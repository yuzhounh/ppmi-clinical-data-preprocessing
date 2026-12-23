"""Independent checks of eligibility, regressions, product limits and within-person slopes."""

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.model_selection import KFold
from sources import OUT, WORK, KEY, panel, form, save, CUTOFF
import json
from prepare import BASE


def get(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def alternate_fit(train, test, y, policy, motor):
    """Fit with pandas transformations, an SVD ridge solution or a Newton logit."""
    x = pd.concat([train, test], ignore_index=True).copy()
    n = len(train)
    fill = train.median()
    if policy == "workflow":
        for c in ["handed", "SEX", "PDTRTMNT"]:
            fill[c] = train[c].mode().iat[0]
    x = x.fillna(fill)
    if policy == "workflow":
        hand = x.pop("handed")
        x["left"] = hand.eq(2).astype(float)
        x["mixed"] = hand.eq(3).astype(float)
        assert x.shape[1] == 14
    z = ((x - x.iloc[:n].mean()) / x.iloc[:n].std(ddof=0).replace(0, 1)).to_numpy(float)
    if motor:
        u, s, vt = np.linalg.svd(z[:n], full_matrices=False)
        coef = vt.T @ ((s / (s * s + 10)) * (u.T @ (y - y.mean())))
        return np.clip(y.mean() + z[n:] @ coef, 0, 52)
    z = np.column_stack([np.ones(len(z)), z])
    a = z[:n]
    penalty = np.diag([0] + [10] * (z.shape[1] - 1))
    beta = np.zeros(z.shape[1])
    for _ in range(60):
        prob = 1 / (1 + np.exp(-a @ beta))
        step = np.linalg.solve(
            (a.T * (prob * (1 - prob))) @ a + penalty, a.T @ (prob - y) + penalty @ beta
        )
        beta -= step
        if np.max(abs(step)) < 1e-11:
            break
    return 1 / (1 + np.exp(-z[n:] @ beta))


def verify_prediction():
    b = pd.read_parquet(WORK / "bl.parquet").sort_values("PATNO").reset_index(drop=True)
    np.testing.assert_array_equal(b.PATNO, panel().query("COHORT==1 and plan==0").PATNO)
    assignment = pd.read_parquet(WORK / "assignment.parquet")
    np.testing.assert_array_equal(b.PATNO, assignment.PATNO)
    order = np.random.RandomState(42100).permutation(len(b))
    held = order[: int(np.ceil(0.3 * len(b)))]
    dev = np.sort(order[len(held) :])
    part = np.full(len(b), -1, dtype=int)
    for j, g in enumerate(np.array_split(np.random.RandomState(42101).permutation(dev), 5)):
        part[g] = j
    np.testing.assert_array_equal(part, assignment.partition)
    results = get("prediction.json")
    stats = {}
    for name, tasks in results.items():
        motor = name == "motor"
        labels = pd.read_parquet(WORK / (name + ".parquet")).set_index("PATNO")
        ids = labels.index[labels.common]
        assert labels.loc[ids, "new_gap"].between(21, 27).all()
        np.testing.assert_array_equal(labels.loc[ids, "old_visit"], labels.loc[ids, "new_visit"])
        np.testing.assert_array_equal(labels.loc[ids, "old_y"], labels.loc[ids, "new_y"])
        err = []
        for key, field, meth in [
            ("common", "new_y", ["direct", "bmi", "sources", "workflow"]),
            ("nominal", "old_y", ["direct"]),
            ("reviewed", "new_y", ["workflow"]),
        ]:
            eligible = ids if key == "common" else labels[field].dropna().index
            subset = b.PATNO.isin(eligible).to_numpy()
            assert b.eligible[subset].all()
            y = b.PATNO.map(labels[field]).to_numpy()
            for suffix in ["_internal", ""]:
                data = np.load(WORK / (name + "_" + key + suffix + ".npz"), allow_pickle=False)
                rows = subset & ((part >= 0) if suffix else (part < 0))
                np.testing.assert_array_equal(data["pid"], b.PATNO[rows])
                np.testing.assert_array_equal(data["y"], y[rows])
                info = tasks[key]["internal"] if suffix else tasks[key]
                if suffix:
                    np.testing.assert_array_equal(data["fold"], part[rows])
                for policy in meth:
                    start = "old_" if policy in ["direct", "bmi"] else "new_"
                    x = b[[start + c for c in BASE]].copy()
                    x.columns = BASE
                    if policy == "bmi":
                        x["BMI"] = b.bmi_checked
                    saved = data[policy].ravel()
                    loss = abs(saved - y[rows]) if motor else (saved - y[rows]) ** 2
                    np.testing.assert_allclose(loss.mean(), info[policy]["loss"], rtol=1e-12)
                    for k in range(5) if suffix else [-1]:
                        train = subset & (part >= 0) & (part != k)
                        test = subset & (part == k)
                        output = alternate_fit(x.loc[train], x.loc[test], y[train], policy, motor)
                        err.append(abs(output - saved[part[rows] == k]).max())
        assert max(err) < (1e-7 if motor else 1e-5), max(err)
        stats[name] = {"fits": len(err), "maximum_absolute_difference": max(err)}
    return stats


def verify_followup():
    d = pd.read_parquet(WORK / "tx.parquet")
    u = get("longitudinal.json")
    together = d.dropna(subset=["nominal_time", "verified_time"])
    for key, rows in [("native", d), ("common", together)]:
        for name in (
            ["nominal", "calendar", "verified", "withhold"]
            if key == "native"
            else ["nominal", "calendar", "verified"]
        ):
            f = rows.dropna(subset=[name + "_time"])
            k = KaplanMeierFitter().fit(f[name + "_time"], f[name + "_event"])
            for horizon in [24, 27]:
                np.testing.assert_allclose(
                    1 - k.predict(horizon), u["tx"][key][name]["risk" + str(horizon)], atol=1e-10
                )
    check = together[
        (together.nominal_event == 1)
        & (together.nominal_time <= 24)
        & ((together.verified_time > 24) | (together.verified_event == 0))
    ]
    a = (check.verified_time.between(25, 27) & check.verified_event.eq(1)).sum()
    b = (check.verified_time.gt(27) & check.verified_event.eq(1)).sum()
    c = (check.verified_event == 0).sum()
    assert a + b + c == len(check) == u["tx"]["common"]["no_longer_by24"]
    auto = pd.read_parquet(WORK / "auto.parquet")
    cross = auto.dropna(subset=["reviewed", "simple"])
    groups = [x for _, x in cross.groupby("PATNO") if x.plan.min() == 0 and len(x) > 1]
    for m, y, t in [
        ("simple", "simple", "plan"),
        ("scoring", "reviewed", "plan"),
        ("reviewed", "reviewed", "fm"),
    ]:
        # Pairwise difference identity for within-participant OLS.
        den = 0.0
        num = 0.0
        for g in groups:
            time = g[t].to_numpy() / 12
            score = g[y].to_numpy()
            dt = np.subtract.outer(time, time)
            num += np.sum(dt * np.subtract.outer(score, score)) / len(g)
            den += np.sum(dt * dt) / len(g)
        np.testing.assert_allclose(num / den, u["auto"]["common"][m]["slope"], atol=1e-11)
    return {
        "km_estimates": 14,
        "slopes": 3,
        "moved_from_24": len(check),
        "record_25_27": a,
        "later": b,
        "now_censored": c,
    }


def verify_inputs():
    d = panel()
    bl = d[(d.COHORT == 1) & (d.plan == 0)].sort_values("PATNO")
    raw = bl.merge(form("vital")[KEY + ["fm", "WGTKG", "HTCM"]], how="left", on=KEY, validate="1:1")
    invalid = raw.HTCM.notna() & ~raw.HTCM.between(100, 250)
    invalid_ids = raw.loc[invalid, "PATNO"]
    z = pd.read_parquet(WORK / "bl.parquet")
    assert z.loc[z.PATNO.isin(invalid_ids), "new_BMI"].isna().all()
    assert z.new_stai_state.dropna().between(20, 80).all()
    assert z.new_updrs2_score.dropna().between(0, 52).all()
    for n in ["motor", "cognition"]:
        p = pd.read_parquet(WORK / (n + ".parquet"))
        field = "updrs2_score" if n == "motor" else "cogstate"
        src = bl[["PATNO", "cogstate"]].merge(
            d[d.EVENT_ID.eq("V06")][["PATNO", field]].rename(columns={field: "target"})
        )
        if n == "cognition":
            src = src.loc[src.cogstate.eq(1) & src.target.isin([1, 2, 3])]
        src = src.dropna(subset=["target"])
        source_clock = pd.read_parquet(WORK / "clock.parquet")
        assert source_clock.eligible.eq(
            ~(source_clock.cm.lt(source_clock.enrolled) | source_clock.cm.lt(source_clock.start))
        ).all()
        src = src[src.PATNO.isin(source_clock.loc[source_clock.eligible, "PATNO"])]
        if n == "cognition":
            c = form("cog")
            c = c[(c.EVENT_ID == "BL") & (c.PAG_NAME == "COGCATG") & c.COGSTATE.eq(1)]
            src = src[
                src.PATNO.map(c.set_index("PATNO").fm).le(src.PATNO.map(bl.set_index("PATNO").cm))
            ]
        assert set(src.PATNO) == set(p.loc[p.old_y.notna(), "PATNO"])
        if n == "cognition":
            expected = src.set_index("PATNO").target.isin([2, 3]).astype(float)
            np.testing.assert_array_equal(
                p.set_index("PATNO").loc[expected.index, "old_y"], expected
            )
        candidate = p.loc[p.new_y.notna()].merge(
            d[KEY + ["blm", "COHORT"]], left_on=["PATNO", "new_visit"], right_on=KEY, validate="1:1"
        )
        forms = form("part2" if n == "motor" else "cog")
        if n == "cognition":
            forms = forms.loc[forms.PAG_NAME.eq("COGCATG")]
            baseline = forms.loc[forms.EVENT_ID.eq("BL") & forms.PATNO.isin(candidate.PATNO)]
            assert set(baseline.PATNO) == set(candidate.PATNO) and baseline.COGSTATE.eq(1).all()
        candidate = candidate.merge(forms, on=KEY, validate="1:1", how="left")
        assert (candidate.fm <= CUTOFF).all()
        np.testing.assert_array_equal(candidate.fm - candidate.blm, candidate.new_gap)
        if n == "motor":
            np.testing.assert_array_equal(
                candidate.filter(regex="^NP2(?!PTOT)").sum(axis=1), candidate.new_y
            )
        else:
            assert candidate.COGSTATE.isin([1, 2, 3]).all()
            np.testing.assert_array_equal(
                candidate.COGSTATE.isin([2, 3]).astype(float), candidate.new_y
            )
    a = pd.read_parquet(WORK / "audit.parquet")
    v = a[a.reason.ne("unresolved_origin")]
    assert not (v.selected.notna() & v.release.isna()).any()
    assert not (v.direct.notna() & v.late).any()
    dated = v[v.fm.notna() & v.selected.notna()]
    assert (dated.cm - dated.fm).between(0, np.where(dated.screen, 6, 3)).all()
    assert (dated.loc[dated.screen, "field"] == "moca").all()
    assert (
        v.selected.isna().sum()
        == v.release.isna().sum() + (v.release.notna() & v.selected.isna()).sum()
    )
    return {"eligible_cells": len(v), "unavailable": v.selected.isna().sum()}


if __name__ == "__main__":
    import lifelines

    data = {
        "source_checks": verify_inputs(),
        "prediction": verify_prediction(),
        "longitudinal": verify_followup(),
        "lifelines": lifelines.__version__,
        "status": "passed",
    }
    print(data)
    save("verification.json", data)
