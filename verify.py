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


def verify_prediction():
    bl = pd.read_parquet(WORK / "bl.parquet").sort_values("PATNO").reset_index(drop=True)
    np.testing.assert_array_equal(bl.PATNO, panel().query("COHORT==1 and plan==0").PATNO)
    results = get("prediction.json")
    stats = {}
    for name in results:
        motor = name == "motor"
        labels = pd.read_parquet(WORK / (name + ".parquet")).set_index("PATNO")
        ids = labels.index[labels.common]
        common = bl[bl.PATNO.isin(ids)]
        p = np.load(WORK / (name + "_common.npz"), allow_pickle=False)
        np.testing.assert_array_equal(p["pid"], common.PATNO)
        for yy in ["old_y", "new_y"]:
            np.testing.assert_array_equal(p["y"], labels.loc[p["pid"], yy])
        assert labels.loc[ids, "new_gap"].between(21, 27).all()
        np.testing.assert_array_equal(labels.loc[ids, "old_visit"], labels.loc[ids, "new_visit"])
        err = []
        nfold = 0
        for i in range(10):
            for k, (_, idx) in enumerate(KFold(5, shuffle=True, random_state=42100 + i).split(bl)):
                test = common.index.isin(idx)
                np.testing.assert_array_equal(p["fold"][i] == k, test)
                nfold += 1
                for policy, prefix in [("direct", "old_"), ("workflow", "new_")]:
                    cols = common[[prefix + c for c in BASE]].copy()
                    cols.columns = BASE
                    miss = cols.isna().astype(float)
                    median = cols[~test].median()
                    if policy == "workflow":
                        for c in ["handed", "SEX", "PDTRTMNT"]:
                            median[c] = cols.loc[~test, c].mode().iloc[0]
                    cols = cols.fillna(median)
                    if policy == "workflow":
                        hand = cols.pop("handed")
                        cols["left"] = hand.eq(2).astype(float)
                        cols["mixed"] = hand.eq(3).astype(float)
                        cols = pd.concat([cols, miss.add_prefix("missing_")], axis=1)
                    means = cols[~test].mean()
                    std = cols[~test].std(ddof=0).replace(0, 1)
                    x = ((cols - means) / std).to_numpy(float)
                    train = x[~test]
                    y = p["y"][~test]
                    if motor:
                        u, s, vt = np.linalg.svd(train, full_matrices=False)
                        coef = vt.T @ ((s / (s * s + 10)) * (u.T @ (y - y.mean())))
                        pred = np.clip(y.mean() + x[test] @ coef, 0, 52)
                    else:
                        # Newton iterations, unpenalized intercept, penalty inverse C=10.
                        x = np.column_stack([np.ones(len(x)), x])
                        train = x[~test]
                        penalty = np.diag([0] + [10] * (x.shape[1] - 1))
                        beta = np.zeros(x.shape[1])
                        for _ in range(60):
                            prob = 1 / (1 + np.exp(-train @ beta))
                            step = np.linalg.solve(
                                (train.T * (prob * (1 - prob))) @ train + penalty,
                                train.T @ (prob - y) + penalty @ beta,
                            )
                            beta -= step
                            if np.max(abs(step)) < 1e-11:
                                break
                        pred = 1 / (1 + np.exp(-x[test] @ beta))
                    err.append(np.max(abs(pred - p[policy][i, test])))
        assert max(err) < (1e-7 if motor else 1e-5), max(err)
        for sub in ("nominal", "reviewed", "common"):
            a = np.load(WORK / (name + "_" + sub + ".npz"), allow_pickle=False)
            assert len(set(a["pid"])) == len(a["y"])
            for m in set(a.files) - {"fold", "pid", "y"}:
                loss = np.abs(a[m] - a["y"]) if motor else np.square(a[m] - a["y"])
                np.testing.assert_allclose(loss.mean(), results[name][sub][m]["loss"], rtol=1e-11)
        stats[name] = {"folds": nfold, "two_pipelines_max_diff": max(err)}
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
    return True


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
