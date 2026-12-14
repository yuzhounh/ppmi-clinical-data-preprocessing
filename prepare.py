"""Form-level, temporal and coding checks. The same release anchors every route."""

import numpy as np
import pandas as pd
from sources import KEY, WORK, CUTOFF, panel, form, save

BASE = [
    "age",
    "dx",
    "onset",
    "SEX",
    "EDUCYRS",
    "handed",
    "BMI",
    "gds",
    "ess",
    "stai_state",
    "PDTRTMNT",
    "moca",
    "updrs2_score",
]
CATEGORICAL = ["SEX", "handed", "PDTRTMNT"]
MOCA = (
    "MCAALTTM MCACUBE MCACLCKC MCACLCKN MCACLCKH MCALION MCARHINO MCACAMEL MCAFDS MCABDS "
    "MCAVIGIL MCASER7 MCASNTNC MCAVF MCAABSTR MCAREC1 MCAREC2 MCAREC3 MCAREC4 MCAREC5 "
    "MCADATE MCAMONTH MCAYR MCADAY MCAPLACE MCACITY"
).split()
PART2 = "NP2SPCH NP2SALV NP2SWAL NP2EAT NP2DRES NP2HYGN NP2HWRT NP2HOBB NP2TURN NP2TRMR NP2RISE NP2WALK NP2FREZ".split()
GDS = "GDSSATIS GDSDROPD GDSEMPTY GDSBORED GDSGSPIR GDSAFRAD GDSHAPPY GDSHLPLS GDSHOME GDSMEMRY GDSALIVE GDSWRTLS GDSENRGY GDSHOPLS GDSBETER".split()


def items(t, cols, lower, upper):
    v = t[cols].apply(pd.to_numeric, errors="coerce")
    return v.where(v.ge(lower) & v.le(upper, axis=1) & v.mod(1).eq(0))


def score(t, name):
    if name == "cog":
        return t.COGSTATE.where(t.COGSTATE.isin([1, 2, 3]))
    if name == "part3":
        return t.PDTRTMNT.where(t.PDTRTMNT.isin([0, 1]))
    if name == "part2":
        v = items(t, PART2, 0, 4)
    elif name == "moca":
        hi = pd.Series(1, index=MOCA)
        hi.update(pd.Series({"MCASER7": 3, "MCASNTNC": 2, "MCAABSTR": 2}))
        v = items(t, MOCA, 0, hi)
    elif name == "mood":
        v = items(t, GDS, 0, 1)
        reverse = "GDSSATIS GDSGSPIR GDSHAPPY GDSALIVE GDSENRGY".split()
        v[reverse] = 1 - v[reverse]
    elif name == "sleep":
        v = items(t, ["ESS" + str(i) for i in range(1, 9)], 0, 3)
    elif name == "anxiety":
        v = items(t, ["STAIAD" + str(i) for i in range(1, 21)], 1, 4)
        reverse = ["STAIAD" + str(i) for i in [1, 2, 5, 8, 10, 11, 15, 16, 19, 20]]
        v[reverse] = 5 - v[reverse]
    else:
        raise KeyError(name)
    return v.sum(axis=1, min_count=v.shape[1])


def consensus(t, cols):
    # Collapse only if every record agrees in score and month, including missingness.
    count = t.groupby(KEY)[cols].nunique(dropna=False)
    out = t.drop_duplicates(KEY).set_index(KEY)[cols].copy()
    conflict = count.gt(1).any(axis=1)
    out.loc[conflict[conflict].index, cols] = np.nan
    out["conflict"] = conflict
    return out.reset_index()


def align(d, name, column):
    q = form(name)
    if name == "cog":
        # The curated investigator rating uses the routine page, not retrospective review.
        q = q.loc[q.PAG_NAME.eq("COGCATG")].copy()
    if name == "vital":
        q["val"] = q.WGTKG / (q.HTCM / 100) ** 2
        q["plausible"] = (q.HTCM.between(100, 250) & q.WGTKG.gt(0)).astype(float)
        fields = ["fm", "val", "plausible"]
    else:
        q["val"] = score(q, name)
        fields = ["fm", "val"]
    a = d[KEY + ["cm", "EDUCYRS", column]].merge(
        consensus(q, fields), on=KEY, how="left", validate="one_to_one"
    )
    if name == "moca":
        screening = consensus(q[q.EVENT_ID.eq("SC")], fields).set_index("PATNO")
        # Screening is a fallback only when there is no baseline form.
        absent = a.conflict.isna() & a.EVENT_ID.eq("BL")
        if absent.any():
            for c in fields + ["conflict"]:
                a.loc[absent, c] = a.loc[absent, "PATNO"].map(screening[c])
        a.val = (a.val + (a.EDUCYRS.le(12) & a.val.lt(30)).astype(int)).where(
            a.EDUCYRS.notna() | a.val.eq(30)
        )
    a["agrees"] = (a.val - a[column]).abs().le(0.1 if name == "vital" else 1e-8)
    if name == "vital":
        a.agrees &= a.plausible.eq(1)
    t = a.EVENT_ID.eq("BL")
    a["dated"] = a.fm.sub(a.cm).between(-3, 0) & a.fm.le(CUTOFF)
    a["valid"] = a.agrees & a.fm.le(CUTOFF) & (~t | a.dated)
    reasons = np.select(
        [
            a[column].isna(),
            a.conflict.eq(True).fillna(False),
            a.fm.isna(),
            t & a.fm.gt(a.cm),
            t & a.fm.lt(a.cm - 3),
            a.val.isna(),
            ~a.agrees,
            ~a.valid,
        ],
        [
            "release_missing",
            "conflict",
            "no_source_month",
            "late",
            "early",
            "incomplete",
            "discordant",
            "post_cutoff",
        ],
        default="kept",
    )
    counts = pd.Series(reasons)[t].value_counts().to_dict()
    assert a[KEY].equals(d[KEY]) and len(a) == len(d)
    return a, counts


def baseline(d):
    bl = d.plan.eq(0)
    b = d[bl].copy()
    direct = b[BASE[:1] + BASE[3:]].copy()
    direct["dx"] = b.duration_yrs
    direct["onset"] = b.age - b.ageonset
    direct = direct[BASE]
    checked = direct.copy()
    checked["age"] = b.age_at_visit
    checked["dx"] = (b.age_at_visit - b.agediag).where(b.age_at_visit.ge(b.agediag))
    gap = b.agediag - b.ageonset
    checked["onset"] = (b.age_at_visit - b.ageonset).where(
        b.age_at_visit.ge(b.ageonset) & ~(gap.lt(0) | gap.gt(40))
    )
    for c, levels in [("handed", [1, 2, 3]), ("SEX", [0, 1]), ("EDUCYRS", range(21))]:
        checked[c] = b[c].where(b[c].isin(levels))
    sources = {}
    for name, col in [
        ("vital", "BMI"),
        ("mood", "gds"),
        ("sleep", "ess"),
        ("anxiety", "stai_state"),
        ("moca", "moca"),
        ("part2", "updrs2_score"),
        ("part3", "PDTRTMNT"),
        ("cog", "cogstate"),
    ]:
        a, sources[col] = align(d, name, col)
        if col != "cogstate":
            checked[col] = b[col].where(a.valid)
        if name == "vital":
            error = (a.val.sub(d.BMI).abs().le(0.1) & a.plausible.eq(0) & a.fm.eq(d.cm)) | d.BMI.le(
                0
            )
            correct_bmi = b.BMI.mask(error.loc[b.index])
        if name in ["part2", "cog", "part3"]:
            d[name + "_month"] = a.fm
            d[name + "_quality"] = d[col].where(a.valid)
    unknown_tx = b.PDTRTMNT.eq(0) & b.LEDD.gt(0)
    checked.loc[unknown_tx, "PDTRTMNT"] = np.nan
    source_changes = {
        "baseline_source": sources,
        "nominal_n": len(b),
        "treatment_conflicts": int(unknown_tx.sum()),
        "reversed_onset": int(gap.lt(0).sum()),
        "prolonged_onset": int(gap.gt(40).sum()),
    }
    out = pd.DataFrame({"PATNO": b.PATNO, "bmi_checked": correct_bmi})
    return pd.concat(
        [out, direct.add_prefix("old_"), checked.add_prefix("new_")], axis=1
    ).reset_index(drop=True), source_changes


def pick(d, task):
    motor = task == "motor"
    field = "updrs2_score" if motor else "cogstate"
    short = "part2" if motor else "cog"
    base = d[d.plan.eq(0)].set_index("PATNO")
    orig = base.index if motor else base.index[base.cogstate.eq(1)]
    usable = base.index if motor else base.index[base.cog_quality.eq(1)]
    observed = d[field].notna() if motor else d[field].isin([1, 2, 3])
    a = d[d.PATNO.isin(orig) & d.plan.eq(24) & observed].copy()
    a = a.set_index("PATNO")[[field, "EVENT_ID", "gap"]].rename(
        columns={field: "old_y", "EVENT_ID": "old_visit", "gap": "old_gap"}
    )
    b = d[d.PATNO.isin(usable) & d.plan.gt(0) & d[short + "_quality"].notna()].copy()
    b["new_gap"] = b[short + "_month"] - b.blm
    b = b[b.new_gap.between(21, 27)].copy()
    b["distance"] = (b.new_gap - 24).abs()
    b = (
        b[~b.duplicated(["PATNO", "new_gap"], keep=False)]
        .sort_values(["distance", "new_gap"])
        .drop_duplicates("PATNO")
    )
    b = b.set_index("PATNO")[[field, "EVENT_ID", "new_gap"]].rename(
        columns={field: "new_y", "EVENT_ID": "new_visit"}
    )
    z = a.join(b, how="outer")
    if not motor:
        for col in ["old_y", "new_y"]:
            z[col] = z[col].map({1: 0.0, 2: 1.0, 3: 1.0})
    z["common"] = z.old_y.eq(z.new_y) & z.old_visit.eq(z.new_visit)
    stats = dict(
        bl_direct=len(orig),
        bl_checked=len(usable),
        n_direct=len(a),
        n_checked=len(b),
        both=int((z.old_y.notna() & z.new_y.notna()).sum()),
        common=int(z.common.sum()),
        only_direct=int(z.new_y.isna().sum()),
        only_checked=int(z.old_y.isna().sum()),
        outside_nominal_clock=int((~a.old_gap.between(21, 27)).sum()),
    )
    return z.reset_index(), stats


def treatment(d):
    routes = {}
    for nm in ["nominal", "calendar", "verified", "withhold"]:
        frame = d.copy()
        q = nm in ["verified", "withhold"]
        frame["state"] = frame.part3_quality if q else frame.PDTRTMNT
        # Use INFODT for treatment documentation. EXAMDT dates a motor examination.
        # All origins are the baseline month. Require a recorded negative status.
        if nm == "withhold":
            frame.loc[frame.state.eq(0) & frame.LEDD.gt(0), "state"] = np.nan
        frame["time"] = (
            frame.plan if nm == "nominal" else frame.part3_month - frame.blm if q else frame.gap
        )
        bl = frame[frame.plan.eq(0) & frame.state.eq(0)].PATNO
        rows = frame[
            frame.PATNO.isin(bl) & frame.plan.gt(0) & frame.time.gt(0) & frame.state.isin([0, 1])
        ]
        rows = rows.groupby(["PATNO", "time"]).state.agg(["min", "max"]).reset_index()
        rows = rows[rows["min"] == rows["max"]]
        first = rows[rows["min"].eq(1)].groupby("PATNO").time.min()
        last = rows.groupby("PATNO").time.max()
        rec = first.reindex(last.index)
        routes[nm] = pd.DataFrame(
            {nm + "_time": rec.fillna(last), nm + "_event": rec.notna().astype(float)}
        )
        yield nm, len(bl), routes[nm]


def autonomic(d):
    data = d.loc[d.plan.le(36), KEY + ["plan", "cm", "blm"]].copy()
    raw = form("scopa")
    orig = raw[["SCAU" + str(i) for i in range(1, 22)]].apply(pd.to_numeric, errors="coerce")
    a = orig.where(orig.isin([0, 1, 2, 3]))
    b = a.mask(orig.eq(9), 3)
    raw["simple"] = a.sum(axis=1, min_count=18)
    raw["recode"] = b.sum(axis=1, min_count=18)
    raw["strict"] = b.sum(axis=1, min_count=21)
    fields = ["fm", "simple", "recode", "strict"]
    t = data.merge(consensus(raw, fields), on=KEY, how="left", validate="one_to_one")
    t["scheduled"] = t.plan / 12
    bl = t[t.plan.eq(0)].set_index("PATNO")
    t["dated"] = (t.fm - t.PATNO.map(bl.fm)) / 12
    eligible = (t.fm - t.cm).abs().le(3) & t.fm.le(CUTOFF) & (t.plan.eq(0) | t.dated.gt(0))
    t["reviewed"] = t.strict.where(eligible)
    t.loc[t.reviewed.notna() & t.duplicated(["PATNO", "fm"], keep=False), "reviewed"] = np.nan
    return t


def main():
    p = panel()
    d = p.loc[p.COHORT.eq(1)].reset_index(drop=True)
    b, stats = baseline(d)
    b.to_parquet(WORK / "bl.parquet", index=False)
    for task in ["motor", "cognition"]:
        tab, stats[task] = pick(d, task)
        tab.to_parquet(WORK / (task + ".parquet"), index=False)
    tabs = []
    stats["tx"] = {}
    for nm, bl, tab in treatment(d):
        stats["tx"][nm] = dict(bl=bl, n=len(tab), events=tab[nm + "_event"].sum())
        tabs.append(tab)
    pd.concat(tabs, axis=1).sort_index().reset_index().to_parquet(WORK / "tx.parquet", index=False)
    auto = autonomic(p[p.COHORT.eq(4)])
    auto.to_parquet(WORK / "auto.parquet", index=False)
    stats["prodromal"] = int(auto.PATNO.nunique())
    stats["scopa_visits"] = int(len(auto))
    stats["scopa_conflict"] = int(auto.conflict.eq(True).sum())
    save("input.json", stats)
    print({k: v for k, v in stats.items() if k != "baseline_source"})


if __name__ == "__main__":
    main()
