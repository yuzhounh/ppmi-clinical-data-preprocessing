"""Form-level, temporal and coding checks. The same release anchors every route."""

import numpy as np
import pandas as pd
from sources import KEY, WORK, CUTOFF, RAW, panel, form, save, month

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


def audited_table(key):
    import zipfile

    path = RAW / "diagnosis_medication_20261214"
    matches = sorted(path.glob(f"*{key}*.csv"))
    if len(matches) == 1:
        return pd.read_csv(matches[0], dtype={"PATNO": str}, low_memory=False)
    for archive in sorted(path.glob("*.zip")):
        with zipfile.ZipFile(archive) as z:
            names = [n for n in z.namelist() if key in n and n.endswith(".csv")]
            if len(names) == 1:
                with z.open(names[0]) as f:
                    return pd.read_csv(f, dtype={"PATNO": str}, low_memory=False)
    raise FileNotFoundError(f"Missing {key} source table under {path}")


def baseline_file(name):
    return pd.read_csv(
        RAW / "clinical_20260929" / (name + "_29Sep2026.csv"),
        dtype={"PATNO": str},
        low_memory=False,
    )


def timing(b):
    """The raw start form cannot establish visit completion."""
    start = baseline_file("Baseline_Visit_Start")
    start = start.loc[start.EVENT_ID.eq("BL")].set_index("PATNO")
    people = baseline_file("Participant_Status").set_index("PATNO")
    x = b[KEY + ["cm"]].copy()
    x["start"] = x.PATNO.map(month(start.INFODT))
    x["enrolled"] = x.PATNO.map(month(people.ENROLL_DATE))
    assert x.enrolled.notna().all()
    x["late_start"] = x.start.gt(x.cm)
    x["late_entry"] = x.enrolled.gt(x.cm)
    x["eligible"] = ~(x.late_start | x.late_entry)
    x.to_parquet(WORK / "clock.parquet", index=False)
    return x


def history(b):
    """Resolve contradictory derived ages at the precision of the same records."""
    modern = audited_table("PD_Diagnosis_History")
    prior = audited_table("PD_Features-Archived")
    h = b[KEY + ["cm", "agediag", "ageonset", "age_at_visit"]].copy()
    for t, prefix in [(modern, "current"), (prior, "archive")]:
        t = t.loc[t.EVENT_ID.isin(["SC", "BL"])].copy()
        t["visit"] = month(t.INFODT)
        t["dx"] = month(t.PDDXDT)
        t["sx"] = month(t.SXDT) if prefix == "current" else t.SXYEAR * 12 + t.SXMO
        t = t.set_index("PATNO")
        for c in ["visit", "dx", "sx"]:
            h[prefix + "_" + c] = h.PATNO.map(t[c])
    for f in ["dx", "sx"]:
        a = h["current_" + f]
        v = h["archive_" + f]
        ok = h.current_visit.le(h.cm)
        old = h.archive_visit.le(h.cm)
        conflict = ok & old & a.notna() & v.notna() & a.ne(v)
        h[f] = a.where(ok).fillna(v.where(old)).mask(conflict)
        h[f + "_future"] = (
            a.gt(h.cm)
            | v.gt(h.cm)
            | (h.current_visit.gt(h.cm) & ~(old & v.notna()))
            | (h.archive_visit.gt(h.cm) & ~(ok & a.notna()))
        )
        h[f + "_conflict"] = conflict
    h["same_month"] = h.sx.eq(h.dx)
    gap = h.agediag - h.ageonset
    h["rounded_reversal"] = gap.lt(0) & h.same_month
    h["unresolved"] = (gap.lt(0) & ~h.same_month) | h.sx.gt(h.dx) | h.sx_conflict
    # Confirm a long duration only when the two source dates support the interval.
    h["long_verified"] = (
        gap.gt(40) & (h.dx - h.sx).gt(480) & ((h.dx - h.sx) / 12 - gap).abs().lt(0.15)
    )
    h["unresolved"] |= gap.gt(40) & ~h.long_verified
    h.to_parquet(WORK / "history.parquet", index=False)
    return h


def medication_audit(b, tx):
    """Drug logs describe exposures, not the examination's registered status."""
    prior = audited_table("Use_of_PD_Medication-Archived")
    prior = prior[prior.EVENT_ID.eq("BL") & prior.F_STATUS.eq("S")].copy()
    prior["arch_month"] = month(prior.INFODT)
    w = b[KEY + ["cm", "PDTRTMNT", "LEDD"]].copy()
    w["form_month"] = tx.fm
    w = w.merge(
        prior[KEY + ["arch_month", "PDMEDYN", "ONLDOPA", "ONDOPAG", "ONOTHER"]],
        on=KEY,
        how="left",
        validate="1:1",
    )
    w["flag"] = w.PDTRTMNT.eq(0) & w.LEDD.gt(0)
    w["other_only"] = (
        w.ONOTHER.eq(1) & ~w.ONLDOPA.eq(1) & ~w.ONDOPAG.eq(1) & w.arch_month.eq(w.form_month)
    )
    med = audited_table("LEDD_Concomitant")
    l = med.merge(w.loc[w.flag, ["PATNO", "form_month"]], on="PATNO")
    start = month(l.STARTDT)
    stop = month(l.STOPDT)
    l["boundary"] = start.eq(l.form_month) | stop.eq(l.form_month)
    l["interior"] = start.lt(l.form_month) & (stop.gt(l.form_month) | l.STOPDT.isna())
    l["named"] = l.LEDTRT.str.contains(
        "levodopa|sinemet|madopar|pramipexole|ropinirole|rotigotine|requip|rytary",
        regex=True,
        case=False,
        na=False,
    )
    l["target_possible"] = l.interior & l.named
    # An indication is not established by these product strings.
    for c in ["boundary", "interior", "target_possible"]:
        w[c] = w.PATNO.isin(l.loc[l[c], "PATNO"])
    w.to_parquet(WORK / "dose_review.parquet", index=False)
    return {
        c: int((w.flag & w[c]).sum())
        for c in ["flag", "other_only", "boundary", "interior", "target_possible"]
    }


def treatment_form(q):
    """Use the harmonized combined field first, checking component agreement."""
    tx = q.PDTRTMNT.where(q.PDTRTMNT.isin([0, 1]))
    both_no = q.PDMEDYN.eq(0) & q.DBSYN.eq(0)
    any_yes = q.PDMEDYN.eq(1) | q.DBSYN.eq(1)
    parts = pd.Series(np.select([both_no, any_yes], [0.0, 1.0], default=np.nan), index=q.index)
    return tx.fillna(parts).mask(tx.notna() & parts.notna() & tx.ne(parts))


def select_moca(d, raw, base, release):
    sc = consensus(raw[raw.EVENT_ID.eq("SC")], ["fm", "val"]).set_index("PATNO")
    a = base.copy()
    for c in ["fm", "val", "conflict"]:
        a["sc_" + c] = a.PATNO.map(sc[c])
    for p in ("", "sc_"):
        v = a[p + "val"]
        a[p + "val"] = (v + (v.lt(30) & a.EDUCYRS.le(12)).astype(int)).where(
            a.EDUCYRS.notna() | v.eq(30)
        )
    a["bl_val"] = a.val
    a["bl_fm"] = a.fm
    a["late_published"] = (
        a.val.eq(release) & a.fm.gt(a.cm) | a.sc_val.eq(release) & a.sc_fm.gt(a.cm)
    ) & ~(a.val.eq(release) & a.fm.le(a.cm) | a.sc_val.eq(release) & a.sc_fm.le(a.cm))
    absent = a.conflict.isna()
    outside = a.fm.gt(a.cm) | a.fm.lt(a.cm - 3)
    allow = absent | (
        ~a.conflict.fillna(False).astype(bool) & a.fm.notna() & (outside | a.val.isna())
    )
    use = allow & a.EVENT_ID.eq("BL") & a.sc_fm.notna()
    a["screen"] = use
    a["fallback"] = np.select(
        [use & absent, use & outside, use], ["absent", "outside", "incomplete"], default=""
    )
    if use.any():
        for c in ["fm", "val", "conflict"]:
            a.loc[use, c] = a.loc[use, "sc_" + c]
    return a


def align(d, name, column):
    q = form(name)
    if name == "cog":
        q = q.loc[q.PAG_NAME.eq("COGCATG")].copy()
    fields = ["fm", "val"]
    if name == "vital":
        q["val"] = q.WGTKG / (q.HTCM / 100) ** 2
        q["plausible"] = (q.HTCM.between(100, 250) & q.WGTKG.gt(0)).astype(float)
        fields.append("plausible")
    elif name == "part3":
        q["val"] = treatment_form(q)
    else:
        q["val"] = score(q, name)
    a = d[KEY + ["cm", "EDUCYRS", column]].merge(
        consensus(q, fields), on=KEY, how="left", validate="one_to_one"
    )
    a["late_published"] = a.fm.gt(a.cm) & a.val.eq(a[column])
    a["screen"] = False
    if name == "moca":
        a = select_moca(d, q, a, a[column])
    if name == "vital":
        a["late_published"] = a.fm.gt(a.cm) & a.val.sub(a[column]).abs().le(0.1)
    if name == "part3":
        # For predictors only: the most recent eligible, unambiguous BL status.
        z = q.loc[q.EVENT_ID.eq("BL")].merge(a.loc[a.EVENT_ID.eq("BL"), KEY + ["cm"]], on=KEY)
        assert z.groupby("PATNO").val.nunique(dropna=False).max() == 1
        zs = (
            z[z.fm.sub(z.cm).between(-3, 0)]
            .sort_values("fm")
            .drop_duplicates("PATNO", keep="last")
            .set_index("PATNO")
        )
        a["status_fm"] = a.PATNO.map(zs.fm)
        a["status_val"] = a.PATNO.map(zs.val)
        a["late_published"] = a.PATNO.map(z.groupby("PATNO").fm.min()).gt(a.cm) & a.PATNO.map(
            z.groupby("PATNO").val.first()
        ).eq(a[column])
    a["agrees"] = a.val.sub(a[column]).abs().le(0.1 if name == "vital" else 1e-8)
    if name == "vital":
        a.agrees &= a.plausible.eq(1)
    lower = np.where(a.screen, -6, -3)
    a["dated"] = (a.fm - a.cm).between(lower, 0) & a.fm.le(CUTOFF)
    a["valid"] = a.agrees & a.fm.le(CUTOFF) & (~a.EVENT_ID.eq("BL") | a.dated)
    if name == "moca":
        a["valid"] = a[column].notna() & a.val.notna() & a.dated
    assert a[KEY].equals(d[KEY])
    return a


def baseline(d):
    bl = d.plan.eq(0)
    b = d.loc[bl].copy().reset_index(drop=True)
    clock = timing(b)
    h = history(b)
    ok = clock.eligible
    direct = b[BASE[:1] + BASE[3:]].copy()
    direct["dx"] = b.duration_yrs
    direct["onset"] = b.age - b.ageonset
    direct = direct[BASE]
    orig = direct.copy()
    direct.loc[h.sx_future, "onset"] = np.nan
    direct.loc[h.dx_future, "dx"] = np.nan
    checked = direct.copy()
    checked["age"] = b.age_at_visit
    checked["dx"] = (b.age_at_visit - b.agediag).where(
        b.age_at_visit.ge(b.agediag) & ~h.dx_future & ~h.dx_conflict & orig.dx.notna()
    )
    checked["onset"] = (b.age_at_visit - b.ageonset).where(
        b.age_at_visit.ge(b.ageonset) & ~h.sx_future & ~h.unresolved
    )
    for c, levels in [("handed", [1, 2, 3]), ("SEX", [0, 1]), ("EDUCYRS", range(21))]:
        checked[c] = b[c].where(b[c].isin(levels))
    flags = []
    sources = {}
    d["late_rating"] = False
    extra = {}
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
        full = align(d, name, col)
        if name in ["part2", "cog", "part3"]:
            d[name + "_month"] = full.fm
            d[name + "_quality"] = d[col].where(full.valid)
        a = full.loc[bl].copy().reset_index(drop=True)
        if name == "cog":
            d.loc[bl, "late_rating"] = a.late_published.to_numpy()
            continue
        if name == "part3":
            extra["medication"] = medication_audit(b, a)
            recent = a.status_fm.notna()
            a.loc[recent, "fm"] = a.loc[recent, "status_fm"]
            a.loc[recent, "val"] = a.loc[recent, "status_val"]
            a.loc[recent, "conflict"] = False
            a.loc[recent, "valid"] = a.loc[recent, "val"].eq(a.loc[recent, col])
        direct.loc[a.late_published, col] = np.nan
        checked[col] = (a.val if name == "moca" else b[col]).where(a.valid)
        if name == "vital":
            error = (a.val.sub(b.BMI).abs().le(0.1) & a.plausible.eq(0)) | b.BMI.le(0)
            correct_bmi = direct.BMI.mask(error)
        if name == "moca":
            a.to_parquet(WORK / "moca_review.parquet", index=False)
            extra["moca"] = {
                "selected_bl": (ok & a.valid & ~a.screen).sum(),
                "selected_sc": (ok & a.valid & a.screen).sum(),
                "changed_score": (ok & a.valid & ~a.agrees).sum(),
                "older_screen": (ok & a.valid & a.screen & (a.cm - a.fm).between(4, 6)).sum(),
                "fallback": a.loc[ok & a.valid & a.screen, "fallback"].value_counts().to_dict(),
            }
        conflict = a.conflict.eq(True).fillna(False)
        a["reason"] = np.select(
            [
                ~ok,
                b[col].isna(),
                conflict,
                a.fm.isna(),
                a.fm.gt(a.cm),
                a.fm.lt(a.cm - np.where(a.screen, 6, 3)),
                a.val.isna(),
                ~a.valid,
            ],
            [
                "unresolved_origin",
                "release_missing",
                "conflict",
                "no_source_month",
                "late",
                "early",
                "incomplete",
                "discordant",
            ],
            default="kept",
        )
        assert a.loc[ok, "reason"].eq("kept").equals(checked.loc[ok, col].notna())
        sources[col] = a.loc[ok, "reason"].value_counts().to_dict()
        flags.append(
            pd.DataFrame(
                dict(
                    PATNO=b.PATNO,
                    field=col,
                    cm=b.cm,
                    fm=a.fm,
                    form_value=a.val,
                    screen=a.screen,
                    reason=a.reason,
                    conflict=conflict,
                    late=a.late_published,
                )
            )
        )
    for c in ["age", "dx", "onset", "SEX", "EDUCYRS", "handed"]:
        reason = np.select(
            [~ok, orig[c].isna(), direct[c].isna(), checked[c].isna()],
            ["unresolved_origin", "release_missing", "late", "discordant"],
            default="kept",
        )
        flags.append(
            pd.DataFrame(
                dict(
                    PATNO=b.PATNO,
                    field=c,
                    cm=b.cm,
                    fm=np.nan,
                    form_value=np.nan,
                    screen=False,
                    reason=reason,
                    conflict=False,
                    late=orig[c].notna() & direct[c].isna(),
                )
            )
        )
    audit = pd.concat(flags, ignore_index=True)

    def stacked(x):
        t = x.copy()
        t["PATNO"] = b.PATNO
        return t.melt("PATNO", var_name="field").set_index(["PATNO", "field"]).value

    audit = audit.set_index(["PATNO", "field"])
    audit["release"] = stacked(orig)
    audit["direct"] = stacked(direct)
    audit["selected"] = stacked(checked)
    audit["class"] = audit.reason.replace(
        dict(
            kept="retained",
            conflict="quality",
            incomplete="quality",
            discordant="quality",
            late="time",
            early="time",
            no_source_month="source",
        )
    )
    audit["action"] = np.select(
        [
            audit.reason.eq("unresolved_origin"),
            audit.selected.isna(),
            audit.selected.ne(audit.release) & (audit.index.get_level_values("field") == "moca"),
            audit.selected.ne(audit.release),
        ],
        ["unresolved_origin", "unavailable", "reselected", "rederived"],
        default="unchanged",
    )
    audit.reset_index().to_parquet(WORK / "audit.parquet", index=False)
    u = audit.loc[audit.reason.ne("unresolved_origin")]
    assert not (u.release.isna() & u.selected.notna()).any()
    assert len(u) == 13 * ok.sum()
    stats = dict(
        baseline_source=sources,
        nominal_n=len(b),
        eligible_n=ok.sum(),
        late_entry=clock.late_entry.sum(),
        late_start=clock.late_start.sum(),
        both_late=(clock.late_start & clock.late_entry).sum(),
        starts=clock.start.notna().sum(),
        reversals=(b.agediag < b.ageonset).sum(),
        same_month=h.rounded_reversal.sum(),
        long_verified=h.long_verified.sum(),
        direct_late=u.loc[u.late & u.release.notna()].groupby(level="field").size().to_dict(),
        codes=u["class"].value_counts().to_dict(),
        actions=u.action.value_counts().to_dict(),
        **extra,
    )
    d["eligible"] = d.PATNO.isin(b.loc[ok, "PATNO"])
    out = pd.DataFrame({"PATNO": b.PATNO, "bmi_checked": correct_bmi, "eligible": ok})
    return pd.concat([out, direct.add_prefix("old_"), checked.add_prefix("new_")], axis=1), stats


def pick(d, task):
    motor = task == "motor"
    field = "updrs2_score" if motor else "cogstate"
    short = "part2" if motor else "cog"
    base = d[d.plan.eq(0)].set_index("PATNO")
    base = base.loc[base.eligible]
    orig = base.index if motor else base.index[base.cogstate.eq(1) & ~base.late_rating]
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
    WORK.mkdir(parents=True, exist_ok=True)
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
