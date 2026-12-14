"""Aggregate table bodies for the four-task manuscript."""

import json
from sources import OUT

T = OUT / "tables"
T.mkdir(parents=True, exist_ok=True)


def read(n):
    return json.loads((OUT / n).read_text(encoding="utf8"))


P = read("prediction.json")
L = read("longitudinal.json")
inputs = read("input.json")
KEY = ["motor", "cognition"]


def tab(name, header, rows, fmt=None):
    fmt = fmt or "l" + "r" * (len(header) - 1)
    body = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + fmt + "@{}}",
        r"\toprule",
        " & ".join(r"\PTh{" + x + "}" for x in header) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        if row is None:
            body.append(r"\addlinespace[3pt]")
            continue
        assert len(row) == len(header)
        body.append(" & ".join(str(x) for x in row) + r" \\")
    body.extend([r"\bottomrule", r"\end{tabular*}"])
    (T / (name + ".tex")).write_text("\n".join(body) + "\n", encoding="utf8")


def n(i):
    return f"{int(i):,}"


def ci(x, scale=1, k=3):
    def plus(a):
        return r"\(" + f"{a * scale:+.{k}f}" + r"\)"

    return plus(x["delta"]) + " [" + plus(x["ci"][0]) + ", " + plus(x["ci"][1]) + "]"


def native():
    a = L["auto"]
    t = L["tx"]
    rows = []
    for k, label in zip(KEY, ["Motor score", "Cognitive status"]):
        v = inputs[k]
        rows.append(
            [label]
            + [
                n(v[x])
                for x in ["n_direct", "n_checked", "only_direct", "only_checked", "both", "common"]
            ]
        )
    for data, labels, title in [
        (t, ("nominal", "verified"), "Treatment"),
        (a, ("simple", "reviewed"), "Autonomic symptoms"),
    ]:
        c = data["common"]
        rows.append(
            [
                title,
                n(data["native"][labels[0]]["n"]),
                n(data["native"][labels[1]]["n"]),
                n(c["only_direct"]),
                n(c["only_review"]),
                n(c.get("overlap", c[labels[0]]["n"])),
                n(c[labels[0]]["n"]),
            ]
        )
    tab(
        "flow_n", ["Analysis", "Direct", "Full", "Direct only", "Full only", "Both", "Paired"], rows
    )
    pairs = []
    sample = []
    for k, label, d in zip(KEY, ["Motor MAE", "Cognitive Brier score"], [3, 4]):
        common = P[k]["common"]
        pairs.append(
            [
                label,
                n(common["n"]),
                f"{common['direct']['loss']:.{d}f}",
                f"{common['workflow']['loss']:.{d}f}",
                ci(common["workflow"], 1, d),
            ]
        )
        sample.append(
            [
                label,
                f"{P[k]['nominal']['direct']['loss']:.{d}f}",
                f"{P[k]['reviewed']['workflow']['loss']:.{d}f}",
            ]
        )
    for h in (24, 27):
        label = "First treatment record by " + str(h) + " months (\\%)"
        c = t["common"]
        pairs.append(
            [
                label,
                n(c["verified"]["n"]),
                f"{100 * c['nominal']['risk' + str(h)]:.2f}",
                f"{100 * c['verified']['risk' + str(h)]:.2f}",
                ci(c["diff" + str(h)], 100, 2),
            ]
        )
        sample.append(
            [label]
            + [f"{100 * t['native'][s]['risk' + str(h)]:.2f}" for s in ["nominal", "verified"]]
        )
    label = "Autonomic slope (points/year)"
    c = a["common"]
    pairs.append(
        [
            label,
            n(c["reviewed"]["n"]),
            f"{c['simple']['slope']:.4f}",
            f"{c['reviewed']['slope']:.4f}",
            ci(c["diff"], 1, 4),
        ]
    )
    sample.append([label] + [f"{a['native'][s]['slope']:.4f}" for s in ["simple", "reviewed"]])
    tab(
        "paired_workflow",
        ["Measure", "People", "Direct", "Full", "Difference [95\\% interval]"],
        pairs,
    )
    tab("own_sample", ["Measure", "Direct", "Full"], sample)


def bridge():
    rows = []
    for k, label in zip(KEY, ["Motor", "Cognition"]):
        c = P[k]["common"]
        mult = 1 if k == "motor" else 100
        for i, name in enumerate(["direct", "bmi", "sources", "workflow"]):
            x = c[name]
            rows.append(
                [
                    label if not i else "",
                    ["Direct", "BMI only", "Source and timing", "Full workflow"][i],
                    f"{x['loss']:.{3 if k == 'motor' else 4}f}",
                    f"{x['auc']:.3f}" if "auc" in x else "---",
                ]
                + (
                    [f"{x[a] * mult:.2f}" for a in ["abs_shift", "median_shift", "q95_shift"]]
                    if i
                    else ["---"] * 3
                )
            )
        if k == "motor":
            rows.append(None)
    tab("bridges", ["Task", "Processing", "Loss", "AUC", "Mean", "Median", "P95"], rows, "llrrrrr")
    c = [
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
    labs = [
        "Age",
        "Years after diagnosis",
        "Years after first symptoms",
        "Sex",
        "Education",
        "Handedness",
        "Body mass index",
        "Depression",
        "Sleepiness",
        "State anxiety",
        "Treatment status",
        "Cognitive screen",
        "Motor score",
    ]
    rows = [
        [lab] + [n(v) for k in KEY for v in P[k]["changes"]["by_field"][f]]
        for f, lab in zip(c, labs)
    ]
    rows += [
        None,
        ["All fields"] + [n(P[k]["changes"][f]) for k in KEY for f in ["before", "after", "cells"]],
    ]
    tab(
        "field_missing",
        ["Predictor", "M direct", "M full", "M changed", "C direct", "C full", "C changed"],
        rows,
    )


def others():
    t = L["tx"]
    rows = []
    for section, names in [
        ("common", ["nominal", "calendar", "verified"]),
        ("native", ["nominal", "calendar", "verified", "withhold"]),
    ]:
        for i, name in enumerate(names):
            d = t[section][name]
            rows.append(
                [
                    ("Paired" if section == "common" else "Own") if i == 0 else "",
                    ["Scheduled", "Visit month", "Full workflow", "Withhold conflicts"][i],
                    n(d["n"]),
                    n(d["events"]),
                    n(d["at_risk24"]),
                    n(d["at_risk27"]),
                    f"{d['risk24'] * 100:.2f}",
                    f"{d['risk27'] * 100:.2f}",
                ]
            )
        rows.append(None)
    tab(
        "treatment",
        ["Set", "Rule", "People", "Events", "Risk 24", "Risk 27", "At 24", "At 27"],
        rows[:-1],
        "llrrrrrr",
    )
    rows = []
    a = L["auto"]
    for section, names in [
        ("common", ["simple", "scoring", "reviewed"]),
        ("native", ["simple", "recode", "strict", "reviewed"]),
    ]:
        for i, name in enumerate(names):
            d = a[section][name]
            rows.append(
                [
                    ("Paired" if section == "common" else "Own") if i == 0 else "",
                    {
                        "simple": "Direct",
                        "scoring": "Scoring only",
                        "recode": "Recode 9",
                        "strict": "Complete scores",
                        "reviewed": "Full workflow",
                    }[name],
                    n(d["n"]),
                    n(d["visits"]),
                    f"{d['baseline_mean']:.3f}",
                    f"{d['median_span']:.2f}",
                    f"{d['slope']:.4f}",
                ]
            )
        rows.append(None)
    tab(
        "symptoms",
        ["Set", "Rule", "People", "Visits", "Baseline", "Span", "Slope"],
        rows[:-1],
        "llrrrrr",
    )
    rows = []
    for k, label in zip(KEY, ["Motor", "Cognition"]):
        for i, (nm, mode) in enumerate(
            [
                ("nominal", "direct"),
                ("reviewed", "workflow"),
                ("common", "direct"),
                ("common", "workflow"),
            ]
        ):
            c = P[k][nm]
            d = c[mode]
            rows.append(
                [
                    label if not i else "",
                    ["Direct", "Full", "Paired direct", "Paired full"][i],
                    n(c["n"]),
                    f"{c['target_mean']:.4f}",
                    f"{d['prediction_mean']:.4f}",
                    f"{d['loss']:.4f}",
                    f"{d['auc']:.3f}" if "auc" in d else "---",
                ]
            )
        rows.append(None)
    tab(
        "task_detail",
        ["Task", "Analysis", "People", "Observed", "Predicted", "Loss", "AUC"],
        rows[:-1],
        "llrrrrr",
    )


if __name__ == "__main__":
    assert read("verification.json")["status"] == "passed"
    native()
    bridge()
    others()
