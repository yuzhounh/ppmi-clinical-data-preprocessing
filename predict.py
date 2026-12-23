"""Paired fixed-estimator comparisons and separate as-analysed summaries."""

import os

# Limit numerical libraries to one thread before importing them.
os.environ.update(
    {
        key: "1"
        for key in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
)
import platform
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score
from prepare import BASE, CATEGORICAL
from sources import WORK, save

METHODS = ["direct", "bmi", "sources", "workflow"]


def inputs(b):
    def arr(prefix):
        return b[[prefix + "_" + c for c in BASE]].to_numpy(float)

    src = arr("new")
    raw = arr("old")
    fixed = raw.copy()
    fixed[:, BASE.index("BMI")] = b.bmi_checked
    return {"direct": raw, "bmi": fixed, "sources": src, "workflow": src}


def transform(x, t, review):
    center = np.nanmedian(x[t], axis=0)
    if review:
        for c in CATEGORICAL:
            j = BASE.index(c)
            a = x[t, j]
            values, counts = np.unique(a[np.isfinite(a)], return_counts=True)
            center[j] = values[counts.argmax()]
    a = np.where(np.isnan(x), center, x)
    if review:
        j = BASE.index("handed")
        # Right-handed is the reference. The 13 inputs occupy 14 columns.
        a = np.column_stack((np.delete(a, j, axis=1), a[:, j] == 2, a[:, j] == 3))
    sd = a[t].std(axis=0)
    sd[sd == 0] = 1
    return (a - a[t].mean(axis=0)) / sd


def fit_one(kind, x, y, train, test, method):
    # x contains exactly one row per participant. No other records enter the fit.
    assert not (train & test).any()
    z = transform(x, train, method == "workflow")
    if not np.isfinite(z).all():
        raise ValueError("Undefined training transformation")
    if kind == "motor":
        est = Ridge(alpha=10, solver="cholesky").fit(z[train], y[train])
        return np.clip(est.predict(z[test]), 0, 52)
    if np.unique(y[train]).size != 2:
        raise ValueError("Training split lacks a class")
    est = LogisticRegression(C=0.1, tol=1e-9, max_iter=500).fit(z[train], y[train])
    assert est.n_iter_[0] < 500
    return est.predict_proba(z[test])[:, 1]


def partitions(bl):
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(bl))
    dev, test = train_test_split(idx, test_size=0.30, random_state=42100)
    dev = np.sort(dev)
    folds = np.full(len(bl), -1, dtype=int)
    for j, (_, v) in enumerate(KFold(5, shuffle=True, random_state=42101).split(dev)):
        folds[dev[v]] = j
    assert (folds[dev] >= 0).all() and (folds[test] == -1).all()
    pd.DataFrame({"PATNO": bl.PATNO, "partition": folds}).to_parquet(
        WORK / "assignment.parquet", index=False
    )
    return folds


def paired_interval(kind, deltas):
    rng = np.random.default_rng(42410 if kind == "motor" else 42411)
    n = len(deltas)
    draws = deltas[rng.integers(n, size=(2000, n))].mean(axis=1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def describe(kind, y, scores):
    """Rows are independent prediction passes. Average losses within person first."""
    info = {"n": len(y), "target_mean": y.mean(), "sum": y.sum()}

    def loss(p):
        return abs(p - y) if kind == "motor" else (p - y) ** 2

    for m, p in scores.items():
        if not np.isfinite(p).all():
            raise ValueError("Missing prediction")
        info[m] = dict(loss=loss(p).mean(axis=0).mean(), prediction_mean=p.mean())
        if kind == "cognition":
            info[m]["auc"] = (
                float(np.mean([roc_auc_score(y, q) for q in p])) if np.unique(y).size == 2 else None
            )
        if "direct" in scores and m != "direct":
            dl = loss(p) - loss(scores["direct"])
            diff = abs(p - scores["direct"])
            delta = dl.mean(axis=0)
            info[m].update(
                delta=delta.mean(),
                ci=paired_interval(kind, delta),
                abs_shift=diff.mean(),
                median_shift=np.median(diff),
                q95_shift=np.quantile(diff, 0.95),
                better=(dl < -1e-10).mean(),
                worse=(dl > 1e-10).mean(),
            )
    return info


def frame(bl, kind):
    labels = pd.read_parquet(WORK / (kind + ".parquet"))
    b = bl.merge(labels, on="PATNO", how="left", validate="1:1")
    assert b.PATNO.equals(bl.PATNO)
    assert not b.loc[~b.eligible, ["old_y", "new_y"]].notna().any().any()
    return b


def samples(b):
    for key, rows, field, methods in [
        ("common", b.common.eq(True), "new_y", METHODS),
        ("nominal", b.old_y.notna(), "old_y", ["direct"]),
        ("reviewed", b.new_y.notna(), "new_y", ["workflow"]),
    ]:
        z = b.loc[rows].copy()
        z["target"] = z[field]
        yield key, z, methods


def evaluate(kind, key, b, parts, methods):
    y = b.target.to_numpy(float)
    X = inputs(b)
    assert np.isfinite(y).all() and b.PATNO.is_unique
    assert np.all((0 <= y) & (y <= 52)) if kind == "motor" else set(y) == {0.0, 1.0}
    test = parts < 0
    train = ~test
    cv = {m: np.full(train.sum(), np.nan) for m in methods}
    # The five transformations including imputation are fitted before the full training fit.
    for j in range(5):
        valid = parts[train] == j
        for m in methods:
            cv[m][valid] = fit_one(kind, X[m][train], y[train], ~valid, valid, m)
    inside = describe(kind, y[train], {m: p[None, :] for m, p in cv.items()})
    scores = {m: fit_one(kind, X[m], y, train, test, m)[None, :] for m in methods}
    info = describe(kind, y[test], scores)
    info["internal"] = inside
    np.savez_compressed(
        WORK / (kind + "_" + key + ".npz"), pid=b.PATNO.to_numpy(str)[test], y=y[test], **scores
    )
    np.savez_compressed(
        WORK / (kind + "_" + key + "_internal.npz"),
        pid=b.PATNO.to_numpy(str)[train],
        y=y[train],
        fold=parts[train],
        **cv,
    )
    return info


def changes(b):
    raw = inputs(b)
    old = raw["direct"]
    new = raw["workflow"]
    diff = ~np.isclose(old, new, atol=1e-8, rtol=0, equal_nan=True)
    return dict(
        before=int(np.isnan(old).sum()),
        after=int(np.isnan(new).sum()),
        people=diff.any(axis=1).sum(),
        cells=diff.sum(),
        newly_unavailable=(np.isfinite(old) & np.isnan(new)).sum(),
        bmi_only=np.sum(np.isfinite(old) & np.isnan(raw["bmi"])),
        by_field={
            c: [int(np.isnan(x[:, j]).sum()) for x in [old, new]] + [int(diff[:, j].sum())]
            for j, c in enumerate(BASE)
        },
    )


def main():
    bl = pd.read_parquet(WORK / "bl.parquet").sort_values("PATNO").reset_index(drop=True)
    parts = partitions(bl)
    results = {}
    for kind in ["motor", "cognition"]:
        b = frame(bl, kind)
        out = {}
        for key, z, methods in samples(b):
            out[key] = evaluate(kind, key, z, parts[z.index], methods)
            if key == "common":
                out["changes"] = changes(z)
                out["test_changes"] = changes(z.loc[parts[z.index] < 0])
        results[kind] = out
        print(
            kind,
            "train/test",
            out["common"]["internal"]["n"],
            out["common"]["n"],
            [round(out["common"][m]["loss"], 6) for m in METHODS],
            out["common"]["workflow"]["ci"],
        )
    save("prediction.json", results)
    save(
        "environment.json",
        dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            sklearn=sklearn.__version__,
            holdout_seed=42100,
            inner_seed=42101,
            bootstrap_seeds=[42410, 42411, 42420, 42421],
            resamples=2000,
        ),
    )


if __name__ == "__main__":
    main()
