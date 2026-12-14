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
REPEATS = 10


def inputs(b):
    def arr(prefix):
        return b[[prefix + "_" + c for c in BASE]].to_numpy(float)

    src = arr("new")
    raw = arr("old")
    fixed = raw.copy()
    fixed[:, BASE.index("BMI")] = b.bmi_checked
    return {"direct": raw, "bmi": fixed, "sources": src, "workflow": src}


def folds(n):
    split = np.full((REPEATS, n), -1, dtype=np.int8)
    for i in range(REPEATS):
        for j, (_, z) in enumerate(
            KFold(n_splits=5, shuffle=True, random_state=42100 + i).split(np.arange(n))
        ):
            split[i, z] = j
    return split


def transform(x, t, review):
    miss = np.isnan(x)
    center = np.nanmedian(x[t], axis=0)
    if review:
        for c in CATEGORICAL:
            j = BASE.index(c)
            a = x[t, j]
            values, counts = np.unique(a[np.isfinite(a)], return_counts=True)
            center[j] = values[counts.argmax()]
    a = np.where(miss, center, x)
    if review:
        j = BASE.index("handed")
        # Reference category is right-handed. The missingness flag is separate.
        a = np.column_stack((np.delete(a, j, axis=1), a[:, j] == 2, a[:, j] == 3, miss))
    sd = a[t].std(axis=0)
    sd[sd == 0] = 1
    return (a - a[t].mean(axis=0)) / sd


def evaluate(kind, key, b, parts, methods):
    y = b["target"].to_numpy(float)
    X = inputs(b)
    assert np.isfinite(y).all() and b.PATNO.is_unique
    if kind == "motor":
        assert np.all((0 <= y) & (y <= 52))
    else:
        assert set(y) == {0.0, 1.0}
    scores = {m: np.full(parts.shape, np.nan) for m in methods}
    for i, f in enumerate(parts):
        for j in range(5):
            t = f != j
            for m in methods:
                z = transform(X[m], t, m == "workflow")
                if kind == "motor":
                    est = Ridge(alpha=10, solver="cholesky").fit(z[t], y[t])
                    p = np.clip(est.predict(z[~t]), 0, 52)
                else:
                    est = LogisticRegression(C=0.1, tol=1e-9, max_iter=500).fit(z[t], y[t])
                    assert est.n_iter_[0] < 500
                    p = est.predict_proba(z[~t])[:, 1]
                scores[m][i, ~t] = p
    info = {"n": len(b), "target_mean": y.mean(), "sum": y.sum()}
    for m, p in scores.items():
        assert np.isfinite(p).all()
        loss = abs(p - y) if kind == "motor" else (p - y) ** 2
        info[m] = dict(
            loss=loss.mean(), repeats=loss.mean(axis=1).tolist(), prediction_mean=p.mean()
        )
        if kind == "cognition":
            info[m]["auc"] = np.mean([roc_auc_score(y, q) for q in p])
        if key == "common":
            base = scores["direct"]
            dl = loss - (abs(base - y) if kind == "motor" else (base - y) ** 2)
            dd = abs(p - base)
            delta = dl.mean(axis=0)
            rng = np.random.default_rng(42410 if kind == "motor" else 42411)
            boot = delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(axis=1)
            info[m].update(
                delta=delta.mean(),
                ci=np.quantile(boot, [0.025, 0.975]).tolist(),
                split_range=[dl.mean(axis=1).min(), dl.mean(axis=1).max()],
                abs_shift=dd.mean(),
                median_shift=np.median(dd),
                q95_shift=np.quantile(dd, 0.95),
                better=(dl < -1e-10).mean(),
                worse=(dl > 1e-10).mean(),
            )
    np.savez_compressed(
        WORK / (kind + "_" + key + ".npz"), pid=b.PATNO.to_numpy(str), y=y, fold=parts, **scores
    )
    return info


def main():
    bl = pd.read_parquet(WORK / "bl.parquet").sort_values("PATNO").reset_index(drop=True)
    parts = folds(len(bl))
    results = {}
    for kind in ["motor", "cognition"]:
        target = pd.read_parquet(WORK / (kind + ".parquet"))
        b = bl.merge(target, how="left", on="PATNO", validate="1:1")
        assert b.PATNO.equals(bl.PATNO)
        common = b.common.eq(True)
        out = {}
        for key, rows, field, methods in [
            ("common", common, "new_y", METHODS),
            ("nominal", b.old_y.notna(), "old_y", ["direct"]),
            ("reviewed", b.new_y.notna(), "new_y", ["workflow"]),
        ]:
            z = b.loc[rows].copy()
            z["target"] = z[field]
            out[key] = evaluate(kind, key, z, parts[:, rows.to_numpy(bool)], methods)
        raw = inputs(b[common])
        old = raw["direct"]
        new = raw["workflow"]
        diff = ~np.isclose(old, new, atol=1e-8, rtol=0, equal_nan=True)
        out["changes"] = dict(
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
        results[kind] = out
        print(
            kind,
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
            fold_seeds=list(range(42100, 42110)),
            bootstrap_seeds=[42410, 42411, 42420, 42421],
            resamples=2000,
        ),
    )


if __name__ == "__main__":
    main()
