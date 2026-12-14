"""Time to first positive annual treatment record and within-person nonsexual symptom slopes."""

from sources import WORK, save
import numpy as np
import pandas as pd


def km(t, e, weights=None):
    ii = np.arange(1, 28)
    if weights is None:
        weights = np.ones(len(t))
    hist = np.bincount(np.minimum(t, 28), weights=weights, minlength=29)
    events = np.bincount(np.minimum(t, 28), weights=e * weights, minlength=29)
    risk = np.cumsum(hist[::-1])[::-1]
    assert (risk[ii] > 0).all()
    return (1 - np.cumprod(1 - events[ii] / risk[ii]))[[23, 26]]


def summary(t, e):
    rates = km(t, e)
    return dict(
        n=len(t),
        events=e.sum(),
        censored=len(t) - e.sum(),
        at_risk24=(t >= 24).sum(),
        at_risk27=(t >= 27).sum(),
        months=np.median(t),
        risk24=rates[0],
        risk27=rates[1],
        by24=((t <= 24) & (e == 1)).sum(),
        by27=((t <= 27) & (e == 1)).sum(),
    )


def intervals(point, boot):
    return dict(delta=float(point), ci=np.quantile(boot, [0.025, 0.975]).tolist())


def tx():
    d = pd.read_parquet(WORK / "tx.parquet")
    modes = ["nominal", "calendar", "verified", "withhold"]

    def pairs(m):
        return d[m + "_time"].notna()

    def values(m, idx):
        return tuple(d.loc[idx, m + "_" + col].to_numpy(int) for col in ("time", "event"))

    assert d.PATNO.is_unique
    native = {m: summary(*values(m, pairs(m))) for m in modes}
    same = pairs("nominal") & pairs("verified")
    assert pairs("calendar")[same].all()
    a, c, b = [values(m, same) for m in modes[:3]]
    comp = {m: summary(*values(m, same)) for m in modes[:3]}
    n = same.sum()
    rng = np.random.default_rng(42420)
    boot = []
    for _ in range(2000):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        boot.append(km(*b, weights) - km(*a, weights))
    direct = km(*a)
    mod = km(*b)
    ae = (a[1] == 1) & (a[0] <= 24)
    be = (b[1] == 1) & (b[0] <= 24)
    comp.update(
        diff24=intervals(mod[0] - direct[0], np.array(boot)[:, 0]),
        diff27=intervals(mod[1] - direct[1], np.array(boot)[:, 1]),
        time_changes=(a[0] != b[0]).sum(),
        event_changes=(a[1] != b[1]).sum(),
        no_longer_by24=(ae & ~be).sum(),
        new_by24=(be & ~ae).sum(),
        earlier=(b[0] < a[0]).sum(),
        later=(b[0] > a[0]).sum(),
        only_direct=(pairs("nominal") & ~pairs("verified")).sum(),
        only_review=(pairs("verified") & ~pairs("nominal")).sum(),
    )
    return dict(native=native, common=comp)


def seq(t, col):
    rows = t[t[col].notna()].copy()
    start = rows[rows.plan.eq(0)].PATNO
    return rows.loc[rows.PATNO.isin(start) & rows.duplicated("PATNO", keep=False)].copy()


def components(t, col, clock):
    g = t.groupby("PATNO")
    dt = t[clock] - g[clock].transform("mean")
    ds = t[col] - g[col].transform("mean")
    z = pd.DataFrame({"cov": dt * ds, "variance": dt**2, "PATNO": t.PATNO}).groupby("PATNO").sum()
    assert z.variance.min() > 0
    ans = z["cov"].sum() / z.variance.sum()
    return dict(
        n=len(z),
        visits=len(t),
        slope=ans,
        baseline_mean=t.loc[t.plan.eq(0), col].mean(),
        median_span=g[clock].max().median(),
    ), z


def auto():
    d = pd.read_parquet(WORK / "auto.parquet")
    modes = [
        ("simple", "scheduled"),
        ("recode", "scheduled"),
        ("strict", "scheduled"),
        ("reviewed", "dated"),
    ]
    native = {col: components(seq(d, col), col, clock)[0] for col, clock in modes}
    first = seq(d, "simple")
    last = seq(d, "reviewed")
    both = seq(d[d.simple.notna() & d.reviewed.notna()], "simple")
    a, A = components(both, "simple", "scheduled")
    b, B = components(both, "reviewed", "scheduled")
    c, C = components(both, "reviewed", "dated")
    assert A.index.equals(C.index)
    rng = np.random.default_rng(42421)
    n = len(A)
    sample = rng.integers(n, size=(2000, n))

    def boot(df):
        return df["cov"].to_numpy()[sample].sum(axis=1) / df.variance.to_numpy()[sample].sum(axis=1)

    left = boot(A)
    right = boot(C)
    overlap = len(set(first.PATNO) & set(last.PATNO))
    counts = dict(
        only_direct=first.PATNO.nunique() - overlap,
        only_review=last.PATNO.nunique() - overlap,
        overlap=overlap,
        changed_scores=(both.simple != both.reviewed).sum(),
        affected_people=both[both.simple != both.reviewed].PATNO.nunique(),
        changed_times=(abs(both.dated - both.scheduled) > 1e-8).sum(),
        later_than_scheduled=(both.dated > both.scheduled).sum(),
        changed_gt3months=(abs(both.dated - both.scheduled) > 0.2500001).sum(),
    )
    return dict(
        native=native,
        common=dict(
            simple=a,
            scoring=b,
            reviewed=c,
            **counts,
            diff=intervals(c["slope"] - a["slope"], right - left),
            direct_ci=np.quantile(left, [0.025, 0.975]).tolist(),
            checked_ci=np.quantile(right, [0.025, 0.975]).tolist(),
        ),
    )


if __name__ == "__main__":
    res = {"tx": tx(), "auto": auto()}
    save("longitudinal.json", res)
    for k, v in res.items():
        print(k, {n: m["slope" if k == "auto" else "risk24"] for n, m in v["native"].items()})
