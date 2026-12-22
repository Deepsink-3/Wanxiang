from itertools import product

import numpy as np
import pandas as pd
from generate import BASE, CACHE, DATES, OUT

base = list(BASE)
fixed = {
    "F1": [2, 3],
    "F2": [3, 1],
    "F3": [2, 1],
    "F4": [3, 0],
    "F5": [2, 0],
    "F6": [2, 3, 1],
    "F7": [0, 1, 2, 3],
}
grid = np.array([w for w in product(range(11), repeat=4) if sum(w) == 10]) / 10


def choose(d):
    e = d[base].sub(d.power_mw, axis=0).div(d.capacity_mw, axis=0).to_numpy()
    return grid[np.abs(e @ grid.T).mean(axis=0).argmin()]


def evaluate():
    frames = []
    weights = []
    OUT.mkdir(exist_ok=True)
    for date in DATES:
        inner = pd.read_csv(CACHE / f"{date}_inner.csv")
        y = pd.read_csv(CACHE / f"{date}_outer.csv")
        assert inner.time.max() < "2025-" + date < y.time.min()
        y["H3_R20"] = 0.8 * y.H3 + 0.2 * y.Ridge
        x = y[base].to_numpy()
        for name, idx in fixed.items():
            y[name] = x[:, idx].mean(axis=1)
        y["F8"] = np.median(x, axis=1)
        for method in ["global_fit", "site_fit", "site_pick"]:
            for site in "ABC" if method != "global_fit" else ["all"]:
                t = inner if site == "all" else inner[inner.site == site]
                mask = y.site.isin(t.site.unique())
                w = (
                    choose(t)
                    if method != "site_pick"
                    else np.eye(4)[
                        np.argmin(
                            t[base]
                            .sub(t.power_mw, axis=0)
                            .abs()
                            .div(t.capacity_mw, axis=0)
                            .mean()
                            .to_numpy()
                        )
                    ]
                )
                weights.append([date, method, site, *w])
                y.loc[mask, method] = x[mask] @ w
        y["cut"] = date
        frames.append(y)
    y = pd.concat(frames, ignore_index=True)
    pd.DataFrame(weights, columns=["start", "method", "site", *base]).to_csv(
        OUT / "weights.csv", index=False
    )
    models = (
        base
        + ["H0", "H1", "H3", "H3_R10", "H3_R20"]
        + list(fixed)
        + ["F8", "global_fit", "site_fit", "site_pick"]
    )
    error = y[models].sub(y.power_mw, axis=0).div(y.capacity_mw, axis=0) * 100
    assert np.isfinite(error).all().all()
    sim = y.cut != "11-30"
    signed = error.loc[sim & (y.nwp_ghi > 0), base]
    signed.corr().to_csv(OUT / "correlation.csv")
    print(signed.corr().round(4))
    e = error.abs()
    rounds = e[sim].groupby([y.cut, y.offset]).mean()
    assert (
        len(rounds) == 56
        and y[sim].groupby(["cut", "offset", "site"]).size().eq(12 * 96).all()
    )
    rounds.to_csv(OUT / "rounds.csv")
    tab = pd.DataFrame(
        {
            "mean": rounds.mean(),
            "worst6": rounds.apply(lambda x: x.nlargest(6).mean()),
            "worst": rounds.max(),
            "beat_Ridge": rounds.lt(rounds.Ridge, axis=0).sum(),
            "beat_low": rounds.lt(rounds.low_ridge, axis=0).sum(),
            "official": e[~sim & (y.offset == 0)].mean(),
            "dec25": e[~sim].mean(),
        }
    )
    monthly = []
    for m in range(2, 13):
        d = pd.read_csv(CACHE / f"month_{m}.csv") if m != 12 else y[~sim].copy()
        d["H3_R20"] = 0.8 * d.H3 + 0.2 * d.Ridge
        for name, idx in fixed.items():
            d[name] = d[[base[i] for i in idx]].mean(axis=1)
        d["F8"] = d[base].median(axis=1)
        cols = base + ["H0", "H1", "H3", "H3_R10", "H3_R20"] + list(fixed) + ["F8"]
        me = d[cols].sub(d.power_mw, axis=0).abs().div(d.capacity_mw, axis=0) * 100
        monthly.append(me.groupby([d.site, d.time.str[:10]]).mean().reset_index())
    daily = pd.concat(monthly, ignore_index=True)
    assert len(daily) == 774 and not daily.duplicated(["site", "time"]).any()
    dates = pd.to_datetime(daily.time)
    common = dates.dt.month.isin([4, 6, 8, 10]) & dates.dt.day.isin([8, 16, 24])
    assert common.sum() == 36
    tab["rolling36"] = daily.loc[common, cols].mean()
    tab["extended774"] = daily[cols].mean()
    daily.groupby(dates.dt.month)[cols].mean().to_csv(OUT / "months.csv")
    # Synchronized circular block bootstrap across all three sites within month.
    daily = daily.groupby("time")[cols].mean()
    rng = np.random.default_rng(42)
    for size in [7, 14]:
        delta = daily[base].rsub(daily.H3_R10, axis=0)
        total = np.zeros((5000, len(base)))
        for _, g in delta.groupby(pd.to_datetime(delta.index).month):
            a = g.to_numpy()
            b = rng.integers(0, len(a), (5000, int(np.ceil(len(a) / size)), 1))
            i = ((b + np.arange(size)) % len(a)).reshape(5000, -1)[:, : len(a)]
            total += a[i].sum(1)
        limits = np.quantile(total / len(delta), [0.025, 0.975], axis=0)
        pd.DataFrame(
            [delta.mean().values, *limits], index=["delta", "lo", "hi"], columns=base
        ).to_csv(OUT / f"paired_{size}.csv")
    tab.to_csv(OUT / "comparison.csv")
    print(tab.round(5).to_string())
    bysite = e[sim].groupby([y.cut, y.offset, y.site]).mean()
    bysite.groupby(level=2).mean().to_csv(OUT / "site.csv")
    async_scores = []
    for cut, part in bysite.groupby(level=0):
        a, b, c = [part.xs(site, level=2).to_numpy() for site in "ABC"]
        async_scores.extend(
            (
                (a[:, None, None, :] + b[None, :, None, :] + c[None, None, :, :]) / 3
            ).reshape(-1, len(models))
        )
    z = pd.DataFrame(async_scores, columns=models)
    pd.DataFrame(
        {"wins": z.lt(z.Ridge, axis=0).sum(), "worst_gap": z.sub(z.Ridge, axis=0).max()}
    ).to_csv(OUT / "asynchronous.csv")
    masks = {
        "stable": y.change <= y.site_threshold,
        "changed": y.change > y.site_threshold,
        "weak": y.nwp_ghi.between(0, 200, inclusive="right"),
        "strong": y.nwp_ghi >= 600,
        "accurate": (y.nwp_ghi > 0) & ((y.nwp_ghi - y.lmd_ghi).abs() <= 50),
        "large_error": (y.nwp_ghi - y.lmd_ghi).abs() >= 200,
    }
    diagnostics = []
    for name, mask in masks.items():
        selected = mask & sim
        diagnostics.append(
            dict(
                group=name,
                points=selected.sum(),
                **e[selected].groupby(y.site).mean().mean().to_dict(),
            )
        )
    pd.DataFrame(diagnostics).to_csv(OUT / "scenarios.csv", index=False)


if __name__ == "__main__":
    evaluate()
