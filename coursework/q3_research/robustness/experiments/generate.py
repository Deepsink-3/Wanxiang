"""Walk forward. Fusion weight fitting uses a 28-day block before the training cutoff."""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1]
S = Path(os.environ.get("PV_STUDENT", P.parents[3] / "Wanxiang_PV_Student")).resolve()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ml = P.parent / "machine_learning"
relative = load("relative", ml / "state_study/submission/solution.py")
low_ridge = load("low_ridge", ml / "c7/submission/solution.py")
Level7 = load("Level7", P.parent / "statistical/solution_statistical.py")
candidate = load("H3_R10", P / "candidate/solution.py")
sys.path.insert(0, str(S))
import run
import solution

BASE = {
    "Ridge": solution,
    "Level7": Level7,
    "low_ridge": low_ridge,
    "relative": relative,
}
OUT = P / "results"
CACHE = P / "local_data"
DATES = ["11-30", "09-20", "09-01", "08-01", "07-01", "06-01", "05-01", "04-01"]


def ablation(k):
    spec = importlib.util.spec_from_file_location("variant", relative.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Keep the same estimator, transform and targets. Select columns after extra().
    cols = (
        list(range(6))
        + list(range(15, 25))
        + [30]
        + list(range(32, 36))
        + list(range(41, 58))
    )
    if k >= 1:
        cols += [6, 7, 8, 25, 26, 36, 37, 39]
    if k >= 3:
        cols += [9, 10, 11, 40]
    if k >= 7:
        cols += [12, 13, 14, 27, 28, 29, 31, 38]
    mod.extra = lambda x, t: relative.extra(x, t)[:, sorted(cols)]
    return mod


def predict_block(data, start, count, mods):
    train = data[data.time < start]
    cases = []
    labels = []
    for site, g in data.groupby("site"):
        d = g[g.time >= start].reset_index(drop=True)
        for j in range(count):
            b = d.iloc[96 * j : 96 * (j + 8)]
            h, f = b.iloc[:672], b.iloc[672:]
            assert (
                len(f) == 96 and h.time.max() < f.time.min() and h.time.min() >= start
            )
            cases.append((f"{site}{j:02}", h, f.iloc[:, :5]))
            labels.append(
                f.assign(
                    offset=j % 8,
                    dayid=j,
                    change=abs(f.lmd_ghi.mean() - h.lmd_ghi.iloc[-96:].mean()),
                )
            )
    y = pd.concat(labels, ignore_index=True)
    y["site_threshold"] = y.site.map(
        {
            s: g.groupby(g.time.dt.date).lmd_ghi.mean().diff().abs().median()
            for s, g in train.groupby("site")
        }
    )
    for name, mod in mods.items():
        run.solution = mod
        p = run.replay(train, cases)
        assert y.time.equals(p.time)
        y[name] = p.prediction_mw
    return y


def full_models():
    return {
        **BASE,
        **{"H" + str(k): ablation(k) for k in (0, 1, 3)},
        "H3_R10": candidate,
    }


def save(data, start, n, key):
    y = predict_block(data, start, n, full_models())
    np.testing.assert_allclose(y.H3_R10, 0.9 * y.H3 + 0.1 * y.Ridge, rtol=0, atol=1e-9)
    y.to_csv(CACHE / f"{key}.csv", index=False)
    print(key, len(y), flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    d = run.load(S / "train.csv")
    for site, g in d.groupby("site"):
        assert pd.DatetimeIndex(g.time).equals(
            pd.date_range("2025-01-01", periods=365 * 96, freq="15min")
        )
    for date in DATES:
        start = pd.Timestamp("2025-" + date)
        predict_block(d, start - pd.Timedelta(days=35), 28, BASE).to_csv(
            CACHE / f"{date}_inner.csv", index=False
        )
        save(d, start, 25 if date == "11-30" else 96, f"{date}_outer")
    for m in range(2, 12):
        start = pd.Timestamp(2025, m, 1)
        save(d, start, start.days_in_month - 7, f"month_{m}")
