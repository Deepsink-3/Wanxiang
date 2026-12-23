"""A's H3_R10. Adapted from C's relative and the course Ridge.

Keep C's feature order for exact replay. Exclude seven-day terms
before training and inference. All samples use the same fixed weights.
"""

import numpy as np
from lightgbm import LGBMRegressor
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits


def arr(v):
    return v.to_numpy().reshape(-1, 96)


def inputs(df, h=None):
    g = arr(df.nwp_ghi) / 1000
    t = arr(df.nwp_temp)
    z = df if h is None else h
    p = arr(z.power_mw / z.capacity_mw)
    a = arr(z.lmd_ghi) / 1000

    def past(x):
        if h is not None:
            return x[None, :, :]
        return np.lib.stride_tricks.sliding_window_view(x, 7, axis=0)[:-1].transpose(
            0, 2, 1
        )

    if h is None:
        g, t = g[7:], t[7:]
    ha, hp = past(a), past(p)
    length = (g > 0).sum(1, keepdims=True)
    avg = lambda v: v.mean(1, keepdims=True)
    peak = g.max(1, keepdims=True)
    rough = np.abs(np.diff(g, n=2)).sum(1, keepdims=True) / (peak + 0.01)
    smooth = gaussian_filter1d(g, 2, axis=1)
    envelope = smooth / (avg(g) * 96 / (length + 1) + 0.01)
    cols = [g, g * (t - 20) / 10, g * g, g * avg(g), g * peak, g * rough]
    for k in (1, 3, 7):
        cols.extend(
            [
                g * ha[:, -k:].mean(1),
                g * ha[:, -k:].mean((1, 2))[:, None],
                g * hp[:, -k:].mean(1),
            ]
        )
    cols.extend(
        [
            smooth,
            g - smooth,
            g - gaussian_filter1d(g, 5, axis=1),
            envelope,
            rough,
            peak,
            avg(g) * 96 / (length + 1),
            peak / (avg(g) + 0.01),
            np.abs(g - smooth).sum(1, keepdims=True) / (peak + 0.01),
            np.abs(np.diff(g)).sum(1, keepdims=True) / (peak + 0.01),
            avg(ha[:, -1]) - avg(g),
            ha[:, -1] - g,
            ha.mean(1) - g,
            ha.std(1),
            ha.mean(2).std(1, keepdims=True),
            t - avg(t),
            avg(t) - arr(z.lmd_temp)[-7:].mean()
            if h is not None
            else avg(t) - past(arr(z.lmd_temp)).mean((1, 2))[:, None],
        ]
    )
    # Estimate a daylight envelope from the available forecast only.
    u = np.arange(96)[None, :]
    center = ((g > 0) * u).sum(1, keepdims=True) / np.maximum(length, 1)
    sun = np.maximum(0, np.cos(np.pi * (u - center) / np.maximum(length, 1))) ** 1.25
    clear = sun * (0.71 + 0.015 * (length - 40))
    clearness = g / (clear + 0.04)
    dayratio = avg(g) / (avg(clear) + 0.01)
    climat = ha.mean(2) / (avg(clear) + 0.01)
    temp = arr(z.lmd_temp)
    recent = (temp[None] if h is not None else past(temp)).mean(2)
    cols.extend(
        [
            clear,
            clearness,
            dayratio,
            clearness - dayratio,
            climat[:, -1:],
            climat[:, -1:] - dayratio,
            climat.mean(1, keepdims=True),
            avg(t) - recent[:, -1:],
            avg(t) - recent[:, -3:].mean(1, keepdims=True),
            np.ptp(t, axis=1, keepdims=True),
            np.std(np.diff(g, n=2), axis=1, keepdims=True),
            avg(abs(g - smooth)),
            np.std(clearness[:, 36:60], axis=1, keepdims=True),
            avg(g - clear),
        ]
    )
    scale = np.maximum(0.04, clear)

    def flat(q):
        return np.broadcast_to(q, g.shape).ravel()

    return np.column_stack([flat(c) for c in cols]), flat(scale), flat(t), flat(rough)


def calibrated(g, t):
    return np.column_stack((g, g * (t - 20) / 10, g * g))


def extra(x, t):
    g = x[:, 0].reshape(-1, 96)
    sm = gaussian_filter1d(g, 1, axis=1)
    a = g.sum(1, keepdims=True)
    n = np.maximum(1, (g > 0).sum(1, keepdims=True))
    level = a / n
    h = g / (level + 0.01)
    normalized = g / (sm + 0.02)
    daylight = np.maximum(x[:, 32].reshape(-1, 96), 0.04)
    ratio = g / daylight
    peak = ratio[:, 34:62]
    z = [
        level,
        n,
        normalized,
        sm / daylight,
        ratio,
        peak.mean(1, keepdims=True),
        np.ptp(peak, axis=1, keepdims=True),
        np.mean(abs(np.diff(peak)), 1, keepdims=True),
        np.std(np.diff(h, n=2), 1, keepdims=True),
        np.mean(abs(normalized - 1) * (g > 0), 1, keepdims=True),
        np.abs(np.diff(h)).max(1, keepdims=True),
        np.std(t.reshape(-1, 96), 1, keepdims=True),
    ]
    features = np.column_stack([x] + [np.broadcast_to(v, g.shape).ravel() for v in z])

    # Seven-day GHI, output, variability, temperature and climatology.
    return np.delete(features, [12, 13, 14, 27, 28, 29, 31, 38], axis=1)


def fit(train):
    ridge = {}
    for site, df in train.groupby("site"):
        g = df.nwp_ghi.to_numpy() / 1000
        y = (df.power_mw / df.capacity_mw).to_numpy()
        ridge[site] = (g @ y) / (g @ g + 1.0)
    params = {}
    blocks = []
    for site, d in train.groupby("site"):
        d = d.sort_values("time")
        a = d.lmd_ghi.to_numpy() / 1000
        p = (d.power_mw / d.capacity_mw).to_numpy()
        params[site] = np.linalg.lstsq(
            calibrated(a, d.lmd_temp.to_numpy()), p, rcond=None
        )[0]
        x, _, t, _ = inputs(d)
        blocks.append(np.column_stack([extra(x, t), a[672:]])[x[:, 0] > 0])
    data = np.vstack(blocks)
    g = data[:, 0]
    scale = g + 0.035
    tree = LGBMRegressor(
        objective="mae",
        n_estimators=115,
        learning_rate=0.055,
        num_leaves=12,
        min_child_samples=100,
        reg_lambda=2,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=2,
        verbosity=-1,
    )
    with threadpool_limits(limits=2):
        tree.fit(data[:, :-1], (data[:, -1] - g) / scale, sample_weight=scale)
    return params, tree.booster_, ridge


def predict(models, history, forecast):
    params, tree, ridge = models
    x, _, t, _ = inputs(forecast, history)
    g = x[:, 0]
    corrected = g + (g + 0.035) * tree.predict(extra(x, t), num_threads=2)
    power = calibrated(corrected, t) @ params[forecast.site.iloc[0]]
    capacity = forecast.capacity_mw.to_numpy()
    ml = np.where(g > 0, np.clip(power, 0, 1), 0) * capacity
    baseline = np.clip(g * ridge[forecast.site.iloc[0]], 0, 1) * capacity
    return ml + 0.1 * (baseline - ml)
