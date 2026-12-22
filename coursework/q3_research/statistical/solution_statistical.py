"""按站拟合带历史辐照度项的稳健回归。预测只读取当次传参。"""
import numpy as np


def matrix(frame, col):
    return frame[col].to_numpy(dtype=float).reshape(-1, 96)


def features(f, history=None, days=7, level_history=False):
    g = matrix(f, "nwp_ghi") / 1000
    t = matrix(f, "nwp_temp")
    if history is None:
        g, t = g[7:], t[7:]
    # 用预报非零点估计日照时长和日中心。整日预报在起报时已知。
    pos = g > 0
    n = np.maximum(pos.sum(axis=1, keepdims=True), 1)
    center = (pos @ np.arange(96.)[:, None]) / n
    sun = np.maximum(np.cos(np.pi*(np.arange(96)-center)/np.maximum(n, 20)), 0)**1.3
    level = g.sum(axis=1, keepdims=True) / n
    rough = np.abs(np.diff(g, 2, axis=1)).mean(axis=1, keepdims=True)
    smooth = np.stack([np.convolve(v, [1,2,3,2,1], mode="same")/9 for v in g])
    cols = [g, g**2, g**3, g*(t-20)/10, g*level, g*level**2, g*rough,
            g*(n-48)/12, smooth, sun, sun*level, sun*level**2, sun*rough]
    if days:
        z = f if history is None else history
        e = matrix(z,"lmd_ghi") / 1000
        if not level_history:
            e = e - matrix(z,"nwp_ghi") / 1000
        if history is None:
            # 第 d 行标签只用 d-7 至 d-1 日的历史。
            windows = np.lib.stride_tricks.sliding_window_view(e, 7, axis=0)[:-1]
        else:
            windows = e.T[None, :, :]
        w = 0.6**np.arange(days-1,-1,-1)
        lag = windows[:, :, -days:] @ (w/w.sum())
        bias = lag.mean(axis=1, keepdims=True)
        cols += [lag*sun, lag*g, sun*bias, g*bias, g*level*bias]
    return np.stack(cols, axis=-1), pos


def train_model(train, days, level_history=False):
    models = {}
    for site, d in train.groupby("site"):
        d = d.sort_values("time")
        x, mask = features(d, days=days, level_history=level_history)
        y = (matrix(d,"power_mw") / matrix(d,"capacity_mw"))[7:][mask]
        x = x[mask]
        # 固定岭惩罚，以迭代重加权降低异常日的影响。
        weights = np.ones(len(y))
        for _ in range(8):
            xt = x.T * weights
            coef = np.linalg.solve(xt @ x + .05*np.eye(x.shape[1]), xt @ y)
            weights = .035 / np.maximum(.035, np.abs(y - x @ coef))
        models[site] = (coef, days, level_history)
    return models


def fit(train):
    return train_model(train, 7, level_history=True)


def predict(models, history, forecast):
    coef, days, level_history = models[forecast.site.iloc[0]]
    x, mask = features(forecast, history, days, level_history)
    ratio = np.where(mask[0], np.clip(x[0] @ coef, 0, 1), 0)
    return forecast.capacity_mw.to_numpy() * ratio
