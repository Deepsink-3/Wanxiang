"""PVOD 事后分组。默认只生成独立预分析，传入 A 的文件才生成正式表。"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STATION = HERE.parents[1] / "packages/energy-expert/dataset/PVOD/station00.csv"
START = pd.Timestamp("2019-05-11 17:45")
GRID = pd.date_range(START, periods=3072, freq="15min")
WEATHER = ("nwp_globalirrad nwp_directirrad nwp_temperature nwp_humidity "
           "nwp_windspeed nwp_winddirection nwp_pressure lmd_totalirrad "
           "lmd_diffuseirrad lmd_temperature lmd_pressure lmd_winddirection lmd_windspeed").split()


def classify(delta, threshold):
    return np.where(delta <= threshold, "STABLE", "CHANGED")


def build(raw, path=None):
    grid = pd.date_range(START - pd.Timedelta(days=91), GRID[-1], freq="15min")
    ghi = raw.loc[grid, "lmd_totalirrad"].to_numpy().reshape(-1, 96)
    if not np.isfinite(ghi).all():
        raise ValueError("Incomplete irradiance")
    diff = np.abs(np.diff(ghi, axis=0)).mean(axis=1)
    threshold = np.median(diff[:90])
    base = raw.loc[GRID, ["power", *WEATHER]].rename(columns={"power": "y_true"}).reset_index(drop=True)
    base["time"] = GRID
    base["lead"] = np.tile(np.arange(1, 97), 32)
    base["forecast_origin"] = GRID - pd.to_timedelta(base.lead * 15, unit="min")
    lag = np.stack([raw.loc[GRID - pd.Timedelta(days=k), "power"] for k in range(1, 8)])
    base["SeasonalNaive"] = lag[0]
    base["SeasonalMean7"] = lag.mean(axis=0)
    if path is None:
        base["SeasonalMean3"] = lag[:3].mean(axis=0)
        models = ["SeasonalNaive", "SeasonalMean3", "SeasonalMean7"]
    else:
        a = pd.read_csv(path, parse_dates=["forecast_origin", "time"])
        for col in ("forecast_origin", "time", "lead"):
            if not np.array_equal(base[col], a[col]):
                raise ValueError("Incorrect " + col)
        cols = ["y_true", *WEATHER, "SeasonalNaive", "SeasonalMean7"]
        np.testing.assert_allclose(a[cols], base[cols], equal_nan=False)
        models = ["SeasonalNaive", "AutoRidge", "SeasonalMean7"]
        if "AutoLasso" in a:
            models.append("AutoLasso")
        base = a.copy()
    if not np.isfinite(base[["y_true", *WEATHER, *models]].to_numpy(float)).all():
        raise ValueError("Nonfinite data")
    base["prev_ghi"] = ghi[-33:-1].ravel()
    base["delta"] = diff[90:].repeat(96)
    base["scenario"] = classify(base.delta, threshold)
    return base, models, threshold


def metrics(df, models):
    rows = []
    for label in ("ALL", "STABLE", "CHANGED"):
        x = df if label == "ALL" else df[df.scenario == label]
        for name in models:
            e = x[name] - x.y_true
            rows.append((label, name, x.forecast_origin.nunique(), len(e),
                         e.abs().mean(), np.sqrt((e**2).mean())))
    return pd.DataFrame(rows, columns="scenario model n_windows n_points mae rmse".split())


def worst(df, models):
    loss = df[models[:3]].sub(df.y_true, axis=0).abs().mean(axis=1)
    rolling = loss.groupby(df.forecast_origin).transform(lambda s: s.rolling(8).mean())
    i = int(rolling.idxmax())
    return df.iloc[i-7:i+1]


def draw(df, models, case, table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter
    colors = ["#08776d", "#d85b29", "#5367ad", "#ab5697"]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, m in enumerate(models):
        y = table.loc[table.model == m, "mae"]
        bars = ax.bar(np.arange(3)+(i-(len(models)-1)/2)*.2, y, .19, color=colors[i], label=m)
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(range(3), ["All", "Stable", "Changed"])
    ax.set_ylabel("MAE (power units)")
    ax.margins(y=.24)
    ax.legend(ncol=len(models), loc="upper center", frameon=False)
    fig.savefig(out/"q2_mae.png", dpi=180)
    plt.close(fig)
    window = df[df.forecast_origin == case.forecast_origin.iloc[0]]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 5), layout="constrained")
    for ax, cols, unit in zip(axes, [["y_true", *models], ["lmd_totalirrad", "prev_ghi", "nwp_globalirrad"]],
                              ["Power", "Irradiance"]):
        for col, color in zip(cols, ["#202f41", *colors]):
            ax.plot(window.time, window[col], label=col, color=color, lw=1.6)
        ax.axvspan(case.time.iloc[0], case.time.iloc[-1]+pd.Timedelta(minutes=15), color="#e59430", alpha=.16)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.set_ylabel(unit)
    axes[-1].xaxis.set_major_formatter(DateFormatter("%m-%d %H:%M"))
    axes[-1].tick_params(labelsize=8)
    fig.savefig(out/"q2_case.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, nargs="?")
    args = parser.parse_args()
    raw = pd.read_csv(STATION, parse_dates=["date_time"]).drop_duplicates("date_time").set_index("date_time")
    df, models, threshold = build(raw, args.predictions)
    out = HERE/"results" if args.predictions else HERE/"preview"
    out.mkdir(exist_ok=True)
    table = metrics(df, models)
    case = worst(df, models)
    window = df.groupby("forecast_origin")[["scenario", "delta"]].first()
    window["threshold"] = threshold
    window.to_csv(out/"q2_windows.csv")
    table.to_csv(out/"q2_metrics.csv", index=False)
    info = dict(start=case.time.iloc[0], last_point=case.time.iloc[-1], origin=case.forecast_origin.iloc[0],
                scenario=case.scenario.iloc[0], sha256=hashlib.sha256((args.predictions or STATION).read_bytes()).hexdigest())
    for col in ["lmd_totalirrad", "prev_ghi", "nwp_globalirrad", "y_true", *models]:
        info[col] = case[col].mean()
    pd.DataFrame([info]).to_csv(out/"q2_case.csv", index=False)
    draw(df, models, case, table, out)
    print(out.name, threshold, info)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
