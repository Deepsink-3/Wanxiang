"""PVOD 事后分组。默认只生成独立预分析，传入 A 的文件才生成正式表。"""
import argparse
import sys
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STATION = HERE.parents[2] / "packages/energy-expert/dataset/PVOD/station00.csv"
START = {"validation":pd.Timestamp("2019-04-08 19:45"), "test":pd.Timestamp("2019-05-11 17:45")}
KEY = ["site","split","forecast_origin","target_time"]
REQUIRED = ["SeasonalNaive","AutoRidge","SeasonalMean7"]


def read_tables(folder):
    # v2 检查器核对原表、日期、完整窗口以及基线。
    sys.path.insert(0, str(HERE.parents[1]/"shared"))
    import check
    pred, met = (pd.read_csv(folder/name, parse_dates=KEY[2:]) for name in ("predictions.csv","weather.csv"))
    check.validate(pred, met)
    return join_tables(pred, met)


def join_tables(pred, met):
    joined = pred.merge(met, on=KEY, how="left", validate="many_to_one", indicator=True)
    if not joined._merge.eq("both").all() or pred.duplicated(KEY+["model"]).any():
        raise ValueError("Unmatched weather or duplicate predictions")
    return joined.drop(columns="_merge")


WEATHER = ("nwp_globalirrad nwp_directirrad nwp_temperature nwp_humidity "
           "nwp_windspeed nwp_winddirection nwp_pressure lmd_totalirrad "
           "lmd_diffuseirrad lmd_temperature lmd_pressure lmd_winddirection lmd_windspeed").split()


def classify(delta, threshold):
    return np.where(delta <= threshold, "STABLE", "CHANGED")


def build(raw, split="test", joined=None):
    start = START[split]
    targets = pd.date_range(start, periods=3072, freq="15min")
    grid = pd.date_range(start - pd.Timedelta(days=91), targets[-1], freq="15min")
    ghi = raw.loc[grid, "lmd_totalirrad"].to_numpy().reshape(-1, 96)
    if not np.isfinite(ghi).all():
        raise ValueError("Incomplete irradiance")
    diff = np.abs(np.diff(ghi, axis=0)).mean(axis=1)
    threshold = np.median(diff[:90])
    base = raw.loc[targets, ["power", *WEATHER]].rename(columns={"power": "y_true"}).reset_index(drop=True)
    base["time"] = targets
    base["lead"] = np.tile(np.arange(1, 97), 32)
    base["forecast_origin"] = targets - pd.to_timedelta(base.lead * 15, unit="min")
    lag = np.stack([raw.loc[targets - pd.Timedelta(days=k), "power"] for k in range(1, 8)])
    base["SeasonalNaive"] = lag[0]
    base["SeasonalMean7"] = lag.mean(axis=0)
    if joined is None:
        base["SeasonalMean3"] = lag[:3].mean(axis=0)
        models = ["SeasonalNaive", "SeasonalMean3", "SeasonalMean7"]
    else:
        rows = joined.loc[joined.split == split]
        models = REQUIRED + sorted(set(rows.model)-set(REQUIRED))
        pivot = rows.pivot(index="target_time", columns="model", values="y_pred").loc[targets,models]
        for name in models:
            base[name] = pivot[name].to_numpy()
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
    loss = df[models].sub(df.y_true, axis=0).abs().mean(axis=1)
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
    width = .78 / len(models)
    for i, m in enumerate(models):
        y = table.loc[table.model == m, "mae"]
        bars = ax.bar(np.arange(3)+(i-(len(models)-1)/2)*width, y, width*.95, color=colors[i%4], label=m)
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(range(3), ["All", "Stable", "Changed"])
    ax.set_ylabel("MAE (power units)")
    ax.margins(y=.24)
    ax.legend(ncol=min(len(models),4), loc="upper center", frameon=False)
    fig.savefig(out/"q2_mae.png", dpi=180)
    plt.close(fig)
    window = df[df.forecast_origin == case.forecast_origin.iloc[0]]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 5), layout="constrained")
    for ax, cols, unit in zip(axes, [["y_true", *models], ["lmd_totalirrad", "prev_ghi", "nwp_globalirrad"]],
                              ["Power", "Irradiance"]):
        for col, color in zip(cols, ["#202f41"]+colors*len(cols)):
            ax.plot(window.time, window[col], label=col, color=color, lw=1.6)
        ax.axvspan(case.time.iloc[0], case.time.iloc[-1]+pd.Timedelta(minutes=15), color="#e59430", alpha=.16)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.set_ylabel(unit)
    axes[-1].xaxis.set_major_formatter(DateFormatter("%m-%d %H:%M"))
    axes[-1].tick_params(labelsize=8)
    fig.savefig(out/"q2_case.png", dpi=180)
    plt.close(fig)


def analyze(raw, joined=None):
    records, windows, cases, plots = [], [], [], {}
    for split in START:
        df, models, threshold = build(raw, split, joined)
        table = metrics(df, models)
        case = worst(df, models)
        window = df.groupby("forecast_origin")[["scenario", "delta"]].first().reset_index()
        window["threshold"] = threshold
        info = dict(start=case.time.iloc[0], last_point=case.time.iloc[-1], origin=case.forecast_origin.iloc[0],
                    scenario=case.scenario.iloc[0])
        for col in ["lmd_totalirrad","prev_ghi","nwp_globalirrad","y_true",*models]:
            info[col] = case[col].mean()
        for group,part in [(records,table),(windows,window),(cases,pd.DataFrame([info]))]:
            result = part.copy()
            result.insert(0,"split",split)
            result.insert(0,"site","station00")
            group.append(result)
        plots[split] = (df, models, case, table)
    return [pd.concat(x,ignore_index=True) for x in (records,windows,cases)], plots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, nargs="?")
    args = parser.parse_args()
    raw = pd.read_csv(STATION, parse_dates=["date_time"]).drop_duplicates("date_time").set_index("date_time")
    folder = args.predictions
    joined = read_tables(folder) if folder else None
    tables, plots = analyze(raw, joined)
    out = HERE.parent/"results" if folder else HERE/"preview"
    out.mkdir(exist_ok=True)
    paths = [folder/"predictions.csv",folder/"weather.csv"] if folder else [STATION]
    for file in paths:
        tables[2][file.stem+"_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    for name, data in zip(["metrics","windows","case"],tables):
        data.to_csv(out/f"q2_{name}.csv", index=False)
    for split, args_plot in plots.items():
        figs = (HERE.parent/"figures" if folder else out)/split
        figs.mkdir(exist_ok=True,parents=True)
        draw(*args_plot,figs)
    if folder:
        detail = []
        for split, (df, models, _, _) in plots.items():
            for model in models:
                e = df[model] - df.y_true
                points = df[["forecast_origin", "scenario"]].assign(ae=e.abs(), se=e**2)
                by_window = points.groupby(["forecast_origin", "scenario"], as_index=False).agg(
                    n_points=("ae", "size"), mae=("ae", "mean"), mse=("se", "mean"))
                detail.append(by_window.assign(site="station00", split=split, model=model))
        pd.concat(detail, ignore_index=True).to_csv(out/"q2_window_metrics.csv", index=False)
    print(tables[0].to_string(index=False))


if __name__ == "__main__":
    main()
