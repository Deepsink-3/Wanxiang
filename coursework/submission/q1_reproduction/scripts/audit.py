"""Independent checks against station00 and the official score tables."""
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(root, out, data, digest):
    raw = pd.read_csv(data, parse_dates=["date_time"])
    grid = raw.sort_values("date_time").drop_duplicates("date_time").set_index("date_time")
    delta = grid.index.to_series().diff()
    grid = grid.loc[delta[delta > pd.Timedelta(minutes=15)].index[-1]:]
    require(len(grid) == 15802 and grid.index.to_series().diff().dropna().eq(
        pd.Timedelta(minutes=15)).all(), "Unexpected continuous segment")
    meta = json.loads((out / "selection.json").read_text(encoding="utf8"))
    marks = [9480, 9481, 12640, 12641, -1]
    names = ["train_end", "validation_start", "validation_end", "test_start", "test_end"]
    require(all(grid.index[i] == pd.Timestamp(meta["boundaries"][k])
                for i, k in zip(marks, names)), "Unexpected split")
    require(meta["inner_n_windows"] == 91, "Unexpected inner window count")
    scores = []
    models = ["SeasonalNaive", "AutoRidge"]
    for split, start in [("validation", 9481), ("test", 12641)]:
        valid = split == "validation"
        table = "validation_scores.csv" if valid else "test_comparison_scores.csv"
        official = pd.read_csv(out / table).set_index("model")
        times = grid.index[start:start+3072]
        result = pd.DataFrame({"time": times, "observed": grid.loc[times, "power"].to_numpy()})
        for model in models:
            file = f"validation_{model}.csv" if valid else "test_comparison_forecasts.csv"
            frame = pd.read_csv(out / file, parse_dates=["ds", "origin"])
            frame = frame[frame.model == model].sort_values("ds")
            require(pd.DatetimeIndex(frame.ds).equals(times), f"{model}: time mismatch")
            require(np.array_equal(frame.lead, np.tile(np.arange(1, 97), 32)), "Bad lead")
            require((frame.ds - frame.origin == pd.to_timedelta(frame.lead*15, unit="min")).all(),
                    "Bad origin")
            np.testing.assert_allclose(frame.y, result.observed)
            if model == "SeasonalNaive":
                np.testing.assert_allclose(frame.y_pred, grid.loc[times-pd.Timedelta(days=1), "power"])
            result[model] = frame.y_pred.to_numpy()
            diff = frame.y_pred - frame.y
            values = [diff.abs().mean(), np.sqrt((diff**2).mean())]
            require(np.isfinite(diff).all(), "Nonfinite prediction")
            np.testing.assert_allclose(values, official.loc[model, ["mae", "rmse"]].astype(float))
            scores.append([split, model, 32, len(frame), *values])
    metrics = pd.DataFrame(scores, columns=["split", "model", "windows", "points", "mae", "rmse"])
    rank = metrics[metrics.split == "validation"].sort_values("mae").model.tolist()
    require(rank == meta["selected_models"] and rank[0] == meta["selected_model"], "Wrong ranking")
    metrics["validation_rank"] = metrics.model.map({m:i+1 for i,m in enumerate(rank)})
    errors = result[models].sub(result.observed, axis=0).abs()
    by_window = errors.groupby(errors.index // 96).mean()
    by_window.insert(0, "origin", result.time.iloc[::96].reset_index(drop=True)-pd.Timedelta(minutes=15))
    log = meta["tuning_logs"]["AutoRidge"][0]
    evidence = dict(python=platform.python_version(), versions={p:version(p) for p in
                    ["numpy","pandas","mlforecast","statsforecast","scikit-learn","optuna"]},
                    station_sha256_lf=digest, raw_rows=len(raw), continuous_rows=len(grid),
                    bounds=meta["boundaries"], split_counts=[9481,3160,3161], unused_tail=[88,89],
                    selected=rank[0], inner_windows=log["inner_n_windows"], inner_mae=log["inner_score"],
                    ridge=log["best_config"]["model_params"], tuning_origin=log["origin"],
                    ridge_wins=int((by_window.AutoRidge < by_window.SeasonalNaive).sum()))
    dest = root / "results"
    dest.mkdir(exist_ok=True)
    (dest / "audit.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf8")
    metrics.to_csv(dest / "metrics.csv", index=False, float_format="%.10f")
    by_window.to_csv(dest / "windows.csv", index=False, float_format="%.10f")
    print(metrics.to_string(index=False))
    from figure import draw
    draw(result.iloc[:96], by_window, root / "figures")
