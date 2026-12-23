"""Check the A-to-B table or a trusted Q3 candidate. Run from coursework/."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

MODELS = ["SeasonalNaive", "AutoRidge", "SeasonalMean7"]
WEATHER = ("nwp_globalirrad nwp_directirrad nwp_temperature nwp_humidity "
           "nwp_windspeed nwp_winddirection nwp_pressure lmd_totalirrad "
           "lmd_diffuseirrad lmd_temperature lmd_pressure lmd_winddirection "
           "lmd_windspeed").split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


KEY = ["site", "split", "forecast_origin", "target_time"]
FIELDS = KEY + ["horizon", "model", "y_true", "y_pred"]
START = {"validation": "2019-04-08 19:45", "test": "2019-05-11 17:45"}


def station():
    path = Path(__file__).resolve().parents[2] / "packages/energy-expert/dataset/PVOD/station00.csv"
    return pd.read_csv(path, parse_dates=["date_time"]).drop_duplicates("date_time").set_index("date_time")


def validate(pred, weather):
    for frame, fields in [(pred, FIELDS), (weather, KEY + WEATHER)]:
        require(not frame[fields].isna().any().any(), "Null fields")
        require(frame.site.eq("station00").all(), "Unexpected site")
    require(not pred.duplicated(KEY + ["model"]).any(), "Duplicate prediction")
    require(not weather.duplicated(KEY).any(), "Duplicate weather")
    require(np.isfinite(pred[["y_true", "y_pred"]].to_numpy(dtype=float)).all(), "Nonfinite power")
    require(np.isfinite(weather[WEATHER].to_numpy(dtype=float)).all(), "Nonfinite weather")
    require(set(pred.split) == set(START), "Expected validation and test")
    require(pred.model.str.strip().ne("").all(), "Empty model name")
    models = set(pred.model)
    require(set(MODELS) <= models, "Missing reference models")
    pairs = pred[KEY].drop_duplicates().merge(weather[KEY], on=KEY, how="outer", indicator=True)
    require(pairs._merge.eq("both").all(), "Mismatched weather keys")
    raw = station()
    for split, start in START.items():
        grid = pd.date_range(start, periods=3072, freq="15min")
        data = pred[pred.split == split]
        require(set(data.model) == models, "Different model sets")
        for model, rows in data.groupby("model"):
            rows = rows.sort_values("target_time")
            require(pd.DatetimeIndex(rows.target_time).equals(grid), "Incorrect grid")
            require(np.array_equal(rows.horizon, np.tile(np.arange(1, 97), 32)), "Incorrect horizon")
            origin = rows.target_time - pd.to_timedelta(rows.horizon * 15, unit="min")
            require(origin.equals(rows.forecast_origin), "Incorrect origin")
            np.testing.assert_allclose(rows.y_true, raw.loc[grid, "power"], rtol=0, atol=1e-10)
            if model in ("SeasonalNaive", "SeasonalMean7", "SeasonalMedian7"):
                days = 1 if model == "SeasonalNaive" else 7
                lag = [raw.loc[grid - pd.Timedelta(days=k), "power"] for k in range(1, days+1)]
                estimator = np.median if model == "SeasonalMedian7" else np.mean
                np.testing.assert_allclose(rows.y_pred, estimator(lag, axis=0), atol=1e-10)
            e = rows.y_pred - rows.y_true
            print(split, model, "MAE %.6f RMSE %.6f" % (e.abs().mean(), np.sqrt((e**2).mean())))
        met = weather[weather.split == split].sort_values("target_time")
        np.testing.assert_allclose(met[WEATHER], raw.loc[grid, WEATHER], rtol=0, atol=1e-10)


def q2(folder):
    tables = []
    for name in ("predictions.csv", "weather.csv"):
        path = folder / name
        print(name, hashlib.sha256(path.read_bytes()).hexdigest())
        tables.append(pd.read_csv(path, parse_dates=KEY[2:], date_format="%Y-%m-%d %H:%M:%S"))
    validate(*tables)


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def q3(folder, candidate):
    driver = folder / "run.py"
    require(hashlib.sha256(driver.read_bytes()).hexdigest() ==
            "707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d",
            "run.py differs from the supplied file, including possible line ending changes")
    sys.path.insert(0, str(candidate.resolve().parent))
    load_module("solution", candidate)
    official = load_module("course_driver", driver)
    data = official.load(folder / "train.csv")
    require(list(data) == "site time capacity_mw nwp_ghi nwp_temp lmd_ghi lmd_temp power_mw".split(),
            "Unexpected student data schema")
    require(set(data.site) == set("ABC"), "Expected sites A, B, C")
    train = data[data.time < "2025-11-30"]
    cases, labels = [], []
    for site, group in data.groupby("site"):
        grid = pd.date_range("2025-01-01", periods=365*96, freq="15min")
        require(pd.DatetimeIndex(group.time).equals(grid), "Unexpected calendar")
        for i in range(4):
            block = group.iloc[(333 + 8*i)*96:(341 + 8*i)*96]
            cases.append((f"{site}{i+1:02d}", block.iloc[:-96], block.iloc[-96:, :5]))
            labels.append(block.iloc[-96:])
    truth = pd.concat(labels, ignore_index=True)
    for naive in (True, False):
        pred = official.replay(train, cases, naive)
        require(pred.time.equals(truth.time), "Prediction time mismatch")
        loss = (pred.prediction_mw - truth.power_mw).abs() / truth.capacity_mw * 100
        print("SeasonalNaive" if naive else candidate.name, "nMAE %.4f%%" % loss.mean(),
              loss.groupby(truth.site).mean().round(4).to_dict())
        if not naive:
            reverse = official.replay(train, cases[::-1]).sort_values(["case_id", "time"])
            np.testing.assert_allclose(pred.prediction_mw, reverse.prediction_mw, atol=1e-8, rtol=1e-8)
    print("12 x 96 OK, reversed case order consistent")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    cmds = parser.add_subparsers(dest="task", required=True)
    cmds.add_parser("q2").add_argument("folder", type=Path)
    check = cmds.add_parser("q3")
    check.add_argument("folder", type=Path)
    check.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.task == "q2":
        q2(args.folder)
    else:
        q3(args.folder, args.candidate)
