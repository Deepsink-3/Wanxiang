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


def q2(path):
    df = pd.read_csv(path, parse_dates=["forecast_origin", "time"])
    models = MODELS + (["AutoLasso"] if "AutoLasso" in df else [])
    values = ["y_true", *models, *WEATHER]
    require(len(df) == 3072, "Expected 32 complete windows")
    require(np.isfinite(df[values].to_numpy(dtype=float)).all(), "Missing or infinite values")
    expected = pd.date_range("2019-05-11 17:45", periods=3072, freq="15min")
    require(pd.DatetimeIndex(df.time).equals(expected), "Incorrect time grid or order")
    require(np.array_equal(df.lead, np.tile(np.arange(1, 97), 32)), "Incorrect lead")
    require((df.time - pd.to_timedelta(df.lead * 15, unit="min") ==
             df.forecast_origin).all(), "Incorrect forecast_origin")
    station = Path(__file__).resolve().parents[2] / "packages/energy-expert/dataset/PVOD/station00.csv"
    raw = pd.read_csv(station, parse_dates=["date_time"]).drop_duplicates("date_time").set_index("date_time")
    np.testing.assert_allclose(df[["y_true", *WEATHER]], raw.loc[expected, ["power", *WEATHER]])
    lag = [raw.loc[expected - pd.Timedelta(days=k), "power"].to_numpy() for k in range(1, 8)]
    np.testing.assert_allclose(df.SeasonalNaive, lag[0])
    np.testing.assert_allclose(df.SeasonalMean7, np.mean(lag, axis=0))
    for model in models:
        e = df[model] - df.y_true
        print(model, "MAE %.6f RMSE %.6f" % (e.abs().mean(), np.sqrt((e**2).mean())))
    print("32 x 96 OK", hashlib.sha256(path.read_bytes()).hexdigest())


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
    cmds.add_parser("q2").add_argument("csv", type=Path)
    check = cmds.add_parser("q3")
    check.add_argument("folder", type=Path)
    check.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.task == "q2":
        q2(args.csv)
    else:
        q3(args.folder, args.candidate)
