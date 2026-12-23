"""Adapt Route B validation and test outputs without changing the upstream pipeline."""
import argparse
from pathlib import Path

import pandas as pd

from check import FIELDS, KEY, MODELS, WEATHER, station, validate


def export(source, output):
    parts = []
    for name, models in [("q2", MODELS[:2] + ["AutoLasso"]), ("mean7", MODELS[2:] + ["SeasonalMedian7"])]:
        folder = source / name
        for model in models:
            path = folder / f"validation_{model}.csv"
            if model not in MODELS and not path.exists():
                continue
            parts.append(pd.read_csv(path).assign(split="validation"))
        tests = pd.read_csv(folder / "test_comparison_forecasts.csv")
        parts.append(tests[tests.model.isin(models)].assign(split="test"))
    pred = pd.concat(parts, ignore_index=True).rename(columns={
        "origin": "forecast_origin", "ds": "target_time", "lead": "horizon", "y": "y_true"
    })
    if not pred.unique_id.eq("PVOD").all():
        raise ValueError("Expected PVOD outputs from station00")
    pred["site"] = "station00"
    for col in KEY[2:]:
        pred[col] = pd.to_datetime(pred[col])
    pred = pred[FIELDS].sort_values(["target_time", "model"])
    weather = pred[KEY].drop_duplicates().join(station()[WEATHER], on="target_time")
    validate(pred, weather)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in [("predictions", pred), ("weather", weather)]:
        frame.to_csv(output / f"{name}.csv", index=False, lineterminator="\n")
        print(name, len(frame))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
