"""Compare two fixed estimators of power at the same slot over seven past days."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

COURSE = Path(__file__).resolve().parents[2]
PACKAGE = COURSE.parent / "packages/energy-expert"
SOURCE = COURSE / "local_data/pvod"
RESULTS = COURSE / "q2_comparison/results"
sys.path[:0] = [str(PACKAGE), str(PACKAGE / "examples"), str(COURSE / "shared")]

from eneygyexpert.data import ForecastData
from eneygyexpert.pipeline import train_validation_test
from eneygyexpert.rolling_models.report import save_pipeline_result
from eneygyexpert.window_models import ModelCapabilities
from pvod_split_pipeline import load_station
from export_q2 import export


class SameSlot:
    capabilities = ModelCapabilities(min_history=672, context_length=672)

    def __init__(self, alias, estimator):
        self.alias, self.estimator = alias, estimator

    def fit_frozen(self, window, freq):
        return self

    def forecast(self, window, freq):
        history = window.history.sort_values("ds").tail(672)
        future = window.future_covariates[["unique_id", "ds"]].copy()
        if history.unique_id.nunique() != 1 or not history.unique_id.eq("PVOD").all():
            raise ValueError("Expected one PVOD station")
        for part, offset, length in [(history, -671, 672), (future, 1, 96)]:
            index = pd.date_range(window.origin + pd.Timedelta(minutes=15*offset),
                                  periods=length, freq="15min")
            if not index.equals(pd.DatetimeIndex(part.ds)):
                raise ValueError("Incomplete history or shifted prediction grid")
        days = history.y.to_numpy().reshape(7, 96)
        future[self.alias] = self.estimator(days, axis=0)
        return future


def evaluate():
    frame = load_station(PACKAGE / "dataset/PVOD/station00.csv")
    frame["unique_id"] = "PVOD"
    data = ForecastData(frame[["unique_id", "ds", "y"]], "15min")
    models = [SameSlot("SeasonalMean7", np.mean), SameSlot("SeasonalMedian7", np.median)]
    result = train_validation_test(data, models, h=96, step_size=96, seasonality=96, top_k=2)
    save_pipeline_result(result, SOURCE / "mean7")


def summarize():
    import hashlib
    pred = pd.read_csv(RESULTS / "predictions.csv")
    pred["error"] = pred.y_pred - pred.y_true
    metrics = pred.groupby(["split", "model"]).error.agg(
        points="size", mae=lambda v: v.abs().mean(), rmse=lambda v: np.sqrt((v**2).mean()))
    # Cross-check both model families against the pipeline before handing off.
    for (split, model), row in metrics.iterrows():
        folder = "mean7" if model in ("SeasonalMean7", "SeasonalMedian7") else "q2"
        name = "validation_scores.csv" if split == "validation" else "test_comparison_scores.csv"
        ref = pd.read_csv(SOURCE / folder / name).set_index("model")
        np.testing.assert_allclose(row[["mae","rmse"]], ref.loc[model, ["mae","rmse"]].astype(float))
    metrics.to_csv(RESULTS / "model_metrics.csv", float_format="%.10f")
    files = ["predictions.csv", "weather.csv"]
    (RESULTS / "SHA256.txt").write_text("".join(
        f"{hashlib.sha256((RESULTS / f).read_bytes()).hexdigest()}  {f}\n" for f in files),
        encoding="ascii", newline="\n")


if __name__ == "__main__":
    evaluate()
    export(SOURCE, RESULTS)
    summarize()
