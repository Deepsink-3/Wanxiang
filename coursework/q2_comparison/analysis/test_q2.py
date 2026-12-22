import unittest

import numpy as np
import pandas as pd
import q2


class TestScenarios(unittest.TestCase):
    def test_worst_uses_all_models(self):
        # Fourth model alone makes the second window the worst.
        d = pd.DataFrame({"forecast_origin": [1]*8+[2]*8,
                          "y_true": [0]*16, "a": [1]*8+[0]*8,
                          "b": [1]*8+[0]*8, "c": [1]*8+[0]*8,
                          "d": [0]*8+[8]*8})
        case = q2.worst(d, ["a", "b", "c", "d"])
        self.assertEqual(case.forecast_origin.tolist(), [2]*8)

    def test_hand(self):
        d = pd.DataFrame(dict(forecast_origin=[1,1,2,2], scenario=["STABLE"]*4,
                              y_true=[0,0,0,0], m=[3,-4,0,0]))
        t = q2.metrics(d, ["m"]).set_index("scenario")
        self.assertEqual(t.at["ALL", "mae"], 1.75)
        self.assertEqual(t.at["STABLE", "rmse"], 2.5)
        self.assertEqual(t.at["STABLE", "n_windows"], 2)
        self.assertEqual(t.at["CHANGED", "n_points"], 0)
        self.assertTrue(np.isnan(t.at["CHANGED", "mae"]))
        self.assertTrue(np.isnan(t.at["CHANGED", "rmse"]))
        self.assertEqual(q2.classify(np.array([4,5]),4).tolist(), ["STABLE","CHANGED"])

    def test_grid_and_handoff(self):
        raw = pd.read_csv(q2.STATION, parse_dates=["date_time"]).drop_duplicates("date_time").set_index("date_time")
        d, models, threshold = q2.build(raw)
        self.assertTrue((d.groupby("forecast_origin").size() == 96).all())
        self.assertEqual(d.time.iloc[0].hour, 17)
        self.assertEqual(d.time.iloc[95].day, 12)
        self.assertEqual(q2.worst(d, models).forecast_origin.nunique(), 1)
        parts,weather = [],[]
        for split in q2.START:
            frame, _, _ = q2.build(raw,split)
            frame = frame.rename(columns={"time":"target_time","lead":"horizon"})
            frame["site"], frame["split"] = "station00", split
            weather.append(frame[q2.KEY+q2.WEATHER])
            frame["AutoRidge"] = frame.y_true+2  # 接口测试专用，绝不进入报告
            frame["SeasonalMedian7"] = np.median(
                [raw.loc[pd.DatetimeIndex(frame.target_time)-pd.Timedelta(days=k),"power"]
                 for k in range(1,8)], axis=0)
            parts.append(frame.melt(id_vars=q2.KEY+["horizon","y_true"],value_vars=q2.REQUIRED+["SeasonalMedian7"],
                                    var_name="model",value_name="y_pred"))
        pred,met = [pd.concat(x,ignore_index=True) for x in (parts,weather)]
        joined = q2.join_tables(pred,met)
        table = q2.analyze(raw,joined)[0][0]
        self.assertEqual(len(table),24)
        self.assertTrue(np.allclose(table[table.model=="AutoRidge"].mae,2))
        with self.assertRaises(ValueError):
            q2.join_tables(pred,met.iloc[1:])
        with self.assertRaises(ValueError):
            q2.join_tables(pred,pd.concat([met,met.iloc[:1]]))
        with self.assertRaises(ValueError):
            q2.join_tables(pd.concat([pred,pred.iloc[:1]]),met)
        if (q2.HERE.parents[1]/"shared/check.py").exists():
            from tempfile import TemporaryDirectory
            from pathlib import Path
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                met.to_csv(folder/"weather.csv", index=False)
                pred.to_csv(folder/"predictions.csv", index=False)
                self.assertEqual(len(q2.read_tables(folder)),24576)
                pred.iloc[1:].to_csv(folder/"predictions.csv", index=False)
                with self.assertRaises(ValueError):
                    q2.read_tables(folder)
        raw.loc[d.time,"lmd_totalirrad"] += 100
        self.assertEqual(q2.build(raw)[2], threshold)


if __name__ == "__main__":
    unittest.main()
