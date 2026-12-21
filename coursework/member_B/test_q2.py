import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
import q2


class TestScenarios(unittest.TestCase):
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
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"fixture.csv"
            d["AutoRidge"] = d.y_true + 2  # synthetic interface test only
            d.to_csv(p,index=False)
            x, m, _ = q2.build(raw, p)
            self.assertAlmostEqual(q2.metrics(x,m).iloc[1].mae, 2)
            for key in ["time","lead","forecast_origin","AutoRidge","y_true"]:
                bad = d.copy()
                bad.loc[0,key] = np.nan if key=="AutoRidge" else d.loc[100,key]
                if key=="y_true":
                    bad.loc[0,key] = 1000
                bad.to_csv(p,index=False)
                with self.assertRaises((ValueError,AssertionError)):
                    q2.build(raw,p)
        raw.loc[q2.GRID, "lmd_totalirrad"] += 100
        self.assertEqual(q2.build(raw)[2], threshold)


if __name__ == "__main__":
    unittest.main()
