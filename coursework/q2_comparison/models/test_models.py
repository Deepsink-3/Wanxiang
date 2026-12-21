"""Synthetic edge cases. No station files needed."""
import unittest
from types import SimpleNamespace
from run import SameSlot, np, pd


class SlotTest(unittest.TestCase):
    def setUp(self):
        clock = pd.date_range("2025-01-01 17:45", periods=768, freq="15min")
        self.past = pd.DataFrame(dict(ds=clock[:672], unique_id="PVOD", y=np.tile(np.arange(96),7)))
        self.future = pd.DataFrame(dict(ds=clock[672:], unique_id="PVOD"))
        self.window = SimpleNamespace(history=self.past, future_covariates=self.future, origin=clock[671])

    def predict(self, op):
        return SameSlot("estimate", op).forecast(self.window, "15min").estimate.to_numpy()

    def test_single_spike(self):
        self.past.loc[4,"y"] += 70
        expected = np.arange(96)
        np.testing.assert_array_equal(self.predict(np.median), expected)
        expected[4] += 10
        np.testing.assert_array_equal(self.predict(np.mean), expected)

    def test_missing_point(self):
        self.window.history = self.past.drop(index=96)
        with self.assertRaises(ValueError):
            self.predict(np.mean)

    def test_shifted_origin(self):
        self.window.origin += pd.Timedelta(minutes=15)
        with self.assertRaises(ValueError):
            self.predict(np.median)

    def test_future_values_are_ignored(self):
        self.future["y"] = 999
        self.future["lmd_totalirrad"] = 123
        np.testing.assert_array_equal(self.predict(np.mean), np.arange(96))


if __name__ == "__main__":
    unittest.main()
