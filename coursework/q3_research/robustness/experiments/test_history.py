"""Verify history boundaries and alignment with C's source implementation."""

import unittest

import numpy as np
from generate import S, ablation, candidate, relative, run


class HistoryTest(unittest.TestCase):
    def setUp(self):
        d = run.load(S / "train.csv")
        d = d[d.site == "A"].iloc[:768]
        self.history = d.iloc[:672].copy()
        self.forecast = d.iloc[672:, :5].copy()

    def features(self, mod, h):
        x, _, t, _ = mod.inputs(self.forecast, h)
        return mod.extra(x, t)

    def test_history_boundary(self):
        for k in (0, 1, 3, 7):
            with self.subTest(k=k):
                mod = ablation(k)
                h = self.history.copy()
                h.loc[h.index[: (7 - k) * 96], ["lmd_ghi", "lmd_temp", "power_mw"]] = (
                    1234.0
                )
                self.assertEqual(
                    self.features(mod, h).shape, (96, {0: 38, 1: 46, 3: 50, 7: 58}[k])
                )
                np.testing.assert_array_equal(
                    self.features(mod, h), self.features(mod, self.history)
                )

    def test_column_order(self):
        for k, reference in [(7, relative), (3, candidate)]:
            np.testing.assert_array_equal(
                self.features(ablation(k), self.history),
                self.features(reference, self.history),
            )


if __name__ == "__main__":
    unittest.main()
