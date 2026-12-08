import unittest

import numpy as np
import pandas as pd

from kw51_phase3 import apply_detector, daily_residual


class ReplayTests(unittest.TestCase):
    def test_alert_requires_consecutive_same_direction_and_resets_after_gap(self):
        daily = pd.DataFrame({"median_hz": [2, -2, -2, -3, np.nan, -2, -2, 0, 2, 2]})
        result = apply_detector(daily, 1)
        self.assertEqual(result.index[result.alert_start].tolist(), [2, 6, 9])

    def test_daily_median_uses_full_past_window_and_requires_minimum_pairs(self):
        index = pd.date_range("2019-01-01 01:00", periods=71, freq="h")
        residual = pd.Series(1.0, index=index)
        residual.loc["2019-01-02"] = np.nan
        residual.loc["2019-01-02 19:00":] = 100
        daily = daily_residual(residual, index)
        self.assertEqual(daily.index.hour.tolist(), [23, 23, 23])
        self.assertEqual(daily.n_pairs.tolist(), [23, 5, 24])
        self.assertEqual(daily.median_hz.dropna().tolist(), [100])
