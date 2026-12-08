import unittest

import numpy as np
import pandas as pd

from kw51 import MODES, TEMPERATURE, split_periods
from kw51_phase2 import evaluate


class Phase2Tests(unittest.TestCase):
    def test_selection_uses_only_training_and_compares_matched_rows(self):
        index = pd.date_range("2019-04-01", "2019-10-01", freq="h")
        rng = np.random.default_rng(42)
        temperature = rng.uniform(-5, 25, len(index))
        response = 4 - 0.02 * temperature + 0.015 * np.maximum(temperature - 10, 0)
        frame = pd.DataFrame({mode: response for mode in MODES}, index=index)
        frame[TEMPERATURE] = temperature
        frame.iloc[::15, frame.columns.get_loc(TEMPERATURE)] = np.nan
        periods = split_periods(index)

        tables, _ = evaluate(frame, periods)
        future = frame.copy()
        future.loc[periods.ne("train")] += 10
        changed, _ = evaluate(future, periods)

        splits = tables["validation_splits"]
        self.assertTrue((splits.fit_end < splits.validation_start).all())
        self.assertLess(splits.validation_end.max(), index[periods.eq("pre_holdout")][0])
        counts = tables["validation_folds"].groupby(["mode", "fold"]).n.nunique()
        self.assertTrue(counts.eq(1).all())
        self.assertTrue(tables["validation_models"].query("selected").candidate.eq("piecewise").all())
        for name in ("validation_models", "fitted_models"):
            pd.testing.assert_frame_equal(tables[name], changed[name])
