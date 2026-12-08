import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from kw51 import MODES, TEMPERATURE, analyse, load_kw51, split_periods


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2019-04-01", "2019-10-01", freq="h")
        self.periods = split_periods(index)
        train = self.periods.eq("train")
        self.frame = pd.DataFrame(index=index)
        self.frame[TEMPERATURE] = np.where(train, np.arange(len(index)) % 10, 20.0)
        for mode in MODES:
            self.frame[mode] = 4 - 0.02 * self.frame[TEMPERATURE] + 0.1 * ~train

    def test_calendar_boundaries(self):
        self.assertEqual(self.periods.loc["2019-05-14 23:00"], "pre_holdout")
        self.assertEqual(self.periods.loc["2019-05-15 00:00"], "retrofit")
        self.assertEqual(self.periods.loc["2019-09-27 23:00"], "retrofit")
        self.assertEqual(self.periods.loc["2019-09-28 00:00"], "post")

    def test_future_values_do_not_change_models(self):
        _, original, _ = analyse(self.frame, self.periods)
        future = ~self.periods.eq("train")
        self.frame.loc[future, :] += 200
        _, altered, _ = analyse(self.frame, self.periods)
        pd.testing.assert_frame_equal(original, altered)

    def test_complete_pairs_extrapolation_and_shift(self):
        post = self.periods.eq("post")
        self.frame.loc[self.frame.index[post][0], MODES[0]] = np.nan
        _, _, metrics = analyse(self.frame, self.periods)
        rows = metrics.query("mode == 'mode_01' and period == 'post'").set_index("support")
        self.assertEqual(rows.loc["all", "n"], post.sum() - 1)
        self.assertEqual(rows.loc["all", "n_extrapolated"], post.sum() - 1)
        self.assertAlmostEqual(rows.loc["all", "bias_hz"], 0.1)
        self.assertEqual(rows.loc["within_train_range", "n"], 0)

    def test_rejects_archive_with_wrong_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "trackedmodes.zip"
            archive.write_bytes(b"incorrect")
            with self.assertRaisesRegex(ValueError, "differs from Zenodo"):
                load_kw51(archive)

    @unittest.skipUnless(os.environ.get("KW51_ARCHIVE"), "Set KW51_ARCHIVE for real-data test")
    def test_published_archive(self):
        frame = load_kw51(Path(os.environ["KW51_ARCHIVE"]))
        self.assertEqual(frame.index[0], pd.Timestamp("2018-10-01"))
        self.assertEqual(frame.index[-1], pd.Timestamp("2020-01-15 23:00"))
        self.assertEqual(frame[list(MODES)].isna().sum().sum(), 61042)
        self.assertEqual(split_periods(frame.index).value_counts().to_dict(),
                         {"train": 4339, "retrofit": 3264, "post": 2640, "pre_holdout": 1085})
