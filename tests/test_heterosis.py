import unittest

import pandas as pd

from ncii.heterosis.metrics import BetterParentMode, compute_metrics


class HeterosisTests(unittest.TestCase):
    def test_use_observed_parent_for_both_effects_and_average_ties(self):
        hybrids = pd.DataFrame(
            {
                "FID": ["f", "f", "f"],
                "IID": ["a", "b", "c"],
                "Mother": ["high", "equal", "missing"],
                "Father": ["low"] * 3,
            }
        )
        obs = pd.Series({"a": 8, "b": 8, "c": 8, "high": 6, "equal": 2, "low": 2})
        pred = pd.DataFrame(
            {"A": [10, 10, 10, 1, 2, 6], "D": [9, 9, 9, 7, 8, 4]},
            index=obs.index,
        )
        for mode, first in [
            (BetterParentMode.MAX, [2, 9, 2]),
            (BetterParentMode.MIN, [6, 4, 5]),
        ]:
            with self.subTest(mode=mode):
                table = compute_metrics(hybrids, obs, pred, mode)
                better = table.loc[
                    table["metric"] == "BPH", ["obs", "pred_A", "pred_D"]
                ]
                self.assertEqual(better.values.tolist(), [first, [6, 6, 3]])
                # Without the mother, only the paternal contrast is defined.
                self.assertEqual(
                    table.loc[table["IID"] == "c", "metric"].tolist(), ["BFH"]
                )
