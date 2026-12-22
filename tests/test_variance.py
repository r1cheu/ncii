import unittest

import pandas as pd

from ncii.variance.formats import Estimate, RemlSummary
from ncii.variance.profile import profile_tables


class ProfileTests(unittest.TestCase):
    def test_profile_boundary_and_interior_components_only(self):
        summary = RemlSummary(
            log_likelihood=-10,
            fixed_effects=pd.Series(dtype=float),
            variances={
                "A": Estimate(1.0, 0.2, 0.5),
                "D": Estimate(0.0, 0.2, 0.0),
                "Residual": Estimate(1.0, 0.2, 0.5),
            },
        )

        def log_likelihood(component: str, value: float) -> float:
            estimate = summary.variances[component]
            return -10 - 0.5 * ((value - estimate.value) / estimate.se) ** 2

        intervals, points = profile_tables("trait", summary, log_likelihood)
        table = intervals.set_index("component")
        self.assertEqual(table.index.tolist(), ["A", "D"])
        self.assertEqual(set(points["component"]), {"A", "D"})
        self.assertAlmostEqual(table.loc["A", "ci_low"], 1 - 1.96 * 0.2, places=3)
        self.assertAlmostEqual(table.loc["A", "ci_high"], 1 + 1.96 * 0.2, places=3)
        self.assertEqual(table.loc["D", "ci_low"], 0)
        self.assertEqual(table.loc["D", "pval"], 1)
