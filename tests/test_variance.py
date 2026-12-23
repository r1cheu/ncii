import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ncii.variance.formats import Estimate, RemlSummary
from ncii.variance.profile import profile_tables
from ncii.variance.summary import variance_table


class ProfileTests(unittest.TestCase):
    def test_each_component_counts_its_own_likelihood_ratio_tests(self):
        with TemporaryDirectory() as directory:
            summary = Path(directory) / "reml.summary"
            summary.write_text(
                "type\tterm\testimate\tse\tratio\n"
                "model\tlogL\t-10\t-\t-\n"
                "variance\tA\t1\t0.2\t0.5\n"
                "variance\tD\t1\t0.2\t0.5\n"
            )
            profile = Path(directory) / "profile.tsv"
            profile.write_text(
                "trait\tcomponent\tci_low\tci_high\tpval\n"
                "first\tA\t0\t2\t0.01\nfirst\tD\t0\t2\t0.01\n"
                "second\tA\t0\t2\t1\nsecond\tD\t0\t2\tNA\n"
            )
            table, _ = variance_table(
                profile, {"first": summary, "second": summary}, {"A": "A", "D": "D"}
            )
        self.assertEqual(table["A_q"].tolist(), [0.02, 1.0])
        self.assertEqual(table.loc[0, "D_q"], 0.01)
        self.assertTrue(pd.isna(table.loc[1, "D_q"]))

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
