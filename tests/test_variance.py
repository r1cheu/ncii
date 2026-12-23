import pandas as pd
import pytest

from ncii.variance.formats import Estimate, RemlSummary
from ncii.variance.profile import profile_tables
from ncii.variance.summary import variance_table


def test_each_component_adjusts_only_its_observed_likelihood_ratio_tests(tmp_path):
    summary = tmp_path / "reml.summary"
    summary.write_text(
        "type\tterm\testimate\tse\tratio\n"
        "model\tlogL\t-10\t-\t-\n"
        "variance\tA\t1\t0.2\t0.5\n"
        "variance\tD\t1\t0.2\t0.5\n"
    )
    profile = tmp_path / "profile.tsv"
    profile.write_text(
        "trait\tcomponent\tci_low\tci_high\tpval\n"
        "first\tA\t0\t2\t0.01\n"
        "first\tD\t0\t2\t0.01\n"
        "second\tA\t0\t2\t1\n"
        "second\tD\t0\t2\tNA\n"
    )

    table, _ = variance_table(
        profile, {"first": summary, "second": summary}, {"A": "A", "D": "D"}
    )
    by_trait = table.set_index("trait")

    assert by_trait.loc["first", "A_q"] == pytest.approx(0.02)
    assert by_trait.loc["second", "A_q"] == 1
    assert by_trait.loc["first", "D_q"] == pytest.approx(0.01)
    assert pd.isna(by_trait.loc["second", "D_q"])


def test_profile_intervals_respect_zero_boundary_and_exclude_residuals():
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

    assert set(table.index) == set(points["component"]) == {"A", "D"}
    # With a quadratic profile the 95% limits are the estimate ± 1.96 SE.
    assert table.loc["A", "ci_low"] == pytest.approx(0.608, abs=0.0001)
    assert table.loc["A", "ci_high"] == pytest.approx(1.392, abs=0.0001)
    assert table.loc["D", "ci_low"] == 0
    assert table.loc["D", "ci_high"] == pytest.approx(0.392, abs=0.0001)
    assert table.loc["D", "pval"] == 1
