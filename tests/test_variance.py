import pandas as pd
import pytest

from ncii.variance import RemlFit, summary_task
from ncii.variance.combine import combine
from ncii.variance.formats import Estimate, RemlSummary
from ncii.variance.profile import profile_tables
from ncii.variance.summary import variance_table


def test_each_component_adjusts_only_its_observed_likelihood_ratio_tests(tmp_path):
    summary = tmp_path / "reml.summary"
    summary.write_text(
        "type\tterm\testimate\tse\tratio\n"
        "model\tlogL\t-10\t-\t-\n"
        "variance\tgrm.A\t1\t0.2\t0.5\n"
        "variance\tgrm.D\t1\t0.2\t0.5\n"
    )
    profile = tmp_path / "profile.tsv"
    profile.write_text(
        "trait\tcomponent\tci_low\tci_high\tpval\n"
        "first\tgrm.A\t0\t2\t0.01\n"
        "first\tgrm.D\t0\t2\t0.01\n"
        "second\tgrm.A\t0\t2\t1\n"
        "second\tgrm.D\t0\t2\tNA\n"
    )

    table = variance_table(profile, {"first": summary, "second": summary}, "A+D")
    assert "ridge" not in table
    assert "A_q" not in table
    path = tmp_path / "variance_A+D.tsv"
    table.to_csv(path, sep="\t", index=False)
    by_trait = combine([path], "A+D", ["second", "first"]).set_index("trait")

    assert by_trait.index.tolist() == ["second", "first"]
    assert by_trait.loc["first", "A_q"] == pytest.approx(0.02)
    assert by_trait.loc["second", "A_q"] == 1
    assert by_trait.loc["first", "D_q"] == pytest.approx(0.01)
    assert pd.isna(by_trait.loc["second", "D_q"])


def test_variance_plots_adjust_across_runs_from_raw_p_values(tmp_path):
    paths = [tmp_path / "first.tsv", tmp_path / "second.tsv"]
    for path, p in zip(paths, [0.01, 0.2], strict=True):
        pd.DataFrame(
            {"trait": ["height", "unused"], "A_p": [p, 0.9], "D_p": 0.6, "A_q": 1}
        ).to_csv(path, sep="\t", index=False)

    result = combine(paths, "A+D", ["height"]).set_index("run")

    assert result.loc[1, "A_q"] == pytest.approx(0.02)
    assert result.loc[2, "A_q"] == pytest.approx(0.2)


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


@pytest.mark.parametrize(
    "model, interactions",
    [("A+D", ()), ("AA", ("AA",)), ("Full", ("AA", "AD", "DD"))],
)
def test_h2_uses_all_fitted_genetic_terms_and_excludes_ridge_and_residual(
    tmp_path, model, interactions
):
    fit = RemlFit(
        tmp_path / "pheno.tsv",
        tmp_path / "reml",
        grm=(tmp_path / "grm", model),
        random_discrete=(tmp_path / "ridge",),
    )
    command = fit.command(fit.prefix)
    assert (
        tuple(
            command[i + 1] for i, flag in enumerate(command) if flag == "--interaction"
        )
        == interactions
    )
    terms = ("grm.A", "grm.D", *interactions)
    residual = 10 - len(terms) - 1
    fit.summary.write_text(
        "type\tterm\testimate\tse\tratio\n"
        "model\tlogL\t-10\t-\t-\n"
        + "".join(f"variance\t{term}\t1\t0.2\t0.1\n" for term in (*terms, "ridge"))
        + f"variance\tResidual\t{residual}\t0.2\t{residual / 10}\n"
    )
    profile = tmp_path / "profile.tsv"
    profile.write_text(
        "trait\tcomponent\tci_low\tci_high\tpval\n"
        + "".join(f"height\t{term}\t0\t2\t0.01\n" for term in terms)
    )
    output = tmp_path / "variance.tsv"
    task = summary_task(model, profile, {"height": fit.summary}, output)
    task["actions"][-1]()
    table = pd.read_table(output)
    assert table.at[0, "H2"] == 10 * len(terms)
    assert table.at[0, "ridge"] == 10
    assert {col for col in table if col.endswith("_p")} == {
        f"{key}_p" for key in ("A", "D", *interactions)
    }
