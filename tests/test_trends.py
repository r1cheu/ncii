import numpy as np
import pandas as pd
import pytest

from ncii.trends import adjust_trends
from ncii.trends.combine import combine


def test_bh_counts_only_observed_tests_per_parent_and_measure():
    summary = pd.DataFrame(
        [
            ("maternal", "positive", 0.01),
            ("maternal", "negative", np.nan),
            ("maternal", "positive", np.nan),
            ("maternal", "positive", 1.0),
            ("paternal", "positive", 0.01),
        ],
        columns=["term", "measure", "pvalue"],
    )

    result = adjust_trends(summary)

    assert result["n_tests"].tolist() == [2, 0, 2, 2, 1]
    assert result["p_adj"].tolist() == pytest.approx(
        [0.02, np.nan, np.nan, 1.0, 0.01], nan_ok=True
    )


def test_combine_recalculates_bh_across_yield_and_morph(tmp_path):
    data = pd.DataFrame(
        [
            ("YieldPerPlant", "yield", "paternal", 0.01),
            ("FlagLeafLength", "morph", "paternal", 0.08),
            ("YieldPerPlant", "yield", "maternal", 0.02),
        ],
        columns=["trait", "group", "term", "pvalue"],
    ).assign(measure="positive", p_adj=1.0)
    path = tmp_path / "summary.tsv"
    data.to_csv(path, sep="\t", index=False)

    combined = combine([[path]])
    paternal = combined.query("term == 'paternal'").set_index("trait")

    assert paternal.loc["YieldPerPlant", "p_adj"] == pytest.approx(0.02)
    assert paternal.loc["FlagLeafLength", "p_adj"] == pytest.approx(0.08)


def test_trend_plots_pool_runs_within_each_parent(tmp_path):
    paths = [tmp_path / "first.tsv", tmp_path / "second.tsv"]
    for path, p in zip(paths, [0.01, 0.2], strict=True):
        pd.DataFrame(
            {
                "trait": "YieldPerPlant",
                "measure": "phenotype",
                "term": ["maternal", "paternal"],
                "pvalue": [0.8, p],
            }
        ).to_csv(path, sep="\t", index=False)

    combined = combine([[path] for path in paths])
    paternal = combined.query("term == 'paternal'").set_index("run")

    assert paternal.loc[1, "p_adj"] == pytest.approx(0.02)
    assert paternal.loc[2, "p_adj"] == pytest.approx(0.2)


def test_combine_drops_retired_measures_from_historical_summaries(tmp_path):
    path = tmp_path / "summary.tsv"
    pd.DataFrame(
        {
            "trait": "YieldPerPlant",
            "measure": ["positive", "negative", "gap", "additive", "dominance"] * 2,
            "term": ["maternal"] * 5 + ["paternal"] * 5,
            "pvalue": 0.1,
        }
    ).to_csv(path, sep="\t", index=False)

    assert combine([[path]])["measure"].tolist() == ["positive", "negative"] * 2


def test_combine_rejects_f1_years(tmp_path):
    path = tmp_path / "summary.tsv"
    pd.DataFrame({"term": ["f1"]}).to_csv(path, sep="\t", index=False)

    with pytest.raises(ValueError, match="parental breeding years"):
        combine([[path]])
