import numpy as np
import pandas as pd
import pytest

from ncii.trends import adjust_trends
from ncii.trends.combine import combine, select_traits
from ncii.trends.summary import trend_summary


def test_bh_counts_only_observed_tests_per_parent_and_measure():
    summary = pd.DataFrame(
        [
            ("maternal", "positive", 0.01),
            ("maternal", "gap", np.nan),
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


def test_combine_recalculates_bh_across_yield_and_morph_for_each_population(tmp_path):
    old = pd.DataFrame(
        [
            ("StrawWeight", "morph", 0.0001),
            ("FullGrainNumber", "yield", 0.001),
            ("FlagLeafLength", "morph", 0.008),
            ("FlagLeafWidth", "morph", 0.8),
            ("GrainToStrawRatio", "morph", 0.8),
            ("PanicleNeckLength", "morph", 0.8),
            ("PanicleNumber", "yield", 0.8),
            ("TotalGrainNumber", "yield", 0.8),
            ("TotalGrainNumberPerPanicle", "yield", 0.8),
            ("SeedSettingRate", "yield", 0.8),
            ("FullGrainNumberPerPanicle", "yield", 0.8),
            ("YieldPerPlant", "yield", 0.8),
        ],
        columns=["trait", "group", "pvalue"],
    ).assign(measure="positive", p_adj=1.0, p_adj_group=1.0, n_tests_group=7)
    inputs = {}
    for population in ["WA", "TL"]:
        path = tmp_path / f"{population}.tsv"
        data = pd.concat([old.assign(term=t) for t in ["maternal", "paternal"]])
        if population == "TL":
            data.loc[data["trait"] == "PanicleNumber", "pvalue"] = np.nan
        data.assign(population=population).to_csv(path, sep="\t", index=False)
        inputs[population] = {"heterozygosity": path}

    combined = combine(inputs)
    paternal = combined.query("term == 'paternal'").set_index(["population", "trait"])

    assert "StrawWeight" not in combined["trait"].values
    assert {"n_tests_group", "p_adj_group"}.isdisjoint(combined.columns)
    # The first two ranks after filtering belong to different trait groups.
    for population, count, grain_q, leaf_q in [
        ("WA", 11, 0.011, 0.044),
        ("TL", 10, 0.010, 0.040),
    ]:
        results = paternal.loc[population]
        assert results["n_tests"].eq(count).all()
        assert results.loc["FullGrainNumberPerPlant", "p_adj"] == pytest.approx(grain_q)
        assert results.loc["FlagLeafLength", "p_adj"] == pytest.approx(leaf_q)
    assert pd.isna(paternal.loc[("TL", "PanicleNumber"), "p_adj"])


def test_selection_requires_concordant_significant_phenotypes_in_both_populations():
    wa = pd.DataFrame(
        {
            "trait": ["up", "down", "opposite", "wa_only", "tl_only", "missing"],
            "population": "WA",
            "term": "paternal",
            "measure": "phenotype",
            "beta_per_decade": [1, -1, 1, 1, 1, 1],
            "p_adj": [0.01, 0.01, 0.01, 0.01, 0.05, 0.01],
        }
    )
    tl = wa.iloc[:5].assign(
        population="TL",
        beta_per_decade=[1, -1, -1, 1, 1],
        p_adj=[0.01, 0.01, 0.01, 0.05, 0.01],
    )
    data = pd.concat(
        [wa, tl, wa.assign(term="maternal"), tl.assign(measure="dominance")]
    )

    selected = select_traits(data, "paternal", 0.05)

    assert set(selected["trait"]) == {"up", "down"}


@pytest.mark.parametrize(
    "population, terms",
    [("TL", ["paternal", "maternal"]), ("WA", ["f1"])],
    ids=["wrong-population", "f1-years"],
)
def test_combine_rejects_incompatible_parental_summaries(tmp_path, population, terms):
    path = tmp_path / "summary.tsv"
    pd.DataFrame(
        {
            "population": population,
            "term": terms,
            "trait": "YieldPerPlant",
            "measure": "additive",
            "pvalue": 0.01,
        }
    ).to_csv(path, sep="\t", index=False)

    with pytest.raises(ValueError):
        combine({"WA": {"genetic": path}})


@pytest.mark.parametrize(
    "filename, expected",
    [("TL_pedigree_confirmed_GSID.list", "TL"), ("v2839_WA_indica.list", "WA")],
)
def test_population_comes_from_original_sample_list(tmp_path, filename, expected):
    results = pd.DataFrame({"term": ["maternal"], "measure": ["gap"], "pvalue": [0.03]})
    table = trend_summary(results, tmp_path / filename)

    assert table.columns[0] == "population"
    assert table.at[0, "population"] == expected
    assert table.at[0, "p_adj"] == pytest.approx(0.03)
    assert results.columns.tolist() == ["term", "measure", "pvalue"]
