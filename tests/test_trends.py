import numpy as np
import pandas as pd
import pytest

from ncii.trends import posterior
from ncii.trends.analysis import MEASURES, fit_decade, summarize
from ncii.trends.posterior import slope_weights


def test_unadjusted_decade_ignores_heterozygosity():
    data = pd.DataFrame(
        {
            "Mother": "m",
            "Father": range(6),
            "paternal_breeding_year": [1990, 1990, 2000, 2010, 2010, 2020],
            "genome_het": [np.nan, 25, 26, 28, 29, 30],
            "phenotype": [3, 4, 2, 1, 2, 5],
        }
    )
    result = fit_decade(data, "phenotype", adjust_het=False)
    expected = np.polyfit(data.paternal_breeding_year, data.phenotype, 1)[0] * 10
    assert result["beta_per_decade"] == pytest.approx(expected)
    assert result["n"] == len(data)
    assert not result["het_adjusted"]
    assert fit_decade(data, "phenotype")["het_adjusted"]


def test_slope_per_decade_controls_for_heterozygosity_and_maternal_line():
    rng = np.random.default_rng(42)
    year = np.repeat(np.arange(1990, 2020, 2), 3)
    decade = (year - 2000) / 10
    het = rng.normal(size=len(year)) - decade + 25
    data = pd.DataFrame(
        {
            "paternal_breeding_year": year,
            "genome_het": het,
            "Mother": year >= 2004,
            "Father": year,
        }
    )
    data["phenotype"] = 2 * decade + 3 * het + 100 * data.Mother
    data.loc[0, "phenotype"] = np.nan
    data.loc[1, "genome_het"] = np.nan
    result = fit_decade(data, "phenotype")
    assert result["beta_per_decade"] == pytest.approx(2)
    assert result["n"] == len(year) - 2
    assert result["n_years"] == 15
    assert (
        fit_decade(data.assign(phenotype=np.nan), "phenotype")["status"]
        == "no_observations"
    )
    assert fit_decade(data.assign(phenotype=0), "phenotype")["status"] == "constant"


@pytest.mark.parametrize("measure", [*MEASURES, "genome_het"])
def test_hc3_uses_leverage_for_all_trends(measure):
    rng = np.random.default_rng(172)
    year = np.repeat(np.arange(1990, 2012, 2), 4)
    decade = (year - 2000) / 10
    het = rng.normal(25, 2, len(year))
    y = 3 * decade + het + rng.normal(size=len(year)) * (decade + 2)
    data = pd.DataFrame(
        {
            "paternal_breeding_year": year,
            "genome_het": het,
            "Mother": year >= 2004,
            "Father": year,
        }
    )
    data[measure] = y
    adjust_het = measure != "genome_het"
    x = np.column_stack([np.ones(len(year)), decade])
    if adjust_het:
        x = np.column_stack([x, het])
    x = np.column_stack([x, data.Mother])
    inv = np.linalg.pinv(x)
    leverage = np.diag(x @ inv)
    residual = y - x @ (inv @ y)
    expected = np.linalg.norm(inv[1] * residual / (1 - leverage))
    fit = fit_decade(data, measure, adjust_het=adjust_het)
    assert fit["inference"] == "HC3"
    assert fit["se_per_decade"] == pytest.approx(expected)


@pytest.mark.parametrize("adjust_het", [True, False])
def test_posterior_slopes_match_individual_draw_regressions(adjust_het):
    rng = np.random.default_rng(12)
    samples = pd.DataFrame({"FID": "f", "IID": np.arange(10)})
    panel = samples.iloc[[4, 2, 9, 1, 0, 6, 8]].assign(
        Mother=["a", "b", "a", "b", "a", "b", "a"],
        Father=range(7),
        paternal_breeding_year=[1991, 1995, 1995, 2000, 2005, 2010, 2017],
        genome_het=[20, 21, 19, 21, 18, 16, 18],
    )
    encoded = rng.normal(size=(10, 12))
    coefficients = rng.normal(size=(12, 30))
    weights = slope_weights(samples, panel, adjust_het=adjust_het)
    actual = (weights @ encoded) @ coefficients
    x = np.column_stack(
        [np.ones(len(panel)), (panel.paternal_breeding_year - 2000) / 10]
    )
    if adjust_het:
        x = np.column_stack([x, panel.genome_het])
    x = np.column_stack([x, panel.Mother == "b"])
    scores = encoded[panel.IID] @ coefficients
    expected = np.linalg.lstsq(x, scores, rcond=None)[0][1]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    fit = fit_decade(
        panel.assign(GEBV=scores.mean(axis=1)), "GEBV", adjust_het=adjust_het
    )
    assert fit["beta_per_decade"] == pytest.approx(actual.mean())


def test_adjustment_separates_panels_measures_and_omits_untested_traits():
    rng = np.random.default_rng(12)
    frames = []
    for panel in ("WA", "TL"):
        for trait in ("a", "b"):
            frame = pd.DataFrame(
                rng.normal(size=(30, 7)),
                columns=[
                    "phenotype",
                    "GEBV",
                    "GEDD",
                    "increasing",
                    "positive",
                    "negative",
                    "genome_het",
                ],
            )
            if panel == "WA" and trait == "a":
                frame["positive"] = np.nan
            frames.append(
                frame.assign(
                    Mother="a",
                    Father=range(30),
                    het_difference=frame.positive - frame.negative,
                    paternal_breeding_year=np.arange(1990, 2020),
                    panel=panel,
                    trait=trait,
                    n_additive=1,
                    n_positive=int(frame.positive.notna().any()),
                    n_negative=1,
                    pheno_sd=1,
                )
            )
    summary = summarize(pd.concat(frames, ignore_index=True))
    genetic = summary.loc[summary.measure.isin(["GEBV", "GEDD"])]
    assert genetic.inference.eq("HC3").all()
    assert genetic[["pvalue", "p_adj", "se_per_decade"]].notna().all().all()
    assert genetic.n_tests.eq(2).all()
    for _, group in genetic.groupby(["panel", "measure"]):
        p = group.sort_values("pvalue")
        assert p.p_adj.tolist() == pytest.approx(
            [min(2 * p.pvalue.iloc[0], p.pvalue.iloc[1]), p.pvalue.iloc[1]]
        )
    positive = summary.loc[summary.measure == "positive"]
    assert positive.n_tests.tolist() == [1, 1, 2, 2]
    assert np.isnan(positive.p_adj.iloc[0])
    assert positive.p_adj.iloc[1] == pytest.approx(positive.pvalue.iloc[1])
    assert summary.loc[summary.measure == "negative", "n_tests"].eq(2).all()
    difference = summary.loc[summary.measure == "het_difference"]
    assert difference.n_tests.tolist() == [1, 1, 2, 2]
    assert difference.iloc[0].status == "no_observations"
    assert np.isnan(difference.iloc[0].p_adj)
    paired = frames[1].assign(gap=frames[1].positive - frames[1].negative)
    expected = fit_decade(paired, "gap")
    for field in ("beta_per_decade", "se_per_decade", "pvalue"):
        assert difference.iloc[1][field] == pytest.approx(expected[field])


def test_supplementary_posterior_intervals_are_separate_from_hc3():
    slopes = pd.DataFrame(
        [
            (panel, trait, True, i, i - 3, i)
            for panel in ("WA", "TL")
            for trait in ("a", "b")
            for i in range(1, 6)
        ],
        columns=["panel", "trait", "het_adjusted", "draw", "GEBV", "GEDD"],
    )
    genetic = posterior.summarize(slopes)
    assert len(genetic) == 8
    assert genetic.n_draws.eq(5).all()
    a = genetic.loc[genetic.measure == "GEBV"].iloc[0]
    assert a.beta_per_decade == pytest.approx(0)
    assert (a.cri_low, a.cri_high) == pytest.approx((-1.9, 1.9))
    assert a.prob_positive == pytest.approx(0.4)
    assert genetic.loc[genetic.measure == "GEDD", "prob_positive"].eq(1).all()


def test_rates_constant_within_mothers_have_no_pvalue():
    data = pd.DataFrame(
        {
            "Mother": ["a", "a", "a", "b", "b", "b", "c", "c"],
            "Father": range(8),
            "paternal_breeding_year": [1990, 2000, 2010, 1990, 2000, 2010, 2000, 2010],
            "genome_het": [23, 21, 22, 24, 20, 19, 21, 24],
            "negative": [0, 0, 0, 100, 100, 100, 0, np.nan],
        }
    )
    fit = fit_decade(data, "negative")
    assert fit["status"] == "constant_within_mother"
    assert fit["n"] == 6
    assert fit["n_mothers"] == 2
    assert np.isnan(fit["pvalue"])


def test_projection_uses_training_codes_and_rejects_unaligned_alleles(tmp_path):
    import gelexy
    from bed_reader import to_bed

    from ncii.prediction.bayesc import score_genotypes

    modes = gelexy.GeneticMode
    lut = tmp_path / "train.lut"
    train = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 1.0], [0.0, 2.0], [0.0, 1.0]])
    gelexy.encode(train, modes.A | modes.D, save_lut=lut)
    effect = tmp_path / "train.effect"
    effect.write_text(
        "SNP\tA1\tA2\tBETA_A\tBETA_D\nfirst\tA\tC\t1\t-2\nsecond\tT\tG\t2\t3\n"
    )
    target = np.array([[0.0, 2.0], [1.0, 0.0], [2.0, 0.0]])
    bfile = tmp_path / "target"
    to_bed(
        bfile.with_suffix(".bed"),
        np.column_stack([target[:, 1], target[:, 0]]),
        properties={
            "sid": ["second", "first"],
            "allele_1": ["T", "A"],
            "allele_2": ["G", "C"],
        },
        count_A1=True,
    )
    output = tmp_path / "scores.tsv"
    score_genotypes(bfile, effect, lut, output)
    scores = pd.read_table(output)
    encoded = gelexy.encode(target, modes.A | modes.D, lut)
    np.testing.assert_allclose(scores.A, encoded[modes.A] @ [1, 2])
    np.testing.assert_allclose(scores.D, encoded[modes.D] @ [-2, 3])

    effect.write_text(effect.read_text().replace("first\tA\tC", "first\tC\tA"))
    with pytest.raises(ValueError, match="Allele mismatch"):
        score_genotypes(bfile, effect, lut, output)


def test_hybrids_keep_qtl_and_scores_with_missing_phenotypes(tmp_path):
    from bed_reader import to_bed

    from ncii.trends.analysis import add_scores, observations

    panels = {"WA": tmp_path / "WA.list"}
    panels["WA"].write_text("FID\tIID\nf\tx\nf\ty\nf\tz\n")
    phenotype = tmp_path / "ncii.tsv"
    phenotype.write_text(
        "FID\tIID\tMother\tFather\tType\tpaternal_breeding_year\t"
        "YieldPerPlant\tFlagLeafLength\n"
        "f\tx\tm\tp1\tHybrid\t2001\t12\tNA\n"
        "f\ty\tm\tp2\tHybrid\t2011\tNA\tNA\n"
        "f\tz\tz\tz\tParent\t1990\t23\tNA\n"
    )
    counts = tmp_path / "genome.scount"
    counts.write_text("#FID\tIID\tHOM_CT\tHET_CT\nf\ty\t6\t2\nf\tx\t9\t1\nf\tz\t5\t5\n")
    predictions = {}
    for trait, value in [("YieldPerPlant", 1), ("FlagLeafLength", 5)]:
        path = tmp_path / f"{trait}.tsv"
        path.write_text(f"FID\tIID\tA\tD\nf\ty\t{value}\t-4\nf\tx\t2\t3\n")
        predictions[trait] = path
    bfile = tmp_path / "geno"
    to_bed(
        bfile.with_suffix(".bed"),
        np.array([[2.0], [1.0], [0.0]]),
        properties={
            "sid": ["snp"],
            "allele_1": ["A"],
            "allele_2": ["G"],
            "fid": ["f"] * 3,
            "iid": ["x", "y", "z"],
        },
    )
    leads = pd.DataFrame(
        [["FlagLeafLength", "snp", "A", "G", "D", 0, 1]],
        columns=["trait", "SNP", "A1", "A2", "kind", "BETA_A", "BETA_D"],
    )
    data = observations(leads, bfile, phenotype, panels, predictions, counts)
    assert "GEBV" not in data
    assert data.paternal_breeding_year.tolist() == [2001, 2011, 2001, 2011]
    data = add_scores(data, predictions)
    assert data.IID.tolist() == ["x", "y", "x", "y"]
    assert data.phenotype.notna().sum() == 1
    assert data.GEBV.tolist() == [2, 1, 2, 5]
    assert data.GEDD.tolist() == [3, -4, 3, -4]
    assert data.panel.eq("WA").all()
    assert data.genome_het.tolist() == [10, 25, 10, 25]
    assert data.positive.iloc[-1] == 100
