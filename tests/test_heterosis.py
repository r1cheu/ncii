import gelexy
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix

from ncii.heterosis import posterior
from ncii.heterosis.metrics import BetterParentMode, compute_metrics
from ncii.heterosis.summary import summary_tables
from ncii.heterosis.validation import FoldPredictions, out_of_fold_metrics


@pytest.mark.parametrize(
    "mode, mother, expected",
    [
        (BetterParentMode.MAX, 6, (2, 9, 2)),
        (BetterParentMode.MIN, 6, (6, 4, 5)),
        (BetterParentMode.MAX, 2, (6, 6.5, 3.5)),
    ],
    ids=["higher-mother", "lower-father", "tied-parents"],
)
def test_bph_uses_the_observed_parent_or_averages_tied_parents(mode, mother, expected):
    hybrids = pd.DataFrame([{"FID": "f", "IID": "h", "Mother": "m", "Father": "p"}])
    observations = pd.Series({"h": 8, "m": mother, "p": 2})
    # The parents rank oppositely for additive and dominance effects.
    predictions = pd.DataFrame(
        {"A_only": [11, 2, 5], "A": [10, 1, 6], "D": [9, 7, 4]}, index=["h", "m", "p"]
    )

    metrics = compute_metrics(hybrids, observations, predictions, mode).set_index(
        "metric"
    )

    assert tuple(metrics.loc["BPH", ["obs", "pred_A", "pred_D"]]) == expected


def test_missing_mother_leaves_only_the_paternal_contrast():
    hybrids = pd.DataFrame([{"FID": "f", "IID": "h", "Mother": "m", "Father": "p"}])
    observations = pd.Series({"h": 8, "p": 2})
    predictions = pd.DataFrame(
        {"A_only": [11, 5], "A": [10, 6], "D": [9, 4]}, index=["h", "p"]
    )

    metrics = compute_metrics(hybrids, observations, predictions, BetterParentMode.MAX)

    assert metrics[["metric", "obs"]].values.tolist() == [["BFH", 6]]


def test_posterior_bfh_uses_paired_draws_and_observed_variance(tmp_path, monkeypatch):
    # Three crosses share one father. The fourth lacks an observation.
    trait = "YieldPerPlant"
    samples = ["m1~p", "m2~p", "m3~p", "m4~p", "p"]
    data = pd.DataFrame(
        {"FID": samples, "IID": samples, trait: [11, 15, 13, np.nan, 10]}
    )
    table = tmp_path / "inputs.tsv"
    data.to_csv(table, sep="\t", index=False)

    # BED order differs from the pedigree. Opposite A draws have zero mean
    # scores but nonzero variance in each draw.
    bed = pd.DataFrame({"IID": ["p", "m2~p", "m1~p", "m3~p", "m4~p"]})
    encoded = {
        gelexy.GeneticMode.A: np.array([[1], [3], [1], [2], [10]]),
        gelexy.GeneticMode.D: np.array([[1], [2], [0], [1], [10]]),
    }
    monkeypatch.setattr(
        posterior, "encoded_genotypes", lambda *args: (bed, None, encoded)
    )

    def read_draws(path):
        assert path == str(tmp_path / "mcmc.draws.csc")
        return {
            "genetic/A/coefficients": csc_matrix([[1, -1]]),
            "genetic/D/coefficients": csc_matrix([[-2, 1]]),
        }

    monkeypatch.setattr(gelexy, "CscReader", read_draws)
    draws = posterior.decompose(tmp_path, table, table, trait, BetterParentMode.MAX)
    assert draws["metric"].tolist() == ["BFH", "BFH"]
    assert draws["n"].tolist() == [3, 3]
    assert draws["mean_A"].tolist() == [1, -1]
    assert draws["var_A"].tolist() == [1, 1]
    assert draws["var_D"].tolist() == [4, 1]
    assert draws["cov_AD"].tolist() == [-2, -1]
    assert draws["var_AD"].tolist() == [1, 0]

    path = tmp_path / "draws.tsv"
    draws.to_csv(path, sep="\t", index=False)
    means, variances = posterior.posterior_tables({trait: path})
    additive = means.set_index("component").loc["A"]
    assert additive["pct_ref_cri_high"] == pytest.approx(9.5)
    assert additive["pct_obs_cri_low"] == pytest.approx(-95 / 3)
    result = variances.iloc[0]
    assert result["n_draws"] == 2
    assert result["var_obs"] == 4
    assert result["pct_var_A"] == 25
    assert result["pct_var_D"] == 62.5
    assert result["pct_twice_cov_AD"] == -75
    assert result["pct_var_AD"] == 12.5
    assert result["pct_var_AD_cri_low"] == pytest.approx(0.625)
    assert result["pct_var_AD_cri_high"] == pytest.approx(24.375)


def test_cv_pairs_independent_model_scores_by_id_and_parent(tmp_path):
    folds = tmp_path / "folds.tsv"
    folds.write_text(
        "FID\tIID\tMother\tFather\trepeat\tfold\n"
        "f\th1\tm1\tp\t1\t1\nf\th2\tm2\tp\t1\t1\n"
    )
    phenotype = tmp_path / "phenotype.tsv"
    phenotype.write_text("IID\ttrait\nh1\t13\nh2\t15\np\t10\n")
    paths = FoldPredictions(tmp_path / "additive.tsv", tmp_path / "joint.tsv")
    paths.additive_only.write_text("IID\tA\np\t7\nh2\t6\nh1\t9\n")
    paths.joint.write_text("IID\tA\tD\nh1\t3\t4\nh2\t4\t7\np\t2\t3\n")

    result = out_of_fold_metrics(
        {(1, 1): paths}, folds, phenotype, "trait", BetterParentMode.MAX
    )
    assert result["obs"].tolist() == [3, 5]
    assert result["pred_A_only"].tolist() == [2, -1]
    assert result["pred_A"].tolist() == [1, 2]
    assert result["pred_AD"].tolist() == [2, 6]


def test_cv_compares_pooled_predictions_then_summarizes_paired_deltas(tmp_path):
    # A-only ranks crosses correctly within each fold, but reverses the
    # ordering between folds in the first repeat. Joint A alone is uninformative.
    path = tmp_path / "heterosis.tsv"
    pd.DataFrame(
        {
            "repeat": [1] * 4 + [2] * 4,
            "fold": [1, 1, 2, 2] * 2,
            "metric": "BFH",
            "obs": [1, 2, 3, 4] * 2,
            "pred_A_only": [3, 4, 1, 2, 1, 2, 3, 4],
            "pred_A": [0] * 8,
            "pred_AD": [1, 2, 3, 4, 4, 3, 2, 1],
        }
    ).to_csv(path, sep="\t", index=False)
    tables = summary_tables({"trait": path})
    np.testing.assert_allclose(tables.by_fold["corr_A_only"], 1)
    np.testing.assert_allclose(tables.by_repeat["corr_A_only"], [-0.6, 1])
    np.testing.assert_allclose(tables.by_repeat["corr_AD"], [1, -1])
    np.testing.assert_allclose(tables.by_repeat["delta_r"], [1.6, -2])
    summary = tables.summary.iloc[0]
    assert summary["n"] == 4
    assert summary["repeats"] == 2
    assert summary["delta_r"] == pytest.approx(-0.2)
    assert summary["delta_r_sd"] == pytest.approx(np.std([1.6, -2], ddof=1))
