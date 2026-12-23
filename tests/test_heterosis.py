import pandas as pd
import pytest

from ncii.heterosis.metrics import BetterParentMode, compute_metrics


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
    predictions = pd.DataFrame({"A": [10, 1, 6], "D": [9, 7, 4]}, index=["h", "m", "p"])

    metrics = compute_metrics(hybrids, observations, predictions, mode).set_index(
        "metric"
    )

    assert tuple(metrics.loc["BPH", ["obs", "pred_A", "pred_D"]]) == expected


def test_missing_mother_leaves_only_the_paternal_contrast():
    hybrids = pd.DataFrame([{"FID": "f", "IID": "h", "Mother": "m", "Father": "p"}])
    observations = pd.Series({"h": 8, "p": 2})
    predictions = pd.DataFrame({"A": [10, 6], "D": [9, 4]}, index=["h", "p"])

    metrics = compute_metrics(hybrids, observations, predictions, BetterParentMode.MAX)

    assert metrics[["metric", "obs"]].values.tolist() == [["BFH", 6]]
