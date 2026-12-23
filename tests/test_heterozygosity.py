import numpy as np
import pandas as pd
import pytest
from bed_reader import to_bed

from ncii.trends.heterozygosity import calculate_rates


@pytest.fixture
def genotypes(tmp_path):
    bfile = tmp_path / "sample"
    to_bed(
        bfile.with_suffix(".bed"),
        np.array([[2, 0, 2, 1], [1, np.nan, 0, np.nan]]),
        properties={
            "fid": ["f", "f"],
            "iid": ["x", "y"],
            "sid": ["one", "two", "three", "four"],
            "allele_1": ["A"] * 4,
            "allele_2": ["C"] * 4,
        },
        count_A1=True,
    )
    return bfile


def test_rates_use_called_loci_for_each_effect_and_hybrid(genotypes):
    hybrids = pd.DataFrame({"FID": ["f", "f"], "IID": ["y", "x"]})
    loci = pd.DataFrame(
        {
            "trait": "height",
            "SNP": ["one", "two", "three", "one", "four"],
            "kind": ["A", "A", "A", "D", "D"],
            "A1": "A",
            "A2": "C",
            "BETA_A": [1, -1, 1, 1, 1],
            "BETA_D": [1, 1, 1, 1, -1],
        }
    )

    rates = calculate_rates(hybrids, loci, genotypes, ["height", "absent"])
    height = rates.query("trait == 'height'").set_index("IID")

    # Count A, C, A. Hybrid y has one increasing allele in two called loci.
    assert height["increasing"].to_dict() == {"x": 100, "y": 25}
    assert height["positive"].to_dict() == {"x": 0, "y": 100}
    assert height.loc["x", "negative"] == 100
    assert height.loc["x", "gap"] == -100
    assert height.loc["y", ["negative", "gap"]].isna().all()
    absent = rates.query("trait == 'absent'").set_index("IID")
    assert set(absent.index) == {"x", "y"}
    assert absent[["increasing", "positive", "negative", "gap"]].isna().all().all()


def test_reversed_additive_alleles_are_rejected_before_scoring(genotypes):
    hybrids = pd.DataFrame({"FID": ["f"], "IID": ["x"]})
    loci = pd.DataFrame(
        [["height", "one", "A", "C", "A", 1, 1]],
        columns=["trait", "SNP", "kind", "A1", "A2", "BETA_A", "BETA_D"],
    )

    with pytest.raises(ValueError):
        calculate_rates(hybrids, loci, genotypes, ["height"])
