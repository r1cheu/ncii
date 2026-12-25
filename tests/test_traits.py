import tomllib
from pathlib import Path

import pytest

from ncii.prep.phenotype import read_trait
from ncii.samples import hybrid_samples
from ncii.traits import TRAITS

PIPELINE = Path(__file__).resolve().parents[1] / "pipeline"


@pytest.mark.parametrize("path", sorted(PIPELINE.glob("*/*.toml")))
def test_pipeline_traits_and_plot_groups_follow_the_shared_order(path):
    config = tomllib.loads(path.read_text())
    traits = list(config["traits"])
    assert traits == [trait for trait in TRAITS if trait in traits]
    if "trait_groups" in config:
        groups = config["trait_groups"]
        assert groups["yield"] + groups["morph"] == traits


def test_per_plant_counts_match_by_column_and_by_name_for_hybrids(tmp_path):
    phenotype = tmp_path / "phenotype.tsv"
    phenotype.write_text(
        "FID\tIID\tFullGrainNumber\tTotalGrainNumber\tTotalGrainNumberPerPanicle\tType\n"
        "f\tp\t11\t15\t4\tParent\n"
        "f\th\t17\t20\t5\tHybrid\n"
    )
    total = "TotalGrainNumber"
    full = "FullGrainNumber"

    samples = tmp_path / "samples.tsv"
    samples.write_text("FID\tIID\nf\tp\nf\th\n")
    hybrids = hybrid_samples(samples, phenotype, [total, full])
    assert hybrids[["IID", total, full]].values.tolist() == [["h", 20, 17]]
    for col, expected in [(0, {full: 17}), (1, {total: 20})]:
        values = read_trait(phenotype, col).set_index(["FID", "IID"])
        assert values.loc[("f", "h")].to_dict() == expected
