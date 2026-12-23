from ncii.prep.phenotype import read_trait
from ncii.trends.genetic import read_hybrids


def test_per_plant_counts_match_by_column_and_by_name_for_hybrids(tmp_path):
    phenotype = tmp_path / "phenotype.tsv"
    phenotype.write_text(
        "FID\tIID\tFullGrainNumber\tTotalGrainNumber\tTotalGrainNumberPerPanicle\tType\n"
        "f\tp\t11\t15\t4\tParent\n"
        "f\th\t17\t20\t5\tHybrid\n"
    )
    total = "TotalGrainNumberPerPlant"
    full = "FullGrainNumberPerPlant"

    hybrids = read_hybrids(phenotype, [total, full], f1=False)
    assert hybrids[["IID", total, full]].values.tolist() == [["h", 20, 17]]
    for col, expected in [(0, {full: 17}), (1, {total: 20})]:
        values = read_trait(phenotype, col).set_index(["FID", "IID"])
        assert values.loc[("f", "h")].to_dict() == expected
