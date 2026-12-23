from ncii import markers


def test_per_plant_leads_come_from_the_matching_original_gwas(tmp_path):
    traits = ["TotalGrainNumber", "FullGrainNumber"]
    plan = markers.per_trait(traits, tmp_path)
    for prefix in plan.values():
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_suffix(".clumps").write_text("ID\nsnp1\n")
    for source, effect in [("TotalGrainNumber", 4), ("FullGrainNumber", 2)]:
        directory = tmp_path / source
        directory.mkdir()
        (directory / "assoc.gwas.tsv").write_text(
            "SNP\tA1\tA2\tBETA_A\tP_A\tBETA_D\tP_D\n"
            "snp2\tA\tC\t8\t0.4\t1\t0.2\n"
            f"snp1\tA\tC\t{effect}\t1e-8\t1\t0.2\n"
        )

    no_leads = markers.per_trait(traits, tmp_path / "D")
    for prefix in no_leads.values():
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_suffix(".log").write_text("No significant --clump results")
    loci = markers.trend_loci({"A": plan, "D": no_leads}, tmp_path)

    assert sorted(loci[["trait", "SNP", "BETA_A"]].values.tolist()) == [
        ["FullGrainNumber", "snp1", 2],
        ["TotalGrainNumber", "snp1", 4],
    ]
