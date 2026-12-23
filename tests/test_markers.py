from ncii import markers


def test_qtl_skips_the_group_without_leads_and_preserves_phenotype_columns(tmp_path):
    traits = {"height": 0, "yield": 1, "width": 2}
    groups = {"height": "morph", "width": "morph", "yield": "yield"}
    plan = markers.plan(
        traits, groups, tmp_path, marker_mode=markers.MarkerMode.QTL, kind="group"
    )
    assert plan is not None
    for prefix, members in plan.items():
        prefix.parent.mkdir(parents=True, exist_ok=True)
        if "yield" in members:
            prefix.with_suffix(".log").write_text("No significant --clump results")
        else:
            prefix.with_suffix(".clumps").write_text("ID\nlead1\n")

    active, sets = markers.resolve(plan, traits)

    assert active == {"height": 0, "width": 2}
    assert [set(members) for members in sets.values()] == [{"height", "width"}]


def test_genome_mode_includes_all_traits_without_clump_files(tmp_path):
    traits = {"height": 0, "yield": 1}
    plan = markers.plan(traits, {}, tmp_path, marker_mode=markers.MarkerMode.GENOME)

    active, sets = markers.resolve(plan, traits)

    assert active == traits
    assert set(sets[None]) == {"height", "yield"}


def test_per_plant_leads_come_from_the_matching_original_gwas(tmp_path):
    traits = ["TotalGrainNumberPerPlant", "FullGrainNumberPerPlant"]
    plan = markers.per_trait(traits, tmp_path)
    for prefix in plan:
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

    loci = markers.trend_loci({"A": plan}, tmp_path)

    assert sorted(loci[["trait", "SNP", "BETA_A"]].values.tolist()) == [
        ["FullGrainNumberPerPlant", "snp1", 2],
        ["TotalGrainNumberPerPlant", "snp1", 4],
    ]
