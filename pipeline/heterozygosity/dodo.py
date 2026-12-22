from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ncii import clump, genotype, heterozygosity, qtl
from ncii.traits import group_by_trait
from ncii.workflow import start_run

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
ROOT_DIR = Path(__file__).resolve().parents[2]
INPUT = CONFIG["input"]
BFILE = ROOT_DIR / INPUT["bfile"]
GWAS_DIR = ROOT_DIR / INPUT["gwas_dir"]
PHENOTYPE = ROOT_DIR / INPUT["phenotype"]
SAMPLE_LIST = ROOT_DIR / INPUT["sample_list"]
PARAMS = CONFIG["params"]
GROUP_BY_TRAIT = group_by_trait(CONFIG["trait_groups"])
PLAN = clump.plan(
    GROUP_BY_TRAIT,
    GROUP_BY_TRAIT,
    OUT_DIR,
    marker_mode=qtl.MarkerMode.QTL,
    kind="per-trait",
)
YEARS = OUT_DIR / "years.tsv"
LOCI = OUT_DIR / "loci.tsv"
RATES = OUT_DIR / "heterozygosity.tsv"
SUMMARY = OUT_DIR / "summary.tsv"


def task_clump() -> Iterator[dict[str, Any]]:
    """Use one set of dominance GWAS leads across populations and years."""
    assert PLAN is not None
    yield from clump.tasks(
        PLAN,
        BFILE,
        GWAS_DIR,
        sample=None,
        p_kind="D",
        clump_p1=PARAMS["clump_p1"],
        clump_p2=PARAMS["clump_p2"],
        threads=CONFIG["resources"]["threads"],
    )


def run_summary() -> None:
    assert PLAN is not None
    loci = heterozygosity.read_loci(PLAN, GWAS_DIR)
    hybrids, years = heterozygosity.read_hybrids(SAMPLE_LIST, PHENOTYPE)
    rates = heterozygosity.calculate_rates(hybrids, loci, BFILE, GROUP_BY_TRAIT)
    summary = heterozygosity.summarize(rates, GROUP_BY_TRAIT)

    loci.to_csv(LOCI, sep="\t", index=False)
    years.to_csv(YEARS, sep="\t", na_rep="NA", float_format="%.0f")
    rates.to_csv(RATES, sep="\t", index=False)
    summary.to_csv(SUMMARY, sep="\t", index=False)


def task_summary() -> dict[str, Any]:
    """Fit separate parental trends in percentage points per decade."""
    return {
        "task_dep": ["clump"],
        "file_dep": [SAMPLE_LIST, PHENOTYPE, *genotype.bfile_path(BFILE)],
        "actions": [run_summary],
        "targets": [YEARS, LOCI, RATES, SUMMARY],
    }


def task_plot() -> dict[str, Any]:
    from plot import plot_trends

    targets = [OUT_DIR / f"trends.{ext}" for ext in ("pdf", "svg", "png")]
    return {
        "file_dep": [SUMMARY, Path(__file__).with_name("plot.py")],
        "actions": [(plot_trends, [SUMMARY, targets])],
        "targets": targets,
    }
