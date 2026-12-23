from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ncii import markers
from ncii.traits import group_by_trait
from ncii.trends import heterozygosity, write_summary
from ncii.workflow import start_run

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
ROOT_DIR = Path(__file__).resolve().parents[3]
INPUT = CONFIG["input"]
BFILE = ROOT_DIR / INPUT["bfile"]
GWAS_DIR = ROOT_DIR / INPUT["gwas_dir"]
PHENOTYPE = ROOT_DIR / INPUT["phenotype"]
SAMPLE_LIST = ROOT_DIR / INPUT["sample_list"]
PARAMS = CONFIG["params"]
GROUP_BY_TRAIT = group_by_trait(CONFIG["trait_groups"])
PLANS = {kind: markers.per_trait(GROUP_BY_TRAIT, OUT_DIR / kind) for kind in ("A", "D")}
YEARS = OUT_DIR / "years.tsv"
LOCI = OUT_DIR / "loci.tsv"
RATES = OUT_DIR / "heterozygosity.tsv"
SUMMARY = OUT_DIR / "summary.tsv"


def task_clump() -> Iterator[dict[str, Any]]:
    """Use the same per-trait additive and dominance leads in both populations."""
    for kind, plan in PLANS.items():
        for task in markers.tasks(
            plan,
            BFILE,
            GWAS_DIR,
            sample=None,
            p_kind=kind,
            clump_p1=PARAMS["clump_p1"],
            clump_p2=PARAMS["clump_p2"],
            threads=CONFIG["resources"]["threads"],
        ):
            yield {**task, "name": f"{kind}_{task['name']}"}


def run_summary() -> None:
    loci = markers.trend_loci(PLANS, GWAS_DIR)
    results = heterozygosity.analyze(
        loci, SAMPLE_LIST, PHENOTYPE, BFILE, GROUP_BY_TRAIT
    )
    loci.to_csv(LOCI, sep="\t", index=False)
    results.years.to_csv(YEARS, sep="\t", na_rep="NA", float_format="%.0f")
    results.rates.to_csv(RATES, sep="\t", index=False)
    write_summary(results.summary, SAMPLE_LIST, SUMMARY)


def task_summary() -> dict[str, Any]:
    """Fit separate parental trends in percentage points per decade."""
    return {
        "task_dep": ["clump"],
        "file_dep": [SAMPLE_LIST, PHENOTYPE, *markers.bfile_path(BFILE)],
        "actions": [run_summary],
        "targets": [YEARS, LOCI, RATES, SUMMARY],
    }
