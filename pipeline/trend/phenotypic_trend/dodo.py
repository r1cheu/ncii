from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ncii import prep
from ncii.samples import hybrid_samples
from ncii.traits import group_by_trait
from ncii.trends import phenotypic, write_summary
from ncii.workflow import start_run

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
ROOT_DIR = Path(__file__).resolve().parents[3]
SAMPLE_LIST = ROOT_DIR / CONFIG["input"]["sample_list"]
INPUTS = prep.PrepInputs(
    sample=OUT_DIR / "hybrids.tsv",
    phenotype=ROOT_DIR / CONFIG["input"]["phenotype"],
    bfile=ROOT_DIR / CONFIG["input"]["bfile"],
)
TRAITS: dict[str, int] = CONFIG["traits"]
GROUP_BY_TRAIT = group_by_trait(CONFIG["trait_groups"])
SUMMARY = OUT_DIR / "summary.tsv"


def task_hybrid_samples() -> dict[str, Any]:
    """Select F1s before computing any trait-specific outlier thresholds."""

    def select_hybrids() -> None:
        samples = hybrid_samples(SAMPLE_LIST, INPUTS.phenotype)
        samples[["FID", "IID"]].to_csv(INPUTS.sample, sep="\t", index=False)

    return {
        "file_dep": [SAMPLE_LIST, INPUTS.phenotype],
        "actions": [select_hybrids],
        "targets": [INPUTS.sample],
    }


def task_prep() -> Iterator[dict[str, Any]]:
    yield from prep.phenotype_tasks(TRAITS, OUT_DIR, INPUTS)


def task_summary() -> dict[str, Any]:
    observations = {trait: OUT_DIR / trait / "pheno.tsv" for trait in TRAITS}

    def run() -> None:
        summary = phenotypic.summarize(
            INPUTS.sample, INPUTS.phenotype, observations, GROUP_BY_TRAIT
        )
        write_summary(summary, SAMPLE_LIST, SUMMARY)

    return {
        "file_dep": [INPUTS.phenotype, INPUTS.sample, *observations.values()],
        "actions": [run],
        "targets": [SUMMARY],
    }
