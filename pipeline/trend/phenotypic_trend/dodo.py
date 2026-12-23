from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ncii import prep
from ncii.samples import hybrid_samples
from ncii.traits import group_by_trait
from ncii.trends import phenotypic_task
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
    return phenotypic_task(
        {trait: prep.phenotype_path(OUT_DIR / trait) for trait in TRAITS},
        OUT_DIR,
        INPUTS.phenotype,
        SAMPLE_LIST,
        GROUP_BY_TRAIT,
    )
