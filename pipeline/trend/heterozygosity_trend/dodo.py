from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ncii import markers
from ncii.traits import group_by_trait
from ncii.trends import heterozygosity_task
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


def task_clump() -> Iterator[dict[str, Any]]:
    """Use a common LD reference for additive and dominance leads."""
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


def task_summary() -> dict[str, Any]:
    """Fit separate parental trends in percentage points per decade."""
    return {
        "task_dep": ["clump"],
        **heterozygosity_task(
            PLANS,
            GWAS_DIR,
            BFILE,
            OUT_DIR,
            PHENOTYPE,
            SAMPLE_LIST,
            GROUP_BY_TRAIT,
        ),
    }
