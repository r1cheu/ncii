from collections.abc import Iterator
from pathlib import Path
from typing import Any

from doit import create_after, get_var

from ncii import markers, prediction, prep
from ncii.traits import group_by_trait
from ncii.trends import genetic_tasks
from ncii.workflow import start_run

if get_var("config") is not None or get_var("sample_list") is not None:
    raise ValueError("Edit the genetic_trend TOML for the selected mode")

MODE = get_var("mode", "parent")
CONFIG_NAME = {"parent": "parent.toml", "f1": "f1.toml"}[MODE]
CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__, CONFIG_NAME)
DOIT_CONFIG["default_tasks"] = ["summary"]
ROOT_DIR = Path(__file__).resolve().parents[3]
THREADS = CONFIG["resources"]["threads"]

INPUT = CONFIG["input"]
PHENOTYPE = ROOT_DIR / INPUT["phenotype"]
BFILE = ROOT_DIR / INPUT["bfile"]
SAMPLE_LIST = ROOT_DIR / INPUT["sample_list"]

PARAMS = CONFIG["params"]
YEAR_MODE = PARAMS["year_mode"]
if YEAR_MODE not in {"parent", "f1"}:
    raise ValueError("year_mode must be 'parent' or 'f1'")
F1 = YEAR_MODE == "f1"
PREP_OPTIONS = prep.PrepOptions(
    min_geno_count=PARAMS["min_geno_count"],
    num_pc=PARAMS["pca"],
)

TRAITS: dict[str, int] = CONFIG["traits"]
GROUP_BY_TRAIT = group_by_trait(CONFIG["trait_groups"])

CLUMP_PLAN = markers.plan(
    TRAITS,
    GROUP_BY_TRAIT,
    OUT_DIR,
    marker_mode=markers.MarkerMode(PARAMS.get("marker_mode", "qtl")),
    kind=PARAMS.get("clump_kind", "all"),
)


def task_clump() -> Iterator[dict[str, Any]]:
    if CLUMP_PLAN is not None:
        yield from markers.tasks(
            CLUMP_PLAN,
            BFILE,
            ROOT_DIR / INPUT["gwas_dir"],
            sample=SAMPLE_LIST if F1 else None,
            p_kind=PARAMS.get("p_kind", "AD"),
            clump_p1=PARAMS["clump_p1"],
            clump_p2=PARAMS["clump_p2"],
            threads=THREADS,
        )


# Expose individual doit targets before the clumping results are available.
@create_after(
    executed="clump",
    creates=[
        "intersect_sample",
        "remove_outlier",
        "filter_geno_count",
        "ld_prune",
        "pca",
        "extract_genome",
        "extract_qtl",
        "filter_qtl",
        "train",
        "predict",
        "regression",
        "summary",
    ],
)
def task_analysis() -> Iterator[dict[str, Any]]:
    """Build models only for sets with at least one lead SNP."""
    traits_to_fit, marker_sets = markers.resolve(CLUMP_PLAN, TRAITS)
    inputs = prep.PrepInputs(sample=SAMPLE_LIST, phenotype=PHENOTYPE, bfile=BFILE)
    yield from prep.tasks(traits_to_fit, OUT_DIR, inputs, PREP_OPTIONS, threads=THREADS)
    for leads, traits in marker_sets.items():
        yield from prediction.tasks(
            {trait: prep.outputs(OUT_DIR / trait, PREP_OPTIONS) for trait in traits},
            OUT_DIR,
            BFILE,
            clump=leads,
            sample=SAMPLE_LIST,
            mcmc=CONFIG["mcmc"],
            threads=THREADS,
        )
    yield from genetic_tasks(
        {trait: prediction.output_path(OUT_DIR / trait) for trait in traits_to_fit},
        OUT_DIR,
        PHENOTYPE,
        SAMPLE_LIST,
        GROUP_BY_TRAIT,
        f1=F1,
    )
