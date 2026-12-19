from collections.abc import Iterator
from pathlib import Path
from typing import Any

import plot

from ncii import genotype, heterosis, prep, qtl
from ncii.workflow import start_run

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
ROOT_DIR = Path(__file__).resolve().parents[2]
THREADS = CONFIG["resources"]["threads"]

INPUT = CONFIG["input"]
PHENOTYPE = ROOT_DIR / INPUT["phenotype"]
BFILE = ROOT_DIR / INPUT["bfile"]
GWAS_DIR = ROOT_DIR / INPUT["gwas_dir"]
TRAIN_LIST = ROOT_DIR / INPUT["train_list"]
TEST_LIST = ROOT_DIR / INPUT["test_list"]
RIDGE = ROOT_DIR / INPUT["ridge"] if "ridge" in INPUT else None

PARAMS = CONFIG["params"]
PREP_OPTIONS = prep.PrepOptions(
    min_geno_count=PARAMS["min_geno_count"],
    num_pc=PARAMS["pca"],
    include_het=PARAMS["het"],
)
CLUMP_PREFIX = OUT_DIR / "clump" / "all"
QTL_BFILE = OUT_DIR / "clump" / "qtl"
CLUMP_P1 = PARAMS["clump_p1"]
CLUMP_P2 = PARAMS["clump_p2"]
LOW_BETTER_TRAITS = set(PARAMS["low_better_traits"])

TRAITS: dict[str, int] = CONFIG["traits"]
TRAIT_GROUPS = {
    group: tuple(traits) for group, traits in CONFIG["trait_groups"].items()
}


def _trait_dir(trait: str) -> Path:
    return OUT_DIR / trait


def task_prep() -> Iterator[dict[str, Any]]:
    inputs = prep.PrepInputs(sample=TRAIN_LIST, phenotype=PHENOTYPE, bfile=BFILE)
    yield from prep.tasks(TRAITS, OUT_DIR, inputs, PREP_OPTIONS, threads=THREADS)


def task_clump() -> dict[str, Any]:
    return genotype.clump(
        bfile=BFILE,
        assocs=[GWAS_DIR / trait / "assoc.gwas.tsv" for trait in TRAITS],
        output_prefix=CLUMP_PREFIX,
        clump_p1=CLUMP_P1,
        clump_p2=CLUMP_P2,
        threads=THREADS,
    )


def task_extract_qtl() -> dict[str, Any]:
    return qtl.extract(
        bfile=BFILE,
        clump=CLUMP_PREFIX.with_suffix(".clumps"),
        output_prefix=QTL_BFILE,
        threads=THREADS,
    )


def task_train() -> Iterator[dict[str, Any]]:
    yield from qtl.train(
        TRAITS,
        OUT_DIR,
        QTL_BFILE,
        PREP_OPTIONS,
        mcmc=CONFIG["mcmc"],
        ridge=(RIDGE, PARAMS["random_pve"]) if RIDGE is not None else None,
        threads=THREADS,
    )


def task_predict() -> Iterator[dict[str, Any]]:
    yield from qtl.predict(TRAITS, OUT_DIR, QTL_BFILE)


def task_heterosis() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        trait_dir = _trait_dir(trait)
        bph_mode = (
            heterosis.BetterParentMode.MIN
            if trait in LOW_BETTER_TRAITS
            else heterosis.BetterParentMode.MAX
        )
        yield {
            "name": trait,
            **heterosis.evaluate(
                pred=trait_dir / "pred.tsv",
                phenotype=PHENOTYPE,
                sample=TEST_LIST,
                trait=trait,
                output=trait_dir / "heterosis.tsv",
                bph_mode=bph_mode,
            ),
        }


def task_summary_heterosis() -> dict[str, Any]:
    heterosis_paths = {trait: _trait_dir(trait) / "heterosis.tsv" for trait in TRAITS}
    return heterosis.summarize(
        heterosis_paths=heterosis_paths,
        output=OUT_DIR / "heterosis_summary.tsv",
    )


def task_plot_heterosis() -> Iterator[dict[str, Any]]:
    heterosis_paths = {trait: _trait_dir(trait) / "heterosis.tsv" for trait in TRAITS}
    summary_path = OUT_DIR / "heterosis_summary.tsv"
    for metric in heterosis.HeterosisMetric:
        for group, group_traits in TRAIT_GROUPS.items():
            yield {
                "name": f"{metric}_{group}",
                **plot.heterosis_decomposition(
                    summary_path=summary_path,
                    heterosis_paths=heterosis_paths,
                    traits=group_traits,
                    metric=metric,
                    output_prefix=OUT_DIR / "plots" / f"heterosis_{metric}_{group}",
                    group=group,
                ),
            }
