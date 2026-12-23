from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import Any

import plot

from ncii import heterosis, prediction, prep
from ncii.workflow import start_run

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
ROOT_DIR = Path(__file__).resolve().parents[2]
THREADS = CONFIG["resources"]["threads"]

INPUT = CONFIG["input"]
PHENOTYPE = ROOT_DIR / INPUT["phenotype"]
BFILE = ROOT_DIR / INPUT["bfile"]
SAMPLE_LIST = ROOT_DIR / INPUT["sample_list"]
RIDGE = ROOT_DIR / INPUT["ridge"] if "ridge" in INPUT else None

PARAMS = CONFIG["params"]
FOLDS = {
    (repeat, fold): OUT_DIR / f"repeat_{repeat}" / f"fold_{fold}"
    for repeat in range(1, PARAMS["repeats"] + 1)
    for fold in range(1, PARAMS["folds"] + 1)
}
FOLD_LIST = OUT_DIR / "folds.tsv"
PREP_OPTIONS = prep.PrepOptions(
    min_geno_count=PARAMS["min_geno_count"],
    num_pc=PARAMS["pca"],
)
LOW_BETTER_TRAITS = set(PARAMS["low_better_traits"])

TRAITS: dict[str, int] = CONFIG["traits"]
TRAIT_GROUPS = {
    group: tuple(traits) for group, traits in CONFIG["trait_groups"].items()
}
HETEROSIS_PATHS = {trait: OUT_DIR / trait / "heterosis.tsv" for trait in TRAITS}


def task_folds() -> dict[str, Any]:
    fam_path = BFILE.with_suffix(".fam")

    def write_folds() -> None:
        heterosis.write_folds(
            SAMPLE_LIST,
            fam_path,
            FOLD_LIST,
            FOLDS,
            n_folds=PARAMS["folds"],
            repeats=PARAMS["repeats"],
            seed=PARAMS["seed"],
        )

    return {
        "file_dep": [SAMPLE_LIST, fam_path],
        "targets": [
            FOLD_LIST,
            *[d / name for d in FOLDS.values() for name in ("train.tsv", "score.tsv")],
        ],
        "actions": [write_folds],
        "clean": True,
    }


def task_cross_validation() -> Iterator[dict[str, Any]]:
    for (repeat, fold), directory in FOLDS.items():
        inputs = prep.PrepInputs(
            sample=directory / "train.tsv", phenotype=PHENOTYPE, bfile=BFILE
        )
        training = prep.tasks(TRAITS, directory, inputs, PREP_OPTIONS, threads=THREADS)
        models = prediction.tasks(
            {trait: prep.outputs(directory / trait, PREP_OPTIONS) for trait in TRAITS},
            directory,
            BFILE,
            clump=None,
            sample=directory / "score.tsv",
            mcmc=CONFIG["mcmc"],
            ridge=(RIDGE, PARAMS["random_pve"]) if RIDGE is not None else None,
            threads=THREADS,
        )
        for task in chain(training, models):
            task["name"] = f"repeat_{repeat}_fold_{fold}_{task['name']}"
            yield task


def task_heterosis() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        bph_mode = (
            heterosis.BetterParentMode.MIN
            if trait in LOW_BETTER_TRAITS
            else heterosis.BetterParentMode.MAX
        )
        yield {
            "name": trait,
            **heterosis.evaluate_cv(
                predictions={
                    split: prediction.output_path(d / trait)
                    for split, d in FOLDS.items()
                },
                folds=FOLD_LIST,
                phenotype=PHENOTYPE,
                trait=trait,
                output=HETEROSIS_PATHS[trait],
                bph_mode=bph_mode,
            ),
        }


def task_summary_heterosis() -> dict[str, Any]:
    return heterosis.summarize(HETEROSIS_PATHS, OUT_DIR)


def task_plot_heterosis() -> Iterator[dict[str, Any]]:
    summary_path = OUT_DIR / "heterosis_summary.tsv"
    for metric in heterosis.HeterosisMetric:
        for group, group_traits in TRAIT_GROUPS.items():
            yield {
                "name": f"{metric}_{group}",
                **plot.heterosis_decomposition(
                    summary_path=summary_path,
                    variance_path=OUT_DIR / "variance_decomposition.tsv",
                    heterosis_paths=HETEROSIS_PATHS,
                    traits=group_traits,
                    metric=metric,
                    output_prefix=OUT_DIR / "plots" / f"heterosis_{metric}_{group}",
                    group=group,
                ),
            }
