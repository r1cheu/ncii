from collections.abc import Iterator
from pathlib import Path
from typing import Any

import plot

from ncii import heterosis, prediction, prep
from ncii.heterosis.posterior import decompose
from ncii.heterosis.validation import hybrid_pedigree
from ncii.plink import bfile_path
from ncii.samples import read_fam, read_samples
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
FULL = OUT_DIR / "full"
SCORE_LIST = FULL / "score.tsv"
DRAW_PATHS = {trait: FULL / trait / "decomposition_draws.tsv" for trait in TRAITS}
RIDGE_EFFECT = (RIDGE, PARAMS["random_pve"]) if RIDGE is not None else None


def bph_mode(trait: str) -> heterosis.BetterParentMode:
    if trait in LOW_BETTER_TRAITS:
        return heterosis.BetterParentMode.MIN
    return heterosis.BetterParentMode.MAX


def task_full_samples() -> dict[str, Any]:
    """Include genotyped parents even when absent from the training list."""
    fam = BFILE.with_suffix(".fam")

    def write_samples() -> None:
        hybrids = hybrid_pedigree(read_samples(SAMPLE_LIST))
        ids = set(hybrids["IID"]) | set(hybrids["Mother"]) | set(hybrids["Father"])
        samples = read_fam(fam)
        FULL.mkdir(parents=True, exist_ok=True)
        samples[samples["IID"].isin(ids)].to_csv(SCORE_LIST, sep="\t", index=False)

    return {
        "file_dep": [SAMPLE_LIST, fam],
        "targets": [SCORE_LIST],
        "actions": [write_samples],
        "clean": True,
    }


def model_tasks(
    directory: Path, train: Path, score: Path, *, cross_validation: bool
) -> Iterator[dict[str, Any]]:
    inputs = prep.PrepInputs(sample=train, phenotype=PHENOTYPE, bfile=BFILE)
    yield from prep.tasks(TRAITS, directory, inputs, PREP_OPTIONS, threads=THREADS)
    yield from prediction.tasks(
        {trait: prep.outputs(directory / trait, PREP_OPTIONS) for trait in TRAITS},
        directory,
        BFILE,
        clump=None,
        sample=score,
        mcmc=CONFIG["mcmc"],
        ridge=RIDGE_EFFECT,
        threads=THREADS,
        predict_mean=cross_validation,
        modes=("A", "AD") if cross_validation else ("AD",),
    )


def task_full_model() -> Iterator[dict[str, Any]]:
    """Fit once per trait independently of the maternal CV splits."""
    for task in model_tasks(FULL, SAMPLE_LIST, SCORE_LIST, cross_validation=False):
        task["basename"] = f"full_{task['basename']}"
        yield task


def task_decomposition() -> Iterator[dict[str, Any]]:
    def write_draws(trait: str) -> None:
        draws = decompose(FULL / trait, SAMPLE_LIST, PHENOTYPE, trait, bph_mode(trait))
        draws.to_csv(DRAW_PATHS[trait], sep="\t", index=False)

    for trait, output in DRAW_PATHS.items():
        directory = FULL / trait
        yield {
            "name": trait,
            "file_dep": [
                SAMPLE_LIST,
                PHENOTYPE,
                *bfile_path(directory / "genome"),
                directory / "mcmc.effect",
                directory / "mcmc.lut",
                directory / "mcmc.draws.csc",
            ],
            "targets": [output],
            "actions": [(write_draws, [trait])],
            "clean": True,
        }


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
        for task in model_tasks(
            directory,
            directory / "train.tsv",
            directory / "score.tsv",
            cross_validation=True,
        ):
            task["name"] = f"repeat_{repeat}_fold_{fold}_{task['name']}"
            yield task


def task_heterosis() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        yield {
            "name": trait,
            **heterosis.evaluate_cv(
                predictions={
                    split: heterosis.FoldPredictions(
                        additive_only=prediction.output_path(d / trait, "A"),
                        joint=prediction.output_path(d / trait, "AD"),
                    )
                    for split, d in FOLDS.items()
                },
                folds=FOLD_LIST,
                phenotype=PHENOTYPE,
                trait=trait,
                output=HETEROSIS_PATHS[trait],
                bph_mode=bph_mode(trait),
            ),
        }


def task_summary_heterosis() -> dict[str, Any]:
    return heterosis.summarize(HETEROSIS_PATHS, DRAW_PATHS, OUT_DIR)


def task_plot_heterosis() -> Iterator[dict[str, Any]]:
    summary_path = OUT_DIR / "heterosis_summary.tsv"
    for metric in heterosis.HeterosisMetric:
        for group, group_traits in TRAIT_GROUPS.items():
            yield {
                "name": f"{metric}_{group}",
                **plot.heterosis_decomposition(
                    summary_path=summary_path,
                    mean_path=OUT_DIR / "mean_decomposition.tsv",
                    variance_path=OUT_DIR / "variance_decomposition.tsv",
                    heterosis_paths=HETEROSIS_PATHS,
                    traits=group_traits,
                    metric=metric,
                    output_prefix=OUT_DIR / "plots" / f"heterosis_{metric}_{group}",
                    group=group,
                ),
            }
