from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import plot
from doit.tools import create_folder

from ncii import prep, variance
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
PREP_OPTIONS = prep.PrepOptions(
    min_geno_count=PARAMS["min_geno_count"],
    num_pc=PARAMS["pca"],
    include_het=PARAMS["het"],
)
MODELS: tuple[variance.Model, ...] = tuple(PARAMS["models"])

TRAITS: dict[str, int] = CONFIG["traits"]
TRAIT_GROUPS = {
    group: tuple(traits) for group, traits in CONFIG["trait_groups"].items()
}


def trait_dir(trait: str) -> Path:
    return OUT_DIR / trait


PREPARED = {trait: prep.outputs(trait_dir(trait), PREP_OPTIONS) for trait in TRAITS}
VARIANCE_TABLES = {model: OUT_DIR / f"variance_{model}.tsv" for model in MODELS}
FITS = {
    (trait, model): variance.RemlFit(
        phenotype=PREPARED[trait].phenotype,
        prefix=trait_dir(trait) / f"reml_{model}",
        grm=(trait_dir(trait) / "grm", model),
        fixed=PREPARED[trait].covariates,
        random_discrete=(RIDGE,) if RIDGE is not None else (),
        threads=THREADS,
    )
    for trait in TRAITS
    for model in MODELS
}


def task_prep() -> Iterator[dict[str, Any]]:
    inputs = prep.PrepInputs(sample=SAMPLE_LIST, phenotype=PHENOTYPE, bfile=BFILE)
    yield from prep.tasks(TRAITS, OUT_DIR, inputs, PREP_OPTIONS, threads=THREADS)


def task_grm() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        d = trait_dir(trait)
        yield {
            "name": trait,
            **variance.grm(PREPARED[trait].pruned, d / "grm", threads=THREADS),
        }


def task_reml() -> Iterator[dict[str, Any]]:
    for (trait, model), fit in FITS.items():
        yield {"name": f"{trait}_{model}", **variance.reml_task(fit)}


def task_profile_ci() -> Iterator[dict[str, Any]]:
    for (trait, model), fit in FITS.items():
        yield {
            "name": f"{trait}_{model}",
            **variance.profile_task(fit, trait, trait_dir(trait) / f"profile_{model}"),
        }


def task_summary_profile_ci() -> Iterator[dict[str, Any]]:
    for model in MODELS:
        inputs = [trait_dir(trait) / f"profile_{model}.ci.tsv" for trait in TRAITS]
        out = OUT_DIR / f"profile_{model}.summary"

        def concat(paths: list[Path] = inputs, target: Path = out) -> None:
            pd.concat((pd.read_table(p) for p in paths), ignore_index=True).to_csv(
                target, sep="\t", index=False
            )

        yield {
            "name": model,
            "file_dep": inputs,
            "targets": [out],
            "actions": [
                (create_folder, [out.parent]),
                concat,
            ],
            "clean": True,
        }


def task_summary_variance() -> Iterator[dict[str, Any]]:
    for model, output in VARIANCE_TABLES.items():
        yield {
            "name": model,
            **variance.summary_task(
                model,
                OUT_DIR / f"profile_{model}.summary",
                {trait: FITS[trait, model].summary for trait in TRAITS},
                output,
            ),
        }


def task_plot_variance_bar() -> Iterator[dict[str, Any]]:
    for model, table in VARIANCE_TABLES.items():
        for group, group_traits in TRAIT_GROUPS.items():
            yield {
                "name": f"{model}_{group}",
                **plot.variance_bar(
                    table_path=table,
                    traits=group_traits,
                    model=model,
                    output_prefix=OUT_DIR / "plots" / f"variance_bar_{model}_{group}",
                    group=group,
                ),
            }


def task_plot_collinearity() -> Iterator[dict[str, Any]]:
    grm_prefixes = [trait_dir(trait) / "grm" for trait in TRAITS]
    for model in MODELS:
        yield {
            "name": model,
            **plot.collinearity(
                grm_prefixes=grm_prefixes,
                vc_cor_paths=[FITS[trait, model].vc_correlation for trait in TRAITS],
                model=model,
                output_prefix=OUT_DIR / "plots" / f"collinearity_{model}",
            ),
        }
