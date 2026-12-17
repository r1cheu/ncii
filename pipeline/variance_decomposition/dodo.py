from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import plot
from doit.tools import create_folder

from ncii import tasks

TAG: str = "WA"
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "results/variance_decomposition" / TAG

TOTAL_CORES: int = 24
THREADS: int = 6
WORKERS: int = max(1, TOTAL_CORES // THREADS)

DOIT_CONFIG = {
    "dep_file": str(ROOT_DIR / f".doit.db.var_decomp.{TAG}"),
    "num_process": WORKERS,
    "par_type": "thread",
}

PHENOTYPE: Path | str = DATA_DIR / "sh_f1_restorer_new_replaced.phen"
BFILE: Path | str = DATA_DIR / "v8223_gs3_filled_xian_subset"
SAMPLE_LIST: Path | str = (
    DATA_DIR / "WA_pedigree_confirmed_drop_unrestoring_hybrid.list"
)

MIN_GENO_COUNT: int = 10
HET: bool = True
PCA: int | None = 5
RIDGE: Path | str | None = DATA_DIR / "songjiang2025_ridge.tsv"

MODELS = ("A+D", "AA", "Full")

TRAITS: dict[str, int] = {
    "PlantHeight": 0,
    "PanicleLength": 2,
    "PanicleNeckLength": 3,
    "FlagLeafLength": 4,
    "FlagLeafWidth": 5,
    "PanicleNumber": 6,
    "StrawWeight": 9,
    "GrainToStrawRatio": 10,
    "YieldPerPlant": 11,
    "SeedSettingRate": 13,
    "TotalGrainNumberPerPanicle": 14,
    "FullGrainNumberPerPanicle": 15,
    "TotalGrainNumber": 16,
    "FullGrainNumber": 18,
    "GrainShape": 19,
    "HeadingDate": 25,
}

TRAIT_GROUPS: dict[str, tuple[str, ...]] = {
    "yield": (
        "YieldPerPlant",
        "FullGrainNumber",
        "FullGrainNumberPerPanicle",
        "TotalGrainNumber",
        "TotalGrainNumberPerPanicle",
        "SeedSettingRate",
        "PanicleNumber",
    ),
    "morph": (
        "PlantHeight",
        "PanicleLength",
        "PanicleNeckLength",
        "FlagLeafLength",
        "FlagLeafWidth",
        "StrawWeight",
        "GrainToStrawRatio",
        "GrainShape",
        "HeadingDate",
    ),
}


def _trait_dir(trait: str) -> Path:
    return OUT_DIR / trait


def task_intersect_sample() -> Iterator[dict[str, Any]]:
    for trait, col in TRAITS.items():
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.intersect_sample(
                SAMPLE_LIST,
                PHENOTYPE,
                BFILE,
                d / "sample.raw.tsv",
                col=col,
            ),
        }


def task_remove_outlier() -> Iterator[dict[str, Any]]:
    for trait, col in TRAITS.items():
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.remove_outlier(
                PHENOTYPE,
                col,
                d / "pheno.tsv",
                sample=d / "sample.raw.tsv",
                sample_output=d / "sample.tsv",
            ),
        }


def task_filter_geno_count() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.filter_geno_count(
                BFILE,
                d / "filtered",
                sample=d / "sample.tsv",
                min_count=MIN_GENO_COUNT,
                threads=THREADS,
            ),
        }


def task_ld_prune() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.ld_prune(d / "filtered", d / "pruned", threads=THREADS),
        }


def task_grm() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.grm(d / "pruned", d / "grm", threads=THREADS),
        }


def task_pca() -> Iterator[dict[str, Any]]:
    if not PCA:
        return
    for trait in TRAITS:
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.pca(d / "pruned", d / "pca", num_pc=PCA, threads=THREADS),
        }


def task_het() -> Iterator[dict[str, Any]]:
    if not HET:
        return
    for trait in TRAITS:
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.het(d / "filtered", d / "het"),
        }


def task_reml() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        d = _trait_dir(trait)
        het_path = d / "het.het" if HET else None
        pca_path = d / "pca.eigenvec" if PCA else None
        for model in MODELS:
            yield {
                "name": f"{trait}_{model}",
                **tasks.reml(
                    grm_prefix=d / "grm",
                    phenotype=d / "pheno.tsv",
                    output_prefix=d / f"reml_{model}",
                    het=het_path,
                    pca=pca_path,
                    ridge=RIDGE,
                    model=model,
                    threads=THREADS,
                ),
            }


def task_profile_ci() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        d = _trait_dir(trait)
        het_path = d / "het.het" if HET else None
        pca_path = d / "pca.eigenvec" if PCA else None
        for model in MODELS:
            yield {
                "name": f"{trait}_{model}",
                **tasks.profile_ci(
                    summary=d / f"reml_{model}.summary",
                    grm_prefix=d / "grm",
                    phenotype=d / "pheno.tsv",
                    output_prefix=d / f"profile_{model}",
                    trait=trait,
                    het=het_path,
                    pca=pca_path,
                    ridge=RIDGE,
                    model=model,
                    threads=THREADS,
                ),
            }


def task_summary_profile_ci() -> Iterator[dict[str, Any]]:
    for model in MODELS:
        inputs = [_trait_dir(trait) / f"profile_{model}.ci.tsv" for trait in TRAITS]
        out = OUT_DIR / f"profile_{model}.summary"

        def _concat(paths: list[Path] = inputs, target: Path = out) -> None:
            pd.concat((pd.read_table(p) for p in paths), ignore_index=True).to_csv(
                target, sep="\t", index=False
            )

        yield {
            "name": model,
            "file_dep": inputs,
            "targets": [out],
            "actions": [
                (create_folder, [out.parent]),
                _concat,
            ],
            "clean": True,
        }


def task_plot_variance_bar() -> Iterator[dict[str, Any]]:
    for model in MODELS:
        reml_summaries = {
            trait: _trait_dir(trait) / f"reml_{model}.summary" for trait in TRAITS
        }
        for group, group_traits in TRAIT_GROUPS.items():
            yield {
                "name": f"{model}_{group}",
                **plot.variance_bar(
                    profile_summary=OUT_DIR / f"profile_{model}.summary",
                    reml_summaries=reml_summaries,
                    traits=group_traits,
                    model=model,
                    output_prefix=OUT_DIR / "plots" / f"variance_bar_{model}_{group}",
                    group=group,
                ),
            }


def task_plot_collinearity() -> Iterator[dict[str, Any]]:
    grm_prefixes = [_trait_dir(trait) / "grm" for trait in TRAITS]
    for model in MODELS:
        reml_summaries = [
            _trait_dir(trait) / f"reml_{model}.summary" for trait in TRAITS
        ]
        yield {
            "name": model,
            **plot.collinearity(
                grm_prefixes=grm_prefixes,
                reml_summaries=reml_summaries,
                model=model,
                output_prefix=OUT_DIR / "plots" / f"collinearity_{model}",
            ),
        }
