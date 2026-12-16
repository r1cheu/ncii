from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ncii import tasks

DOIT_CONFIG = {
    "dep_file": ".doit.db.var_decomp",
}

DATA_DIR = Path("data")
OUT_DIR = Path("results/variance_decomposition")

PHENOTYPE: Path | str = DATA_DIR / "sh_f1_restorer_new_replaced.phen"
BFILE: Path | str = DATA_DIR / "v8223_gs3_filled_xian_subset"
SAMPLE_LIST: Path | str = (
    DATA_DIR / "WA_pedigree_confirmed_drop_unrestoring_hybrid.list"
)

HET: bool | None = True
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


def _trait_dir(trait: str) -> Path:
    return OUT_DIR / trait


def task_remove_outlier() -> Iterator[dict[str, Any]]:
    for trait, col in TRAITS.items():
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.remove_outlier(PHENOTYPE, col, d / "pheno.tsv"),
        }


def task_intersect_sample() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.intersect_sample(
                SAMPLE_LIST,
                d / "pheno.tsv",
                BFILE,
                d / "sample.tsv",
            ),
        }


def task_ld_prune() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.ld_prune(BFILE, d / "pruned", sample=d / "sample.tsv"),
        }


def task_grm() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.grm(d / "pruned", d / "grm"),
        }


def task_pca() -> Iterator[dict[str, Any]]:
    if not PCA:
        return
    for trait in TRAITS:
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.pca(d / "pruned", d / "pca", num_pc=PCA),
        }


def task_het() -> Iterator[dict[str, Any]]:
    if not HET:
        return
    for trait in TRAITS:
        d = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.het(d / "pruned", d / "het"),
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
                ),
            }
