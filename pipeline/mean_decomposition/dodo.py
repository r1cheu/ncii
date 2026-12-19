from collections.abc import Iterator
from pathlib import Path
from typing import Any

import plot

from ncii import tasks

TAG: str = "WA_train_pseudo"
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "results/mean_decomposition" / TAG

TOTAL_CORES: int = 24
THREADS: int = 6
WORKERS: int = max(1, TOTAL_CORES // THREADS)

DOIT_CONFIG = {
    "dep_file": str(ROOT_DIR / f".doit.db.mean_decomposition.{TAG}"),
    "num_process": WORKERS,
    "par_type": "thread",
    "check_file_uptodate": "timestamp",
}

PHENOTYPE = DATA_DIR / "sh_f1_restorer_maintainer_GSID.tsv"
BFILE = DATA_DIR / "pseudo_1127"
GWAS_DIR = DATA_DIR / "pseudo_WA"
TRAIN_LIST = DATA_DIR / "wa_train_GSID.list"
TEST_LIST = DATA_DIR / "wa_test_GSID.list"

MIN_GENO_COUNT: int = 10
CLUMP_P1: float = 1e-5
CLUMP_P2: float = 1e-4
HET: bool = False
PCA: int | None = 5
RIDGE: Path | None = DATA_DIR / "songjiang2025_ridge_GSID.tsv"
LOW_BETTER_TRAITS: set[str] = set()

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


def _fixed_covariates(trait_dir: Path) -> list[Path]:
    covars: list[Path] = []
    if PCA:
        covars.append(trait_dir / "pca.eigenvec")
    if HET:
        covars.append(trait_dir / "het.het")
    return covars


def task_prep() -> Iterator[dict[str, Any]]:
    yield from tasks.prep_tasks(
        traits=TRAITS,
        out_dir=OUT_DIR,
        sample_list=TRAIN_LIST,
        phenotype=PHENOTYPE,
        bfile=BFILE,
        min_geno_count=MIN_GENO_COUNT,
        num_pc=PCA,
        include_het=HET,
        threads=THREADS,
    )


def task_clump() -> Iterator[dict[str, Any]]:
    for group, group_traits in TRAIT_GROUPS.items():
        assocs = [GWAS_DIR / trait / "assoc.gwas.tsv" for trait in group_traits]
        yield {
            "name": group,
            **tasks.clump(
                bfile=BFILE,
                assocs=assocs,
                output_prefix=OUT_DIR / "clump" / group,
                clump_p1=CLUMP_P1,
                clump_p2=CLUMP_P2,
                threads=THREADS,
            ),
        }


def task_encode() -> Iterator[dict[str, Any]]:
    for group, traits in TRAIT_GROUPS.items():
        clump_path = OUT_DIR / "clump" / f"{group}.clumps"
        for trait in traits:
            trait_dir = _trait_dir(trait)
            yield {
                "name": trait,
                **tasks.encode_qtl(
                    clump=clump_path,
                    bfile=trait_dir / "filtered",
                    output_prefix=trait_dir / "qtl",
                ),
            }


def task_reml() -> Iterator[dict[str, Any]]:
    random_discrete = (RIDGE,) if RIDGE is not None else ()
    for trait in TRAITS:
        trait_dir = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.reml(
                phenotype=trait_dir / "pheno.tsv",
                output_prefix=trait_dir / "reml",
                fixed=[trait_dir / "qtl.tsv", *_fixed_covariates(trait_dir)],
                random_discrete=random_discrete,
                threads=THREADS,
                transform="none",
            ),
        }


def task_predict() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        trait_dir = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.predict_qtl(
                bfile=BFILE,
                snps=trait_dir / "qtl.snps",
                summary=trait_dir / "reml.summary",
                lut=trait_dir / "qtl.lut",
                output=trait_dir / "pred.tsv",
            ),
        }


def task_heterosis() -> Iterator[dict[str, Any]]:
    for trait in TRAITS:
        trait_dir = _trait_dir(trait)
        bph_mode = (
            tasks.BetterParentMode.MIN
            if trait in LOW_BETTER_TRAITS
            else tasks.BetterParentMode.MAX
        )
        yield {
            "name": trait,
            **tasks.heterosis(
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
    return tasks.summarize_heterosis(
        heterosis_paths=heterosis_paths,
        output=OUT_DIR / "heterosis_summary.tsv",
    )


def task_plot_heterosis() -> Iterator[dict[str, Any]]:
    heterosis_paths = {trait: _trait_dir(trait) / "heterosis.tsv" for trait in TRAITS}
    summary_path = OUT_DIR / "heterosis_summary.tsv"
    for metric in tasks.HeterosisMetric:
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
