from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ncii import tasks

TAG: str = "WA"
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
}

PHENOTYPE: Path | str = DATA_DIR / "sh_f1_restorer_new_replaced.phen"
BFILE: Path | str = DATA_DIR / "v8223_gs3_filled_xian_subset"
GWAS_DIR: Path = DATA_DIR / "gwas"
TRAIN_LIST: Path | str = DATA_DIR / "wa_train.list"
TEST_LIST: Path | str = DATA_DIR / "wa_test.list"

MIN_GENO_COUNT: int = 10
HET: bool = False
PCA: int | None = 5
RIDGE: Path | str | None = DATA_DIR / "songjiang2025_ridge.tsv"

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
                TRAIN_LIST,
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
            **tasks.het(d / "pruned", d / "het"),
        }


def task_clump() -> Iterator[dict[str, Any]]:
    for group, group_traits in TRAIT_GROUPS.items():
        assocs = [GWAS_DIR / trait / "assoc.gwas.tsv" for trait in group_traits]
        yield {
            "name": group,
            **tasks.clump(
                bfile=BFILE,
                assocs=assocs,
                output_prefix=OUT_DIR / "clump" / group,
                threads=THREADS,
            ),
        }


def task_encode() -> Iterator[dict[str, Any]]:
    for group, traits in TRAIT_GROUPS.items():
        clump_path = OUT_DIR / "clump" / f"{group}.clumps"
        for trait in traits:
            d = _trait_dir(trait)
            yield {
                "name": trait,
                **tasks.encode_snp_to_tsv(
                    clump=clump_path,
                    bfile=BFILE,
                    output_prefix=d / "qtl",
                    sample=d / "sample.tsv",
                ),
            }


def task_reml() -> Iterator[dict[str, Any]]:
    for traits in TRAIT_GROUPS.values():
        for trait in traits:
            d = _trait_dir(trait)
            het_path = d / "het.het" if HET else None
            pca_path = d / "pca.eigenvec" if PCA else None
            yield {
                "name": f"{trait}",
                **tasks.reml(
                    phenotype=d / "pheno.tsv",
                    output_prefix=d / "reml",
                    qtl=d / "qtl.tsv",
                    het=het_path,
                    pca=pca_path,
                    ridge=RIDGE,
                    threads=THREADS,
                    transform="none",
                ),
            }


def task_predict() -> Iterator[dict[str, Any]]:
    for group, traits in TRAIT_GROUPS.items():
        clump_path = OUT_DIR / "clump" / f"{group}.clumps"
        for trait in traits:
            d = _trait_dir(trait)
            yield {
                "name": trait,
                **tasks.predict(
                    bfile=BFILE,
                    clump=clump_path,
                    sample=TEST_LIST,
                    summary=d / "reml.summary",
                    lut=d / "qtl.lut",
                    output_prefix=str(d / "pred"),
                ),
            }
