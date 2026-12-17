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

PHENOTYPE = DATA_DIR / "sh_f1_restorer_new_replaced.phen"
BFILE = DATA_DIR / "v8223_gs3_filled_xian_subset"
GWAS_DIR = DATA_DIR / "gwas"
TRAIN_LIST = DATA_DIR / "wa_train.list"
TEST_LIST = DATA_DIR / "wa_test.list"

MIN_GENO_COUNT: int = 10
HET: bool = False
PCA: int | None = 5
RIDGE: Path | None = DATA_DIR / "songjiang2025_ridge.tsv"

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


def _fixed_covariates(d: Path) -> list[Path]:
    covars: list[Path] = []
    if PCA:
        covars.append(d / "pca.eigenvec")
    if HET:
        covars.append(d / "het.het")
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
                **tasks.encode_qtl(
                    clump=clump_path,
                    bfile=BFILE,
                    output_prefix=d / "qtl",
                    sample=d / "sample.tsv",
                ),
            }


def task_reml() -> Iterator[dict[str, Any]]:
    random_discrete = (RIDGE,) if RIDGE is not None else ()
    for traits in TRAIT_GROUPS.values():
        for trait in traits:
            d = _trait_dir(trait)
            yield {
                "name": trait,
                **tasks.reml(
                    phenotype=d / "pheno.tsv",
                    output_prefix=d / "reml",
                    fixed=[d / "qtl.tsv", *_fixed_covariates(d)],
                    random_discrete=random_discrete,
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
                **tasks.predict_qtl(
                    bfile=BFILE,
                    clump=clump_path,
                    sample=TEST_LIST,
                    summary=d / "reml.summary",
                    lut=d / "qtl.lut",
                    output=d / "pred.tsv",
                ),
            }
