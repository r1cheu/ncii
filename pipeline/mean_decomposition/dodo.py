from collections.abc import Iterator
from pathlib import Path
from typing import Any

import plot

from ncii import tasks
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
MIN_GENO_COUNT = PARAMS["min_geno_count"]
CLUMP_P1 = PARAMS["clump_p1"]
CLUMP_P2 = PARAMS["clump_p2"]
HET = PARAMS["het"]
PCA = PARAMS["pca"]
LOW_BETTER_TRAITS = set(PARAMS["low_better_traits"])

TRAITS: dict[str, int] = CONFIG["traits"]
TRAIT_GROUPS = {
    group: tuple(traits) for group, traits in CONFIG["trait_groups"].items()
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
