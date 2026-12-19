from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import statsmodels.formula.api as smf

from ncii import tasks
from ncii.workflow import start_run

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
ROOT_DIR = Path(__file__).resolve().parents[2]
THREADS = CONFIG["resources"]["threads"]

INPUT = CONFIG["input"]
PHENOTYPE = ROOT_DIR / INPUT["phenotype"]
BFILE = ROOT_DIR / INPUT["bfile"]
GWAS_DIR = ROOT_DIR / INPUT["gwas_dir"]
SAMPLE_LIST = ROOT_DIR / INPUT["sample_list"]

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

MODELS = {
    "maternal": "center(maternal_breeding_year)",
    "paternal": "center(paternal_breeding_year)",
    "joint": "center(maternal_breeding_year) + center(paternal_breeding_year)",
    "interaction": "center(maternal_breeding_year) * center(paternal_breeding_year)",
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
        sample_list=SAMPLE_LIST,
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
    for trait in TRAITS:
        trait_dir = _trait_dir(trait)
        yield {
            "name": trait,
            **tasks.reml(
                phenotype=trait_dir / "pheno.tsv",
                output_prefix=trait_dir / "reml",
                fixed=[trait_dir / "qtl.tsv", *_fixed_covariates(trait_dir)],
                random_discrete=(),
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
                sample=SAMPLE_LIST,
            ),
        }


def task_regression() -> Iterator[dict[str, Any]]:
    maternal = "maternal_breeding_year"
    paternal = "paternal_breeding_year"
    predictors = {
        "maternal": [maternal],
        "paternal": [paternal],
        "joint": [maternal, paternal],
        "interaction": [maternal, paternal],
    }
    required_columns = {
        f"{effect} ~ {rhs}": [effect, *predictors[name]]
        for effect in ("A", "D")
        for name, rhs in MODELS.items()
    }

    breeding_time = pd.read_table(
        PHENOTYPE,
        usecols=[
            "FID",
            "IID",
            "Type",
            maternal,
            paternal,
        ],
    ).query("Type == 'Hybrid'")

    def _run(trait_dir: Path, targets: dict[str, Path]) -> None:
        pred = pd.read_table(trait_dir / "pred.tsv")
        dataset = pd.merge(pred, breeding_time, on=["FID", "IID"])

        for formula, target in targets.items():
            data = dataset.dropna(subset=required_columns[formula])
            result = smf.ols(formula, data=data).fit()
            target.write_text(result.summary().as_text())
            result.summary2().tables[1].to_csv(
                target.with_suffix(".tsv"), sep="\t", index_label="term"
            )

    for trait in TRAITS:
        trait_dir = _trait_dir(trait)
        targets = {
            formula: trait_dir / f"{formula.replace('*', '×')}.txt"
            for formula in required_columns
        }
        yield {
            "name": trait,
            "file_dep": [trait_dir / "pred.tsv", PHENOTYPE],
            "actions": [(_run, [trait_dir, targets])],
            "targets": [
                *targets.values(),
                *(path.with_suffix(".tsv") for path in targets.values()),
            ],
        }


def task_summary() -> dict[str, Any]:
    rhs = MODELS["joint"]
    terms = {
        "center(maternal_breeding_year)": "maternal",
        "center(paternal_breeding_year)": "paternal",
    }
    tables = {
        (trait, effect): _trait_dir(trait) / f"{effect} ~ {rhs}.tsv"
        for trait in TRAITS
        for effect in ("A", "D")
    }
    target = OUT_DIR / "summary.tsv"

    def _run() -> None:
        ids = ["FID", "IID"]
        samples = pd.read_table(SAMPLE_LIST, usecols=ids)
        phenotypes = pd.read_table(PHENOTYPE, usecols=[*ids, "Type", *TRAITS])
        # Keep target hybrids even when their parents' breeding years are unknown.
        hybrids = phenotypes.query("Type == 'Hybrid'").merge(
            samples, on=ids, validate="one_to_one"
        )
        pheno_sd = hybrids[list(TRAITS)].std()
        groups = {
            trait: group for group, traits in TRAIT_GROUPS.items() for trait in traits
        }
        rows = []
        for (trait, effect), path in tables.items():
            coefficients = pd.read_table(path, index_col="term")
            for term, parent in terms.items():
                row = coefficients.loc[term]
                rows.append(
                    {
                        "trait": trait,
                        "group": groups[trait],
                        "effect": effect,
                        "term": parent,
                        "beta": row["Coef."],
                        "se": row["Std.Err."],
                        "pvalue": row["P>|t|"],
                        "pheno_sd": pheno_sd[trait],
                    }
                )
        pd.DataFrame(rows).to_csv(target, sep="\t", index=False)

    return {
        "file_dep": [PHENOTYPE, SAMPLE_LIST, *tables.values()],
        "actions": [_run],
        "targets": [target],
    }


def task_plot() -> dict[str, Any]:
    from plot import plot_scatter

    summary = OUT_DIR / "summary.tsv"
    targets = [OUT_DIR / "scatter.svg", OUT_DIR / "scatter.png"]
    return {
        "file_dep": [summary, Path(__file__).with_name("plot.py")],
        "actions": [(plot_scatter, [summary, targets])],
        "targets": targets,
    }
