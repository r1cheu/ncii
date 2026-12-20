from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import statsmodels.formula.api as smf
from doit import get_var
from scipy.stats import false_discovery_control

from ncii import genotype, prep, qtl
from ncii.workflow import start_run

if get_var("config") is not None or get_var("sample_list") is not None:
    raise ValueError("Edit pipeline/timeline/config.toml directly before running")

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
ROOT_DIR = Path(__file__).resolve().parents[2]
THREADS = CONFIG["resources"]["threads"]

INPUT = CONFIG["input"]
PHENOTYPE = ROOT_DIR / INPUT["phenotype"]
BFILE = ROOT_DIR / INPUT["bfile"]
GWAS_DIR = ROOT_DIR / INPUT["gwas_dir"]
SAMPLE_LIST = ROOT_DIR / INPUT["sample_list"]

PARAMS = CONFIG["params"]
YEAR_MODE = PARAMS["year_mode"]
if YEAR_MODE not in {"parent", "f1"}:
    raise ValueError("year_mode must be 'parent' or 'f1'")
F1 = YEAR_MODE == "f1"
PREP_OPTIONS = prep.PrepOptions(
    min_geno_count=PARAMS["min_geno_count"],
    num_pc=PARAMS["pca"],
    include_het=PARAMS["het"],
)
CLUMP_PREFIX = OUT_DIR / "clump" / "all"
QTL_BFILE = OUT_DIR / "clump" / "qtl"
CLUMP_P1 = PARAMS["clump_p1"]
CLUMP_P2 = PARAMS["clump_p2"]

TRAITS: dict[str, int] = CONFIG["traits"]
TRAIT_GROUPS = {
    group: tuple(traits) for group, traits in CONFIG["trait_groups"].items()
}

IDS = ["FID", "IID"]
if F1:
    TERMS = {"center(breeding_year)": "f1"}
    SUMMARY_RHS = "center(breeding_year)"
    MODELS = {SUMMARY_RHS: ["breeding_year"]}
else:
    maternal = "maternal_breeding_year"
    paternal = "paternal_breeding_year"
    TERMS = {f"center({maternal})": "maternal", f"center({paternal})": "paternal"}
    SUMMARY_RHS = " + ".join(TERMS)
    MODELS = {
        f"center({maternal})": [maternal],
        f"center({paternal})": [paternal],
        SUMMARY_RHS: [maternal, paternal],
        " * ".join(TERMS): [maternal, paternal],
    }


def _read_hybrids(columns: list[str]) -> pd.DataFrame:
    if F1:
        return pd.read_table(PHENOTYPE, usecols=[*IDS, *columns])
    data = pd.read_table(PHENOTYPE, usecols=[*IDS, "Type", *columns])
    return data.query("Type == 'Hybrid'")


def _trait_dir(trait: str) -> Path:
    return OUT_DIR / trait


def task_prep() -> Iterator[dict[str, Any]]:
    inputs = prep.PrepInputs(sample=SAMPLE_LIST, phenotype=PHENOTYPE, bfile=BFILE)
    yield from prep.tasks(TRAITS, OUT_DIR, inputs, PREP_OPTIONS, threads=THREADS)


def task_clump() -> dict[str, Any]:
    return genotype.clump(
        bfile=BFILE,
        assocs=[GWAS_DIR / trait / "assoc.gwas.tsv" for trait in TRAITS],
        output_prefix=CLUMP_PREFIX,
        sample=SAMPLE_LIST if F1 else None,
        clump_p1=CLUMP_P1,
        clump_p2=CLUMP_P2,
        threads=THREADS,
    )


def task_extract_qtl() -> dict[str, Any]:
    return qtl.extract(
        bfile=BFILE,
        clump=CLUMP_PREFIX.with_suffix(".clumps"),
        output_prefix=QTL_BFILE,
        sample=SAMPLE_LIST,
        threads=THREADS,
    )


def task_train() -> Iterator[dict[str, Any]]:
    yield from qtl.train(
        TRAITS,
        OUT_DIR,
        QTL_BFILE,
        PREP_OPTIONS,
        mcmc=CONFIG["mcmc"],
        threads=THREADS,
    )


def task_predict() -> Iterator[dict[str, Any]]:
    yield from qtl.predict(TRAITS, OUT_DIR, QTL_BFILE)


def task_regression() -> Iterator[dict[str, Any]]:
    required_columns = {
        f"{effect} ~ {rhs}": [effect, *predictors]
        for effect in ("A", "D")
        for rhs, predictors in MODELS.items()
    }
    breeding_time = _read_hybrids(MODELS[SUMMARY_RHS])

    def _run(trait_dir: Path, targets: dict[str, Path]) -> None:
        pred = pd.read_table(trait_dir / "pred.tsv")
        dataset = pred.merge(breeding_time, on=IDS, validate="one_to_one")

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
    tables = {
        (trait, effect): _trait_dir(trait) / f"{effect} ~ {SUMMARY_RHS}.tsv"
        for trait in TRAITS
        for effect in ("A", "D")
    }
    target = OUT_DIR / "summary.tsv"

    def _run() -> None:
        samples = pd.read_table(SAMPLE_LIST, usecols=IDS)
        phenotypes = _read_hybrids(list(TRAITS))
        # Scale against all target hybrids, even those without breeding years.
        hybrids = phenotypes.merge(samples, on=IDS, validate="one_to_one")
        pheno_sd = hybrids[list(TRAITS)].std()
        groups = {
            trait: group for group, traits in TRAIT_GROUPS.items() for trait in traits
        }
        rows = []
        for (trait, effect), path in tables.items():
            coefficients = pd.read_table(path, index_col="term")
            for term, label in TERMS.items():
                row = coefficients.loc[term]
                rows.append(
                    {
                        "trait": trait,
                        "group": groups[trait],
                        "effect": effect,
                        "term": label,
                        "beta": row["Coef."],
                        "se": row["Std.Err."],
                        "pvalue": row["P>|t|"],
                        "pheno_sd": pheno_sd[trait],
                    }
                )
        summary = pd.DataFrame(rows)
        summary["p_adj"] = summary.groupby(["term", "effect"])["pvalue"].transform(
            lambda p: false_discovery_control(p.to_numpy(dtype=float), method="bh")
        )
        summary.to_csv(target, sep="\t", index=False)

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
