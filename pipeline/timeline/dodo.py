from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import statsmodels.formula.api as smf
from doit import create_after, get_var
from scipy.stats import false_discovery_control

from ncii import clump, prep, qtl
from ncii.workflow import start_run

if get_var("config") is not None or get_var("sample_list") is not None:
    raise ValueError("Edit pipeline/timeline/config.toml directly before running")

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
DOIT_CONFIG["default_tasks"] = ["plot"]
ROOT_DIR = Path(__file__).resolve().parents[2]
THREADS = CONFIG["resources"]["threads"]

INPUT = CONFIG["input"]
PHENOTYPE = ROOT_DIR / INPUT["phenotype"]
BFILE = ROOT_DIR / INPUT["bfile"]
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

TRAITS: dict[str, int] = CONFIG["traits"]
GROUP_BY_TRAIT = {
    trait: group for group, traits in CONFIG["trait_groups"].items() for trait in traits
}

CLUMP_PLAN = clump.plan(
    TRAITS,
    GROUP_BY_TRAIT,
    OUT_DIR,
    marker_mode=qtl.MarkerMode(PARAMS.get("marker_mode", "qtl")),
    kind=PARAMS.get("clump_kind", "all"),
)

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


def task_clump() -> Iterator[dict[str, Any]]:
    if CLUMP_PLAN is not None:
        yield from clump.tasks(
            CLUMP_PLAN,
            BFILE,
            ROOT_DIR / INPUT["gwas_dir"],
            sample=SAMPLE_LIST if F1 else None,
            p_kind=PARAMS.get("p_kind", "AD"),
            clump_p1=PARAMS["clump_p1"],
            clump_p2=PARAMS["clump_p2"],
            threads=THREADS,
        )


# Expose individual doit targets before the clumping results are available.
@create_after(
    executed="clump",
    creates=[
        "intersect_sample",
        "remove_outlier",
        "filter_geno_count",
        "ld_prune",
        "pca",
        "het",
        "extract_genome",
        "predict_het",
        "extract_qtl",
        "filter_qtl",
        "train",
        "predict",
        "regression",
        "summary",
    ],
)
def task_analysis() -> Iterator[dict[str, Any]]:
    """Build models only for sets with at least one lead SNP."""
    traits_to_fit, marker_sets = clump.resolve(CLUMP_PLAN, TRAITS)
    inputs = prep.PrepInputs(sample=SAMPLE_LIST, phenotype=PHENOTYPE, bfile=BFILE)
    yield from prep.tasks(traits_to_fit, OUT_DIR, inputs, PREP_OPTIONS, threads=THREADS)
    for markers, traits in marker_sets.items():
        yield from qtl.tasks(
            traits,
            OUT_DIR,
            BFILE,
            PREP_OPTIONS,
            clump=markers,
            sample=SAMPLE_LIST,
            mcmc=CONFIG["mcmc"],
            threads=THREADS,
        )
    yield from _regression(traits_to_fit)
    yield {"basename": "summary", **_summary(traits_to_fit)}


def _regression(traits: dict[str, int]) -> Iterator[dict[str, Any]]:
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

    for trait in traits:
        trait_dir = _trait_dir(trait)
        targets = {
            formula: trait_dir / f"{formula.replace('*', '×')}.txt"
            for formula in required_columns
        }
        yield {
            "basename": "regression",
            "name": trait,
            "file_dep": [trait_dir / "pred.tsv", PHENOTYPE],
            "actions": [(_run, [trait_dir, targets])],
            "targets": [
                *targets.values(),
                *(path.with_suffix(".tsv") for path in targets.values()),
            ],
        }


def _summary(traits: dict[str, int]) -> dict[str, Any]:
    tables = {
        (trait, effect): _trait_dir(trait) / f"{effect} ~ {SUMMARY_RHS}.tsv"
        for trait in traits
        for effect in ("A", "D")
    }
    target = OUT_DIR / "summary.tsv"

    def _run() -> None:
        samples = pd.read_table(SAMPLE_LIST, usecols=IDS)
        phenotypes = _read_hybrids(list(traits))
        # Scale against all target hybrids, even those without breeding years.
        hybrids = phenotypes.merge(samples, on=IDS, validate="one_to_one")
        pheno_sd = hybrids[list(traits)].std()
        rows = []
        for (trait, effect), path in tables.items():
            coefficients = pd.read_table(path, index_col="term")
            for term, label in TERMS.items():
                row = coefficients.loc[term]
                rows.append(
                    {
                        "trait": trait,
                        "group": GROUP_BY_TRAIT[trait],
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
        "task_dep": ["summary"],
        "file_dep": [summary, Path(__file__).with_name("plot.py")],
        "actions": [(plot_scatter, [summary, targets])],
        "targets": targets,
    }
