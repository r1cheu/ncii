from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import false_discovery_control

from ncii import prep
from ncii.io import read_samples
from ncii.workflow import start_run

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
ROOT_DIR = Path(__file__).resolve().parents[2]
SAMPLE_LIST = ROOT_DIR / CONFIG["input"]["sample_list"]
INPUTS = prep.PrepInputs(
    sample=OUT_DIR / "hybrids.tsv",
    phenotype=ROOT_DIR / CONFIG["input"]["phenotype"],
    bfile=ROOT_DIR / CONFIG["input"]["bfile"],
)
TRAITS: dict[str, int] = CONFIG["traits"]
GROUP_BY_TRAIT = {
    trait: group for group, traits in CONFIG["trait_groups"].items() for trait in traits
}
IDS = ["FID", "IID"]
PARENTS = ["Mother", "Father"]
TERMS = ["maternal", "paternal"]
SUMMARY = OUT_DIR / "summary.tsv"


def task_hybrid_samples() -> dict[str, Any]:
    """Select F1s before computing any trait-specific outlier thresholds."""

    def _run() -> None:
        types = pd.read_table(INPUTS.phenotype, usecols=[*IDS, "Type"], dtype=str)
        hybrids = types.loc[types["Type"] == "Hybrid", IDS]
        samples = read_samples(SAMPLE_LIST).merge(
            hybrids, on=IDS, validate="one_to_one"
        )
        samples.to_csv(INPUTS.sample, sep="\t", index=False)

    return {
        "file_dep": [SAMPLE_LIST, INPUTS.phenotype],
        "actions": [_run],
        "targets": [INPUTS.sample],
    }


def task_prep() -> Iterator[dict[str, Any]]:
    yield from prep.phenotype_tasks(TRAITS, OUT_DIR, INPUTS)


def _fit_trait(trait: str, pedigree: pd.DataFrame) -> pd.DataFrame:
    observed = pd.read_table(OUT_DIR / trait / "pheno.tsv")
    data = observed.merge(pedigree, on=IDS, validate="one_to_one").dropna()
    # Crosses can share either parent. Keep the two cluster dimensions separate.
    clusters = data[PARENTS].apply(lambda col: pd.factorize(col)[0]).to_numpy()
    fit = smf.ols(f"{trait} ~ maternal + paternal", data=data).fit(
        cov_type="cluster", cov_kwds={"groups": clusters}, use_t=True
    )
    ci = fit.conf_int()
    return pd.DataFrame(
        {
            "trait": trait,
            "group": GROUP_BY_TRAIT[trait],
            "term": TERMS,
            "n": len(data),
            "n_mothers": data["Mother"].nunique(),
            "n_fathers": data["Father"].nunique(),
            "mean": data[trait].mean(),
            "beta_per_decade": fit.params.loc[TERMS],
            "se_per_decade": fit.bse.loc[TERMS],
            "ci_low": ci.loc[TERMS, 0],
            "ci_high": ci.loc[TERMS, 1],
            "pvalue": fit.pvalues.loc[TERMS],
        }
    )


def _summary() -> None:
    samples = read_samples(INPUTS.sample)
    phenotypes = pd.read_table(INPUTS.phenotype)
    hybrids = samples.merge(phenotypes, on=IDS, validate="one_to_one")
    # As in timeline, scale by all target hybrids, including those with missing years.
    pheno_sd = hybrids[list(TRAITS)].std()
    for term in TERMS:
        years = hybrids[f"{term}_breeding_year"]
        hybrids[term] = (years - years.mean()) / 10
    pedigree = hybrids[IDS + PARENTS + TERMS]
    fits = [_fit_trait(trait, pedigree) for trait in TRAITS]
    summary = pd.concat(fits, ignore_index=True)
    summary["pheno_sd"] = summary["trait"].map(pheno_sd)
    summary["p_adj"] = summary.groupby("term")["pvalue"].transform(
        false_discovery_control, method="bh"
    )
    summary["p_adj_group"] = summary.groupby(["term", "group"])["pvalue"].transform(
        false_discovery_control, method="bh"
    )
    summary.to_csv(SUMMARY, sep="\t", index=False)


def task_summary() -> dict[str, Any]:
    return {
        "file_dep": [
            INPUTS.phenotype,
            INPUTS.sample,
            *(OUT_DIR / trait / "pheno.tsv" for trait in TRAITS),
        ],
        "actions": [_summary],
        "targets": [SUMMARY],
    }


def task_plot() -> dict[str, Any]:
    from plot import plot_trends

    targets = [OUT_DIR / f"trends.{ext}" for ext in ("pdf", "svg", "png")]
    return {
        "file_dep": [SUMMARY, Path(__file__).with_name("plot.py")],
        "actions": [(plot_trends, [SUMMARY, targets])],
        "targets": targets,
    }
