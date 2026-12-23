"""Phenotypic trends by parental breeding year, clustered on both parents."""

from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import false_discovery_control

from ncii.samples import read_samples

__all__ = ["summarize"]

IDS = ["FID", "IID"]
PARENTS = ["Mother", "Father"]
TERMS = ["maternal", "paternal"]


def fit_trait(
    trait: str, group: str, observed: pd.DataFrame, pedigree: pd.DataFrame
) -> pd.DataFrame:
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
            "measure": "phenotype",
            "group": group,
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


def summarize(
    sample_list: Path,
    phenotype: Path,
    observations: Mapping[str, Path],
    group_by_trait: Mapping[str, str],
) -> pd.DataFrame:
    """Estimate change per decade and adjust p-values overall and by trait group."""
    samples = read_samples(sample_list)
    phenotypes = pd.read_table(phenotype)
    hybrids = samples.merge(phenotypes, on=IDS, validate="one_to_one")
    # Scale by all target hybrids, including those with missing years.
    pheno_sd = hybrids[list(observations)].std()
    for term in TERMS:
        years = hybrids[f"{term}_breeding_year"]
        hybrids[term] = (years - years.mean()) / 10
    pedigree = hybrids[IDS + PARENTS + TERMS]
    fits = [
        fit_trait(trait, group_by_trait[trait], pd.read_table(path), pedigree)
        for trait, path in observations.items()
    ]
    summary = pd.concat(fits, ignore_index=True)
    summary["pheno_sd"] = summary["trait"].map(pheno_sd)
    summary["p_adj"] = summary.groupby("term")["pvalue"].transform(
        false_discovery_control, method="bh"
    )
    summary["p_adj_group"] = summary.groupby(["term", "group"])["pvalue"].transform(
        false_discovery_control, method="bh"
    )
    return summary
