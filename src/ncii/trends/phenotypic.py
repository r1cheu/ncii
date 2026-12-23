"""Phenotypic trends by parental breeding year, clustered on both parents."""

from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

from ncii.samples import hybrid_samples
from ncii.traits import TRAIT_NAMES, source_name

from .summary import trend_summary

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
    """Estimate change per decade and adjust across all traits for each parent."""
    columns = [*PARENTS, *(f"{term}_breeding_year" for term in TERMS)]
    columns.extend(source_name(trait) for trait in observations)
    hybrids = hybrid_samples(sample_list, phenotype, columns).rename(
        columns=TRAIT_NAMES
    )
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
    return trend_summary(summary, sample_list)
