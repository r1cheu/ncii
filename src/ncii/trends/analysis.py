"""Estimate trends within NCII maternal lines by restorer breeding year."""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ncii.fdr import adjust_bh
from ncii.prep.phenotype import inlier_mask
from ncii.samples import read_samples

from .frequency_analysis import IDS, calculate_rates

YEAR = "paternal_breeding_year"
MEASURES = [
    "phenotype",
    "GEBV",
    "GEDD",
    "increasing",
    "positive",
    "negative",
    "het_difference",
]


def informative_hybrids(data: pd.DataFrame, *, adjust_het: bool) -> pd.DataFrame:
    """Retain mothers spanning at least two restorer years after exclusions."""
    columns = [YEAR, "Mother"]
    if adjust_het:
        columns.append("genome_het")
    observed = data.dropna(subset=columns)
    return observed.loc[observed.groupby("Mother")[YEAR].transform("nunique") > 1]


def design_matrix(data: pd.DataFrame, *, adjust_het: bool) -> pd.DataFrame:
    design = pd.DataFrame({"intercept": 1.0, "decade": (data[YEAR] - 2000) / 10})
    if adjust_het:
        design["genome_het"] = data["genome_het"]
    mothers = pd.get_dummies(data["Mother"], drop_first=True, dtype=float)
    return pd.concat([design, mothers], axis=1)


def fit_decade(
    data: pd.DataFrame, measure: str, *, adjust_het: bool = True
) -> dict[str, Any]:
    """Estimate the change per decade with HC3 robust standard errors."""
    observed = informative_hybrids(data.dropna(subset=[measure]), adjust_het=adjust_het)
    year = observed[YEAR]
    result = {
        "measure": measure,
        "het_adjusted": adjust_het,
        "mother_adjusted": True,
        "inference": "HC3",
        "n": len(observed),
        "n_fathers": observed["Father"].nunique(),
        "n_mothers": observed["Mother"].nunique(),
        "n_years": year.nunique(),
        "first_year": year.min(),
        "last_year": year.max(),
        "pvalue": np.nan,
    }
    if observed.empty:
        return {**result, "status": "no_observations"}
    if observed[measure].nunique() == 1:
        return {**result, "status": "constant"}
    # Mother fixed effects can explain a pseudo-genotype rate exactly.
    if observed.groupby("Mother")[measure].nunique().max() == 1:
        return {**result, "status": "constant_within_mother"}
    design = design_matrix(observed, adjust_het=adjust_het)
    fit = sm.OLS(observed[measure], design).fit(cov_type="HC3", use_t=True)
    low, high = fit.conf_int().loc["decade"]
    return {
        **result,
        "status": "ok",
        "beta_per_decade": fit.params["decade"],
        "se_per_decade": fit.bse["decade"],
        "ci_low": low,
        "ci_high": high,
        "pvalue": fit.pvalues["decade"],
        "score_sd": observed[measure].std() if measure in ("GEBV", "GEDD") else np.nan,
    }


def observations(
    loci: pd.DataFrame,
    bfile: Path,
    phenotype: Path,
    panels: Mapping[str, Path],
    traits: Iterable[str],
    counts: Path,
) -> pd.DataFrame:
    """Keep phenotypes and QTL rates on the same F1s until each regression."""
    samples = pd.concat(
        [read_samples(path).assign(panel=name) for name, path in panels.items()],
        ignore_index=True,
    )
    records = pd.read_table(phenotype)
    # Parents can occur in both panel lists. Only hybrids enter the trends.
    hybrids = samples.merge(records.loc[records.Type == "Hybrid"], on=IDS)
    genome = pd.read_table(counts).rename(columns={"#FID": "FID"})
    genome["genome_het"] = 100 * genome.HET_CT / (genome.HET_CT + genome.HOM_CT)
    hybrids = hybrids.merge(
        genome[[*IDS, "genome_het"]], on=IDS, how="left", validate="one_to_one"
    )
    columns = [*IDS, "panel", "Mother", "Father", YEAR, "genome_het"]
    rates = calculate_rates(hybrids[columns], loci, bfile, traits)
    rates["het_difference"] = rates.positive - rates.negative
    phenotypes = hybrids.melt(
        id_vars=IDS, value_vars=list(traits), var_name="trait", value_name="phenotype"
    )
    rates = rates.merge(phenotypes, on=[*IDS, "trait"], validate="one_to_one")
    by_trait = rates.groupby(["panel", "trait"])["phenotype"]
    rates["pheno_sd"] = by_trait.transform("std")
    rates.loc[~by_trait.transform(inlier_mask), "phenotype"] = np.nan
    return rates


def add_scores(data: pd.DataFrame, predictions: Mapping[str, Path]) -> pd.DataFrame:
    scores = pd.concat(
        [pd.read_table(path).assign(trait=t) for t, path in predictions.items()],
        ignore_index=True,
    ).rename(columns={"A": "GEBV", "D": "GEDD"})
    result = data.merge(scores, on=[*IDS, "trait"], how="left", validate="one_to_one")
    if result[["GEBV", "GEDD"]].isna().any().any():
        raise ValueError("Missing NCII scores for hybrids")
    return result


def summarize(observations: pd.DataFrame, *, adjust_het: bool = True) -> pd.DataFrame:
    """Fit trends and apply BH across traits within each panel and measure."""
    rows = []
    columns = ["panel", "trait", "pheno_sd", "n_additive", "n_positive", "n_negative"]
    measures = [m for m in MEASURES if m in observations]
    for _, data in observations.groupby(["panel", "trait"], sort=False):
        metadata = data.iloc[0][columns].to_dict()
        for measure in measures:
            fit = fit_decade(data, measure, adjust_het=adjust_het)
            rows.append({**metadata, **fit})
    summary = pd.DataFrame(rows)
    tests = summary.groupby(["panel", "measure"])["pvalue"]
    summary["n_tests"] = tests.transform("count")
    summary["p_adj"] = tests.transform(adjust_bh)
    return summary
