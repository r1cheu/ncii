"""Approval-year trends in commercial F1s using NCII marker effects."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from ncii.fdr import adjust_bh
from ncii.prep.phenotype import inlier_mask
from ncii.samples import read_samples

from .frequency_analysis import IDS, calculate_rates

MEASURES = ["phenotype", "GEBV", "GEDD", "increasing", "positive", "negative"]


def year_counts(year: pd.Series) -> dict[str, Any]:
    return {
        "n": len(year),
        "n_years": year.nunique(),
        "first_year": year.min(),
        "last_year": year.max(),
    }


def fit_decade(
    data: pd.DataFrame, measure: str, *, adjust_het: bool = True
) -> dict[str, Any]:
    """Use HC3 for phenotypes and posterior mean scores, year clusters for QTL rates."""
    hc3 = measure in ("phenotype", "GEBV", "GEDD")
    columns = [measure, "approval_year"]
    formula = f"{measure} ~ decade"
    if adjust_het:
        columns.append("genome_het")
        formula += " + genome_het"
    observed = data.dropna(subset=columns)
    year = observed["approval_year"]
    result = {
        "measure": measure,
        "het_adjusted": adjust_het,
        "inference": "HC3" if hc3 else "year_cluster",
        **year_counts(year),
        "pvalue": np.nan,
    }
    if observed.empty:
        return {**result, "status": "no_observations"}
    if observed[measure].nunique() == 1:
        return {**result, "status": "constant"}
    observed = observed.assign(decade=(year - 2000) / 10)
    model = smf.ols(formula, data=observed)
    if hc3:
        fit = model.fit(cov_type="HC3", use_t=True)
    else:
        fit = model.fit(cov_type="cluster", cov_kwds={"groups": year}, use_t=True)
    low, high = fit.conf_int().loc["decade"]
    return {
        **result,
        "status": "ok",
        "beta_per_decade": fit.params["decade"],
        "se_per_decade": fit.bse["decade"],
        "ci_low": low,
        "ci_high": high,
        "pvalue": fit.pvalues["decade"],
    }


def training_summary(phenotype: Path, training: Mapping[str, Path]) -> pd.DataFrame:
    """Scale both panels by the SD of training records labelled Hybrid."""
    types = pd.read_table(phenotype, usecols=[*IDS, "Type"])
    rows = []
    for trait, path in training.items():
        train = pd.read_table(path).merge(types, on=IDS, validate="one_to_one")
        hybrids = train["Type"].eq("Hybrid")
        rows.append(
            {
                "trait": trait,
                "n_training": len(train),
                "n_hybrids": hybrids.sum(),
                "n_parents": train["Type"].eq("Parent").sum(),
                "n_untyped": train["Type"].isna().sum(),
                "ncii_f1_sd": train.loc[hybrids, trait].std(),
            }
        )
    return pd.DataFrame(rows)


def observations(
    loci: pd.DataFrame,
    bfile: Path,
    phenotype: Path,
    panels: Mapping[str, Path],
    predictions: Mapping[str, Path],
    counts: Path,
) -> pd.DataFrame:
    """Keep all dated F1s for predictions and QTL, including unphenotyped F1s."""
    samples = pd.concat(
        [read_samples(path).assign(panel=name) for name, path in panels.items()],
        ignore_index=True,
    )
    records = pd.read_table(phenotype).rename(
        columns={"breeding_year": "approval_year"}
    )
    hybrids = samples.merge(records, on=IDS, validate="one_to_one")
    hybrids = hybrids.dropna(subset=["approval_year"])
    genome = pd.read_table(counts).rename(columns={"#FID": "FID"})
    genome["genome_het"] = 100 * genome.HET_CT / (genome.HET_CT + genome.HOM_CT)
    hybrids = hybrids.merge(genome[[*IDS, "genome_het"]], on=IDS, validate="one_to_one")
    rates = calculate_rates(
        hybrids[[*samples.columns, "approval_year", "genome_het"]],
        loci,
        bfile,
        predictions,
    )
    scores = pd.concat(
        [pd.read_table(path).assign(trait=t) for t, path in predictions.items()],
        ignore_index=True,
    ).rename(columns={"A": "GEBV", "D": "GEDD"})
    keys = [*IDS, "trait"]
    rates = rates.merge(scores, on=keys, how="left", validate="one_to_one")
    if rates[["GEBV", "GEDD"]].isna().any().any():
        raise ValueError("Missing NCII predictions for dated commercial hybrids")
    phenotypes = hybrids.melt(
        id_vars=IDS,
        value_vars=list(predictions),
        var_name="trait",
        value_name="phenotype",
    )
    rates = rates.merge(phenotypes, how="left", on=keys, validate="one_to_one")
    by_trait = rates.groupby(["panel", "trait"])["phenotype"]
    # Use the panel SD before removing outliers.
    rates["pheno_sd"] = by_trait.transform("std")
    rates.loc[~by_trait.transform(inlier_mask), "phenotype"] = np.nan
    return rates


def summarize(
    observations: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    adjust_het: bool = True,
) -> pd.DataFrame:
    """Fit trends and apply BH across traits within each panel and measure."""
    sd = reference.set_index("trait")["ncii_f1_sd"]
    rows = []
    columns = ["panel", "trait", "pheno_sd", "n_additive", "n_positive", "n_negative"]
    for _, data in observations.groupby(["panel", "trait"], sort=False):
        metadata = data.iloc[0][columns].to_dict()
        metadata["ncii_f1_sd"] = sd.loc[metadata["trait"]]
        for measure in MEASURES:
            fit = fit_decade(data, measure, adjust_het=adjust_het)
            rows.append({**metadata, **fit})
    summary = pd.DataFrame(rows)
    tests = summary.groupby(["panel", "measure"])["pvalue"]
    summary["n_tests"] = tests.transform("count")
    summary["p_adj"] = tests.transform(adjust_bh)
    return summary
