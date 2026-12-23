"""Regress predicted additive and dominance effects on breeding years."""

from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

from ncii.traits import TRAIT_NAMES, source_name

from .summary import trend_summary

__all__ = ["fit_regressions", "summarize"]

IDS = ["FID", "IID"]
EFFECTS = ("A", "D")
F1_YEARS = {"breeding_year": "f1"}
PARENT_YEARS = {
    "maternal_breeding_year": "maternal",
    "paternal_breeding_year": "paternal",
}


def summary_rhs(*, f1: bool) -> str:
    years = F1_YEARS if f1 else PARENT_YEARS
    return " + ".join(f"center({column})" for column in years)


def formulas(*, f1: bool) -> dict[str, list[str]]:
    """Map each regression to the columns required for complete observations."""
    if f1:
        models = {summary_rhs(f1=True): list(F1_YEARS)}
    else:
        models = {f"center({column})": [column] for column in PARENT_YEARS}
        interaction = " * ".join(models)
        models[summary_rhs(f1=False)] = list(PARENT_YEARS)
        models[interaction] = list(PARENT_YEARS)
    return {
        f"{effect} ~ {rhs}": [effect, *predictors]
        for effect in EFFECTS
        for rhs, predictors in models.items()
    }


def read_hybrids(phenotype: Path, columns: Iterable[str], *, f1: bool) -> pd.DataFrame:
    usecols = [*IDS, *(source_name(column) for column in columns)]
    if not f1:
        usecols.append("Type")
    data = pd.read_table(phenotype, usecols=usecols).rename(columns=TRAIT_NAMES)
    return data if f1 else data.query("Type == 'Hybrid'")


def fit_regressions(
    predictions: Path,
    phenotype: Path,
    *,
    f1: bool,
) -> Iterator[tuple[str, str, pd.DataFrame]]:
    """Yield each formula, its OLS report and coefficient table for one trait."""
    years = read_hybrids(phenotype, F1_YEARS if f1 else PARENT_YEARS, f1=f1)
    pred = pd.read_table(predictions)
    dataset = pred.merge(years, on=IDS, validate="one_to_one")
    for formula, columns in formulas(f1=f1).items():
        data = dataset.dropna(subset=columns)
        result = smf.ols(formula, data=data).fit()
        coefficients = result.summary2().tables[1].assign(n=int(result.nobs))
        yield formula, result.summary().as_text(), coefficients


def summarize(
    tables: Mapping[tuple[str, str], Path],
    phenotype: Path,
    sample_list: Path,
    group_by_trait: Mapping[str, str],
    *,
    f1: bool,
) -> pd.DataFrame:
    """Collect slopes and adjust p-values across traits for each term and effect."""
    traits = list(dict.fromkeys(trait for trait, effect in tables))
    samples = pd.read_table(sample_list, usecols=IDS)
    phenotypes = read_hybrids(phenotype, traits, f1=f1)
    # Scale against all target hybrids, even those without breeding years.
    hybrids = phenotypes.merge(samples, on=IDS, validate="one_to_one")
    pheno_sd = hybrids[traits].std()
    years = F1_YEARS if f1 else PARENT_YEARS
    rows = []
    for (trait, effect), path in tables.items():
        coefficients = pd.read_table(path, index_col="term")
        for column, label in years.items():
            row = coefficients.loc[f"center({column})"]
            rows.append(
                {
                    "trait": trait,
                    "group": group_by_trait[trait],
                    "measure": "additive" if effect == "A" else "dominance",
                    "term": label,
                    "n": int(row["n"]),
                    "beta_per_decade": 10 * row["Coef."],
                    "se_per_decade": 10 * row["Std.Err."],
                    "ci_low": 10 * row["[0.025"],
                    "ci_high": 10 * row["0.975]"],
                    "pvalue": row["P>|t|"],
                    "pheno_sd": pheno_sd[trait],
                }
            )
    return trend_summary(pd.DataFrame(rows), sample_list)
