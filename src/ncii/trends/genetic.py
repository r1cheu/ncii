"""Regress predicted additive and dominance effects on breeding years."""

from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import false_discovery_control

from ncii.trends import write_summary

__all__ = ["tasks"]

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
    if f1:
        return pd.read_table(phenotype, usecols=[*IDS, *columns])
    data = pd.read_table(phenotype, usecols=[*IDS, "Type", *columns])
    return data.query("Type == 'Hybrid'")


def fit_regressions(
    predictions: Path,
    years: pd.DataFrame,
    required_columns: Mapping[str, list[str]],
    reports: Mapping[str, Path],
) -> None:
    """Write each OLS report and its coefficient table for one trait."""
    pred = pd.read_table(predictions)
    dataset = pred.merge(years, on=IDS, validate="one_to_one")
    for formula, target in reports.items():
        data = dataset.dropna(subset=required_columns[formula])
        result = smf.ols(formula, data=data).fit()
        target.write_text(result.summary().as_text())
        result.summary2().tables[1].assign(n=int(result.nobs)).to_csv(
            target.with_suffix(".tsv"), sep="\t", index_label="term"
        )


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
    summary = pd.DataFrame(rows)
    summary["p_adj"] = summary.groupby(["term", "measure"])["pvalue"].transform(
        lambda p: false_discovery_control(p.to_numpy(dtype=float), method="bh")
    )
    return summary


def tasks(
    traits: Iterable[str],
    out_dir: Path,
    phenotype: Path,
    sample_list: Path,
    group_by_trait: Mapping[str, str],
    *,
    f1: bool,
) -> Iterator[dict[str, Any]]:
    """Schedule all regressions and summarize the main effects from their reports."""
    required_columns = formulas(f1=f1)
    years = read_hybrids(phenotype, F1_YEARS if f1 else PARENT_YEARS, f1=f1)
    rhs = summary_rhs(f1=f1)
    tables = {}
    for trait in traits:
        directory = out_dir / trait
        predictions = directory / "pred.tsv"
        reports = {
            formula: directory / f"{formula.replace('*', '×')}.txt"
            for formula in required_columns
        }
        for effect in EFFECTS:
            tables[trait, effect] = reports[f"{effect} ~ {rhs}"].with_suffix(".tsv")
        yield {
            "basename": "regression",
            "name": trait,
            "file_dep": [predictions, phenotype],
            "actions": [
                (fit_regressions, [predictions, years, required_columns, reports])
            ],
            "targets": [
                *reports.values(),
                *(path.with_suffix(".tsv") for path in reports.values()),
            ],
        }

    target = out_dir / "summary.tsv"

    def run() -> None:
        summary = summarize(tables, phenotype, sample_list, group_by_trait, f1=f1)
        write_summary(summary, sample_list, target)

    yield {
        "basename": "summary",
        "file_dep": [phenotype, sample_list, *tables.values()],
        "actions": [run],
        "targets": [target],
    }
