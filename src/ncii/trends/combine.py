"""Combine parental fits and adjust across the current set of traits."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from ncii.traits import TRAITS

from .summary import adjust_trends

__all__ = ["combine"]

# Keep the fit results from each input and recompute all adjustments below.
FIT_COLUMNS = {
    "trait",
    "group",
    "term",
    "measure",
    "n",
    "n_mothers",
    "n_fathers",
    "n_additive",
    "n_positive",
    "n_negative",
    "status",
    "mean",
    "pheno_sd",
    "beta_per_decade",
    "se_per_decade",
    "ci_low",
    "ci_high",
    "pvalue",
}


def combine(runs: Iterable[Iterable[Path]]) -> pd.DataFrame:
    """Pool runs for BH adjustment, keeping their rows separate for plotting."""
    tables = []
    for run, paths in enumerate(runs, start=1):
        for path in paths:
            data = pd.read_table(path, usecols=lambda col: col in FIT_COLUMNS)
            if set(data["term"]) != {"maternal", "paternal"}:
                raise ValueError(f"Expected parental breeding years in {path}")
            tables.append(data.assign(run=run))

    data = pd.concat(tables, ignore_index=True)
    # Keep only current traits and measures when replotting historical summaries.
    measures = ("phenotype", "increasing", "positive", "negative")
    data = data.loc[data["trait"].isin(TRAITS) & data["measure"].isin(measures)]
    order = {trait: i for i, trait in enumerate(TRAITS)}
    data = data.sort_values(
        "trait", key=lambda names: names.map(order), kind="stable", ignore_index=True
    )
    return adjust_trends(data)
