"""Combine parental fits using the current set of traits for FDR control."""

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from ncii.traits import TRAIT_NAMES, TRAITS
from ncii.trends import adjust_trends

__all__ = ["combine", "select_traits"]


def combine(inputs: Mapping[str, Mapping[str, Path]]) -> pd.DataFrame:
    """Recompute from raw p-values before selecting traits for the main figure."""
    tables = []
    for population, paths in inputs.items():
        for path in paths.values():
            data = pd.read_table(
                path, usecols=lambda col: col not in {"p_adj_group", "n_tests_group"}
            )
            if set(data["population"]) != {population}:
                raise ValueError(f"Expected {population} results in {path}")
            if set(data["term"]) != {"maternal", "paternal"}:
                raise ValueError(f"Expected parental breeding years in {path}")
            # Pinned summaries can include extra traits and their old adjustments.
            data["trait"] = data["trait"].replace(TRAIT_NAMES)
            data = data.loc[data["trait"].isin(TRAITS)].copy()
            data["trait"] = pd.Categorical(data["trait"], categories=list(TRAITS))
            data = data.sort_values("trait", kind="stable")
            tables.append(adjust_trends(data))
    return pd.concat(tables, ignore_index=True)


def select_traits(data: pd.DataFrame, term: str, fdr: float) -> pd.DataFrame:
    """Require significant, concordant phenotype slopes in both populations."""
    phenotype = data.loc[(data["term"] == term) & (data["measure"] == "phenotype")]
    columns = ["trait", "beta_per_decade", "p_adj"]
    paired = phenotype.loc[phenotype["population"] == "WA", columns].merge(
        phenotype.loc[phenotype["population"] == "TL", columns],
        on="trait",
        suffixes=("_WA", "_TL"),
        validate="one_to_one",
    )
    significant = (paired["p_adj_WA"] < fdr) & (paired["p_adj_TL"] < fdr)
    concordant = paired["beta_per_decade_WA"] * paired["beta_per_decade_TL"] > 0
    return paired.loc[significant & concordant]
