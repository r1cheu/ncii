"""Breeding-year analyses and summary integration."""

from pathlib import Path

import pandas as pd

__all__ = ["write_summary"]


def write_summary(summary: pd.DataFrame, sample_list: Path, output: Path) -> None:
    """Use the population in the sample-list name, including v2839_WA/TL lists."""
    population = next(
        part for part in sample_list.stem.split("_") if part in {"WA", "TL"}
    )
    summary.insert(0, "population", population)
    summary.to_csv(output, sep="\t", index=False)
