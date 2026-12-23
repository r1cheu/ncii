"""Breeding-year analyses and summary integration."""

from pathlib import Path

import pandas as pd

from ncii.fdr import adjust_bh

__all__ = ["adjust_trends", "write_summary"]


def adjust_trends(summary: pd.DataFrame) -> pd.DataFrame:
    """Adjust across all tested traits per term and measure in one population."""
    tests = summary.groupby(["term", "measure"])["pvalue"]
    summary["n_tests"] = tests.transform("count")
    summary["p_adj"] = tests.transform(adjust_bh)
    return summary


def write_summary(summary: pd.DataFrame, sample_list: Path, output: Path) -> None:
    """Use the population in the sample-list name, including v2839_WA/TL lists."""
    population = next(
        part for part in sample_list.stem.split("_") if part in {"WA", "TL"}
    )
    summary.insert(0, "population", population)
    summary.to_csv(output, sep="\t", index=False)
