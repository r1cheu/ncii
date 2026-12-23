"""Multiple testing and tabular output shared by breeding-year analyses."""

from pathlib import Path

import pandas as pd

from ncii.fdr import adjust_bh
from ncii.samples import population_from_sample_list

__all__ = ["adjust_trends", "trend_summary", "summary_path"]


def adjust_trends(summary: pd.DataFrame) -> pd.DataFrame:
    """Adjust across all tested traits per term and measure in one population."""
    tests = summary.groupby(["term", "measure"])["pvalue"]
    summary["n_tests"] = tests.transform("count")
    summary["p_adj"] = tests.transform(adjust_bh)
    return summary


def trend_summary(results: pd.DataFrame, sample_list: Path) -> pd.DataFrame:
    """Label and adjust one analysis using the original sample list."""
    summary = results.copy(deep=False)
    summary.insert(0, "population", population_from_sample_list(sample_list))
    return adjust_trends(summary)


def summary_path(directory: Path) -> Path:
    return directory / "summary.tsv"
