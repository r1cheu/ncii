"""Multiple testing and tabular output shared by breeding-year analyses."""

from pathlib import Path

import pandas as pd

from ncii.fdr import adjust_bh

__all__ = ["adjust_trends", "summary_path"]


def adjust_trends(summary: pd.DataFrame) -> pd.DataFrame:
    """Adjust across all tested traits for each term and measure."""
    tests = summary.groupby(["term", "measure"])["pvalue"]
    summary["n_tests"] = tests.transform("count")
    summary["p_adj"] = tests.transform(adjust_bh)
    return summary


def summary_path(directory: Path) -> Path:
    return directory / "summary.tsv"
