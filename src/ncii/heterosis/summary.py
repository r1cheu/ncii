"""Summarize heterosis within folds and across equally weighted CV repeats."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

__all__ = ["SummaryTables", "summary_tables"]


def summary_rows(trait: str, data: pd.DataFrame) -> list[dict[str, object]]:
    """Compare independent A-only and A+D fits on the same held-out crosses."""
    rows = []
    for metric, group in data.groupby("metric", sort=False):
        obs = group["obs"]
        r_a = obs.corr(group["pred_A_only"])
        r_ad = obs.corr(group["pred_AD"])
        rows.append(
            {
                "trait": trait,
                "metric": str(metric),
                "n": len(group),
                "corr_A_only": r_a,
                "corr_AD": r_ad,
                "delta_r": r_ad - r_a,
            }
        )
    return rows


def aggregate_repeats(data: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Give each complete CV repeat equal weight. Count each hybrid once."""
    groups = data.groupby(keys, sort=False)
    stats = [c for c in data.columns if c not in [*keys, "repeat", "n"]]
    return pd.concat(
        [
            groups.agg(n=("n", "first"), repeats=("repeat", "size")),
            groups[stats].mean(),
            groups[stats].std().add_suffix("_sd"),
        ],
        axis=1,
    ).reset_index()


@dataclass(frozen=True)
class SummaryTables:
    by_fold: pd.DataFrame
    by_repeat: pd.DataFrame
    summary: pd.DataFrame


def summary_tables(heterosis_paths: Mapping[str, Path]) -> SummaryTables:
    rows = []
    fold_rows = []
    for trait, path in heterosis_paths.items():
        data = pd.read_table(path, dtype={"FID": str, "IID": str, "metric": str})
        for repeat, group in data.groupby("repeat"):
            rows.extend({"repeat": repeat, **row} for row in summary_rows(trait, group))
            for fold, test in group.groupby("fold"):
                fold_rows.extend(
                    {"repeat": repeat, "fold": fold, **row}
                    for row in summary_rows(trait, test)
                )
    estimates = pd.DataFrame(rows)
    return SummaryTables(
        by_fold=pd.DataFrame(fold_rows),
        by_repeat=estimates,
        summary=aggregate_repeats(estimates, ["trait", "metric"]),
    )
