"""Summarize heterosis within folds and across equally weighted CV repeats."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import GeneticComponent

__all__ = ["SummaryTables", "summary_tables"]


def summary_rows(trait: str, data: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for metric, group in data.groupby("metric", sort=False):
        obs = group["obs"]
        obs_mean = obs.mean()
        obs_ref_mean = group["obs_ref"].mean()
        for component in GeneticComponent:
            pred = group[component.pred_column]
            pred_mean = pred.mean()
            rows.append(
                {
                    "trait": trait,
                    "metric": str(metric),
                    "component": component,
                    "n": len(group),
                    "obs_mean": obs_mean,
                    "obs_ref_mean": obs_ref_mean,
                    "pred_mean": pred_mean,
                    "pred_pct": 100 * pred_mean / obs_ref_mean,
                    "obs_pct": 100 * obs_mean / obs_ref_mean,
                    "mean_ratio": pred_mean / obs_mean if obs_mean != 0 else np.nan,
                    "corr": obs.corr(pred),
                }
            )
    return rows


def variance_components(trait: str, data: pd.DataFrame) -> list[dict[str, object]]:
    # Normalize within each repeat before averaging the signed percentages.
    rows = []
    for metric, group in data.groupby("metric", sort=False):
        additive = group[GeneticComponent.A.pred_column]
        dominance = group[GeneticComponent.D.pred_column]
        total = group[GeneticComponent.AD.pred_column].var()
        var_a = additive.var()
        var_d = dominance.var()
        cov = additive.cov(dominance)
        rows.append(
            {
                "trait": trait,
                "metric": metric,
                "n": len(group),
                "var_A": var_a,
                "var_D": var_d,
                "cov_AD": cov,
                "var_pred_AD": total,
                "pct_var_A": 100 * var_a / total,
                "pct_var_D": 100 * var_d / total,
                "pct_twice_cov_AD": 200 * cov / total,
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
    variance_by_repeat: pd.DataFrame
    variance: pd.DataFrame


def summary_tables(heterosis_paths: Mapping[str, Path]) -> SummaryTables:
    rows = []
    fold_rows = []
    variance_rows = []
    for trait, path in heterosis_paths.items():
        data = pd.read_table(path, dtype={"FID": str, "IID": str, "metric": str})
        for repeat, group in data.groupby("repeat"):
            rows.extend({"repeat": repeat, **row} for row in summary_rows(trait, group))
            variance_rows.extend(
                {"repeat": repeat, **row} for row in variance_components(trait, group)
            )
            for fold, test in group.groupby("fold"):
                fold_rows.extend(
                    {"repeat": repeat, "fold": fold, **row}
                    for row in summary_rows(trait, test)
                )
    estimates = pd.DataFrame(rows)
    variances = pd.DataFrame(variance_rows)
    return SummaryTables(
        by_fold=pd.DataFrame(fold_rows),
        by_repeat=estimates,
        summary=aggregate_repeats(estimates, ["trait", "metric", "component"]),
        variance_by_repeat=variances,
        variance=aggregate_repeats(variances, ["trait", "metric"]),
    )
