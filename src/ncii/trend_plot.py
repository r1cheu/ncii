"""Trait colours, markers and confidence intervals shared by trend figures."""

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from ncii.traits import GROUP_TITLES

__all__ = ["plot_estimates", "legend_handles"]

GROUPS = {
    "yield": (GROUP_TITLES["yield"], "#C95000", "o"),
    "morph": (GROUP_TITLES["morph"], "#0072B2", "D"),
}


def plot_estimates(ax: Axes, points: pd.DataFrame) -> None:
    """Use the original row positions to leave unavailable estimates blank."""
    valid = points.dropna(subset=["beta_per_decade"])
    for group, rows in valid.groupby("group", sort=False):
        _, color, marker = GROUPS[str(group)]
        ax.hlines(rows.index, rows["ci_low"], rows["ci_high"], color, lw=0.85)
        ax.scatter(
            rows["beta_per_decade"],
            rows.index,
            s=12,
            marker=marker,
            edgecolors=color,
            facecolors=np.where(rows["p_adj"] < 0.05, color, "white"),
            linewidths=0.8,
            zorder=3,
        )


def legend_handles() -> list[Line2D]:
    return [
        *[
            Line2D([], [], marker=marker, color=color, label=label, ls="", ms=4)
            for label, color, marker in GROUPS.values()
        ],
        Line2D([], [], color="black", lw=0.85, label="95% CI"),
        Line2D([], [], color="black", marker="o", ls="", ms=4, label="FDR < 0.05"),
        Line2D(
            [],
            [],
            color="black",
            marker="o",
            ls="",
            ms=4,
            mfc="white",
            label="FDR ≥ 0.05",
        ),
    ]
