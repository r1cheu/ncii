from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ncii.traits import TRAITS
from ncii.trends.plot import legend_handles, plot_estimates

__all__ = ["plot_trends"]


def plot_trends(summary: Path, targets: list[Path]) -> None:
    data = pd.read_table(summary)
    columns = ["beta_per_decade", "ci_low", "ci_high"]
    data[columns] = data[columns].div(data["pheno_sd"], axis=0)
    with mpl.rc_context(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        fig = Figure(figsize=(183 / 25.4, 112 / 25.4))
        axes = fig.subplots(1, 2, sharex=True, sharey=True)
        fig.subplots_adjust(left=0.225, right=0.985, top=0.92, bottom=0.19, wspace=0.12)
        for ax, letter, term in zip(axes, "ab", ["maternal", "paternal"], strict=True):
            points = data.loc[data["term"] == term].reset_index(drop=True)
            y = np.arange(len(points))
            ax.text(
                -0.045, 1.035, letter, transform=ax.transAxes, weight="bold", size=8
            )
            ax.set_title(f"{term.capitalize()} breeding year", fontsize=7, pad=8)
            ax.set_yticks(y, [TRAITS[t].label for t in points["trait"]])
            ax.set_ylim(len(points) - 0.4, -0.6)
            ax.spines[["left", "right", "top"]].set_visible(False)
            ax.tick_params(axis="y", length=0, pad=6)
            ax.tick_params(axis="x", length=2.5, width=0.6)
            ax.axvline(0, lw=0.6, color="0.55", ls="--", zorder=0)
            plot_estimates(ax, points)

        fig.supxlabel(
            "Change in F1 phenotype (phenotypic SD per decade)",
            x=0.605,
            y=0.092,
            fontsize=7,
        )
        handles = legend_handles()
        fig.legend(
            handles=handles,
            loc="lower center",
            ncols=len(handles),
            handlelength=1.2,
            handletextpad=0.5,
            frameon=False,
        )
        for path in targets:
            fig.savefig(path, dpi=300)
