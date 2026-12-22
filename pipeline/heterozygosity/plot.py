from pathlib import Path

import matplotlib as mpl
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ncii.traits import TRAITS
from ncii.trends.plot import legend_handles, plot_estimates

__all__ = ["plot_trends"]

PANELS = {
    "positive": "Positive D (H+)",
    "negative": "Negative D (H−)",
    "gap": "Difference (H+ − H−)",
}


def plot_trends(summary: Path, targets: list[Path]) -> None:
    data = pd.read_table(summary)
    traits = data.drop_duplicates("trait")
    labels = [
        f"{TRAITS[trait].label}   {positive}/{negative}"
        for trait, positive, negative in traits[
            ["trait", "n_positive", "n_negative"]
        ].itertuples(index=False, name=None)
    ]
    with mpl.rc_context(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        fig = Figure(figsize=(183 / 25.4, 165 / 25.4))
        axes = fig.subplots(2, 3, sharex="row", sharey=True)
        fig.subplots_adjust(
            left=0.27, right=0.985, top=0.94, bottom=0.135, wspace=0.15, hspace=0.28
        )
        letters = iter("abcdef")
        for row, term in zip(axes, ("maternal", "paternal"), strict=True):
            subset = data.loc[data["term"] == term]
            row[0].text(
                -0.07,
                1.055,
                f"{term.capitalize()} breeding year",
                transform=row[0].transAxes,
                ha="right",
                weight="bold",
                size=7,
            )
            for ax, (measure, title) in zip(row, PANELS.items(), strict=True):
                points = subset.loc[subset["measure"] == measure].reset_index(drop=True)
                ax.set_yticks(points.index, labels)
                ax.set_ylim(len(points) - 0.4, -0.6)
                ax.text(
                    0.01,
                    1.055,
                    next(letters),
                    transform=ax.transAxes,
                    weight="bold",
                    size=8,
                )
                ax.set_title(title, fontsize=7, pad=9)
                ax.spines[["left", "right", "top"]].set_visible(False)
                ax.tick_params(axis="y", length=0, pad=7)
                ax.tick_params(axis="x", length=2.5, width=0.6)
                ax.axvline(0, color="0.55", lw=0.6, ls="--", zorder=0)
                plot_estimates(ax, points)
        fig.supxlabel(
            "Change in F1 heterozygosity (percentage points per decade)",
            x=0.61,
            y=0.064,
            fontsize=7,
        )
        handles = legend_handles()
        handles.append(
            Line2D([], [], ls="", label="QTL counts (+/−) after trait names")
        )
        fig.legend(
            handles=handles,
            loc="lower center",
            ncols=len(handles),
            handlelength=1.2,
            handletextpad=0.5,
            columnspacing=1.1,
            frameon=False,
        )
        for path in targets:
            fig.savefig(path, dpi=300)
