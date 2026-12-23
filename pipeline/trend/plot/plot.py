"""Paired WA and TL forest plots of change per decade of parental breeding year."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ncii import plotting
from ncii.traits import TRAITS

COLUMNS = {
    "phenotype": ("Phenotype", None, plotting.GREEN),
    "increasing": ("Trait-increasing allele\nfrequency", "n_additive", plotting.BLUE),
    "positive": ("H$^{+}$ (D > 0)", "n_positive", plotting.ORANGE),
    "negative": ("H$^{-}$ (D < 0)", "n_negative", plotting.ORANGE),
    "gap": ("H$^{+}$ − H$^{-}$", None, plotting.ORANGE),
}

STYLE = mpl.RcParams(
    {
        **plotting.STYLE,
        "font.size": 6,
        "axes.linewidth": 0.55,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.cal": "Arial",
    }
)


def plot_column(
    ax: Axes, points: pd.DataFrame, limit: float, fdr: float, color: str
) -> None:
    valid = points.dropna(subset=["beta_per_decade"])
    ax.axvline(0, lw=0.6, color=plotting.GRAY, zorder=0)
    ax.hlines(valid.index, valid["ci_low"], valid["ci_high"], color, lw=0.7)
    ax.scatter(
        valid["beta_per_decade"],
        valid.index,
        s=10,
        edgecolors=color,
        facecolors=np.where(valid["p_adj"] < fdr, color, "white"),
        linewidths=0.7,
        zorder=3,
    )
    ax.set_xticks([-limit, 0, limit], [f"−{limit:g}", "0", f"{limit:g}"])
    ax.set_xlim(-1.1 * limit, 1.1 * limit)
    ax.set_ylim(len(points) - 0.4, -0.6)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="x", length=2, width=0.55, pad=2)
    ax.tick_params(axis="y", length=0, pad=5)


def plot_trends(
    data: pd.DataFrame, traits: list[str], term: str, fdr: float, output_prefix: Path
) -> None:
    subset = data.loc[(data["term"] == term) & data["trait"].isin(traits)].copy()
    scaled = subset["measure"] == "phenotype"
    estimates = ["beta_per_decade", "ci_low", "ci_high"]
    subset.loc[scaled, estimates] = subset.loc[scaled, estimates].div(
        subset.loc[scaled, "pheno_sd"], axis=0
    )
    with plotting.PLOT_LOCK, mpl.rc_context(STYLE):
        height = 110 if len(traits) <= 8 else 150
        fig = Figure(figsize=(183 / 25.4, height / 25.4))
        axes = fig.subplots(2, len(COLUMNS), sharex="col", sharey=True)
        fig.subplots_adjust(
            left=39 / 183,
            right=0.98,
            top=1 - 16 / height,
            bottom=14 / height,
            wspace=0.43,
            hspace=22 / (height - 52) * 2,
        )
        locator = MaxNLocator(
            nbins=1, min_n_ticks=1, steps=[1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]
        )
        for col, (measure, (title, count, color)) in enumerate(COLUMNS.items()):
            rows = subset.loc[subset["measure"] == measure]
            maximum = rows[["ci_low", "ci_high"]].abs().max().max()
            limit = locator.tick_values(0, maximum)[-1] if pd.notna(maximum) else 1
            for row, population in enumerate(("WA", "TL")):
                points = rows.loc[rows["population"] == population].set_index("trait")
                points = points.reindex(traits).reset_index()
                ax = axes[row, col]
                plot_column(ax, points, limit, fdr, color)
                ax.tick_params(labelbottom=True)
                ax.set_title(
                    title, fontsize=5.5 if measure == "increasing" else 6, pad=3
                )
                if count:
                    ax.annotate(
                        "SNPs",
                        xy=(-0.21, 1),
                        xycoords="axes fraction",
                        xytext=(0, 2.5),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        size=5.5,
                    )
                    for index, n in enumerate(points[count]):
                        ax.text(
                            -0.21,
                            index,
                            f"{n:.0f}",
                            transform=ax.get_yaxis_transform(),
                            ha="center",
                            va="center",
                            size=5.5,
                        )

        for row, (letter, panel) in enumerate((("a", "WA"), ("b", "TL"))):
            first = axes[row, 0]
            first.set_yticks(range(len(traits)), [TRAITS[t].label for t in traits])
            top = first.get_position().y1
            y = top + 11 / height
            fig.text(0.012, y, letter, weight="bold", size=8, va="center")
            fig.text(0.04, y, f"{panel} hybrids", weight="bold", size=7, va="center")
            fig.text(
                0.04,
                top + 4 / height,
                f"{term.capitalize()} breeding year",
                va="center",
            )
            for start, end, heading in (
                (0, 0, "SD per decade"),
                (1, 1, "Additive QTL (pp per decade)"),
                (2, 4, "Dominance QTL heterozygosity (pp per decade)"),
            ):
                left = axes[row, start].get_position().x0
                right = axes[row, end].get_position().x1
                fig.text(
                    (left + right) / 2,
                    y,
                    heading,
                    ha="center",
                    va="center",
                    weight="bold",
                )

        handles = [
            Line2D([], [], color="black", lw=0.7, label="95% CI"),
            Line2D(
                [], [], marker="o", color="black", ms=3.3, ls="", label=f"FDR < {fdr:g}"
            ),
            Line2D(
                [],
                [],
                marker="o",
                color="black",
                ms=3.3,
                mfc="white",
                ls="",
                label=f"FDR ≥ {fdr:g}",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncols=3,
            frameon=False,
            bbox_to_anchor=(0.39, 0),
        )
        fig.text(0.6, 3.3 / height, "pp, percentage points", va="center")
        plotting.save_figure(fig, output_prefix)
