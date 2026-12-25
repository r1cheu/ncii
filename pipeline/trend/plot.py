"""Forest plots of commercial approval-year slopes."""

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
from ncii.trends.commercial import MEASURES

TITLES = {
    "phenotype": "Phenotype",
    "GEBV": "GEBV",
    "GEDD": "GEDD",
    "increasing": "Trait-increasing allele\nfrequency",
    "positive": "H$^{+}$ (D > 0)",
    "negative": "H$^{-}$ (D < 0)",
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


PANELS = {
    "WA": (-0.17, "o", plotting.BLUE),
    "TL": (0.17, "s", plotting.RED),
}


def scaled_trends(data: pd.DataFrame) -> pd.DataFrame:
    """Convert estimates and both CI endpoints to the displayed units."""
    subset = data.copy()
    estimates = ["beta_per_decade", "ci_low", "ci_high"]
    divisors = subset["pheno_sd"].where(subset["measure"] == "phenotype", 1.0)
    genetic = subset["measure"].isin(["GEBV", "GEDD"])
    divisors = divisors.mask(genetic, subset["ncii_f1_sd"])
    subset[estimates] = subset[estimates].div(divisors, axis=0)
    return subset


def trend_limits(scaled: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Give each measure a linear axis covering zero and all of its CIs."""
    limits = {}
    locator = MaxNLocator(nbins=10, steps=[1, 2, 5, 10])
    for measure, rows in scaled.groupby("measure"):
        low = min(0.0, rows["ci_low"].min())
        high = max(0.0, rows["ci_high"].max())
        if low == high:
            limits[str(measure)] = (-1.0, 1.0)
        else:
            ticks = locator.tick_values(low, high)
            limits[str(measure)] = (ticks[0], ticks[-1])
    return limits


def plot_column(
    ax: Axes,
    rows: pd.DataFrame,
    traits: list[str],
    limits: tuple[float, float],
    fdr: float,
) -> None:
    ax.axvline(0, lw=0.6, color=plotting.GRAY, zorder=0)
    for panel, (offset, marker, shade) in PANELS.items():
        data = rows.loc[rows.panel == panel]
        points = data.set_index("trait").reindex(traits).reset_index()
        valid = points.dropna(subset=["beta_per_decade"])
        y = valid.index.to_numpy() + offset
        ax.hlines(y, valid["ci_low"], valid["ci_high"], color=shade, lw=0.6)
        filled = valid["p_adj"] < fdr
        if "inference" in valid:
            excludes_zero = (valid["ci_low"] > 0) | (valid["ci_high"] < 0)
            filled = filled.mask(valid["inference"] == "BayesC", excludes_zero)
        ax.scatter(
            valid["beta_per_decade"],
            y,
            marker=marker,
            s=3.6,
            edgecolors=shade,
            facecolors=np.where(filled, shade, "white"),
            linewidths=0.5,
            zorder=3,
        )
    low, high = limits
    ticks = [low, 0, high] if low < 0 < high else np.linspace(low, high, 3)
    ax.set_xticks(ticks, [f"{x:g}".replace("-", "−") for x in ticks])
    pad = (high - low) * 0.04
    ax.set_xlim(low - pad, high + pad)
    ax.set_ylim(len(traits) - 0.4, -0.6)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="x", length=2, width=0.55, pad=2)
    ax.tick_params(axis="y", length=0, pad=5)


def plot_trends(
    data: pd.DataFrame,
    fdr: float,
    output_prefix: Path,
) -> None:
    if "n_pcs" in data and data["n_pcs"].gt(0).any():
        raise ValueError("This summary includes PC adjustment.")
    # Earlier heterozygosity-only summaries have no adjustment flag.
    adjusted = "het_adjusted" not in data or data["het_adjusted"].iloc[0]
    model = "Adjusted for heterozygosity" if adjusted else "Unadjusted"
    caption = f"Change per decade of approval\n{model}"
    headings = [
        (0, 0, "Panel SD"),
        (1, 2, "BayesC (NCII F$_1$ SD)"),
        (3, 3, "Additive QTL (pp)"),
        (4, 5, "Dominance QTL (pp)"),
    ]
    subset = scaled_trends(data)
    traits = subset["trait"].unique().tolist()
    limits = trend_limits(subset)
    with plotting.PLOT_LOCK, mpl.rc_context(STYLE):
        height = 34 + 8 * len(traits)
        fig = Figure(figsize=(183 / 25.4, height / 25.4))
        axes = fig.subplots(1, len(MEASURES), sharey=True)
        fig.subplots_adjust(
            left=39 / 183,
            right=0.98,
            top=1 - 16 / height,
            bottom=18 / height,
            wspace=0.2,
        )
        for col, measure in enumerate(MEASURES):
            rows = subset.loc[subset["measure"] == measure]
            ax = axes[col]
            plot_column(ax, rows, traits, limits[measure], fdr)
            ax.set_title(TITLES[measure], fontsize=6, pad=3)
            ax.text(
                -0.03,
                1.075,
                "abcdef"[col],
                transform=ax.transAxes,
                fontsize=8,
                weight="bold",
            )

        axes[0].set_yticks(range(len(traits)), [TRAITS[t].label for t in traits])
        fig.text(
            0.012,
            1 - 5 / height,
            caption,
            weight="bold",
            va="center",
        )
        for start, end, heading in headings:
            left = axes[start].get_position().x0
            right = axes[end].get_position().x1
            fig.text(
                (left + right) / 2,
                1 - 5 / height,
                heading,
                ha="center",
                va="center",
                weight="bold",
            )

        panel_handles = [
            Line2D([], [], marker=marker, color=shade, ms=3.3, ls="", label=panel)
            for panel, (_, marker, shade) in PANELS.items()
        ]
        interval_label = "95% CI"
        filled_label = f"FDR < {fdr:g}"
        if "inference" in data and data["inference"].eq("BayesC").any():
            interval_label = "95% CI (a, d–f) or 95% CrI (b, c)"
            filled_label += " (a, d–f) or CrI excludes zero (b, c)"
        handles = [
            *panel_handles,
            Line2D([], [], color="black", lw=0.6, label=interval_label),
            Line2D(
                [], [], marker="o", color="black", ms=3.3, ls="", label=filled_label
            ),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncols=len(handles),
            frameon=False,
            bbox_to_anchor=(0.5, 4 / height),
        )
        fig.text(
            0.5,
            2.7 / height,
            "pp, percentage points    Blank cells indicate no estimate",
            ha="center",
            va="center",
        )
        plotting.save_figure(fig, output_prefix)
