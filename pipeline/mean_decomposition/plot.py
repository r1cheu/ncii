from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from doit.tools import create_folder
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator
from matplotlib.transforms import ScaledTranslation

from ncii import plotting
from ncii.heterosis import (
    GeneticComponent,
    HeterosisMetric,
    density_curve,
    observed_percentages,
)
from ncii.traits import GROUP_TITLES, TRAITS

__all__ = ["heterosis_decomposition"]

PALETTE: dict[str, str] = {
    "additive": plotting.BLUE,
    "dominance": plotting.ORANGE,
    "net": plotting.TEAL,
    "density": plotting.GRAY,
    "interval_95": plotting.LIGHT_BLUE,
    "interval_80": plotting.MID_BLUE,
    "interval_50": plotting.BLUE,
    "spine": "#333333",
}


METRIC_LABELS: dict[HeterosisMetric, str] = {
    HeterosisMetric.BPH: "BPH",
    HeterosisMetric.MPH: "MPH",
    HeterosisMetric.BFH: "BFH (paternal)",
}

PANEL_A_BOUNDS: tuple[float, float] = (-80.0, 180.0)


STYLE = mpl.RcParams(
    {
        **plotting.STYLE,
        "font.size": 5.5,
        "axes.linewidth": 0.5,
        "axes.labelsize": 6,
        "axes.labelpad": 3,
        "xtick.major.size": 2.2,
        "xtick.major.width": 0.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 3,
    }
)


def format_panel_axis(
    axis: Axes,
    letter: str,
    title: str,
    xlabel: str,
    legend_handles: list[Any],
) -> None:
    axis.set_xlabel(xlabel)
    for x, label, size in ((0, letter, 8), (10, title, 6.5)):
        axis.annotate(
            label,
            (0, 1),
            xycoords="axes fraction",
            xytext=(x, 14),
            textcoords="offset points",
            fontsize=size,
            fontweight="bold",
        )
    axis.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(0, 1),
        bbox_transform=axis.transAxes
        + ScaledTranslation(0, 5 / 72, axis.figure.dpi_scale_trans),
        frameon=False,
        borderaxespad=0,
        borderpad=0,
        ncol=len(legend_handles),
        fontsize=5,
        columnspacing=0.70,
        handlelength=1.0,
        handletextpad=0.35,
    )
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(PALETTE["spine"])
    axis.tick_params(axis="y", length=0)
    axis.set_axisbelow(True)


def draw_distribution_panel(
    axis: Axes,
    relative_by_trait: Mapping[str, np.ndarray],
    metric: HeterosisMetric,
    y_positions: list[int],
) -> None:
    q025_values: list[float] = []
    q975_values: list[float] = []

    for rel_pct in relative_by_trait.values():
        if len(rel_pct) >= 2:
            low, high = np.percentile(rel_pct, [2.5, 97.5])
            if low >= PANEL_A_BOUNDS[0]:
                q025_values.append(float(low))
            if high <= PANEL_A_BOUNDS[1]:
                q975_values.append(float(high))

    raw_min = min(q025_values, default=-40.0)
    raw_max = max(q975_values, default=100.0)
    x_min = max(
        PANEL_A_BOUNDS[0], float(np.floor((min(raw_min, -10.0) - 6.0) / 10.0) * 10.0)
    )
    x_max = min(
        PANEL_A_BOUNDS[1], float(np.ceil((max(raw_max, 20.0) + 6.0) / 10.0) * 10.0)
    )

    density_height = 0.60
    interval_height = 0.22
    axis.axvline(0.0, color="#777777", linewidth=0.45, linestyle=(0, (3, 2)), zorder=1)

    for y_center, rel_pct in zip(y_positions, relative_by_trait.values(), strict=True):
        if len(rel_pct) < 2:
            continue

        y_base = y_center - 0.25
        q025, q10, q25, median, q75, q90, q975 = np.percentile(
            rel_pct, [2.5, 10, 25, 50, 75, 90, 97.5]
        )
        curve = density_curve(rel_pct, x_min, x_max)
        if curve is not None:
            x_grid, density = curve
            axis.fill_between(
                x_grid,
                y_base,
                y_base + density * density_height,
                color=PALETTE["density"],
                alpha=0.84,
                linewidth=0,
                zorder=2,
            )

        for lower, upper, color, zorder in (
            (q025, q975, PALETTE["interval_95"], 3),
            (q10, q90, PALETTE["interval_80"], 4),
            (q25, q75, PALETTE["interval_50"], 5),
        ):
            left_edge = float(max(lower, x_min))
            right_edge = float(min(upper, x_max))
            if right_edge > left_edge:
                axis.add_patch(
                    mpatches.Rectangle(
                        (left_edge, y_base),
                        right_edge - left_edge,
                        interval_height,
                        facecolor=color,
                        edgecolor="none",
                        zorder=zorder,
                    )
                )

        axis.scatter(
            [float(np.clip(median, x_min, x_max))],
            [y_base + interval_height * 0.5],
            color="black",
            edgecolors="white",
            linewidths=0.35,
            s=6,
            zorder=6,
        )

    axis.set_xlim(x_min, x_max)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    metric_label = METRIC_LABELS[metric]
    format_panel_axis(
        axis,
        "a",
        f"Observed {metric} distribution",
        f"Relative {metric_label} (%)",
        [
            mpatches.Patch(facecolor=PALETTE["density"], alpha=0.84, label="Density"),
            mpatches.Patch(facecolor=PALETTE["interval_95"], label="95%"),
            mpatches.Patch(facecolor=PALETTE["interval_80"], label="80%"),
            mpatches.Patch(facecolor=PALETTE["interval_50"], label="50%"),
            mlines.Line2D(
                [],
                [],
                color="#111111",
                marker="o",
                linestyle="None",
                markersize=2.4,
                label="Median",
            ),
        ],
    )


def draw_interval(
    axis: Axes,
    y: np.ndarray,
    table: pd.DataFrame,
    column: str,
) -> None:
    """Draw capped 95% credible intervals."""
    low = table[f"{column}_cri_low"].to_numpy()
    high = table[f"{column}_cri_high"].to_numpy()
    style: dict[str, Any] = dict(color="black", linewidth=0.5, zorder=3)
    axis.hlines(y, low, high, **style)
    for x in (low, high):
        axis.vlines(x, y - 0.055, y + 0.055, **style)


def draw_mean_panel(
    axis: Axes,
    means: pd.DataFrame,
    traits: Sequence[str],
    metric: HeterosisMetric,
    y_positions: list[int],
) -> None:
    def component_rows(component: GeneticComponent) -> pd.DataFrame:
        rows = means[means["component"] == component]
        return rows.set_index("trait").loc[list(traits)]

    additive = component_rows(GeneticComponent.A)
    dominance = component_rows(GeneticComponent.D)
    total = component_rows(GeneticComponent.AD)
    start_d = additive["pct_ref"].to_numpy()
    y = np.asarray(y_positions)
    offset = 0.21
    height = 0.17
    edge = offset + height / 2
    axis.axvline(0, color=PALETTE["spine"], linewidth=0.45, zorder=1)
    axis.vlines(
        start_d, y - edge, y + edge, color=PALETTE["spine"], linewidth=0.4, zorder=2.5
    )
    bars_a = axis.barh(
        y + offset,
        start_d,
        height=height,
        color=PALETTE["additive"],
        linewidth=0,
        label="A",
        zorder=2,
    )
    bars_d = axis.barh(
        y - offset,
        dominance["pct_ref"],
        left=start_d,
        height=height,
        color=PALETTE["dominance"],
        linewidth=0,
        label="D",
        zorder=2,
    )
    draw_interval(axis, y, total, "pct_ref")
    measured = axis.scatter(
        total["obs_pct"],
        y,
        marker="o",
        s=9,
        facecolor="white",
        edgecolor="black",
        linewidth=0.55,
        label="Observed",
        zorder=4,
    )
    predicted = axis.scatter(
        total["pct_ref"],
        y,
        marker="D",
        s=8,
        facecolor=PALETTE["net"],
        edgecolor="white",
        linewidth=0.3,
        label="A + D",
        zorder=5,
    )
    axis.use_sticky_edges = False
    axis.margins(x=0.07)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    reference = {
        HeterosisMetric.BPH: "better-parent",
        HeterosisMetric.MPH: "mid-parent",
        HeterosisMetric.BFH: "paternal",
    }[metric]
    format_panel_axis(
        axis,
        "b",
        "Mean decomposition (95% credible interval for A + D)",
        f"Difference (% of {reference} mean)",
        [bars_a, bars_d, predicted, measured],
    )


def draw_prediction_panel(
    axis: Axes,
    metric_summary: pd.DataFrame,
    traits: Sequence[str],
    y_positions: list[int],
) -> None:
    # Points and bars show mean ± 1 SD across complete maternal CV repeats.
    correlations = metric_summary.set_index("trait").loc[list(traits)]
    axis.xaxis.set_major_locator(MultipleLocator(0.2))
    axis.axvline(0, color="#606060", linewidth=0.45, zorder=1)

    models = [
        ("corr_A_only", "A-only", 0.15, "additive", "o", 2.5),
        ("corr_AD", "A + D", -0.15, "net", "D", 2.2),
    ]
    handles = []
    y = np.asarray(y_positions)
    for column, label, offset, key, marker, size in models:
        points = axis.errorbar(
            correlations[column].to_numpy(),
            y + offset,
            xerr=correlations[f"{column}_sd"].to_numpy(),
            fmt=marker,
            linestyle="none",
            markersize=size,
            markeredgewidth=0.5,
            elinewidth=0.6,
            capsize=1.2,
            color=PALETTE[key],
            label=label,
            zorder=3,
        )
        handles.append(points)

    low, high = axis.dataLim.intervalx
    axis.set_xlim(min(-0.10, low - 0.05), max(0.85, high + 0.05))
    format_panel_axis(
        axis, "c", "Predictive ability", "Pearson correlation (r)", handles
    )


def draw_variance_panel(
    axis: Axes,
    variance: pd.DataFrame,
    metric: HeterosisMetric,
    y_positions: list[int],
) -> None:
    axis.axvline(0, color=PALETTE["spine"], linewidth=0.45, zorder=1)
    axis.axvline(100, color="#858585", linewidth=0.4, linestyle=(0, (3, 2)), zorder=1)
    components = [
        ("pct_var_A", "Var(A)", PALETTE["additive"], 0.23),
        ("pct_var_D", "Var(D)", PALETTE["dominance"], 0.0),
        ("pct_var_AD", "Var(A + D)", PALETTE["net"], -0.23),
    ]
    handles = []
    for column, label, color, offset in components:
        y = np.asarray(y_positions) + offset
        bars = axis.barh(
            y,
            variance[column],
            height=0.17,
            color=color,
            linewidth=0,
            label=label,
            zorder=2,
        )
        draw_interval(axis, y, variance, column)
        handles.append(bars)
    axis.use_sticky_edges = False
    axis.margins(x=0.07)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    format_panel_axis(
        axis,
        "d",
        "Variance decomposition (95% credible intervals)",
        f"Contribution to observed {metric} variance (%)",
        handles,
    )


def heterosis_decomposition(
    summary_path: Path | str,
    mean_path: Path | str,
    variance_path: Path | str,
    heterosis_paths: Mapping[str, Path | str],
    traits: Sequence[str],
    metric: HeterosisMetric,
    output_prefix: Path | str,
    group: str,
) -> dict[str, Any]:
    """Show posterior decompositions alongside observed heterosis and CV accuracy."""
    summary_file = Path(summary_path)
    trait_files = {trait: Path(heterosis_paths[trait]) for trait in traits}
    out = Path(output_prefix)
    group_title = GROUP_TITLES[group]

    def run() -> None:
        summary_df = pd.read_table(summary_file, dtype={"trait": str, "metric": str})
        metric_summary = summary_df[
            (summary_df["metric"] == metric) & summary_df["trait"].isin(traits)
        ]
        # Test sets with only paternal references have BFH but no BPH or MPH.
        if metric_summary.empty:
            return
        means = pd.read_table(mean_path)
        means = means[means["metric"] == metric]
        variance = pd.read_table(variance_path)
        variance = (
            variance[variance["metric"] == metric].set_index("trait").loc[list(traits)]
        )
        relative_by_trait = {
            trait: observed_percentages(path, metric)
            for trait, path in trait_files.items()
        }

        y_positions = list(range(len(traits) - 1, -1, -1))
        labels = [TRAITS[trait].label for trait in traits]
        abbreviations = [TRAITS[trait].abbreviation for trait in traits]
        # Dimensions in points, laid out for a 183 mm double-column figure.
        width = 183 / 25.4 * 72
        panel_height = 23 * len(traits)
        height = 2 * panel_height + 106
        with plotting.PLOT_LOCK, mpl.rc_context(STYLE):
            figure = Figure(figsize=(width / 72, height / 72))
            panels = figure.subplots(2, 2)
            figure.subplots_adjust(
                wspace=0.16,
                hspace=53 / panel_height,
                left=91 / width,
                right=1 - 8 / width,
                top=1 - 26 / height,
                bottom=27 / height,
            )
            (panel_distribution, panel_mean), (panel_prediction, panel_variance) = (
                panels
            )
            for panel in (panel_mean, panel_prediction, panel_variance):
                for row in y_positions[:-1]:
                    panel.axhline(
                        row - 0.5, color=plotting.GRAY, linewidth=0.3, zorder=0
                    )
            for panel in (panel_distribution, panel_prediction):
                panel.set_ylim(-0.55, len(traits) - 0.45)
                panel.set_yticks(y_positions, labels, fontsize=5.5)
                panel.annotate(
                    group_title,
                    (0, 1),
                    xycoords="axes fraction",
                    xytext=(-3, 5),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=5.5,
                    fontweight="bold",
                )
            for panel in (panel_mean, panel_variance):
                panel.set_ylim(-0.55, len(traits) - 0.45)
                panel.set_yticks(y_positions, abbreviations, fontsize=5.5)

            draw_distribution_panel(
                panel_distribution, relative_by_trait, metric, y_positions
            )
            draw_mean_panel(panel_mean, means, traits, metric, y_positions)
            draw_prediction_panel(panel_prediction, metric_summary, traits, y_positions)
            draw_variance_panel(panel_variance, variance, metric, y_positions)
            plotting.save_figure(figure, out)

    return {
        "file_dep": [
            Path(__file__),
            Path(plotting.__file__),
            summary_file,
            Path(mean_path),
            Path(variance_path),
            *trait_files.values(),
        ],
        "targets": plotting.figure_paths(out),
        "actions": [
            (create_folder, [out.parent]),
            run,
        ],
        "clean": True,
    }
