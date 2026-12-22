import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from doit.tools import create_folder
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator
from matplotlib.transforms import ScaledTranslation

from ncii.heterosis import (
    GeneticComponent,
    HeterosisMetric,
    density_curve,
    observed_percentages,
)
from ncii.traits import GROUP_TITLES, TRAITS

__all__ = ["heterosis_decomposition"]

FORMATS: tuple[str, ...] = ("pdf", "svg", "png")
PLOT_LOCK = threading.Lock()

PALETTE: dict[str, str] = {
    "additive": "#2878B5",
    "dominance": "#DB692D",
    "covariance": "#72559B",
    "net": "#171717",
    "density": "#D6DADD",
    "interval_95": "#C4E3DD",
    "interval_80": "#7CC1B5",
    "interval_50": "#32998A",
    "text": "#171717",
    "spine": "#333333",
}


METRIC_LABELS: dict[HeterosisMetric, str] = {
    HeterosisMetric.BPH: "BPH",
    HeterosisMetric.MPH: "MPH",
    HeterosisMetric.BFH: "BFH (paternal)",
}

PANEL_A_BOUNDS: tuple[float, float] = (-80.0, 180.0)


def configure_mpl() -> None:
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 5.5,
            "axes.linewidth": 0.5,
            "axes.labelsize": 6,
            "axes.labelpad": 3,
            "text.color": PALETTE["text"],
            "axes.labelcolor": PALETTE["text"],
            "xtick.major.size": 2.2,
            "xtick.major.width": 0.5,
            "xtick.major.pad": 2,
            "ytick.major.pad": 3,
        }
    )


def save_figure(figure: Figure, out_prefix: Path, dpi: int = 600) -> None:
    for fmt in FORMATS:
        path = Path(f"{out_prefix}.{fmt}")
        if fmt == "png":
            figure.savefig(path, dpi=dpi)
        else:
            figure.savefig(path)
    plt.close(figure)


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

        for lower, upper, color, alpha, zorder in (
            (q025, q975, PALETTE["interval_95"], 0.92, 3),
            (q10, q90, PALETTE["interval_80"], 0.94, 4),
            (q25, q75, PALETTE["interval_50"], 0.96, 5),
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
                        alpha=alpha,
                        zorder=zorder,
                    )
                )

        axis.scatter(
            [float(np.clip(median, x_min, x_max))],
            [y_base + interval_height * 0.5],
            color="#111111",
            edgecolors="none",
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


def draw_mean_panel(
    axis: Axes,
    metric_summary: pd.DataFrame,
    traits: Sequence[str],
    metric: HeterosisMetric,
    y_positions: list[int],
) -> None:
    # Each repeat scales all contrasts by the same observed reference mean.
    percentages = metric_summary.pivot(
        index="trait", columns="component", values="pred_pct"
    ).loc[list(traits)]
    observed = metric_summary[
        metric_summary["component"] == GeneticComponent.AD
    ].set_index("trait")
    additive = percentages[GeneticComponent.A].to_numpy()
    dominance = percentages[GeneticComponent.D].to_numpy()
    net = percentages[GeneticComponent.AD].to_numpy()
    obs = observed.loc[list(traits), "obs_pct"].to_numpy()

    y = np.asarray(y_positions)
    bar_height = 0.17
    middle_height = 0.19
    bar_offset = (middle_height + bar_height) / 2
    axis.axvline(0, color=PALETTE["spine"], linewidth=0.45, zorder=1)
    outer_edge = bar_offset + bar_height / 2
    axis.vlines(
        additive,
        y - outer_edge,
        y + outer_edge,
        color=PALETTE["spine"],
        linewidth=0.4,
        zorder=2.5,
    )
    bars_a = axis.barh(
        y + bar_offset,
        additive,
        height=bar_height,
        color=PALETTE["additive"],
        linewidth=0,
        zorder=2,
        label="A",
    )
    bars_d = axis.barh(
        y - bar_offset,
        dominance,
        left=additive,
        height=bar_height,
        color=PALETTE["dominance"],
        linewidth=0,
        zorder=2,
        label="D",
    )

    # Match the bars in print units, including the circle stroke and diamond tips.
    panel_height_pt = axis.bbox.height * 72 / axis.figure.dpi
    marker_height = bar_height * panel_height_pt / np.ptp(axis.get_ylim())
    circle_stroke = 0.4
    measured = axis.scatter(
        obs,
        y,
        marker="o",
        s=(marker_height - circle_stroke) ** 2,
        facecolors="white",
        edgecolors=PALETTE["net"],
        linewidths=circle_stroke,
        zorder=3,
        label="Observed",
    )
    predicted = axis.scatter(
        net,
        y,
        marker="D",
        s=marker_height**2 / 2,
        color=PALETTE["net"],
        edgecolors="none",
        path_effects=[path_effects.withStroke(linewidth=0.45, foreground="white")],
        zorder=4,
        label="Predicted",
    )
    axis.use_sticky_edges = False
    axis.margins(x=0.07)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    reference = {
        HeterosisMetric.BPH: "better-parent",
        HeterosisMetric.MPH: "mid-parent",
        HeterosisMetric.BFH: "paternal",
    }[metric]
    format_panel_axis(
        axis,
        "b",
        "Mean decomposition",
        f"Difference (% of {reference} mean)",
        [bars_a, bars_d, predicted, measured],
    )


def draw_prediction_panel(
    axis: Axes,
    metric_summary: pd.DataFrame,
    traits: Sequence[str],
    y_positions: list[int],
) -> None:
    # Each correlation is the mean of the out-of-fold correlations across repeats.
    correlations = metric_summary.pivot(
        index="trait", columns="component", values="corr"
    ).loc[list(traits)]
    axis.set_xlim(
        min(-0.10, correlations.min().min() - 0.05),
        max(0.85, correlations.max().max() + 0.05),
    )
    axis.xaxis.set_major_locator(MultipleLocator(0.2))
    axis.axvline(0, color="#606060", linewidth=0.45, zorder=1)

    components = [
        (GeneticComponent.A, 0.23, "additive", "o", 9),
        (GeneticComponent.D, 0.0, "dominance", "s", 9),
        (GeneticComponent.AD, -0.23, "net", "D", 7),
    ]
    handles = []
    y = np.asarray(y_positions)
    for component, offset, key, marker, size in components:
        values = correlations[component].to_numpy()
        axis.hlines(y + offset, 0, values, color=PALETTE[key], linewidth=0.6, zorder=2)
        points = axis.scatter(
            values,
            y + offset,
            marker=marker,
            s=size,
            color=PALETTE[key],
            edgecolors="none",
            label=str(component),
            zorder=3,
        )
        handles.append(points)

    format_panel_axis(
        axis, "c", "Predictive ability", "Pearson correlation (r)", handles
    )


def draw_variance_panel(
    axis: Axes,
    percentages: np.ndarray,
    metric: HeterosisMetric,
    y_positions: list[int],
) -> None:
    # Leave 10 percentage points beyond the most negative bar or the zero line.
    axis.set_xlim(min(0, percentages.min()) - 10, max(125, percentages.max() + 5))
    axis.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    axis.axvline(0, color=PALETTE["spine"], linewidth=0.45, zorder=1)
    axis.axvline(100, color="#858585", linewidth=0.4, linestyle=(0, (3, 2)), zorder=1)
    components = [
        ("Var(A)", "additive", 0.22),
        ("Var(D)", "dominance", 0.0),
        ("2Cov(A, D)", "covariance", -0.22),
    ]
    handles = []
    y = np.asarray(y_positions)
    for (label, key, offset), values in zip(components, percentages.T, strict=True):
        bars = axis.barh(
            y + offset,
            values,
            height=0.17,
            color=PALETTE[key],
            linewidth=0,
            label=label,
            zorder=2,
        )
        handles.append(bars)
    format_panel_axis(
        axis,
        "d",
        f"Variance of predicted {metric}",
        "Component (% of predicted variance)",
        handles,
    )


def heterosis_decomposition(
    summary_path: Path | str,
    variance_path: Path | str,
    heterosis_paths: Mapping[str, Path | str],
    traits: Sequence[str],
    metric: HeterosisMetric,
    output_prefix: Path | str,
    group: str,
) -> dict[str, Any]:
    """Plot observed heterosis, mean components, prediction and predicted variance."""
    summary_file = Path(summary_path)
    trait_files = {trait: Path(heterosis_paths[trait]) for trait in traits}
    out = Path(output_prefix)
    group_title = GROUP_TITLES[group]

    def run() -> None:
        summary_df = pd.read_table(
            summary_file, dtype={"trait": str, "metric": str, "component": str}
        )
        metric_summary = summary_df[
            (summary_df["metric"] == metric) & summary_df["trait"].isin(traits)
        ]
        # Test sets with only paternal references have BFH but no BPH or MPH.
        if metric_summary.empty:
            return
        variance = pd.read_table(variance_path)
        percentages = (
            variance[variance["metric"] == metric]
            .set_index("trait")
            .loc[list(traits), ["pct_var_A", "pct_var_D", "pct_twice_cov_AD"]]
            .to_numpy()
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
        panel_height = 20 * len(traits)
        height = 2 * panel_height + 106
        with PLOT_LOCK, plt.rc_context():
            configure_mpl()
            figure, panels = plt.subplots(
                2, 2, figsize=(width / 72, height / 72), facecolor="white"
            )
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
                    panel.axhline(row - 0.5, color="#D1D5D8", linewidth=0.3, zorder=0)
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
            draw_mean_panel(panel_mean, metric_summary, traits, metric, y_positions)
            draw_prediction_panel(panel_prediction, metric_summary, traits, y_positions)
            draw_variance_panel(panel_variance, percentages, metric, y_positions)
            save_figure(figure, out)

    return {
        "file_dep": [summary_file, Path(variance_path), *trait_files.values()],
        "targets": [Path(f"{out}.{fmt}") for fmt in FORMATS],
        "actions": [
            (create_folder, [out.parent]),
            run,
        ],
        "clean": True,
    }
