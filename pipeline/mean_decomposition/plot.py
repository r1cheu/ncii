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
from scipy.stats import gaussian_kde

from ncii.heterosis import GeneticComponent, HeterosisMetric

FORMATS: tuple[str, ...] = ("pdf", "svg", "png")
_PLOT_LOCK = threading.Lock()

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

TRAIT_SHORT_LABELS: dict[str, str] = {
    "YieldPerPlant": "Yield per plant (YD)",
    "FullGrainNumber": "Full grain no. (FGN)",
    "FullGrainNumberPerPanicle": "Full grain / panicle (FGNP)",
    "TotalGrainNumber": "Total grain no. (TGN)",
    "TotalGrainNumberPerPanicle": "Total grain / panicle (TGNP)",
    "SeedSettingRate": "Seed setting rate (SSR)",
    "PanicleNumber": "Panicle no. (PN)",
    "PlantHeight": "Plant height (PH)",
    "PanicleLength": "Panicle length (PL)",
    "PanicleNeckLength": "Panicle neck length (PNL)",
    "FlagLeafLength": "Flag leaf length (FLL)",
    "FlagLeafWidth": "Flag leaf width (FLW)",
    "StrawWeight": "Straw weight (SW)",
    "GrainToStrawRatio": "Grain-to-straw ratio (GSR)",
    "GrainShape": "Grain shape (GS)",
    "HeadingDate": "Heading date (HD)",
}

GROUP_TITLES: dict[str, str] = {
    "yield": "Yield-related traits",
    "morph": "Morphological traits",
}

METRIC_LABELS: dict[HeterosisMetric, str] = {
    HeterosisMetric.BPH: "BPH",
    HeterosisMetric.MPH: "MPH",
    HeterosisMetric.BFH: "BFH (paternal)",
}

_PANEL_A_BOUNDS: tuple[float, float] = (-80.0, 180.0)


def _configure_mpl() -> None:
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


def _save_figure(figure: Figure, out_prefix: Path, dpi: int = 600) -> None:
    for fmt in FORMATS:
        path = Path(f"{out_prefix}.{fmt}")
        if fmt == "png":
            figure.savefig(path, dpi=dpi)
        else:
            figure.savefig(path)
    plt.close(figure)


def _format_panel_axis(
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


def _draw_distribution_panel(
    axis: Axes,
    data_by_trait: Mapping[str, pd.DataFrame],
    metric: HeterosisMetric,
    y_positions: list[int],
) -> None:
    relative_by_trait: dict[str, np.ndarray] = {}
    q025_values: list[float] = []
    q975_values: list[float] = []

    for trait, df in data_by_trait.items():
        sub = df[df["obs_ref"] != 0.0]
        rel_pct = (sub["obs"] / sub["obs_ref"] * 100.0).to_numpy(dtype=np.float64)
        relative_by_trait[trait] = rel_pct
        if len(rel_pct) >= 2:
            low, high = np.percentile(rel_pct, [2.5, 97.5])
            if low >= _PANEL_A_BOUNDS[0]:
                q025_values.append(float(low))
            if high <= _PANEL_A_BOUNDS[1]:
                q975_values.append(float(high))

    raw_min = min(q025_values, default=-40.0)
    raw_max = max(q975_values, default=100.0)
    x_min = max(
        _PANEL_A_BOUNDS[0], float(np.floor((min(raw_min, -10.0) - 6.0) / 10.0) * 10.0)
    )
    x_max = min(
        _PANEL_A_BOUNDS[1], float(np.ceil((max(raw_max, 20.0) + 6.0) / 10.0) * 10.0)
    )

    density_height = 0.60
    interval_height = 0.22
    axis.axvline(0.0, color="#777777", linewidth=0.45, linestyle=(0, (3, 2)), zorder=1)

    for y_center, rel_pct in zip(y_positions, relative_by_trait.values(), strict=True):
        if len(rel_pct) < 2:
            continue

        y_base = y_center - 0.25
        (
            percentile_1,
            quantile_025,
            quantile_10,
            quantile_25,
            median,
            quantile_75,
            quantile_90,
            quantile_975,
            percentile_99,
        ) = np.percentile(rel_pct, [1, 2.5, 10, 25, 50, 75, 90, 97.5, 99])

        percentile_2, percentile_98 = np.percentile(rel_pct, [2, 98])
        kde_low = max(float(percentile_2), x_min - 20.0)
        kde_high = min(float(percentile_98), x_max + 20.0)
        trimmed = rel_pct[(rel_pct >= kde_low) & (rel_pct <= kde_high)]

        if len(trimmed) >= 5 and float(np.std(trimmed)) > 0.0:
            x_grid = np.linspace(
                max(x_min, min(float(percentile_1), float(quantile_025) - 4.0)),
                min(x_max, max(float(percentile_99), float(quantile_975) + 4.0)),
                300,
            )
            density = gaussian_kde(trimmed, bw_method="scott")(x_grid)
            max_density = float(density.max())
            if max_density > 0.0:
                density /= max_density
                visible = np.flatnonzero(density >= 0.012)
                x_grid = x_grid[visible[0] : visible[-1] + 1]
                density = density[visible[0] : visible[-1] + 1]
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
            (quantile_025, quantile_975, PALETTE["interval_95"], 0.92, 3),
            (quantile_10, quantile_90, PALETTE["interval_80"], 0.94, 4),
            (quantile_25, quantile_75, PALETTE["interval_50"], 0.96, 5),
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
    _format_panel_axis(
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


def _draw_mean_panel(
    axis: Axes,
    metric_summary: pd.DataFrame,
    traits: Sequence[str],
    metric: HeterosisMetric,
    y_positions: list[int],
) -> None:
    # Scale the mean contrasts together so A + D remains the predicted mean.
    means = metric_summary.pivot(index="trait", columns="component", values="pred_mean")
    observed = metric_summary[
        metric_summary["component"] == GeneticComponent.AD
    ].set_index("trait")
    means["Obs"] = observed["obs_mean"]
    percentages = means.div(observed["obs_ref_mean"], axis=0).loc[list(traits)] * 100
    additive = percentages[GeneticComponent.A].to_numpy()
    dominance = percentages[GeneticComponent.D].to_numpy()
    net = percentages[GeneticComponent.AD].to_numpy()
    obs = percentages["Obs"].to_numpy()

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
    _format_panel_axis(
        axis,
        "b",
        "Mean decomposition",
        f"Difference (% of {reference} mean)",
        [bars_a, bars_d, predicted, measured],
    )


def _draw_prediction_panel(
    axis: Axes,
    metric_summary: pd.DataFrame,
    traits: Sequence[str],
    y_positions: list[int],
) -> None:
    # Use the original test predictions for all three correlations, including A+D.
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

    _format_panel_axis(
        axis, "c", "Predictive ability", "Pearson correlation (r)", handles
    )


def _variance_percentages(data: pd.DataFrame) -> np.ndarray:
    # Across hybrids, Var(A+D) = Var(A) + Var(D) + 2 Cov(A,D).
    additive = data[GeneticComponent.A.pred_column]
    dominance = data[GeneticComponent.D.pred_column]
    total = data[GeneticComponent.AD.pred_column].var()
    terms = np.array([additive.var(), dominance.var(), 2 * additive.cov(dominance)])
    return 100 * terms / total


def _draw_variance_panel(
    axis: Axes,
    data_by_trait: Mapping[str, pd.DataFrame],
    metric: HeterosisMetric,
    y_positions: list[int],
) -> None:
    percentages = np.stack([_variance_percentages(df) for df in data_by_trait.values()])
    # A negative covariance can put either variance above 100%.
    axis.set_xlim(min(-100, percentages.min() - 5), max(125, percentages.max() + 5))
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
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
    _format_panel_axis(
        axis,
        "d",
        f"Variance of predicted {metric}",
        "Component (% of predicted variance)",
        handles,
    )


def heterosis_decomposition(
    summary_path: Path | str,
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

    def _run() -> None:
        summary_df = pd.read_table(
            summary_file, dtype={"trait": str, "metric": str, "component": str}
        )
        metric_summary = summary_df[
            (summary_df["metric"] == metric) & summary_df["trait"].isin(traits)
        ]
        # Test sets with only paternal references have BFH but no BPH or MPH.
        if metric_summary.empty:
            return
        data_by_trait = {}
        for trait, path in trait_files.items():
            data = pd.read_table(path)
            data_by_trait[trait] = data[data["metric"] == metric]

        y_positions = list(range(len(traits) - 1, -1, -1))
        labels = [TRAIT_SHORT_LABELS[trait] for trait in traits]
        abbreviations = [label.rsplit("(", 1)[1].removesuffix(")") for label in labels]
        # Dimensions in points, laid out for a 183 mm double-column figure.
        width = 183 / 25.4 * 72
        panel_height = 20 * len(traits)
        height = 2 * panel_height + 106
        with _PLOT_LOCK, plt.rc_context():
            _configure_mpl()
            figure, panels = plt.subplots(
                2, 2, figsize=(width / 72, height / 72), facecolor="white"
            )
            figure.subplots_adjust(
                wspace=0.16,
                hspace=53 / panel_height,
                left=79 / width,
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

            _draw_distribution_panel(
                panel_distribution, data_by_trait, metric, y_positions
            )
            _draw_mean_panel(panel_mean, metric_summary, traits, metric, y_positions)
            _draw_prediction_panel(
                panel_prediction, metric_summary, traits, y_positions
            )
            _draw_variance_panel(panel_variance, data_by_trait, metric, y_positions)
            _save_figure(figure, out)

    return {
        "file_dep": [summary_file, *trait_files.values()],
        "targets": [Path(f"{out}.{fmt}") for fmt in FORMATS],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }
