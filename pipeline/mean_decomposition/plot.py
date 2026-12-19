import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from doit.tools import create_folder
from matplotlib import gridspec
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.stats import gaussian_kde

from ncii.heterosis import GeneticComponent, HeterosisMetric

FORMATS: tuple[str, ...] = ("svg", "png")
_PLOT_LOCK = threading.Lock()

PALETTE: dict[str, str] = {
    "additive": "#2B5C8F",
    "dominance": "#E06C3E",
    "net": "#0F172A",
    "density": "#C6C6C6",
    "interval_95": "#EAE6C8",
    "interval_80": "#C3DA9B",
    "interval_50": "#8AB570",
    "text": "#1E293B",
    "spine": "#475569",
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
    "yield": "Yield-Related Traits",
    "morph": "Morphological Traits",
}

METRIC_LABELS: dict[HeterosisMetric, str] = {
    HeterosisMetric.BPH: "BPH",
    HeterosisMetric.MPH: "MPH",
    HeterosisMetric.BFH: "BFH (paternal)",
}

_PANEL_A_BOUNDS: tuple[float, float] = (-80.0, 180.0)
_PANEL_B_BOUNDS: tuple[float, float] = (-250.0, 260.0)


def _configure_mpl() -> None:
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.9,
        }
    )


def _save_figure(figure: Figure, out_prefix: Path, dpi: int = 300) -> None:
    for fmt in FORMATS:
        path = Path(f"{out_prefix}.{fmt}")
        if fmt == "png":
            figure.savefig(path, dpi=dpi)
        else:
            figure.savefig(path)
    plt.close(figure)


def _format_panel_axis(
    axis: Axes,
    trait_count: int,
    title: str,
    xlabel: str,
    legend_handles: list[Any],
    legend_columns: int,
    legend_kwargs: dict[str, Any],
    *,
    hide_left_spine: bool = False,
) -> None:
    axis.set_ylim(-0.55, trait_count - 0.35)
    axis.set_xlabel(xlabel, fontsize=9.5, fontweight="bold", color=PALETTE["text"])
    axis.set_title(
        title,
        loc="left",
        fontsize=10.8,
        fontweight="bold",
        pad=32,
        color=PALETTE["text"],
    )
    axis.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        ncol=legend_columns,
        **legend_kwargs,
    )
    for spine_name in ("top", "right"):
        axis.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        axis.spines[spine_name].set_color(PALETTE["spine"])
    axis.tick_params(colors=PALETTE["text"], labelsize=8.8)
    axis.set_axisbelow(True)
    if hide_left_spine:
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)


def _nice_tick_step(span: float, target_ticks: int = 6) -> float:
    raw = max(span / target_ticks, 1e-6)
    for step in (5.0, 10.0, 20.0, 25.0, 40.0, 50.0, 100.0):
        if raw <= step:
            return step
    return 100.0


def _draw_distribution_panel(
    axis: Axes,
    heterosis_paths: Mapping[str, Path],
    traits: Sequence[str],
    metric: HeterosisMetric,
    y_positions: list[int],
) -> None:
    relative_by_trait: dict[str, np.ndarray] = {}
    q025_values: list[float] = []
    q975_values: list[float] = []

    for trait in traits:
        df = pd.read_table(
            heterosis_paths[trait],
            usecols=["metric", "obs", "obs_ref"],
            dtype={"metric": str},
        )
        sub = df[(df["metric"] == metric) & (df["obs_ref"] != 0.0)].dropna()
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
    axis.axvline(
        0.0, color=PALETTE["spine"], linewidth=1.0, linestyle="--", alpha=0.85, zorder=1
    )

    for y_center, trait in zip(y_positions, traits, strict=True):
        rel_pct = relative_by_trait[trait]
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
                if len(visible):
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
            s=15,
            zorder=6,
        )

    axis.set_yticks(y_positions)
    axis.set_yticklabels(
        [TRAIT_SHORT_LABELS.get(trait, trait) for trait in traits], fontsize=9.2
    )
    axis.set_xlim(x_min, x_max)
    step = _nice_tick_step(x_max - x_min)
    first_tick = float(np.ceil(x_min / step) * step)
    x_ticks = np.arange(first_tick, x_max + 0.5 * step, step)
    x_ticks = x_ticks[(x_ticks >= x_min) & (x_ticks <= x_max)]
    axis.set_xticks(x_ticks)
    axis.set_xticklabels([f"{int(round(tick))}%" for tick in x_ticks])

    metric_label = METRIC_LABELS[metric]
    _format_panel_axis(
        axis,
        len(traits),
        f"A   Observed {metric_label} distribution",
        f"Observed relative {metric_label} (%)",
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
                markersize=4.0,
                label="Median",
            ),
        ],
        5,
        {
            "fontsize": 7.6,
            "columnspacing": 0.65,
            "handlelength": 1.1,
            "handletextpad": 0.35,
        },
        hide_left_spine=True,
    )


def _draw_mean_panel(
    axis: Axes,
    metric_summary: pd.DataFrame,
    traits: Sequence[str],
    metric: HeterosisMetric,
    y_positions: list[int],
) -> bool:
    mean_table = (
        metric_summary.pivot(index="trait", columns="component", values="mean_ratio")
        * 100.0
    )
    in_bounds: list[float] = [0.0, 100.0]
    for trait in traits:
        if trait not in mean_table.index:
            continue
        for component in GeneticComponent:
            value = float(mean_table.loc[trait, component])
            if np.isfinite(value) and _PANEL_B_BOUNDS[0] <= value <= _PANEL_B_BOUNDS[1]:
                in_bounds.append(value)

    bar_min = max(
        _PANEL_B_BOUNDS[0], float(np.floor((min(in_bounds) - 15.0) / 25.0) * 25.0)
    )
    bar_max = min(
        _PANEL_B_BOUNDS[1], float(np.ceil((max(in_bounds) + 15.0) / 25.0) * 25.0)
    )
    span = max(bar_max - bar_min, 100.0)
    x_min = bar_min - 0.04 * span
    x_max = bar_max + 0.30 * span

    axis.axvline(0.0, color="#334155", linewidth=1.05, zorder=2)
    axis.axvline(
        100.0,
        color=PALETTE["net"],
        linewidth=1.15,
        linestyle="--",
        alpha=0.82,
        zorder=2,
    )

    any_clipped = False
    for y_center, trait in zip(y_positions, traits, strict=True):
        if trait not in mean_table.index:
            continue
        additive_pct = float(mean_table.loc[trait, GeneticComponent.A])
        dominance_pct = float(mean_table.loc[trait, GeneticComponent.D])
        net_pct = float(mean_table.loc[trait, GeneticComponent.AD])
        if not (
            np.isfinite(additive_pct)
            and np.isfinite(dominance_pct)
            and np.isfinite(net_pct)
        ):
            continue

        same_direction = additive_pct * dominance_pct >= 0.0
        bar_clipped = (
            additive_pct < bar_min
            or additive_pct > bar_max
            or dominance_pct < bar_min
            or dominance_pct > bar_max
            or net_pct < bar_min
            or net_pct > bar_max
        )
        any_clipped = any_clipped or bar_clipped

        if same_direction:
            drawn_total = float(np.clip(net_pct, bar_min, bar_max))
            if abs(net_pct) > 1e-9 and (net_pct < bar_min or net_pct > bar_max):
                drawn_additive = drawn_total * (additive_pct / net_pct)
            else:
                drawn_additive = float(np.clip(additive_pct, bar_min, bar_max))
            dom_start = drawn_additive
            dom_end = drawn_total
            dom_width = dom_end - dom_start
        else:
            drawn_additive = float(np.clip(additive_pct, bar_min, bar_max))
            dom_start = 0.0
            dom_end = float(np.clip(dominance_pct, bar_min, bar_max))
            dom_width = dom_end

        axis.barh(
            y_center,
            drawn_additive,
            height=0.52,
            color=PALETTE["additive"],
            alpha=0.90,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )

        if abs(dom_width) > 1e-9:
            axis.barh(
                y_center,
                dom_width,
                left=dom_start,
                height=0.52,
                color=PALETTE["dominance"],
                alpha=0.90,
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )

        drawn_net = float(np.clip(net_pct, bar_min, bar_max))
        axis.scatter(
            [drawn_net],
            [y_center],
            marker="D",
            s=40,
            color=PALETTE["net"],
            edgecolor="#FFFFFF",
            linewidth=0.95,
            zorder=5,
        )

        right_anchor = (
            max(0.0, drawn_net)
            if same_direction
            else max(0.0, drawn_additive, dom_end, drawn_net)
        )
        label = f"{net_pct:.0f}%" if abs(net_pct) >= 200.0 else f"{net_pct:.1f}%"
        if bar_clipped:
            label = f"{label}*"
        axis.text(
            right_anchor + 0.025 * span,
            y_center,
            label,
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color=PALETTE["text"],
        )

    axis.set_yticks(y_positions)
    axis.set_yticklabels([])
    axis.set_xlim(x_min, x_max)
    step = _nice_tick_step(bar_max - bar_min, target_ticks=5)
    first_tick = float(np.ceil(bar_min / step) * step)
    ticks = np.arange(first_tick, bar_max + 0.5 * step, step)
    ticks = ticks[(ticks >= bar_min) & (ticks <= bar_max)]
    axis.set_xticks(ticks)
    axis.set_xticklabels([f"{int(round(tick))}%" for tick in ticks])

    metric_label = METRIC_LABELS[metric]
    _format_panel_axis(
        axis,
        len(traits),
        "B   Mean decomposition (A vs D)",
        f"Predicted mean (% of observed {metric_label})",
        [
            mpatches.Patch(color=PALETTE["additive"], alpha=0.90, label="A"),
            mpatches.Patch(color=PALETTE["dominance"], alpha=0.90, label="D"),
            mlines.Line2D(
                [],
                [],
                color=PALETTE["net"],
                marker="D",
                linestyle="None",
                markersize=5.0,
                label="Net A+D",
            ),
            mlines.Line2D(
                [],
                [],
                color=PALETTE["net"],
                linestyle="--",
                linewidth=1.1,
                label="Obs (100%)",
            ),
        ],
        4,
        {"fontsize": 7.8, "columnspacing": 0.8, "handletextpad": 0.35},
    )
    return any_clipped


def _ols_r2(frame: pd.DataFrame) -> np.ndarray:
    """Fit A-only and joint A+D models with intercepts on the same complete cases."""
    data = frame[["obs", "pred_A", "pred_D"]].to_numpy(dtype=np.float64)
    data = data[np.isfinite(data).all(axis=1)]
    if len(data) < 2 or np.ptp(data[:, 0]) == 0:
        return np.full(2, np.nan)

    y, additive, dominance = data.T
    total = np.sum((y - y.mean()) ** 2)
    scores = []
    for predictors in ((additive,), (additive, dominance)):
        design = np.column_stack((np.ones_like(y), *predictors))
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ coef
        scores.append(1.0 - (residual @ residual) / total)
    return np.clip(scores, 0.0, 1.0)


def _draw_variation_panel(
    axis: Axes,
    heterosis_paths: Mapping[str, Path],
    metric_summary: pd.DataFrame,
    traits: Sequence[str],
    metric: HeterosisMetric,
    y_positions: list[int],
) -> None:
    scores = []
    for trait in traits:
        frame = pd.read_table(
            heterosis_paths[trait], usecols=["metric", "obs", "pred_A", "pred_D"]
        )
        scores.append(_ols_r2(frame[frame["metric"] == metric]))

    percentages = 100 * np.asarray(scores)
    peak = np.nanmax(percentages, initial=0.0)
    limit = max(50.0, np.ceil(peak / 10) * 10)
    axis.set_xlim(0, max(56.0, peak * 1.55))
    ticks = np.arange(0, limit + 1, 10 if limit <= 60 else 20)
    axis.set_xticks(ticks, [f"{tick:.0f}%" for tick in ticks])
    axis.set_yticks(y_positions)
    axis.set_yticklabels([])
    additive, joint = percentages.T
    dominance_gain = np.maximum(joint - additive, 0.0)
    handles = []
    for width, left, key, label in (
        (additive, 0.0, "additive", r"Additive ($R^2_A$)"),
        (dominance_gain, additive, "dominance", r"Dominance gain ($\Delta R^2_{D|A}$)"),
    ):
        axis.barh(
            y_positions,
            width,
            left=left,
            height=0.52,
            color=PALETTE[key],
            alpha=0.9,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        handles.append(mpatches.Patch(color=PALETTE[key], alpha=0.9, label=label))
    correlations = (
        metric_summary.loc[metric_summary["component"] == GeneticComponent.AD]
        .set_index("trait")["corr"]
        .reindex(traits)
    )
    for y, value, gain, corr in zip(
        y_positions, joint, dominance_gain, correlations, strict=True
    ):
        if not np.isfinite(value):
            continue
        r_label = f"{corr:.2f}" if np.isfinite(corr) else "NA"
        share_label = f"{gain / value:.0%}" if value > 0 else "NA"
        axis.text(
            value + 0.9,
            y,
            f"r={r_label} (D:{share_label})",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=PALETTE["net"],
        )

    _format_panel_axis(
        axis,
        len(traits),
        "C   Predictive-power decomposition",
        f"Observed {METRIC_LABELS[metric]} variance explained (R², %)",
        handles,
        2,
        {"fontsize": 7.8, "columnspacing": 0.9, "handletextpad": 0.4},
    )


def heterosis_decomposition(
    summary_path: Path | str,
    heterosis_paths: Mapping[str, Path | str],
    traits: Sequence[str],
    metric: HeterosisMetric,
    output_prefix: Path | str,
    group: str,
) -> dict[str, Any]:
    """Build a doit task dict plotting 3-panel heterosis decomposition figures."""
    summary_file = Path(summary_path)
    trait_files = {trait: Path(heterosis_paths[trait]) for trait in traits}
    out = Path(output_prefix)
    group_title = GROUP_TITLES.get(group, group.title())
    metric_label = METRIC_LABELS[metric]

    def _run() -> None:
        summary_df = pd.read_table(
            summary_file, dtype={"trait": str, "metric": str, "component": str}
        )
        metric_summary = summary_df[
            (summary_df["metric"] == metric) & summary_df["trait"].isin(traits)
        ]
        y_positions = list(range(len(traits) - 1, -1, -1))
        fig_height = max(5.2, 0.72 * len(traits) + 1.45)

        with _PLOT_LOCK:
            _configure_mpl()
            figure = plt.figure(
                figsize=(16.8, fig_height), dpi=180, facecolor="#FFFFFF"
            )
            grid = gridspec.GridSpec(
                1,
                3,
                width_ratios=[1.15, 1.0, 1.0],
                wspace=0.12,
                left=0.145,
                right=0.985,
                top=1.0 - 1.15 / fig_height,
                bottom=0.72 / fig_height,
            )
            panel_distribution, panel_mean, panel_variation = (
                figure.add_subplot(grid[index]) for index in range(3)
            )

            _draw_distribution_panel(
                panel_distribution, trait_files, traits, metric, y_positions
            )
            mean_clipped = _draw_mean_panel(
                panel_mean, metric_summary, traits, metric, y_positions
            )
            _draw_variation_panel(
                panel_variation,
                trait_files,
                metric_summary,
                traits,
                metric,
                y_positions,
            )

            figure.suptitle(
                f"{group_title} — {metric_label}",
                fontsize=12.0,
                fontweight="bold",
                color="#111111",
                y=1.0 - 0.16 / fig_height,
            )
            if mean_clipped:
                figure.text(
                    0.5,
                    0.04 / fig_height,
                    "* Panel B bars clipped to display bounds; "
                    "label shows exact net A+D percentage.",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    color="#555555",
                )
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
