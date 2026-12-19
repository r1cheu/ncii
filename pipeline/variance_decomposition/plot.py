import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from doit.tools import create_folder
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from scipy.stats import false_discovery_control

from ncii.gelex import Model, grm_path
from ncii.io import read_grm_tril, read_reml_summary

BAR_HEIGHT = 0.56
FORMATS = ("svg", "png")
_PLOT_LOCK = threading.Lock()

PALETTE = {
    "A": "#3B6EA5",
    "D": "#E69F00",
    "AA": "#2A8C55",
    "AD": "#8856A7",
    "DD": "#C95B42",
    "ridge": "#D0D5DD",
    "residual": "#F5F6F8",
}

STEEL_DIV = LinearSegmentedColormap.from_list(
    "steel_div",
    ["#B83A2D", "#E38B78", "#F7D6CE", "#FFFFFF", "#D2E2F2", "#6B9BC7", "#2B5C8F"],
)

TRAIT_LABELS: dict[str, str] = {
    "YieldPerPlant": "Yield per plant",
    "FullGrainNumber": "Full grain number",
    "FullGrainNumberPerPanicle": "Full grains / panicle",
    "TotalGrainNumber": "Total grain number",
    "TotalGrainNumberPerPanicle": "Total grains / panicle",
    "SeedSettingRate": "Seed setting rate",
    "PanicleNumber": "Panicle number",
    "PlantHeight": "Plant height",
    "PanicleLength": "Panicle length",
    "PanicleNeckLength": "Panicle neck length",
    "FlagLeafLength": "Flag leaf length",
    "FlagLeafWidth": "Flag leaf width",
    "StrawWeight": "Straw weight",
    "GrainToStrawRatio": "Grain-to-straw ratio",
    "GrainShape": "Grain shape",
    "HeadingDate": "Heading date",
}

GROUP_TITLES: dict[str, str] = {
    "yield": "Yield-Related Traits",
    "morph": "Morphological Traits",
}


@dataclass(frozen=True)
class ComponentSpec:
    key: str
    term: str
    title: str
    color: str
    default_xmax: float
    ticks: tuple[int, ...]


@dataclass(frozen=True)
class ModelSpec:
    tag: str
    h2_formula: str
    components: tuple[ComponentSpec, ...]
    collinearity_terms: tuple[tuple[str, str], ...]
    figure_width: float
    left_margin: float


_COMP_A = ComponentSpec(
    "A", "grm.A", "Additive (A)", PALETTE["A"], 100.0, (0, 25, 50, 75, 100)
)
_COMP_D = ComponentSpec(
    "D", "grm.D", "Dominance (D)", PALETTE["D"], 25.0, (0, 5, 10, 15, 20, 25)
)
_COMP_AA = ComponentSpec(
    "AA", "AA", "Epistasis (A×A)", PALETTE["AA"], 35.0, (0, 10, 20, 30)
)
_COMP_AD = ComponentSpec(
    "AD", "AD", "Epistasis (A×D)", PALETTE["AD"], 25.0, (0, 5, 10, 15, 20, 25)
)
_COMP_DD = ComponentSpec(
    "DD", "DD", "Epistasis (D×D)", PALETTE["DD"], 25.0, (0, 5, 10, 15, 20, 25)
)

MODEL_SPECS: dict[Model, ModelSpec] = {
    "A+D": ModelSpec(
        tag="A+D",
        h2_formula="A + D",
        components=(_COMP_A, _COMP_D),
        collinearity_terms=(
            ("grm.A", "A"),
            ("grm.D", "D"),
            ("ridge", "Ridge"),
            ("Residual", "Residual"),
        ),
        figure_width=11.2,
        left_margin=0.175,
    ),
    "AA": ModelSpec(
        tag="A+D+AA",
        h2_formula="A + D + A×A",
        components=(_COMP_A, _COMP_D, _COMP_AA),
        collinearity_terms=(
            ("grm.A", "A"),
            ("grm.D", "D"),
            ("AA", "A×A"),
            ("ridge", "Ridge"),
            ("Residual", "Residual"),
        ),
        figure_width=13.6,
        left_margin=0.145,
    ),
    "Full": ModelSpec(
        tag="A+D+AA+AD+DD",
        h2_formula="A + D + Epistasis",
        components=(_COMP_A, _COMP_D, _COMP_AA, _COMP_AD, _COMP_DD),
        collinearity_terms=(
            ("grm.A", "A"),
            ("grm.D", "D"),
            ("AA", "A×A"),
            ("AD", "A×D"),
            ("DD", "D×D"),
            ("ridge", "Ridge"),
            ("Residual", "Residual"),
        ),
        figure_width=17.5,
        left_margin=0.115,
    ),
}


def _configure_mpl() -> None:
    plt.switch_backend("Agg")
    plt.rcParams["font.family"] = "DejaVu Sans"


def _style_bar_axis(ax: Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#A0A8B0")
    ax.spines["bottom"].set_color("#A0A8B0")
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(colors="#333333", labelsize=9.0, length=2.5, width=0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)


def _save_figure(fig: Figure, out_prefix: Path, dpi: int = 200) -> None:
    for fmt in FORMATS:
        path = Path(f"{out_prefix}.{fmt}")
        if fmt == "png":
            fig.savefig(path, dpi=dpi)
        else:
            fig.savefig(path)
    plt.close(fig)


def _load_variance_table(
    profile_summary: Path,
    reml_summaries: Mapping[str, Path],
    traits: Sequence[str],
    spec: ModelSpec,
) -> tuple[pd.DataFrame, int, bool]:
    ci_df = pd.read_table(profile_summary)
    rows: list[dict[str, float | str]] = []
    has_ridge = False

    for trait, summary_path in reml_summaries.items():
        summary = read_reml_summary(summary_path)
        total_var = sum(est.value for est in summary.variances.values())
        trait_ci = ci_df[ci_df["trait"] == trait].set_index("component")
        ridge_est = summary.variances.get("ridge")
        has_ridge = has_ridge or (ridge_est is not None)

        row: dict[str, float | str] = {
            "trait": trait,
            "label": TRAIT_LABELS.get(trait, trait),
            "ridge": ridge_est.ratio * 100.0 if ridge_est is not None else 0.0,
        }
        h2 = 0.0
        for comp in spec.components:
            pct = summary.variances[comp.term].ratio * 100.0
            ci_lo = float(trait_ci.loc[comp.term, "ci_low"]) / total_var * 100.0
            ci_hi = float(trait_ci.loc[comp.term, "ci_high"]) / total_var * 100.0
            row[comp.key] = pct
            row[f"{comp.key}_lo"] = max(0.0, min(pct, ci_lo))
            row[f"{comp.key}_hi"] = max(pct, ci_hi)
            row[f"{comp.key}_p"] = float(trait_ci.loc[comp.term, "pval"])
            h2 += pct
        row["H2"] = h2
        rows.append(row)

    table = pd.DataFrame(rows)
    n_tested = len(table)
    for comp in spec.components:
        qvals = false_discovery_control(
            table[f"{comp.key}_p"].to_numpy(dtype=float), method="bh"
        )
        table[f"{comp.key}_star"] = ["*" if q < 0.05 else "" for q in qvals]

    filtered = (
        table[table["trait"].isin(traits)]
        .sort_values("H2", ascending=False)
        .reset_index(drop=True)
    )
    return filtered, n_tested, has_ridge


def _draw_stacked_panel(
    ax: Axes,
    table: pd.DataFrame,
    y_pos: np.ndarray,
    spec: ModelSpec,
    *,
    has_ridge: bool,
) -> None:
    n = len(table)
    _style_bar_axis(ax)
    ax.barh(
        y_pos,
        np.full(n, 100.0),
        height=BAR_HEIGHT,
        color=PALETTE["residual"],
        edgecolor="none",
    )

    left = np.zeros(n, dtype=float)
    for comp in spec.components:
        vals = table[comp.key].to_numpy(dtype=float)
        ax.barh(
            y_pos,
            vals,
            left=left,
            height=BAR_HEIGHT,
            color=comp.color,
            edgecolor="#FFFFFF",
            linewidth=0.7,
        )
        text_color = "#222222" if comp.key == "D" else "#FFFFFF"
        for y, x0, v in zip(y_pos, left, vals, strict=True):
            if v >= 8.0:
                ax.text(
                    x0 + v / 2.0,
                    y,
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8.2,
                )
        left = left + vals

    if has_ridge:
        ax.barh(
            y_pos,
            table["ridge"].to_numpy(dtype=float),
            left=left,
            height=BAR_HEIGHT,
            color=PALETTE["ridge"],
            edgecolor="#FFFFFF",
            linewidth=0.7,
        )

    for y, h2 in zip(y_pos, table["H2"].to_numpy(dtype=float), strict=True):
        ax.text(
            101.8,
            y,
            f"{h2:.1f}%",
            ha="left",
            va="center",
            color="#333333",
            fontsize=8.4,
        )

    ax.text(
        101.8,
        n - 0.38,
        "H²",
        ha="left",
        va="bottom",
        color="#333333",
        fontsize=8.8,
        fontweight="bold",
    )
    ax.set_xlim(0, 113)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(table["label"].tolist(), fontsize=9.0, color="#1A1A1A")
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel(
        "Proportion of phenotypic variance (%)",
        fontsize=9.0,
        color="#333333",
        labelpad=5,
    )
    ax.set_title(
        f"Total genetic variance (H² = {spec.h2_formula})",
        fontsize=10.0,
        color="#1A1A1A",
        pad=14,
    )


def _draw_component_panels(
    axes: Sequence[Axes],
    table: pd.DataFrame,
    y_pos: np.ndarray,
    spec: ModelSpec,
) -> None:
    n = len(table)
    non_add = [c.key for c in spec.components if c.key != "A"]
    non_add_xmax = 25.0
    if non_add:
        max_hi = max(float(table[f"{k}_hi"].max()) for k in non_add)
        non_add_xmax = max(25.0, float(np.ceil((max_hi + 5.0) / 5.0) * 5.0))
    step = 5 if non_add_xmax <= 30.0 else 10
    non_add_ticks = list(range(0, int(non_add_xmax) + 1, step))

    for ax, comp in zip(axes, spec.components, strict=True):
        _style_bar_axis(ax)
        vals = table[comp.key].to_numpy(dtype=float)
        lo = table[f"{comp.key}_lo"].to_numpy(dtype=float)
        hi = table[f"{comp.key}_hi"].to_numpy(dtype=float)
        stars = table[f"{comp.key}_star"].tolist()

        if comp.key == "A":
            xmax = max(comp.default_xmax, float(np.ceil((hi.max() + 5.0) / 5.0) * 5.0))
            ticks = [t for t in comp.ticks if t <= xmax]
        else:
            xmax = non_add_xmax
            ticks = non_add_ticks

        ax.barh(y_pos, vals, height=BAR_HEIGHT, color=comp.color, edgecolor="none")
        mask = (vals > 0.05) | (hi > 0.05)
        if mask.any():
            ax.errorbar(
                vals[mask],
                y_pos[mask],
                xerr=[vals[mask] - lo[mask], hi[mask] - vals[mask]],
                fmt="none",
                ecolor="#222222",
                elinewidth=0.8,
                capsize=1.8,
                capthick=0.75,
            )

        pad = xmax * 0.025
        for y, upper, star in zip(y_pos, hi, stars, strict=True):
            if star:
                ax.text(
                    upper + pad,
                    y,
                    star,
                    ha="left",
                    va="center",
                    color="#222222",
                    fontsize=9.0,
                )

        ax.set_xlim(0, xmax)
        ax.set_xticks(ticks)
        ax.spines["bottom"].set_bounds(0, ticks[-1])
        ax.set_yticks(y_pos)
        ax.set_yticklabels([])
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_title(comp.title, fontsize=10.0, color="#1A1A1A", pad=14)


def variance_bar(
    profile_summary: Path | str,
    reml_summaries: Mapping[str, Path | str],
    traits: Sequence[str],
    model: Model,
    output_prefix: Path | str,
    group: str,
) -> dict[str, Any]:
    """Build a doit task dict plotting stacked variance bars and 95% profile CIs."""
    summary_path = Path(profile_summary)
    reml_map = {trait: Path(path) for trait, path in reml_summaries.items()}
    out = Path(output_prefix)
    spec = MODEL_SPECS[model]
    group_title = GROUP_TITLES.get(group, group.title())

    def _run() -> None:
        table, n_tested, has_ridge = _load_variance_table(
            summary_path, reml_map, traits, spec
        )
        n = len(table)
        k = len(spec.components)
        y_pos = np.arange(n)[::-1]

        with _PLOT_LOCK:
            _configure_mpl()
            fig_h = 0.40 * n + 1.68
            fig, axes = plt.subplots(
                1,
                1 + k,
                figsize=(spec.figure_width, fig_h),
                gridspec_kw={"width_ratios": [2.05, *([1.0] * k)], "wspace": 0.12},
            )

            _draw_stacked_panel(axes[0], table, y_pos, spec, has_ridge=has_ridge)
            _draw_component_panels(list(axes[1:]), table, y_pos, spec)

            fig.suptitle(
                f"{group_title} ({spec.tag})",
                fontsize=11.5,
                color="#111111",
                y=1.0 - 0.14 / fig_h,
            )
            handles = [
                mpatches.Patch(facecolor=c.color, label=c.title)
                for c in spec.components
            ]
            if has_ridge:
                handles.append(
                    mpatches.Patch(facecolor=PALETTE["ridge"], label="Ridge")
                )
            handles.append(
                mpatches.Patch(
                    facecolor=PALETTE["residual"],
                    edgecolor="#D0D5DD",
                    linewidth=0.6,
                    label="Residual",
                )
            )
            fig.legend(
                handles=handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.27 / fig_h),
                ncol=len(handles),
                frameon=False,
                fontsize=8.8,
                handlelength=1.1,
                handleheight=0.75,
                columnspacing=1.2,
            )
            fig.text(
                0.5,
                0.05 / fig_h,
                f"LD-pruned, NS coding, IINT.  Whiskers: 95% profile likelihood CI.  "
                f"* BH-FDR < 0.05 across {n_tested} traits (LRT).",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#555555",
            )
            fig.subplots_adjust(
                left=spec.left_margin,
                right=0.985,
                top=1.0 - 0.70 / fig_h,
                bottom=1.04 / fig_h,
            )

            center_x = (axes[1].get_position().x0 + axes[-1].get_position().x1) / 2.0
            fig.text(
                center_x,
                axes[1].get_position().y0 - 0.27 / fig_h,
                "Component variance (%)",
                ha="center",
                va="top",
                fontsize=9.0,
                color="#333333",
            )

            if len(axes) >= 3:
                pos_a = axes[1].get_position()
                pos_d = axes[2].get_position()
                div_x = (pos_a.x1 + pos_d.x0) / 2.0
                fig.lines.append(
                    Line2D(
                        [div_x, div_x],
                        [pos_a.y0, pos_a.y1 + 0.22 / fig_h],
                        transform=fig.transFigure,
                        color="#D0D5DD",
                        linestyle="--",
                        linewidth=0.7,
                    )
                )

            _save_figure(fig, out)

    return {
        "file_dep": [summary_path, *reml_map.values()],
        "targets": [Path(f"{out}.{fmt}") for fmt in FORMATS],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }


def _kernel_cosine(grm_prefix: Path) -> pd.DataFrame:
    a, n = read_grm_tril(f"{grm_prefix}.A")
    d, _ = read_grm_tril(f"{grm_prefix}.D")

    idx = np.arange(n, dtype=np.int64)
    diag = (idx + 1) * (idx + 2) // 2 - 1
    weights = np.full(len(a), 2.0, dtype=np.float64)
    weights[diag] = 1.0
    identity = np.zeros(len(a), dtype=np.float64)
    identity[diag] = 1.0

    kernels = {
        "A": a,
        "D": d,
        "A×A": a * a,
        "A×D": a * d,
        "D×D": d * d,
        "Residual (I)": identity,
    }
    names = list(kernels)
    norms = {k: float(np.sqrt(np.sum(weights * v * v))) for k, v in kernels.items()}

    mat = np.zeros((len(names), len(names)), dtype=float)
    for i, left in enumerate(names):
        for j, right in enumerate(names):
            dot = float(np.sum(weights * kernels[left] * kernels[right]))
            mat[i, j] = dot / (norms[left] * norms[right])
    return pd.DataFrame(mat, index=names, columns=names)


def _median_kernel_cosine(grm_prefixes: Sequence[Path]) -> pd.DataFrame:
    mats = [_kernel_cosine(prefix) for prefix in grm_prefixes]
    stacked = np.stack([m.to_numpy(dtype=float) for m in mats], axis=0)
    return pd.DataFrame(
        np.nanmedian(stacked, axis=0), index=mats[0].index, columns=mats[0].columns
    )


def _median_vc_correlation(
    vc_cor_paths: Sequence[Path], spec: ModelSpec
) -> pd.DataFrame:
    tables = [
        pd.read_table(path, index_col=0, na_values=["-"]) for path in vc_cor_paths
    ]
    present = set().union(*(t.index for t in tables))
    active = [
        (term, label) for term, label in spec.collinearity_terms if term in present
    ]
    raw_terms = [term for term, _ in active]
    labels = [label for _, label in active]

    stacked = np.stack(
        [
            t.reindex(index=raw_terms, columns=raw_terms).to_numpy(dtype=float)
            for t in tables
        ],
        axis=0,
    )
    return pd.DataFrame(np.nanmedian(stacked, axis=0), index=labels, columns=labels)


def _draw_lower_heatmap(
    ax: Axes,
    matrix: pd.DataFrame,
    title: str,
    *,
    signed: bool,
) -> AxesImage:
    size = len(matrix)
    vals = matrix.to_numpy(dtype=float)
    masked = np.ma.array(vals, mask=np.triu(np.ones((size, size), dtype=bool), k=0))

    cmap = STEEL_DIV.copy()
    cmap.set_bad(color="#FFFFFF")
    img = ax.imshow(masked, vmin=-1.0, vmax=1.0, cmap=cmap, aspect="equal")

    for r in range(1, size):
        for c in range(r):
            v = vals[r, c]
            if np.isnan(v):
                ax.text(
                    c, r, "—", ha="center", va="center", color="#999999", fontsize=9.5
                )
                continue
            ax.text(
                c,
                r,
                f"{v:+.2f}" if signed else f"{v:.2f}",
                ha="center",
                va="center",
                color="#FFFFFF" if abs(v) > 0.62 else "#1A1A1A",
                fontsize=9.5,
                fontweight="bold" if abs(v) >= 0.40 else "normal",
            )

    ax.set_xticks(np.arange(size - 1))
    ax.set_yticks(np.arange(1, size))
    ax.set_xticklabels(
        matrix.columns[:-1].tolist(),
        fontsize=9.5,
        rotation=22,
        ha="right",
        color="#1A1A1A",
    )
    ax.set_yticklabels(matrix.index[1:].tolist(), fontsize=9.5, color="#1A1A1A")
    ax.set_xlim(-0.5, size - 1.5)
    ax.set_ylim(size - 0.5, 0.5)
    ax.set_xticks(np.arange(-0.5, size - 1, 1), minor=True)
    ax.set_yticks(np.arange(0.5, size, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linewidth=1.6)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=10.5, color="#111111", pad=10)
    return img


def collinearity(
    grm_prefixes: Sequence[Path | str],
    reml_summaries: Sequence[Path | str],
    model: Model,
    output_prefix: Path | str,
) -> dict[str, Any]:
    """Build a doit task dict plotting kernel cosine and REML correlation heatmaps."""
    grms = [Path(p) for p in grm_prefixes]
    summaries = [Path(p) for p in reml_summaries]
    out = Path(output_prefix)
    spec = MODEL_SPECS[model]

    vc_cor_paths = [p.with_suffix(".vc.cor") for p in summaries]

    def _run() -> None:
        cosine = _median_kernel_cosine(grms)
        vc_cor = _median_vc_correlation(vc_cor_paths, spec)
        n_traits = len(summaries)

        with _PLOT_LOCK:
            _configure_mpl()
            fig, (ax_left, ax_right) = plt.subplots(
                1, 2, figsize=(11.0, 5.2), gridspec_kw={"wspace": 0.24}
            )
            img = _draw_lower_heatmap(
                ax_left, cosine, "Kernel Cosine Similarity (median)", signed=False
            )
            _draw_lower_heatmap(
                ax_right, vc_cor, "REML Estimate Correlation (median)", signed=True
            )

            cbar_ax = fig.add_axes((0.30, 0.11, 0.40, 0.025))
            cbar = fig.colorbar(img, cax=cbar_ax, orientation="horizontal")
            cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
            cbar.set_label("Similarity / Correlation", fontsize=9.0, color="#333333")
            cbar.ax.tick_params(labelsize=8.5)

            fig.suptitle(
                f"Empirical Collinearity of Variance Components ({spec.tag})",
                fontsize=12.5,
                color="#111111",
                y=0.96,
            )
            fig.text(
                0.5,
                0.02,
                "Left: median Frobenius cosine similarity between covariance kernels "
                f"across {n_traits} traits.  Right: median AI-REML estimate "
                "correlation.  Bold: |r| ≥ 0.40.",
                ha="center",
                va="bottom",
                fontsize=8.3,
                color="#444444",
            )
            fig.subplots_adjust(left=0.11, right=0.96, top=0.86, bottom=0.23)
            _save_figure(fig, out)

    file_dep = [p for prefix in grms for p in grm_path(prefix)] + vc_cor_paths
    return {
        "file_dep": file_dep,
        "targets": [Path(f"{out}.{fmt}") for fmt in FORMATS],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }
