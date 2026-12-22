from pathlib import Path
from typing import Literal

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.path import Path as Segment
from matplotlib.text import Text
from matplotlib.transforms import Affine2D, Bbox

GROUPS = {
    "yield": ("Yield-related traits", "#C95000", "o"),
    "morph": ("Morphological traits", "#0072B2", "D"),
}

# Each point represents two separate, two-sided OLS tests.
ALPHA = 0.05
type Fill = Literal["full", "left", "right", "none"]
FILLS: dict[tuple[bool, bool], tuple[Fill, str]] = {
    (True, True): ("full", "Both"),
    (True, False): ("left", "A only"),
    (False, True): ("right", "D only"),
    (False, False): ("none", "Neither"),
}

LABELS = {
    "KiloGrainWeight": "KGW",
    "YieldPerPlant": "YD",
    "FullGrainNumber": "FGN",
    "FullGrainNumberPerPanicle": "FGNP",
    "TotalGrainNumber": "TGN",
    "TotalGrainNumberPerPanicle": "TGNP",
    "SeedSettingRate": "SSR",
    "PanicleNumber": "PN",
    "PlantHeight": "PH",
    "PanicleLength": "PL",
    "PanicleNeckLength": "PNL",
    "FlagLeafLength": "FLL",
    "FlagLeafWidth": "FLW",
    "StrawWeight": "SW",
    "GrainToStrawRatio": "GSR",
    "GrainShape": "GS",
    "HeadingDate": "HD",
}

# Optional (dx, dy) in points, keyed by (panel, trait abbreviation).
LABEL_OFFSETS: dict[tuple[str, str], tuple[float, float]] = {}
LEADER_GAP = 3

# Try short diagonals first, then progressively wider rings around the estimate.
CANDIDATE_OFFSETS = [
    (sx * dx * scale, sy * dy * scale)
    for scale in (1, 1.35, 1.75, 2.25, 3)
    for dx, dy in ((15, 9), (16, 5), (10, 14), (5, 16))
    for sx in (1, -1)
    for sy in (1, -1)
]


def _place_labels(
    ax: Axes, term: str, points: pd.DataFrame, renderer: RendererAgg
) -> None:
    # Compare text, error bars and leader lines in print points at any output DPI.
    to_pt = Affine2D().scale(1 / renderer.points_to_pixels(1))
    transform = ax.transData + to_pt
    bounds = ax.bbox.transformed(to_pt)
    x0, y0 = transform.transform((0, 0))
    estimates = points["beta"][["A", "D"]].to_numpy()
    centers = transform.transform(estimates)
    errors = points["se"][["A", "D"]].to_numpy()
    extents = transform.transform(estimates + errors) - centers
    # Protect each arm of the error bars, including its caps and the marker.
    marks = [
        Bbox([center - arm, center + arm]).padded(2)
        for center, extent in zip(centers, extents, strict=True)
        for arm in ((extent[0], 0), (0, extent[1]))
    ]
    names = [LABELS[trait] for trait, _ in points.index]
    fixed = [LABEL_OFFSETS.get((term, name)) for name in names]
    labels: list[Bbox] = []
    leaders: list[Segment] = []

    def priority(i: int) -> tuple[bool, float]:
        distances = np.linalg.norm(centers - centers[i], axis=1)
        # Weight neighbours by proximity on the scale of a short leader (18 pt).
        crowding = np.exp(-distances / 18).sum()
        return fixed[i] is None, -float(crowding)

    def choose_offset(i: int, box: Bbox) -> tuple[float, float]:
        center = centers[i]
        # Send leaders from close pairs in opposite directions.
        vectors = centers - center
        nearby = vectors[np.linalg.norm(vectors, axis=1) < 4]
        # Skip the two error bars attached to this point.
        other_marks = marks[: 2 * i] + marks[2 * i + 2 :]
        scores = {}
        for offset in CANDIDATE_OFFSETS:
            candidate = box.translated(*offset)
            if not (
                bounds.contains(*candidate.min) and bounds.contains(*candidate.max)
            ):
                continue

            start = center + LEADER_GAP * np.asarray(offset) / np.hypot(*offset)
            line = Segment([start, center + offset])
            # Compare conflicts in priority order. Ties favour shorter leaders.
            score = (
                candidate.count_overlaps(labels),
                candidate.count_overlaps(marks),
                sum(line.intersects_bbox(label, filled=False) for label in labels)
                + sum(
                    leader.intersects_bbox(candidate, filled=False)
                    for leader in leaders
                ),
                sum(line.intersects_path(leader, filled=False) for leader in leaders),
                np.count_nonzero(nearby @ offset > 0),
                sum(line.intersects_bbox(mark, filled=False) for mark in other_marks),
                int(candidate.containsx(x0)) + int(candidate.containsy(y0)),
            )
            if not any(score):
                return offset
            scores[offset] = score
        return min(scores, key=scores.__getitem__)

    # Reserve fixed positions first, then give crowded points the most choices.
    for i in sorted(range(len(names)), key=priority):
        annotation = ax.annotate(
            names[i],
            tuple(estimates[i]),
            xytext=(0, 0),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=5.75,
            arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4", shrinkB=LEADER_GAP),
        )
        # Annotation.get_window_extent includes the leader. Measure only the text.
        size = np.asarray(
            Text.get_window_extent(annotation, renderer).transformed(to_pt).size
        )
        center = centers[i]
        box = Bbox([center - size / 2, center + size / 2]).padded(1)
        offset = fixed[i] or choose_offset(i, box)
        annotation.set_position(offset)
        labels.append(box.translated(*offset))
        leaders.append(Segment([center, center + offset]))


def plot_scatter(summary: Path, targets: list[Path]) -> None:
    data = pd.read_table(summary)
    # Express both slopes and their standard errors in % phenotype SD per year.
    data[["beta", "se"]] = data[["beta", "se"]].div(data.pheno_sd, axis=0) * 100
    points = data.pivot(
        index=["term", "trait", "group"],
        columns="effect",
        values=["beta", "se", "p_adj"],
    )
    if not np.isfinite(points.to_numpy()).all():
        raise ValueError("Each trait needs finite A and D estimates, SEs and P values")

    with mpl.rc_context(
        {
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "font.family": "sans-serif",
            "font.size": 6,
            "axes.labelsize": 7,
            "axes.linewidth": 0.6,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    ):
        # doit runs this task in a worker thread. Keep it independent of GUI backends.
        f1 = set(data["term"]) == {"f1"}
        panels = (
            [("f1", "F1 breeding year")]
            if f1
            else [
                ("maternal", "Maternal breeding year"),
                ("paternal", "Paternal breeding year"),
            ]
        )
        width = 112 if f1 else 183
        fig = Figure(figsize=(width / 25.4, 96 / 25.4))
        canvas = FigureCanvasAgg(fig)
        axes = fig.subplots(1, len(panels), sharex=True, sharey=True, squeeze=False)[0]
        fig.subplots_adjust(
            left=0.13 if f1 else 0.078,
            right=0.98 if f1 else 0.99,
            bottom=0.22 if f1 else 0.18,
            top=0.925,
            wspace=0.1,
        )
        for i, (term, title) in enumerate(panels):
            ax = axes[i]
            if not f1:
                ax.text(
                    -0.09,
                    1.04,
                    "ab"[i],
                    transform=ax.transAxes,
                    fontsize=8,
                    weight="bold",
                    va="baseline",
                )
            ax.set_title(title, fontsize=7, pad=8)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(length=2.5, width=0.6, pad=2.5, labelleft=True)
            ax.axhline(0, color="0.62", lw=0.5, ls=(0, (3, 2)), zorder=0)
            ax.axvline(0, color="0.62", lw=0.5, ls=(0, (3, 2)), zorder=0)
            ax.margins(x=0.08, y=0.1)
            ax.set_xlabel(
                "Change in additive genetic value (% of phenotypic SD per year)"
            )

            for (_, group), row in points.loc[term].iterrows():
                _, color, marker = GROUPS[group]
                x, y = row["beta", "A"], row["beta", "D"]
                fill, _ = FILLS[row["p_adj", "A"] < ALPHA, row["p_adj", "D"] < ALPHA]
                ax.errorbar(
                    x,
                    y,
                    xerr=row["se", "A"],
                    yerr=row["se", "D"],
                    fmt="none",
                    color=color,
                    capthick=0.55,
                    elinewidth=0.6,
                    capsize=1.5,
                    zorder=3,
                )
                # Mask the error bars behind the unfilled parts of each marker.
                ax.plot(
                    x,
                    y,
                    marker=marker,
                    ms=3.3,
                    color=color,
                    mew=0.65,
                    mfc="white" if fill == "none" else color,
                    mfcalt="white",
                    fillstyle="full" if fill == "none" else fill,
                    zorder=4,
                )

        axes[0].set_ylabel(
            "Change in dominance genetic value (% of phenotypic SD per year)"
        )
        handles = [
            Line2D([], [], label=name, color=color, marker=marker, ls="", ms=3.5)
            for name, color, marker in GROUPS.values()
        ]
        handles.append(Line2D([], [], ls="", label=f"BH-FDR < {ALPHA}"))
        handles.extend(
            Line2D(
                [],
                [],
                label=label,
                marker="o",
                color="black",
                ls="",
                ms=4,
                mew=0.65,
                fillstyle=fill,
                mfcalt="white",
            )
            for fill, label in FILLS.values()
        )
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.53, 0.005),
            ncols=4 if f1 else 7,
            columnspacing=1.4,
            frameon=False,
            fontsize=6.5,
            handletextpad=0.3,
        )
        # Shared limits are final only after all panels have been drawn.
        canvas.draw()
        for ax, (term, _) in zip(axes, panels, strict=True):
            _place_labels(ax, term, points.loc[term], canvas.get_renderer())

        for path in targets:
            fig.savefig(path, dpi=600)
