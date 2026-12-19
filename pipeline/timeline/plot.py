from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import false_discovery_control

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

# Label offsets in points from each estimate, maternal then paternal.
LABELS = {
    "YieldPerPlant": ("YD", (-8, -30), (20, -13)),
    "FullGrainNumber": ("FGN", (24, -12), (19, -5)),
    "FullGrainNumberPerPanicle": ("FGNP", (-31, 9), (23, 6)),
    "TotalGrainNumber": ("TGN", (27, -10), (8, 18)),
    "TotalGrainNumberPerPanicle": ("TGNP", (34, 3), (6, 16)),
    "SeedSettingRate": ("SSR", (-23, -2), (19, -10)),
    "PanicleNumber": ("PN", (-16, 7), (-16, 5)),
    "PlantHeight": ("PH", (8, -19), (-14, -10)),
    "PanicleLength": ("PL", (0, 16), (6, 18)),
    "PanicleNeckLength": ("PNL", (21, 2), (-21, -2)),
    "FlagLeafLength": ("FLL", (-6, -24), (-22, -4)),
    "FlagLeafWidth": ("FLW", (7, 21), (15, -8)),
    "StrawWeight": ("SW", (4, 19), (14, 10)),
    "GrainToStrawRatio": ("GSR", (23, 5), (20, -10)),
    "GrainShape": ("GS", (-8, 14), (16, -9)),
    "HeadingDate": ("HD", (-6, -24), (-19, 9)),
}


def plot_scatter(summary: Path, targets: list[Path]) -> None:
    data = pd.read_table(summary)
    if not (np.isfinite(data.pheno_sd) & (data.pheno_sd > 0)).all():
        raise ValueError("Expected a positive, finite phenotype SD for every trait")
    # Express both slopes and their standard errors in % phenotype SD per year.
    data[["beta", "se"]] = data[["beta", "se"]].div(data.pheno_sd, axis=0) * 100
    # As in variance decomposition, adjust each coefficient across all traits.
    data["p_adj"] = data.groupby(["term", "effect"])["pvalue"].transform(
        lambda p: false_discovery_control(p.to_numpy(dtype=float), method="bh")
    )
    points = data.pivot(
        index=["term", "trait", "group"],
        columns="effect",
        values=["beta", "se", "p_adj"],
    )
    if not np.isfinite(points.to_numpy()).all():
        raise ValueError("Each trait needs finite A and D estimates, SEs and P values")

    with plt.rc_context(
        {
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "font.family": "sans-serif",
            "font.size": 6,
            "axes.labelsize": 7,
            "axes.linewidth": 0.6,
            "svg.fonttype": "none",
        }
    ):
        fig, axes = plt.subplots(
            1, 2, figsize=(183 / 25.4, 96 / 25.4), sharex=True, sharey=True
        )
        fig.subplots_adjust(left=0.078, right=0.99, bottom=0.18, top=0.925, wspace=0.1)
        panels = [
            ("maternal", "Maternal breeding year"),
            ("paternal", "Paternal breeding year"),
        ]
        for i, (term, title) in enumerate(panels):
            ax = axes[i]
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

            for (trait, group), row in points.loc[term].iterrows():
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
                label, *offsets = LABELS.get(trait, (trait, (0, 15), (0, 15)))
                ax.annotate(
                    label,
                    (x, y),
                    xytext=offsets[i],
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=5.75,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4", shrinkB=3),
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
            ncols=7,
            columnspacing=1.4,
            frameon=False,
            fontsize=6.5,
            handletextpad=0.3,
        )
        for path in targets:
            fig.savefig(path, dpi=600)
        plt.close(fig)
