"""Shared colours and publication output for the NCII figures."""

from pathlib import Path
from threading import Lock

import matplotlib as mpl
from matplotlib.figure import Figure

BLUE = "#3B6EA5"
ORANGE = "#E69F00"
TEAL = "#008C91"
GREEN = "#2A8C55"
PURPLE = "#8856A7"
RED = "#C95B42"
GRAY = "#D0D5DD"
PALE_GRAY = "#F5F6F8"
LIGHT_BLUE = "#D2E2F2"
MID_BLUE = "#6B9BC7"

# Matplotlib's configuration is process-wide, including in threaded doit tasks.
PLOT_LOCK = Lock()
STYLE = mpl.RcParams(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "text.color": "black",
        "axes.labelcolor": "black",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
FORMATS = ("svg", "png", "pdf")


def figure_paths(prefix: Path) -> list[Path]:
    return [Path(f"{prefix}.{fmt}") for fmt in FORMATS]


def save_figure(figure: Figure, prefix: Path) -> None:
    for path in figure_paths(prefix):
        figure.savefig(path, dpi=600)
