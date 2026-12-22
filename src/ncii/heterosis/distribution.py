"""Observed heterosis distributions for the decomposition panels."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from .metrics import HeterosisMetric

__all__ = ["observed_percentages", "density_curve"]


def observed_percentages(path: Path, metric: HeterosisMetric) -> np.ndarray:
    """Return one observed percentage per F1, excluding zero references."""
    data = pd.read_table(path, usecols=["FID", "IID", "metric", "obs", "obs_ref"])
    # Every cross-validation repeat has the same observations.
    observed = data[data["metric"] == metric].drop_duplicates(["FID", "IID"])
    observed = observed[observed["obs_ref"] != 0.0]
    return (observed["obs"] / observed["obs_ref"] * 100.0).to_numpy(dtype=np.float64)


def density_curve(
    percentages: np.ndarray, x_min: float, x_max: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Estimate a peak-normalized density after trimming the tails."""
    p1, p2, p025, p975, p98, p99 = np.percentile(percentages, [1, 2, 2.5, 97.5, 98, 99])
    low = max(p2, x_min - 20.0)
    high = min(p98, x_max + 20.0)
    trimmed = percentages[(percentages >= low) & (percentages <= high)]
    if len(trimmed) < 5 or np.std(trimmed) == 0.0:
        return None

    grid = np.linspace(
        max(x_min, min(p1, p025 - 4.0)), min(x_max, max(p99, p975 + 4.0)), 300
    )
    density = gaussian_kde(trimmed, bw_method="scott")(grid)
    peak = density.max()
    if peak == 0.0:
        return None
    density /= peak
    visible = np.flatnonzero(density >= 0.012)
    span = slice(visible[0], visible[-1] + 1)
    return grid[span], density[span]
