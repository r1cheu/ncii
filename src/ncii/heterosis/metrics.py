"""Compute observed and predicted contrasts against the same parental reference."""

from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd

__all__ = ["HeterosisMetric", "BetterParentMode", "GeneticComponent", "compute_metrics"]


class HeterosisMetric(StrEnum):
    BPH = "BPH"
    MPH = "MPH"
    BFH = "BFH"


class BetterParentMode(StrEnum):
    MAX = "max"
    MIN = "min"


class GeneticComponent(StrEnum):
    A = "A"
    D = "D"
    AD = "A+D"


@dataclass(frozen=True, slots=True)
class Triplet:
    f1: np.ndarray
    mother: np.ndarray
    father: np.ndarray

    @classmethod
    def from_mapping(cls, hybrids: pd.DataFrame, values: pd.DataFrame) -> Triplet:
        return cls(
            f1=values.reindex(hybrids["IID"]).to_numpy(dtype=np.float64),
            mother=values.reindex(hybrids["Mother"]).to_numpy(dtype=np.float64),
            father=values.reindex(hybrids["Father"]).to_numpy(dtype=np.float64),
        )

    @property
    def midparent(self) -> np.ndarray:
        return 0.5 * (self.mother + self.father)


def contrast_matrices(
    hybrids: pd.DataFrame,
    observations: pd.Series,
    scores: pd.DataFrame,
    bph_mode: BetterParentMode,
) -> Iterator[tuple[pd.DataFrame, np.ndarray]]:
    """Choose the better parent by phenotype, averaging ties for all effects."""
    # A single observation column broadcasts the same choice across all draws.
    obs = Triplet.from_mapping(hybrids, observations.to_frame())
    genetic = Triplet.from_mapping(hybrids, scores)

    both = np.isfinite(obs.mother) & np.isfinite(obs.father)
    better = np.greater if bph_mode is BetterParentMode.MAX else np.less
    mother_wins = both & better(obs.mother, obs.father)
    father_wins = both & better(obs.father, obs.mother)
    tied = both & (obs.mother == obs.father)

    def reference(values: Triplet, metric: HeterosisMetric) -> np.ndarray:
        match metric:
            case HeterosisMetric.BPH:
                return np.select(
                    [mother_wins, father_wins, tied],
                    [values.mother, values.father, values.midparent],
                    default=np.nan,
                )
            case HeterosisMetric.MPH:
                return values.midparent
            case HeterosisMetric.BFH:
                return values.father

    for metric in HeterosisMetric:
        obs_ref = reference(obs, metric)
        frame = hybrids[["FID", "IID"]].assign(
            metric=metric, obs=(obs.f1 - obs_ref)[:, 0], obs_ref=obs_ref[:, 0]
        )
        if frame["obs"].isna().all():
            yield frame.iloc[:0], genetic.f1[:0]
            continue
        difference = genetic.f1 - reference(genetic, metric)
        valid = frame["obs"].notna().to_numpy() & np.isfinite(difference).all(axis=1)
        yield frame.loc[valid], difference[valid]


def compute_metrics(
    hybrids: pd.DataFrame,
    observations: pd.Series,
    predictions: pd.DataFrame,
    bph_mode: BetterParentMode,
) -> pd.DataFrame:
    """Contrast both fitted models against the same observed parent."""
    frames = []
    for frame, differences in contrast_matrices(
        hybrids, observations, predictions[["A_only", "A", "D"]], bph_mode
    ):
        frame["pred_A_only"], frame["pred_A"], frame["pred_D"] = differences.T
        frame["pred_AD"] = frame["pred_A"] + frame["pred_D"]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
