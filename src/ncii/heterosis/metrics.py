"""Compute observed and predicted contrasts against the same parental reference."""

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

    @property
    def pred_column(self) -> str:
        match self:
            case GeneticComponent.A:
                return "pred_A"
            case GeneticComponent.D:
                return "pred_D"
            case GeneticComponent.AD:
                return "pred_AD"


@dataclass(frozen=True, slots=True)
class Triplet:
    f1: np.ndarray
    mother: np.ndarray
    father: np.ndarray

    @classmethod
    def from_mapping(cls, hybrids: pd.DataFrame, values_by_id: pd.Series) -> Triplet:
        return cls(
            f1=hybrids["IID"].map(values_by_id).to_numpy(dtype=np.float64),
            mother=hybrids["Mother"].map(values_by_id).to_numpy(dtype=np.float64),
            father=hybrids["Father"].map(values_by_id).to_numpy(dtype=np.float64),
        )

    @property
    def midparent(self) -> np.ndarray:
        return 0.5 * (self.mother + self.father)


def compute_metrics(
    hybrids: pd.DataFrame,
    observations: pd.Series,
    predictions: pd.DataFrame,
    bph_mode: BetterParentMode,
) -> pd.DataFrame:
    """Choose the better parent by phenotype, averaging ties for all effects."""
    obs = Triplet.from_mapping(hybrids, observations)
    additive = Triplet.from_mapping(hybrids, predictions["A"])
    dominance = Triplet.from_mapping(hybrids, predictions["D"])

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

    frames: list[pd.DataFrame] = []
    for metric in HeterosisMetric:
        obs_ref = reference(obs, metric)
        obs_heterosis = obs.f1 - obs_ref
        pred_additive = additive.f1 - reference(additive, metric)
        pred_dominance = dominance.f1 - reference(dominance, metric)

        metric_df = pd.DataFrame(
            {
                "FID": hybrids["FID"].to_numpy(),
                "IID": hybrids["IID"].to_numpy(),
                "metric": metric,
                "obs": obs_heterosis,
                "obs_ref": obs_ref,
                GeneticComponent.A.pred_column: pred_additive,
                GeneticComponent.D.pred_column: pred_dominance,
                GeneticComponent.AD.pred_column: pred_additive + pred_dominance,
            }
        ).dropna()
        frames.append(metric_df)

    return pd.concat(frames, ignore_index=True)
