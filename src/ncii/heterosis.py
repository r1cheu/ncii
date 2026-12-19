from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd

from ncii.io import read_samples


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


_HETEROSIS_COLUMNS: tuple[str, ...] = (
    "FID",
    "IID",
    "metric",
    "obs",
    "obs_ref",
    *(component.pred_column for component in GeneticComponent),
)

_SUMMARY_COLUMNS: tuple[str, ...] = (
    "trait",
    "metric",
    "component",
    "n",
    "obs_mean",
    "pred_mean",
    "mean_ratio",
    "corr",
)


@dataclass(frozen=True, slots=True)
class _Triplet:
    f1: np.ndarray
    mother: np.ndarray
    father: np.ndarray

    @classmethod
    def from_mapping(cls, hybrids: pd.DataFrame, values_by_id: pd.Series) -> _Triplet:
        return cls(
            f1=hybrids["IID"].map(values_by_id).to_numpy(dtype=np.float64),
            mother=hybrids["Mother"].map(values_by_id).to_numpy(dtype=np.float64),
            father=hybrids["Father"].map(values_by_id).to_numpy(dtype=np.float64),
        )


def compute_heterosis(
    pred: Path | str,
    phenotype: Path | str,
    sample: Path | str,
    trait: str,
    *,
    metrics: Sequence[HeterosisMetric] = tuple(HeterosisMetric),
    bph_mode: BetterParentMode = BetterParentMode.MAX,
    sep: str = "~",
) -> pd.DataFrame:
    """Compute per-hybrid observed and predicted (A, D, A+D) heterosis for GS IDs."""
    sample_df = read_samples(sample)
    hybrids = sample_df.loc[sample_df["IID"].str.contains(sep, regex=False)].copy()
    if hybrids.empty or not metrics:
        return pd.DataFrame(columns=list(_HETEROSIS_COLUMNS))

    parents = hybrids["IID"].str.split(sep, n=1, expand=True)
    hybrids["Mother"] = parents[0]
    hybrids["Father"] = parents[1]

    pred_df = pd.read_table(pred, dtype={"FID": str, "IID": str})
    pred_df["A"] = pd.to_numeric(pred_df["A"], errors="coerce")
    pred_df["D"] = pd.to_numeric(pred_df["D"], errors="coerce")
    pred_by_id = pred_df.drop_duplicates(subset=["IID"]).set_index("IID")[["A", "D"]]

    pheno_df = pd.read_table(
        phenotype,
        usecols=["IID", trait],
        dtype={"IID": str},
    )
    pheno_df[trait] = pd.to_numeric(pheno_df[trait], errors="coerce")
    obs_by_id = pheno_df.groupby("IID")[trait].mean()

    obs = _Triplet.from_mapping(hybrids, obs_by_id)
    additive = _Triplet.from_mapping(hybrids, pred_by_id["A"])
    dominance = _Triplet.from_mapping(hybrids, pred_by_id["D"])

    frames: list[pd.DataFrame] = []
    for metric in metrics:
        match metric:
            case HeterosisMetric.BPH:
                both_obs = np.isfinite(obs.mother) & np.isfinite(obs.father)
                if bph_mode is BetterParentMode.MAX:
                    mother_wins = both_obs & (obs.mother > obs.father)
                    father_wins = both_obs & (obs.father > obs.mother)
                else:
                    mother_wins = both_obs & (obs.mother < obs.father)
                    father_wins = both_obs & (obs.father < obs.mother)
                tied = both_obs & (obs.mother == obs.father)

                def pick_obs_better(
                    triplet: _Triplet,
                    mother_mask: np.ndarray = mother_wins,
                    father_mask: np.ndarray = father_wins,
                    tied_mask: np.ndarray = tied,
                ) -> np.ndarray:
                    selected = np.full(len(triplet.f1), np.nan, dtype=np.float64)
                    selected = np.where(mother_mask, triplet.mother, selected)
                    selected = np.where(father_mask, triplet.father, selected)
                    return np.where(
                        tied_mask, 0.5 * (triplet.mother + triplet.father), selected
                    )

                obs_ref = pick_obs_better(obs)
                obs_heterosis = obs.f1 - obs_ref
                pred_additive = additive.f1 - pick_obs_better(additive)
                pred_dominance = dominance.f1 - pick_obs_better(dominance)
            case HeterosisMetric.MPH:
                obs_ref = 0.5 * (obs.mother + obs.father)
                obs_heterosis = obs.f1 - obs_ref
                pred_additive = additive.f1 - 0.5 * (additive.mother + additive.father)
                pred_dominance = dominance.f1 - 0.5 * (
                    dominance.mother + dominance.father
                )
            case HeterosisMetric.BFH:
                obs_ref = obs.father
                obs_heterosis = obs.f1 - obs_ref
                pred_additive = additive.f1 - additive.father
                pred_dominance = dominance.f1 - dominance.father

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


def summarize_heterosis(
    heterosis_paths: Mapping[str, Path | str],
) -> pd.DataFrame:
    """Aggregate mean ratio and correlation across traits and metrics."""
    rows: list[dict[str, object]] = []
    for trait, path in heterosis_paths.items():
        heterosis_df = pd.read_table(
            path,
            dtype={"FID": str, "IID": str, "metric": str},
        )
        for metric, group in heterosis_df.groupby("metric", sort=False):
            for component in GeneticComponent:
                pred_col = component.pred_column
                sub = group[["obs", pred_col]].dropna()
                count = len(sub)
                if count == 0:
                    obs_mean = pred_mean = mean_ratio = corr = np.nan
                else:
                    obs_arr = sub["obs"].to_numpy(dtype=np.float64)
                    pred_arr = sub[pred_col].to_numpy(dtype=np.float64)
                    obs_mean = float(obs_arr.mean())
                    pred_mean = float(pred_arr.mean())
                    mean_ratio = pred_mean / obs_mean if obs_mean != 0.0 else np.nan
                    if count >= 2 and obs_arr.std() > 0.0 and pred_arr.std() > 0.0:
                        corr = float(np.corrcoef(obs_arr, pred_arr)[0, 1])
                    else:
                        corr = np.nan
                rows.append(
                    {
                        "trait": trait,
                        "metric": str(metric),
                        "component": component,
                        "n": count,
                        "obs_mean": obs_mean,
                        "pred_mean": pred_mean,
                        "mean_ratio": mean_ratio,
                        "corr": corr,
                    }
                )
    return pd.DataFrame(rows, columns=list(_SUMMARY_COLUMNS))
