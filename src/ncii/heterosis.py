from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from doit.tools import create_folder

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


def _compute_metrics(
    hybrids: pd.DataFrame,
    obs: _Triplet,
    additive: _Triplet,
    dominance: _Triplet,
    bph_mode: BetterParentMode,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for metric in HeterosisMetric:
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


def evaluate(
    pred: Path | str,
    phenotype: Path | str,
    sample: Path | str,
    trait: str,
    output: Path | str,
    *,
    bph_mode: BetterParentMode = BetterParentMode.MAX,
) -> dict[str, Any]:
    """Build a doit task dict computing per-hybrid observed and predicted heterosis."""
    pred_path = Path(pred)
    pheno_path = Path(phenotype)
    sample_path = Path(sample)
    out = Path(output)

    def _run() -> None:
        sep = "~"
        sample_df = read_samples(sample_path)
        hybrids = sample_df.loc[sample_df["IID"].str.contains(sep, regex=False)].copy()
        parents = hybrids["IID"].str.split(sep, n=1, expand=True)
        hybrids["Mother"] = parents[0]
        hybrids["Father"] = parents[1]

        pred_by_id = pd.read_table(
            pred_path, index_col="IID", dtype={"IID": str, "A": float, "D": float}
        )
        obs_by_id = pd.read_table(
            pheno_path,
            usecols=["IID", trait],
            index_col="IID",
            dtype={"IID": str, trait: float},
        )[trait]

        obs = _Triplet.from_mapping(hybrids, obs_by_id)
        additive = _Triplet.from_mapping(hybrids, pred_by_id["A"])
        dominance = _Triplet.from_mapping(hybrids, pred_by_id["D"])

        df = _compute_metrics(hybrids, obs, additive, dominance, bph_mode)
        df.to_csv(out, sep="\t", index=False)

    return {
        "file_dep": [pred_path, pheno_path, sample_path],
        "targets": [out],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }


def _summary_rows(trait: str, data: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for metric, group in data.groupby("metric", sort=False):
        obs = group["obs"]
        obs_mean = obs.mean()
        obs_ref_mean = group["obs_ref"].mean()
        for component in GeneticComponent:
            pred = group[component.pred_column]
            pred_mean = pred.mean()
            rows.append(
                {
                    "trait": trait,
                    "metric": str(metric),
                    "component": component,
                    "n": len(group),
                    "obs_mean": obs_mean,
                    "obs_ref_mean": obs_ref_mean,
                    "pred_mean": pred_mean,
                    "mean_ratio": pred_mean / obs_mean if obs_mean != 0 else np.nan,
                    "corr": obs.corr(pred),
                }
            )
    return rows


def summarize(
    heterosis_paths: Mapping[str, Path | str],
    output: Path | str,
) -> dict[str, Any]:
    """Build a doit task dict summarizing heterosis evaluation across traits."""
    paths = {trait: Path(path) for trait, path in heterosis_paths.items()}
    out = Path(output)

    def _run() -> None:
        rows = []
        for trait, path in paths.items():
            data = pd.read_table(path, dtype={"FID": str, "IID": str, "metric": str})
            rows.extend(_summary_rows(trait, data))
        pd.DataFrame(rows).to_csv(out, sep="\t", index=False)

    return {
        "file_dep": list(paths.values()),
        "targets": [out],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }
