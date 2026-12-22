from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from doit.tools import create_folder
from scipy.stats import gaussian_kde

from ncii.io import read_fam, read_samples

__all__ = [
    "HeterosisMetric",
    "BetterParentMode",
    "GeneticComponent",
    "maternal_folds",
    "write_folds",
    "evaluate_cv",
    "summarize",
    "observed_percentages",
    "density_curve",
]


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


def compute_metrics(
    hybrids: pd.DataFrame,
    obs: Triplet,
    additive: Triplet,
    dominance: Triplet,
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
                    triplet: Triplet,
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


def maternal_folds(
    samples: pd.DataFrame, *, n_folds: int, repeats: int, seed: int
) -> pd.DataFrame:
    """Shuffle mothers once per repeat and share the resulting splits across traits."""
    hybrids = samples[samples["IID"].str.contains("~", regex=False)].copy()
    hybrids[["Mother", "Father"]] = hybrids["IID"].str.split("~", n=1, expand=True)
    mothers = np.sort(hybrids["Mother"].unique())
    rng = np.random.default_rng(seed)
    frames = []
    for repeat in range(1, repeats + 1):
        groups = np.array_split(rng.permutation(mothers), n_folds)
        assignment = {
            mother: fold
            for fold, group in enumerate(groups, start=1)
            for mother in group
        }
        frames.append(
            hybrids.assign(repeat=repeat, fold=hybrids["Mother"].map(assignment))
        )
    return pd.concat(frames, ignore_index=True)


def write_folds(
    sample_list: Path,
    fam_path: Path,
    fold_list: Path,
    directories: Mapping[tuple[int, int], Path],
    *,
    n_folds: int,
    repeats: int,
    seed: int,
) -> None:
    """Write maternal splits and the training and scoring samples for each fold."""
    samples = read_samples(sample_list)
    hybrids = maternal_folds(samples, n_folds=n_folds, repeats=repeats, seed=seed)
    hybrids.to_csv(fold_list, sep="\t", index=False)
    # Some mothers have genotypes but no phenotype or sample-list entry.
    genotyped = read_fam(fam_path)
    splits = hybrids.groupby(["repeat", "fold"])
    for split, directory in directories.items():
        test = splits.get_group(split)
        directory.mkdir(parents=True, exist_ok=True)
        held_out = set(test["IID"]) | set(test["Mother"])
        train = samples[~samples["IID"].isin(held_out)]
        train.to_csv(directory / "train.tsv", sep="\t", index=False)

        # Score the held-out F1 and both references under the same model.
        score = genotyped[genotyped["IID"].isin(held_out | set(test["Father"]))]
        score.to_csv(directory / "score.tsv", sep="\t", index=False)


def evaluate_cv(
    predictions: Mapping[tuple[int, int], Path],
    folds: Path,
    phenotype: Path,
    trait: str,
    output: Path,
    *,
    bph_mode: BetterParentMode = BetterParentMode.MAX,
) -> dict[str, Any]:
    """Pool out-of-fold contrasts after matching each F1 to its own fold's parents."""

    def run() -> None:
        hybrids = pd.read_table(
            folds, dtype={"FID": str, "IID": str, "Mother": str, "Father": str}
        )
        obs_by_id = pd.read_table(
            phenotype,
            usecols=["IID", trait],
            index_col="IID",
            dtype={"IID": str, trait: float},
        )[trait]
        frames = []
        splits = hybrids.groupby(["repeat", "fold"])
        for (repeat, fold), pred_path in predictions.items():
            test = cast(pd.DataFrame, splits.get_group((repeat, fold)))
            pred_by_id = pd.read_table(pred_path, index_col="IID", dtype={"IID": str})
            obs = Triplet.from_mapping(test, obs_by_id)
            additive = Triplet.from_mapping(test, pred_by_id["A"])
            dominance = Triplet.from_mapping(test, pred_by_id["D"])
            frame = compute_metrics(test, obs, additive, dominance, bph_mode)
            frame.insert(2, "repeat", repeat)
            frame.insert(3, "fold", fold)
            frames.append(frame)
        pd.concat(frames, ignore_index=True).to_csv(output, sep="\t", index=False)

    return {
        "file_dep": [folds, phenotype, *predictions.values()],
        "targets": [output],
        "actions": [(create_folder, [output.parent]), run],
        "clean": True,
    }


def summary_rows(trait: str, data: pd.DataFrame) -> list[dict[str, object]]:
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
                    "pred_pct": 100 * pred_mean / obs_ref_mean,
                    "obs_pct": 100 * obs_mean / obs_ref_mean,
                    "mean_ratio": pred_mean / obs_mean if obs_mean != 0 else np.nan,
                    "corr": obs.corr(pred),
                }
            )
    return rows


def variance_components(trait: str, data: pd.DataFrame) -> list[dict[str, object]]:
    # Normalize within each repeat before averaging the signed percentages.
    rows = []
    for metric, group in data.groupby("metric", sort=False):
        additive = group[GeneticComponent.A.pred_column]
        dominance = group[GeneticComponent.D.pred_column]
        total = group[GeneticComponent.AD.pred_column].var()
        var_a = additive.var()
        var_d = dominance.var()
        cov = additive.cov(dominance)
        rows.append(
            {
                "trait": trait,
                "metric": metric,
                "n": len(group),
                "var_A": var_a,
                "var_D": var_d,
                "cov_AD": cov,
                "var_pred_AD": total,
                "pct_var_A": 100 * var_a / total,
                "pct_var_D": 100 * var_d / total,
                "pct_twice_cov_AD": 200 * cov / total,
            }
        )
    return rows


def aggregate_repeats(data: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Give each complete CV repeat equal weight. Count each hybrid once."""
    groups = data.groupby(keys, sort=False)
    stats = [c for c in data.columns if c not in [*keys, "repeat", "n"]]
    return pd.concat(
        [
            groups.agg(n=("n", "first"), repeats=("repeat", "size")),
            groups[stats].mean(),
            groups[stats].std().add_suffix("_sd"),
        ],
        axis=1,
    ).reset_index()


def summarize(heterosis_paths: Mapping[str, Path], out_dir: Path) -> dict[str, Any]:
    """Report fold diagnostics, repeat estimates and their mean and SD."""
    by_fold = out_dir / "heterosis_summary_by_fold.tsv"
    by_repeat = out_dir / "heterosis_summary_by_repeat.tsv"
    summary = out_dir / "heterosis_summary.tsv"
    variance_by_repeat = out_dir / "variance_decomposition_by_repeat.tsv"
    variance = out_dir / "variance_decomposition.tsv"

    def run() -> None:
        rows = []
        fold_rows = []
        variance_rows = []
        for trait, path in heterosis_paths.items():
            data = pd.read_table(path, dtype={"FID": str, "IID": str, "metric": str})
            for repeat, group in data.groupby("repeat"):
                rows.extend(
                    {"repeat": repeat, **row} for row in summary_rows(trait, group)
                )
                variance_rows.extend(
                    {"repeat": repeat, **row}
                    for row in variance_components(trait, group)
                )
                for fold, test in group.groupby("fold"):
                    fold_rows.extend(
                        {"repeat": repeat, "fold": fold, **row}
                        for row in summary_rows(trait, test)
                    )
        pd.DataFrame(fold_rows).to_csv(by_fold, sep="\t", index=False)
        estimates = pd.DataFrame(rows)
        estimates.to_csv(by_repeat, sep="\t", index=False)
        aggregate_repeats(estimates, ["trait", "metric", "component"]).to_csv(
            summary, sep="\t", index=False
        )
        variances = pd.DataFrame(variance_rows)
        variances.to_csv(variance_by_repeat, sep="\t", index=False)
        aggregate_repeats(variances, ["trait", "metric"]).to_csv(
            variance, sep="\t", index=False
        )

    return {
        "file_dep": list(heterosis_paths.values()),
        "targets": [by_fold, by_repeat, summary, variance_by_repeat, variance],
        "actions": [(create_folder, [out_dir]), run],
        "clean": True,
    }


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
