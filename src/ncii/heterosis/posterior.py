"""Full-sample BayesC decomposition of observed heterosis."""

from collections.abc import Mapping
from pathlib import Path

import gelexy
import numpy as np
import pandas as pd

from ncii.prediction.bayesc import encoded_genotypes
from ncii.samples import read_samples

from .metrics import BetterParentMode, GeneticComponent, contrast_matrices
from .validation import hybrid_pedigree


def posterior_scores(directory: Path) -> pd.DataFrame:
    """Score all A draws followed by the matching D draws, in BED sample order."""
    samples, _, encoded = encoded_genotypes(
        directory / "genome", directory / "mcmc.effect", directory / "mcmc.lut"
    )
    draws = gelexy.CscReader(str(directory / "mcmc.draws.csc"))
    scores = [
        encoded[mode] @ draws[f"genetic/{mode.name}/coefficients"]
        for mode in (gelexy.GeneticMode.A, gelexy.GeneticMode.D)
    ]
    return pd.DataFrame(np.column_stack(scores), index=samples["IID"])


def draw_statistics(
    observed: pd.DataFrame, additive: np.ndarray, dominance: np.ndarray
) -> pd.DataFrame:
    """Each column represents one joint draw. Each row represents one cross."""
    mean_a = additive.mean(axis=0)
    mean_d = dominance.mean(axis=0)
    cov = np.einsum("ij,ij->j", additive - mean_a, dominance - mean_d) / (
        len(observed) - 1
    )
    var_a = additive.var(axis=0, ddof=1)
    var_d = dominance.var(axis=0, ddof=1)
    return pd.DataFrame(
        {
            "metric": observed["metric"].iloc[0],
            "n": len(observed),
            "draw": np.arange(1, len(mean_a) + 1),
            "obs_mean": observed["obs"].mean(),
            "obs_ref_mean": observed["obs_ref"].mean(),
            "var_obs": observed["obs"].var(),
            "mean_A": mean_a,
            "mean_D": mean_d,
            "mean_AD": mean_a + mean_d,
            "var_A": var_a,
            "var_D": var_d,
            "cov_AD": cov,
            "var_AD": (additive + dominance).var(axis=0, ddof=1),
        }
    )


def decompose(
    directory: Path,
    sample_list: Path,
    phenotype: Path,
    trait: str,
    bph_mode: BetterParentMode,
) -> pd.DataFrame:
    """Use the same observed crosses and parental references as validation."""
    hybrids = hybrid_pedigree(read_samples(sample_list))
    observations = pd.read_table(
        phenotype, usecols=["IID", trait], index_col="IID", dtype={"IID": str}
    )[trait]
    scores = posterior_scores(directory)
    tables = []
    for observed, differences in contrast_matrices(
        hybrids, observations, scores, bph_mode
    ):
        if observed.empty:
            continue
        additive, dominance = np.hsplit(differences, 2)
        tables.append(draw_statistics(observed, additive, dominance))
    return pd.concat(tables, ignore_index=True)


def summarize_draws(name: str, values: pd.Series) -> dict[str, float]:
    low, high = values.quantile([0.025, 0.975])
    return {
        name: values.mean(),
        f"{name}_sd": values.std(),
        f"{name}_cri_low": low,
        f"{name}_cri_high": high,
    }


def posterior_tables(paths: Mapping[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize ratios after computing them within each draw."""
    means = []
    variances = []
    for trait, path in paths.items():
        for metric, group in pd.read_table(path).groupby("metric", sort=False):
            first = group.iloc[0]
            keys = dict(trait=trait, metric=metric, n=first["n"], n_draws=len(group))
            ref = first["obs_ref_mean"]
            obs = first["obs_mean"]
            for component in GeneticComponent:
                values = group[f"mean_{component.name}"]
                means.append(
                    {
                        **keys,
                        "component": component,
                        "obs_mean": obs,
                        "obs_ref_mean": ref,
                        "obs_pct": 100 * obs / ref,
                        **summarize_draws("mean", values),
                        **summarize_draws("pct_ref", 100 * values / ref),
                        **summarize_draws(
                            "pct_obs", 100 * values / obs if obs else values * np.nan
                        ),
                    }
                )

            total = first["var_obs"]
            row = {**keys, "var_obs": total}
            for name in ("var_A", "var_D", "cov_AD", "var_AD"):
                values = group[name]
                row.update(summarize_draws(name, values))
                if name == "cov_AD":
                    row.update(
                        summarize_draws("pct_twice_cov_AD", 200 * values / total)
                    )
                else:
                    row.update(summarize_draws(f"pct_{name}", 100 * values / total))
            variances.append(row)
    return pd.DataFrame(means), pd.DataFrame(variances)
