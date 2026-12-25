"""Approval-decade slopes for paired NCII BayesC marker-effect draws."""

from pathlib import Path

import gelexy
import numpy as np
import pandas as pd

from ncii.plink import bfile_path
from ncii.prediction.bayesc import encoded_genotypes

from .frequency_analysis import IDS

COMPONENTS = {"GEBV": gelexy.GeneticMode.A, "GEDD": gelexy.GeneticMode.D}


def model_files(directory: Path) -> list[Path]:
    """Commercial genotypes and fitted NCII model for one trait."""
    return [
        *bfile_path(directory / "genome"),
        directory / "mcmc.effect",
        directory / "mcmc.lut",
        directory / "mcmc.draws.csc",
    ]


def slope_weights(
    samples: pd.DataFrame, panel: pd.DataFrame, *, adjust_het: bool
) -> np.ndarray:
    """Return the OLS decade row in BED order, zero outside the panel."""
    design = pd.DataFrame(
        {"intercept": 1.0, "decade": (panel["approval_year"] - 2000) / 10}
    )
    if adjust_het:
        design["genome_het"] = panel["genome_het"]
    indices = pd.MultiIndex.from_frame(samples[IDS]).get_indexer(
        pd.MultiIndex.from_frame(panel[IDS])
    )
    if (indices < 0).any():
        raise ValueError("Dated hybrids missing from the BayesC prediction BED")
    weights = np.zeros(len(samples))
    weights[indices] = np.linalg.pinv(design.to_numpy())[1]
    return weights


def trait_slopes(
    directory: Path, data: pd.DataFrame, *, adjust_het: bool
) -> pd.DataFrame:
    """Project the decade contrast once per panel, then apply every joint draw."""
    samples, _, encoded = encoded_genotypes(
        directory / "genome", directory / "mcmc.effect", directory / "mcmc.lut"
    )
    draws = gelexy.CscReader(str(directory / "mcmc.draws.csc"))
    coefficients = {
        name: draws[f"genetic/{mode.name}/coefficients"]
        for name, mode in COMPONENTS.items()
    }
    tables = []
    for panel, group in data.groupby("panel", sort=False):
        weights = slope_weights(samples, group, adjust_het=adjust_het)
        # w @ (genotypes @ draws) is identical to fitting each projected score.
        # Multiply on the left first to avoid a hybrids-by-draws matrix.
        slopes = pd.DataFrame(
            {
                name: (weights @ encoded[mode]) @ coefficients[name]
                for name, mode in COMPONENTS.items()
            }
        )
        tables.append(slopes.assign(panel=panel, draw=np.arange(1, len(slopes) + 1)))
    return pd.concat(tables, ignore_index=True)


def posterior_slopes(
    observations: pd.DataFrame, bayesc_dir: Path, *, adjust_het: bool
) -> pd.DataFrame:
    """Keep matching draw indices for both components and panels within trait."""
    tables = []
    for trait, data in observations.groupby("trait", sort=False):
        slopes = trait_slopes(bayesc_dir / str(trait), data, adjust_het=adjust_het)
        tables.append(slopes.assign(trait=trait, het_adjusted=adjust_het))
    return pd.concat(tables, ignore_index=True)


def summarize(slopes: pd.DataFrame) -> pd.DataFrame:
    """Report NCII effect uncertainty separately from the commercial HC3 analysis."""
    keys = ["panel", "trait", "het_adjusted"]
    draws = slopes.melt(
        id_vars=keys,
        value_vars=list(COMPONENTS),
        var_name="measure",
        value_name="slope",
    )
    return (
        draws.groupby([*keys, "measure"], sort=False)["slope"]
        .agg(
            beta_per_decade="mean",
            posterior_sd="std",
            cri_low=lambda x: x.quantile(0.025),
            cri_high=lambda x: x.quantile(0.975),
            prob_positive=lambda x: (x > 0).mean(),
            n_draws="size",
        )
        .reset_index()
    )
