"""Intersect phenotype records with genotypes and filter trait outliers."""

from pathlib import Path

import pandas as pd
from scipy.stats import median_abs_deviation

from ncii.samples import read_fam, read_samples

__all__ = ["inlier_mask", "intersect_sample", "remove_outlier"]


def read_trait(phenotype: Path, col: int) -> pd.DataFrame:
    """Read one trait. Column zero is the first trait after IID."""
    df = pd.read_table(
        phenotype,
        usecols=[0, 1, col + 2],
        dtype={0: str, 1: str},
    )
    trait_col = df.columns[2]
    df[trait_col] = pd.to_numeric(df[trait_col])
    return df.dropna()


def intersect_sample(
    sample: Path, phenotype: Path, fam: Path, col: int, output: Path
) -> None:
    ids = ["FID", "IID"]
    observed = read_trait(phenotype, col)[ids]
    common = (
        read_fam(fam)
        .merge(read_samples(sample), on=ids, validate="one_to_one")
        .merge(observed, on=ids, validate="one_to_one")
    )
    common.to_csv(output, sep="\t", index=False)


def remove_outlier(
    phenotype: Path, col: int, sample: Path, output: Path, sample_output: Path
) -> None:
    """Retain observations within four scaled median absolute deviations."""
    ids = ["FID", "IID"]
    df = read_trait(phenotype, col).merge(read_samples(sample), on=ids)
    df = df.loc[inlier_mask(df.iloc[:, 2])]
    df.to_csv(output, sep="\t", index=False)
    df[ids].to_csv(sample_output, sep="\t", index=False)


def inlier_mask(values: pd.Series) -> pd.Series:
    """Identify observations within four scaled median absolute deviations."""
    observed = values.dropna()
    if observed.empty:
        return values.notna()
    med = observed.median()
    mad = median_abs_deviation(observed, scale="normal")
    if mad > 0:
        return values.between(med - 4 * mad, med + 4 * mad)
    return values.notna()
