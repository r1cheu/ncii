"""Intersect phenotype records with genotypes and filter trait outliers."""

from pathlib import Path

import pandas as pd
from scipy.stats import median_abs_deviation

from ncii.samples import read_fam, read_samples
from ncii.traits import TRAIT_NAMES

__all__ = ["intersect_sample", "remove_outlier"]


def read_trait(phenotype: Path, col: int) -> pd.DataFrame:
    """Read one trait. Column zero is the first trait after IID."""
    df = pd.read_table(
        phenotype,
        usecols=[0, 1, col + 2],
        dtype={0: str, 1: str},
    )
    trait_col = df.columns[2]
    df[trait_col] = pd.to_numeric(df[trait_col])
    return df.dropna().rename(columns=TRAIT_NAMES)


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
    values = df.iloc[:, 2]
    med = values.median()
    mad = median_abs_deviation(values, scale="normal")
    if mad > 0:
        df = df[values.between(med - 4 * mad, med + 4 * mad)]
    df.to_csv(output, sep="\t", index=False)
    df[ids].to_csv(sample_output, sep="\t", index=False)
