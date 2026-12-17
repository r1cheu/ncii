from pathlib import Path

import pandas as pd
from scipy.stats import median_abs_deviation

from ncii.io import read_samples


def intersect_samples(
    sample: Path | str,
    phenotype: Path | str,
    bfile: Path | str,
    col: int = 0,
) -> pd.DataFrame:
    """Intersect sample list, non-missing phenotype records, and PLINK .fam."""
    fam = pd.read_csv(
        f"{bfile}.fam",
        sep=r"\s+",
        header=None,
        usecols=[0, 1],
        names=["FID", "IID"],
        dtype=str,
    ).drop_duplicates(subset=["FID", "IID"])
    sample_list = read_samples(sample)
    pheno_df = pd.read_table(
        phenotype,
        usecols=[0, 1, col + 2],
        header=0,
        dtype={0: str, 1: str},
    )
    pheno_df.columns = ["FID", "IID", "pheno"]
    pheno_df["pheno"] = pd.to_numeric(pheno_df["pheno"], errors="coerce")
    pheno_df = pheno_df.dropna().drop_duplicates(subset=["FID", "IID"])[["FID", "IID"]]
    return fam.merge(sample_list, on=["FID", "IID"], how="inner").merge(
        pheno_df, on=["FID", "IID"], how="inner"
    )


def filter_outliers(
    phenotype: Path | str,
    col: int,
    sample: Path | str | None = None,
    *,
    mad_threshold: float = 4.0,
) -> pd.DataFrame:
    """Remove phenotype outliers outside median +/- mad_threshold normal-scaled MAD."""
    df = pd.read_table(
        phenotype,
        usecols=[0, 1, col + 2],
        dtype={0: str, 1: str},
    )
    trait_col = str(df.columns[2])
    df.columns = ["FID", "IID", trait_col]
    df[trait_col] = pd.to_numeric(df[trait_col], errors="coerce")
    df = df.dropna()
    if sample is not None:
        keep = read_samples(sample)
        df = df.merge(keep, on=["FID", "IID"], how="inner")
    if not df.empty:
        med = float(df[trait_col].median())
        mad = float(median_abs_deviation(df[trait_col], scale="normal"))
        if mad > 0:
            lower = med - mad_threshold * mad
            upper = med + mad_threshold * mad
            df = df[df[trait_col].between(lower, upper)]
    return df
