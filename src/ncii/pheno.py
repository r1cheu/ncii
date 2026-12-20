from pathlib import Path
from typing import Any

import pandas as pd
from doit.tools import create_folder
from scipy.stats import median_abs_deviation

from ncii.io import read_samples


def _read_trait(phenotype: Path, col: int) -> pd.DataFrame:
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
    sample: Path | str,
    phenotype: Path | str,
    bfile: Path | str,
    output: Path | str,
    col: int = 0,
) -> dict[str, Any]:
    """Build a doit task dict intersecting sample list, phenotype, and PLINK .fam."""
    sample_path = Path(sample)
    pheno_path = Path(phenotype)
    fam_path = Path(f"{bfile}.fam")
    out = Path(output)

    def _run() -> None:
        ids = ["FID", "IID"]
        fam = pd.read_csv(
            fam_path,
            sep=r"\s+",
            header=None,
            usecols=[0, 1],
            names=ids,
            dtype=str,
        )
        sample_list = read_samples(sample_path)
        observed = _read_trait(pheno_path, col)[ids]
        common = fam.merge(sample_list, on=ids, validate="one_to_one").merge(
            observed, on=ids, validate="one_to_one"
        )
        common.to_csv(out, sep="\t", index=False)

    return {
        "file_dep": [sample_path, pheno_path, fam_path],
        "targets": [out],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }


def remove_outlier(
    path: Path | str,
    col: int,
    output: Path | str,
    sample: Path | str,
    sample_output: Path | str,
) -> dict[str, Any]:
    """Build a doit task dict removing phenotype outliers (median +/- 4 MAD)."""
    pheno_path = Path(path)
    out = Path(output)
    sample_path = Path(sample)
    sample_out = Path(sample_output)

    def _run() -> None:
        ids = ["FID", "IID"]
        df = _read_trait(pheno_path, col).merge(read_samples(sample_path), on=ids)
        values = df.iloc[:, 2]
        med = values.median()
        mad = median_abs_deviation(values, scale="normal")
        if mad > 0:
            df = df[values.between(med - 4 * mad, med + 4 * mad)]
        df.to_csv(out, sep="\t", index=False)
        df[ids].to_csv(sample_out, sep="\t", index=False)

    return {
        "file_dep": [pheno_path, sample_path],
        "targets": [out, sample_out],
        "actions": [(create_folder, [out.parent]), _run],
        "clean": True,
    }
