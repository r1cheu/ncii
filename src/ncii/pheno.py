from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd
from doit.tools import create_folder
from scipy.stats import median_abs_deviation

from ncii.io import read_fam, read_samples

__all__ = ["hybrid_samples", "intersect_sample", "remove_outlier"]


def hybrid_samples(
    sample_list: Path, phenotype: Path, columns: Iterable[str] = ()
) -> pd.DataFrame:
    """Select F1s in sample-list order, optionally including pedigree columns."""
    ids = ["FID", "IID"]
    data = pd.read_table(
        phenotype, usecols=[*ids, "Type", *columns], dtype={"FID": str, "IID": str}
    )
    return read_samples(sample_list).merge(
        data.loc[data["Type"] == "Hybrid"], on=ids, validate="one_to_one"
    )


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

    def run() -> None:
        ids = ["FID", "IID"]
        fam = read_fam(fam_path)
        sample_list = read_samples(sample_path)
        observed = read_trait(pheno_path, col)[ids]
        common = fam.merge(sample_list, on=ids, validate="one_to_one").merge(
            observed, on=ids, validate="one_to_one"
        )
        common.to_csv(out, sep="\t", index=False)

    return {
        "file_dep": [sample_path, pheno_path, fam_path],
        "targets": [out],
        "actions": [
            (create_folder, [out.parent]),
            run,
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

    def run() -> None:
        ids = ["FID", "IID"]
        df = read_trait(pheno_path, col).merge(read_samples(sample_path), on=ids)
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
        "actions": [(create_folder, [out.parent]), run],
        "clean": True,
    }
