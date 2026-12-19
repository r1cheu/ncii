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
    trait_col = str(df.columns[2])
    df.columns = ["FID", "IID", trait_col]
    df[trait_col] = pd.to_numeric(df[trait_col], errors="coerce")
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
        ).drop_duplicates()
        sample_list = read_samples(sample_path)
        observed = _read_trait(pheno_path, col)[ids].drop_duplicates()
        common = fam.merge(sample_list, on=ids).merge(observed, on=ids)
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
    sample: Path | str | None = None,
    sample_output: Path | str | None = None,
) -> dict[str, Any]:
    """Build a doit task dict removing phenotype outliers (median +/- 4 MAD)."""
    pheno_path = Path(path)
    out = Path(output)
    file_dep = [pheno_path]
    targets = [out]
    sample_path: Path | None = None
    if sample is not None:
        sample_path = Path(sample)
        file_dep.append(sample_path)
    sample_out: Path | None = None
    if sample_output is not None:
        sample_out = Path(sample_output)
        if sample_path is not None and sample_path.resolve() == sample_out.resolve():
            raise ValueError("sample_output must differ from sample")
        targets.append(sample_out)

    def _run() -> None:
        df = _read_trait(pheno_path, col)
        if sample_path is not None:
            df = df.merge(read_samples(sample_path), on=["FID", "IID"])
        if not df.empty:
            values = df.iloc[:, 2]
            med = float(values.median())
            mad = float(median_abs_deviation(values, scale="normal"))
            if mad > 0:
                df = df[values.between(med - 4 * mad, med + 4 * mad)]
        df.to_csv(out, sep="\t", index=False)
        if sample_out is not None:
            df[["FID", "IID"]].drop_duplicates().to_csv(
                sample_out, sep="\t", index=False
            )

    actions: list[Any] = [(create_folder, [out.parent])]
    if sample_out is not None and sample_out.parent != out.parent:
        actions.append((create_folder, [sample_out.parent]))
    actions.append(_run)

    return {
        "file_dep": file_dep,
        "targets": targets,
        "actions": actions,
        "clean": True,
    }
