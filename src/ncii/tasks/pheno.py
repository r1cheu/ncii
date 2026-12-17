from pathlib import Path
from typing import Any

import pandas as pd
from doit.tools import create_folder
from scipy.stats import median_abs_deviation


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
        fam = pd.read_csv(
            fam_path,
            sep=r"\s+",
            header=None,
            usecols=[0, 1],
            names=["FID", "IID"],
            dtype=str,
        ).drop_duplicates(subset=["FID", "IID"])
        sample_list = pd.read_table(
            sample_path,
            usecols=[0, 1],
            header=0,
            dtype=str,
        )
        sample_list.columns = ["FID", "IID"]
        sample_list = sample_list.dropna().drop_duplicates(subset=["FID", "IID"])
        pheno_df = pd.read_table(
            pheno_path,
            usecols=[0, 1, col + 2],
            header=0,
            dtype={0: str, 1: str},
        )
        pheno_df.columns = ["FID", "IID", "pheno"]
        pheno_df["pheno"] = pd.to_numeric(pheno_df["pheno"], errors="coerce")
        pheno_df = pheno_df.dropna().drop_duplicates(subset=["FID", "IID"])[
            ["FID", "IID"]
        ]
        common = fam.merge(sample_list, on=["FID", "IID"], how="inner").merge(
            pheno_df, on=["FID", "IID"], how="inner"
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
    sample: Path | str | None = None,
    sample_output: Path | str | None = None,
) -> dict[str, Any]:
    """Remove phenotype outliers outside median +/- 4 normal-scaled MAD."""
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
        df = pd.read_table(
            pheno_path,
            usecols=[0, 1, col + 2],
            dtype={0: str, 1: str},
        )
        trait_col = str(df.columns[2])
        df.columns = ["FID", "IID", trait_col]
        df[trait_col] = pd.to_numeric(df[trait_col], errors="coerce")
        df = df.dropna()
        if sample_path is not None:
            keep = pd.read_table(
                sample_path,
                usecols=[0, 1],
                header=0,
                dtype=str,
            )
            keep.columns = ["FID", "IID"]
            keep = keep.dropna().drop_duplicates(subset=["FID", "IID"])
            df = df.merge(keep, on=["FID", "IID"], how="inner")
        if not df.empty:
            med = float(df[trait_col].median())
            mad = float(median_abs_deviation(df[trait_col], scale="normal"))
            if mad > 0:
                lower = med - 4.0 * mad
                upper = med + 4.0 * mad
                df = df[df[trait_col].between(lower, upper)]
        df.to_csv(out, sep="\t", index=False)
        if sample_out is not None:
            df[["FID", "IID"]].drop_duplicates(subset=["FID", "IID"]).to_csv(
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
