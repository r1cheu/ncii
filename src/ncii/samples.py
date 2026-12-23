"""Sample identifiers and pedigree selection shared by NCII analyses."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

__all__ = ["read_samples", "read_fam", "hybrid_samples", "population_from_sample_list"]


def population_from_sample_list(sample_list: Path) -> str:
    """Read the WA or TL token from the original sample-list filename."""
    return next(part for part in sample_list.stem.split("_") if part in {"WA", "TL"})


def read_samples(path: Path | str) -> pd.DataFrame:
    return pd.read_table(path, usecols=["FID", "IID"], dtype=str)


def read_fam(path: Path | str) -> pd.DataFrame:
    """Read sample IDs from the first two columns of a PLINK .fam file."""
    return pd.read_csv(
        path, sep=r"\s+", header=None, usecols=[0, 1], names=["FID", "IID"], dtype=str
    )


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
