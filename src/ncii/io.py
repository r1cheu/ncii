from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Estimate:
    value: float
    se: float
    ratio: float


@dataclass(frozen=True)
class RemlSummary:
    log_likelihood: float
    fixed_effects: pd.Series
    variances: dict[str, Estimate]


def read_samples(path: Path | str) -> pd.DataFrame:
    """Read a headered sample table into deduplicated (FID, IID) string columns."""
    df = pd.read_table(path, usecols=[0, 1], header=0, dtype=str)
    df.columns = ["FID", "IID"]
    return df.dropna().drop_duplicates(subset=["FID", "IID"])


def read_reml_summary(path: Path | str) -> RemlSummary:
    """Parse a gelex REML .summary TSV file."""
    df = pd.read_table(path, na_values=["-"])
    log_likelihood = float(df.loc[df["term"] == "logL", "estimate"].iloc[0])
    fixed_effects = (
        df.loc[df["type"] == "fixed"].set_index("term")["estimate"].astype(float)
    )
    var_rows = df.loc[df["type"] == "variance"]
    variances = {
        str(term): Estimate(value=float(est), se=float(se), ratio=float(ratio))
        for term, est, se, ratio in zip(
            var_rows["term"],
            var_rows["estimate"],
            var_rows["se"],
            var_rows["ratio"],
            strict=True,
        )
    }
    return RemlSummary(
        log_likelihood=log_likelihood,
        fixed_effects=fixed_effects,
        variances=variances,
    )


def read_grm_tril(prefix: Path | str) -> tuple[np.ndarray, int]:
    """Read a binary lower-triangular GRM (.bin + .id)."""
    with Path(f"{prefix}.id").open() as f:
        n = sum(1 for line in f if line.strip())
    tril = np.fromfile(f"{prefix}.bin", dtype=np.float32).astype(np.float64)
    return tril, n
