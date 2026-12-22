"""Variance components and collinearity across traits."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from .formats import read_grm_tril, read_reml_summary

__all__ = ["variance_table", "median_kernel_cosine", "median_vc_correlation"]


def variance_table(
    profile_summary: Path,
    reml_summaries: Mapping[str, Path],
    components: Mapping[str, str],
) -> tuple[pd.DataFrame, bool]:
    """Scale estimates and intervals to percentages and adjust across all traits."""
    ci_df = pd.read_table(profile_summary)
    rows: list[dict[str, float | str]] = []
    has_ridge = False

    for trait, summary_path in reml_summaries.items():
        summary = read_reml_summary(summary_path)
        total_var = sum(est.value for est in summary.variances.values())
        trait_ci = ci_df[ci_df["trait"] == trait].set_index("component")
        ridge_est = summary.variances.get("ridge")
        has_ridge = has_ridge or (ridge_est is not None)

        row: dict[str, float | str] = {
            "trait": trait,
            "ridge": ridge_est.ratio * 100.0 if ridge_est is not None else 0.0,
        }
        h2 = 0.0
        for key, term in components.items():
            pct = summary.variances[term].ratio * 100.0
            ci_lo = float(trait_ci.loc[term, "ci_low"]) / total_var * 100.0
            ci_hi = float(trait_ci.loc[term, "ci_high"]) / total_var * 100.0
            row[key] = pct
            row[f"{key}_lo"] = ci_lo
            row[f"{key}_hi"] = ci_hi
            row[f"{key}_p"] = float(trait_ci.loc[term, "pval"])
            h2 += pct
        row["H2"] = h2
        rows.append(row)

    table = pd.DataFrame(rows)
    for key in components:
        table[f"{key}_q"] = false_discovery_control(
            table[f"{key}_p"].to_numpy(dtype=float), method="bh"
        )
    return table, has_ridge


def kernel_cosine(grm_prefix: Path) -> pd.DataFrame:
    a, n = read_grm_tril(f"{grm_prefix}.A")
    d, _ = read_grm_tril(f"{grm_prefix}.D")

    idx = np.arange(n, dtype=np.int64)
    diag = (idx + 1) * (idx + 2) // 2 - 1
    weights = np.full(len(a), 2.0, dtype=np.float64)
    weights[diag] = 1.0
    identity = np.zeros(len(a), dtype=np.float64)
    identity[diag] = 1.0

    kernels = {
        "A": a,
        "D": d,
        "A×A": a * a,
        "A×D": a * d,
        "D×D": d * d,
        "Residual (I)": identity,
    }
    names = list(kernels)
    norms = {k: float(np.sqrt(np.sum(weights * v * v))) for k, v in kernels.items()}

    mat = np.zeros((len(names), len(names)), dtype=float)
    for i, left in enumerate(names):
        for j, right in enumerate(names):
            dot = float(np.sum(weights * kernels[left] * kernels[right]))
            mat[i, j] = dot / (norms[left] * norms[right])
    return pd.DataFrame(mat, index=names, columns=names)


def median_kernel_cosine(grm_prefixes: Sequence[Path]) -> pd.DataFrame:
    mats = [kernel_cosine(prefix) for prefix in grm_prefixes]
    stacked = np.stack([m.to_numpy(dtype=float) for m in mats], axis=0)
    return pd.DataFrame(
        np.nanmedian(stacked, axis=0), index=mats[0].index, columns=mats[0].columns
    )


def median_vc_correlation(
    vc_cor_paths: Sequence[Path], terms: Sequence[tuple[str, str]]
) -> pd.DataFrame:
    tables = [
        pd.read_table(path, index_col=0, na_values=["-"]) for path in vc_cor_paths
    ]
    present = set().union(*(t.index for t in tables))
    active = [(term, label) for term, label in terms if term in present]
    raw_terms = [term for term, _ in active]
    labels = [label for _, label in active]

    stacked = np.stack(
        [
            t.reindex(index=raw_terms, columns=raw_terms).to_numpy(dtype=float)
            for t in tables
        ],
        axis=0,
    )
    return pd.DataFrame(np.nanmedian(stacked, axis=0), index=labels, columns=labels)
