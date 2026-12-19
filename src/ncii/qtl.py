from pathlib import Path
from typing import Any

import gelexy
import numpy as np
import pandas as pd
from bed_reader import open_bed
from scipy.linalg import qr

from ncii.io import read_reml_summary, read_samples


def qr_filter_columns(x: np.ndarray) -> list[int]:
    """Keep columns linearly independent of the intercept."""
    if x.shape[0] == 0 or x.shape[1] == 0:
        return []
    cols = x.astype(np.float64, copy=False)
    augmented = np.column_stack([np.ones(x.shape[0]), cols])
    norms = np.concatenate(([np.sqrt(x.shape[0])], np.linalg.norm(cols, axis=0)))
    _, r, pivots = qr(augmented, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    keep = diag > 1e-8 * np.maximum(1.0, norms[pivots[: len(diag)]])
    return sorted(int(p) - 1 for p in pivots[: len(diag)][keep] if p > 0)


def read_dosage(
    bfile: Path | str,
    clump: Path | str | None = None,
    samples: Path | str | None = None,
    *,
    skip_missing_snps: bool = False,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Read dosages in list order; prediction requires every SNP in the LUT."""
    bed_path = Path(f"{bfile}.bed")
    with open_bed(bed_path) as bed:
        if clump is not None:
            snp_ids = pd.read_table(clump, usecols=["ID"], dtype=str)["ID"].tolist()
        else:
            snp_ids = bed.sid.tolist()

        if samples is not None:
            sample_df = read_samples(samples)
            keep = set(zip(sample_df["FID"], sample_df["IID"], strict=True))
            sample_idx: np.ndarray | slice = np.array(
                [
                    idx
                    for idx, pair in enumerate(zip(bed.fid, bed.iid, strict=True))
                    if pair in keep
                ],
                dtype=np.intp,
            )
            fids = bed.fid[sample_idx]
            iids = bed.iid[sample_idx]
        else:
            sample_idx = slice(None)
            fids = bed.fid
            iids = bed.iid

        sid_to_idx = {sid: idx for idx, sid in enumerate(bed.sid)}
        if skip_missing_snps:
            snp_ids = [sid for sid in snp_ids if sid in sid_to_idx]
        if not snp_ids:
            raise ValueError(f"No matching SNPs found in {bed_path}")
        snp_idx = np.array([sid_to_idx[snp_id] for snp_id in snp_ids], dtype=np.intp)
        dosages = bed.read((sample_idx, snp_idx), dtype="float64")
    return snp_ids, fids, iids, dosages


def encode_qtl(
    bfile: Path | str,
    clump: Path | str,
    lut_path: Path | str,
    sample: Path | str | None = None,
    *,
    snps_path: Path | str | None = None,
) -> pd.DataFrame:
    """Encode clumped SNPs with gelexy AD, save LUT, and drop collinear columns."""
    snp_ids, fids, iids, dosages = read_dosage(
        bfile, clump=clump, samples=sample, skip_missing_snps=True
    )

    option = gelexy.EncodingOption(
        parameterization=gelexy.Parameterization.Statistical,
        frequencies=gelexy.GenotypeFrequencies.Observed,
        scaling=gelexy.Scaling.Center,
    )
    encoded = gelexy.encode(
        dosages,
        gelexy.GeneticMode.A | gelexy.GeneticMode.D,
        option,
        save_lut=Path(lut_path),
    )
    if snps_path is not None:
        pd.DataFrame({"ID": snp_ids}).to_csv(snps_path, sep="\t", index=False)

    mat_a = encoded[gelexy.GeneticMode.A]
    mat_d = encoded[gelexy.GeneticMode.D]
    n_snps = len(snp_ids)
    kept = qr_filter_columns(np.hstack([mat_a, mat_d]))
    a_kept = [idx for idx in kept if idx < n_snps]
    d_kept = [idx - n_snps for idx in kept if idx >= n_snps]

    data: dict[str, Any] = {"FID": fids, "IID": iids}
    for idx in a_kept:
        data[f"A_{snp_ids[idx]}"] = mat_a[:, idx]
    for idx in d_kept:
        data[f"D_{snp_ids[idx]}"] = mat_d[:, idx]
    return pd.DataFrame(data)


def predict_qtl(
    bfile: Path | str,
    snps: Path | str,
    summary: Path | str,
    lut: Path | str,
    sample: Path | str | None = None,
) -> pd.DataFrame:
    """Predict additive and dominance fixed-effect GEBVs using trained LUT."""
    snp_ids, fids, iids, dosages = read_dosage(bfile, clump=snps, samples=sample)
    summary_data = read_reml_summary(summary)

    encoded = gelexy.encode(
        dosages,
        gelexy.GeneticMode.A | gelexy.GeneticMode.D,
        Path(lut),
    )
    fixed = summary_data.fixed_effects
    gebv = {
        "A": np.zeros(len(fids), dtype=np.float64),
        "D": np.zeros(len(fids), dtype=np.float64),
    }

    for mode, prefix in (
        (gelexy.GeneticMode.A, "A"),
        (gelexy.GeneticMode.D, "D"),
    ):
        terms = [f"{prefix}_{snp_id}" for snp_id in snp_ids]
        coef = np.array(
            [float(fixed[term]) if term in fixed.index else 0.0 for term in terms],
            dtype=np.float64,
        )
        gebv[prefix] = encoded[mode] @ coef

    return pd.DataFrame({"FID": fids, "IID": iids, **gebv})
