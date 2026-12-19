from pathlib import Path
from typing import Any

import gelexy
import numpy as np
import pandas as pd
from bed_reader import open_bed
from doit.tools import create_folder
from scipy.linalg import qr

from ncii.io import read_reml_summary, read_samples
from ncii.tasks.genotype import bfile_path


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


def _prediction_files(prefix: Path | str) -> tuple[Path, Path]:
    return Path(f"{prefix}.lut"), Path(f"{prefix}.snps")


def encode(
    clump: Path | str,
    bfile: Path | str,
    output_prefix: Path | str,
    *,
    sample: Path | str | None = None,
) -> dict[str, Any]:
    """Build a doit task dict encoding clumped SNPs and saving the LUT."""
    clump_path = Path(clump)
    out = Path(output_prefix)
    tsv_path = Path(f"{out}.tsv")
    lut_path, snps_path = _prediction_files(out)
    file_dep = [clump_path, *bfile_path(bfile)]
    sample_path = Path(sample) if sample is not None else None
    if sample_path is not None:
        file_dep.append(sample_path)

    def _run() -> None:
        snp_ids, fids, iids, dosages = read_dosage(
            bfile, clump=clump_path, samples=sample_path, skip_missing_snps=True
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
            save_lut=lut_path,
        )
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
        pd.DataFrame(data).to_csv(tsv_path, sep="\t", index=False)

    return {
        "file_dep": file_dep,
        "targets": [tsv_path, lut_path, snps_path],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }


def predict(
    bfile: Path | str,
    qtl_prefix: Path | str,
    summary: Path | str,
    output: Path | str,
    *,
    sample: Path | str | None = None,
) -> dict[str, Any]:
    """Build a doit task dict predicting additive and dominance GEBVs."""
    out = Path(output)
    lut_path, snps_path = _prediction_files(qtl_prefix)
    summary_path = Path(summary)
    file_dep = [*bfile_path(bfile), summary_path, lut_path, snps_path]
    sample_path = Path(sample) if sample is not None else None
    if sample_path is not None:
        file_dep.append(sample_path)

    def _run() -> None:
        snp_ids, fids, iids, dosages = read_dosage(
            bfile, clump=snps_path, samples=sample_path
        )
        fixed = read_reml_summary(summary_path).fixed_effects

        encoded = gelexy.encode(
            dosages,
            gelexy.GeneticMode.A | gelexy.GeneticMode.D,
            lut_path,
        )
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

        pd.DataFrame({"FID": fids, "IID": iids, **gebv}).to_csv(
            out, sep="\t", index=False
        )

    return {
        "file_dep": file_dep,
        "targets": [out],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }
