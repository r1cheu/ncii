from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gelexy
import numpy as np
import pandas as pd
from bed_reader import open_bed
from doit.tools import create_folder
from scipy.linalg import qr


def bfile_path(prefix: Path | str) -> list[Path]:
    return [Path(f"{prefix}.{ext}") for ext in ("bed", "bim", "fam")]


def filter_geno_count(
    bfile: Path | str,
    output_prefix: Path | str,
    sample: Path | str | None = None,
    min_count: int = 10,
    threads: int = 12,
) -> dict[str, Any]:
    """Keep variants with HOM_REF, HET, and HOM_ALT counts all >= min_count."""
    out = Path(output_prefix)
    tmp_prefix = Path(f"{out}.tmp")
    gcount_path = Path(f"{tmp_prefix}.gcount")
    snps_path = Path(f"{tmp_prefix}.snps")
    file_dep = bfile_path(bfile)
    keep_args: list[str] = []
    if sample is not None:
        sample_path = Path(sample)
        file_dep.append(sample_path)
        keep_args = ["--keep", str(sample_path)]

    def _filter_snps() -> None:
        with gcount_path.open() as src, snps_path.open("w") as dst:
            next(src)
            for line in src:
                snp_id, c0, c1, c2 = line.strip().split("\t")
                if (
                    int(c0) >= min_count
                    and int(c1) >= min_count
                    and int(c2) >= min_count
                ):
                    dst.write(f"{snp_id}\n")

    def _cleanup() -> None:
        for suffix in ("gcount", "snps", "log"):
            Path(f"{tmp_prefix}.{suffix}").unlink(missing_ok=True)

    return {
        "file_dep": file_dep,
        "targets": bfile_path(out),
        "actions": [
            (create_folder, [out.parent]),
            [
                "plink2",
                "--bfile",
                str(bfile),
                *keep_args,
                "--geno-counts",
                "cols=homref,refalt1,homalt1",
                "--threads",
                str(threads),
                "--out",
                str(tmp_prefix),
            ],
            _filter_snps,
            [
                "plink2",
                "--bfile",
                str(bfile),
                *keep_args,
                "--extract",
                str(snps_path),
                "--make-bed",
                "--threads",
                str(threads),
                "--out",
                str(out),
            ],
            _cleanup,
        ],
        "clean": True,
    }


def ld_prune(
    bfile: Path | str,
    output_prefix: Path | str,
    sample: Path | str | None = None,
    threads: int = 12,
) -> dict[str, Any]:
    """Build a doit task dict for two-step LD pruning (10kb 1 0.8, then 50 1 0.8)."""
    out = Path(output_prefix)
    step1 = Path(f"{out}.step1")
    step2 = Path(f"{out}.step2")
    file_dep = bfile_path(bfile)
    keep_args: list[str] = []
    if sample is not None:
        sample_path = Path(sample)
        file_dep.append(sample_path)
        keep_args = ["--keep", str(sample_path)]

    def _cleanup_steps() -> None:
        for prefix in (step1, step2):
            for suffix in ("prune.in", "prune.out", "log"):
                Path(f"{prefix}.{suffix}").unlink(missing_ok=True)

    return {
        "file_dep": file_dep,
        "targets": bfile_path(out),
        "actions": [
            (create_folder, [out.parent]),
            [
                "plink2",
                "--bfile",
                str(bfile),
                *keep_args,
                "--indep-pairwise",
                "10kb",
                "1",
                "0.8",
                "--threads",
                str(threads),
                "--out",
                str(step1),
            ],
            [
                "plink2",
                "--bfile",
                str(bfile),
                *keep_args,
                "--extract",
                f"{step1}.prune.in",
                "--indep-pairwise",
                "50",
                "1",
                "0.8",
                "--threads",
                str(threads),
                "--out",
                str(step2),
            ],
            [
                "plink2",
                "--bfile",
                str(bfile),
                *keep_args,
                "--extract",
                f"{step2}.prune.in",
                "--make-bed",
                "--threads",
                str(threads),
                "--out",
                str(out),
            ],
            _cleanup_steps,
        ],
        "clean": True,
    }


def pca(
    bfile: Path | str,
    output_prefix: Path | str,
    num_pc: int = 5,
    threads: int = 12,
) -> dict[str, Any]:
    """Build a doit task dict computing top PCs via plink2."""
    out = Path(output_prefix)
    eigenvec = Path(f"{out}.eigenvec")
    eigenval = Path(f"{out}.eigenval")

    def _strip_header_hash() -> None:
        text = eigenvec.read_text()
        if text.startswith("#"):
            eigenvec.write_text(text[1:])

    return {
        "file_dep": bfile_path(bfile),
        "targets": [eigenvec, eigenval],
        "actions": [
            (create_folder, [out.parent]),
            [
                "plink2",
                "--bfile",
                str(bfile),
                "--pca",
                str(num_pc),
                "scols=fid",
                "--threads",
                str(threads),
                "--out",
                str(out),
            ],
            _strip_header_hash,
        ],
        "clean": True,
    }


def het(bfile: Path | str, output_prefix: Path | str) -> dict[str, Any]:
    """Build a doit task dict computing per-sample observed heterozygosity."""
    bed_path = Path(f"{bfile}.bed")
    out_file = Path(f"{output_prefix}.het")

    def _run() -> None:
        chunk_size = 10_000
        with open_bed(bed_path) as bed:
            n_samples = bed.iid_count
            n_variants = bed.sid_count
            het_count = np.zeros(n_samples, dtype=np.int64)
            obs_count = np.zeros(n_samples, dtype=np.int64)
            for start in range(0, n_variants, chunk_size):
                end = min(start + chunk_size, n_variants)
                geno = bed.read(np.s_[:, start:end], dtype="int8")
                het_count += np.count_nonzero(geno == 1, axis=1)
                obs_count += np.count_nonzero(geno >= 0, axis=1)
            het_rate = np.divide(
                het_count,
                obs_count,
                out=np.full(n_samples, np.nan, dtype=np.float64),
                where=obs_count > 0,
            )
            het_rate -= het_rate.mean()
            df = pd.DataFrame({"FID": bed.fid, "IID": bed.iid, "het": het_rate})
        df.to_csv(out_file, sep="\t", index=False)

    return {
        "file_dep": bfile_path(bfile),
        "targets": [out_file],
        "actions": [
            (create_folder, [out_file.parent]),
            _run,
        ],
        "clean": True,
    }


def clump(
    bfile: Path | str,
    assocs: Sequence[Path | str],
    output_prefix: Path | str,
    threads: int = 12,
) -> dict[str, Any]:
    """Build a doit task dict for LD clumping via plink2."""
    assoc_paths = [Path(a) for a in assocs]
    out = Path(output_prefix)
    out_file = Path(f"{out}.clumps")
    cmd = [
        "plink2",
        "--bfile",
        str(bfile),
        "--clump",
        ",".join(str(a) for a in assoc_paths),
        "--clump-p-field",
        "P_AD",
        "--clump-p1",
        "1e-6",
        "--clump-p2",
        "1e-4",
        "--clump-r2",
        "0.2",
        "--clump-kb",
        "2000",
        "--threads",
        str(threads),
        "--out",
        str(out),
    ]
    return {
        "file_dep": [*bfile_path(bfile), *assoc_paths],
        "targets": [out_file],
        "actions": [
            (create_folder, [out_file.parent]),
            cmd,
        ],
        "clean": True,
    }


def _qr_filter_snps(mat_a: np.ndarray, mat_d: np.ndarray) -> list[int]:
    kept = list(range(mat_a.shape[1]))
    while kept:
        x = np.hstack([mat_a[:, kept], mat_d[:, kept]])
        r, piv = qr(x, mode="r", pivoting=True)
        diag = np.abs(np.diag(r))
        if diag.size == 0 or diag[0] == 0.0:
            return []
        tol = max(x.shape) * np.finfo(np.float64).eps * diag[0]
        rank = int(np.sum(diag > tol))
        if rank == x.shape[1]:
            break
        kept.pop(int(piv[-1]) % len(kept))
    return kept


def encode_snp_to_tsv(
    clump: Path | str,
    bfile: Path | str,
    output_prefix: Path | str,
    sample: Path | str | None = None,
) -> dict[str, Any]:
    """Encode clumped SNPs with gelexy NC (AD), save LUT, and QR-filter whole SNPs."""
    clump_path = Path(clump)
    bed_path = Path(f"{bfile}.bed")
    out = Path(output_prefix)
    tsv_path = Path(f"{out}.tsv")
    lut_path = Path(f"{out}.lut")
    file_dep = [clump_path, *bfile_path(bfile)]
    sample_path = Path(sample) if sample is not None else None
    if sample_path is not None:
        file_dep.append(sample_path)

    def _run() -> None:
        snp_ids = pd.read_table(clump_path, usecols=["ID"], dtype=str)["ID"].tolist()
        with open_bed(bed_path) as bed:
            if sample_path is not None:
                sample_df = pd.read_table(
                    sample_path, usecols=[0, 1], header=0, dtype=str
                )
                keep = set(zip(sample_df.iloc[:, 0], sample_df.iloc[:, 1], strict=True))
                sample_idx: np.ndarray | slice = np.array(
                    [
                        i
                        for i, pair in enumerate(zip(bed.fid, bed.iid, strict=True))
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

            sid_to_idx = {sid: i for i, sid in enumerate(bed.sid)}
            snp_idx = np.array([sid_to_idx[s] for s in snp_ids], dtype=np.intp)
            dosages = bed.read((sample_idx, snp_idx), dtype="float64")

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
        mat_a = encoded[gelexy.GeneticMode.A]
        mat_d = encoded[gelexy.GeneticMode.D]
        kept = _qr_filter_snps(mat_a, mat_d)

        data: dict[str, Any] = {"FID": fids, "IID": iids}
        for idx in kept:
            data[f"A_{snp_ids[idx]}"] = mat_a[:, idx]
        for idx in kept:
            data[f"D_{snp_ids[idx]}"] = mat_d[:, idx]
        pd.DataFrame(data).to_csv(tsv_path, sep="\t", index=False)

    return {
        "file_dep": file_dep,
        "targets": [tsv_path, lut_path],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }
