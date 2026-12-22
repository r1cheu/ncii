from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bed_reader import open_bed
from doit.tools import config_changed, create_folder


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


def het(
    bfile: Path | str, output_prefix: Path | str, *, training_mean: Path | None = None
) -> dict[str, Any]:
    """Center observed heterozygosity on the training mean, fitting it if omitted."""
    bed_path = Path(f"{bfile}.bed")
    out_file = Path(f"{output_prefix}.het")
    mean_file = Path(f"{output_prefix}.mean")
    file_dep = bfile_path(bfile)
    targets = [out_file]
    if training_mean is None:
        targets.append(mean_file)
    else:
        file_dep.append(training_mean)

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
            if training_mean is None:
                het_mean = het_rate.mean()
                mean_file.write_text(f"{het_mean}\n")
            else:
                het_mean = float(training_mean.read_text())
            het_rate -= het_mean
            df = pd.DataFrame({"FID": bed.fid, "IID": bed.iid, "het": het_rate})
        df.to_csv(out_file, sep="\t", index=False)

    return {
        "file_dep": file_dep,
        "targets": targets,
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
    *,
    sample: Path | None = None,
    p_kind: str = "AD",
    clump_p1: float = 1e-5,
    clump_p2: float = 1e-4,
) -> dict[str, Any]:
    """Build a doit task dict for LD clumping via plink2."""
    if p_kind not in {"A", "D", "AD"}:
        raise ValueError("p_kind must be 'A', 'D' or 'AD'")
    assoc_paths = [Path(a) for a in assocs]
    out = Path(output_prefix)
    out_file = Path(f"{out}.clumps")
    cmd = [
        "plink2",
        "--bfile",
        str(bfile),
        *(["--keep", str(sample)] if sample is not None else []),
        "--clump",
        ",".join(str(a) for a in assoc_paths),
        "--clump-p-field",
        f"P_{p_kind}",
        "--clump-p1",
        str(clump_p1),
        "--clump-p2",
        str(clump_p2),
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
        "file_dep": [*bfile_path(bfile), *assoc_paths, *([sample] if sample else [])],
        "uptodate": [
            config_changed(
                {"p_kind": p_kind, "clump_p1": clump_p1, "clump_p2": clump_p2}
            )
        ],
        "targets": [out_file],
        "actions": [
            (create_folder, [out_file.parent]),
            cmd,
        ],
        "clean": True,
    }
