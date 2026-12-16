from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from bed_reader import open_bed
from doit.tools import create_folder


def grm_path(prefix: Path | str) -> list[Path]:
    return [
        Path(f"{prefix}.{effect}.{ext}")
        for effect in ("A", "D")
        for ext in ("bin", "id")
    ]


def bfile_path(prefix: Path | str) -> list[Path]:
    return [Path(f"{prefix}.{ext}") for ext in ("bed", "bim", "fam")]


def intersect_sample(
    sample: Path | str,
    phenotype: Path | str,
    bfile: Path | str,
    output: Path | str,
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
            usecols=[0, 1, 2],
            header=0,
            dtype={0: str, 1: str},
        )
        pheno_df.columns = ["FID", "IID", "pheno"]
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
) -> dict[str, Any]:
    """Remove phenotype outliers outside [Q1 - 3*IQR, Q3 + 3*IQR]."""
    pheno_path = Path(path)
    out = Path(output)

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
        if not df.empty:
            q1 = df[trait_col].quantile(0.25)
            q3 = df[trait_col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - 3 * iqr
                upper = q3 + 3 * iqr
                df = df[df[trait_col].between(lower, upper)]
        df.to_csv(out, sep="\t", index=False)

    return {
        "file_dep": [pheno_path],
        "targets": [out],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }


def ld_prune(
    bfile: Path | str,
    output_prefix: Path | str,
    sample: Path | str | None = None,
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


def grm(bfile: Path | str, output_prefix: Path | str) -> dict[str, Any]:
    """Build a doit task dict for generating gelex AD GRMs."""
    out = Path(output_prefix)
    return {
        "file_dep": bfile_path(bfile),
        "targets": grm_path(out),
        "actions": [
            (create_folder, [out.parent]),
            [
                "gelex",
                "grm",
                "--mode",
                "AD",
                "--gm",
                "NS",
                "--bfile",
                str(bfile),
                "--out",
                str(out),
            ],
        ],
        "clean": True,
    }


def reml(
    grm_prefix: Path | str,
    phenotype: Path | str,
    output_prefix: Path | str,
    het: Path | str | None = None,
    pca: Path | str | None = None,
    ridge: Path | str | None = None,
    model: Literal["A+D", "AA", "Full"] = "A+D",
) -> dict[str, Any]:
    """Build a doit task dict for running gelex REML."""
    out = Path(output_prefix)
    pheno_path = Path(phenotype)
    file_dep: list[Path] = [*grm_path(grm_prefix), pheno_path]
    a = f"{grm_prefix}.A:g"
    d = f"{grm_prefix}.D:g"
    cmd = [
        "gelex",
        "reml",
        "--pheno",
        str(pheno_path),
        "--out",
        str(out),
    ]
    match model:
        case "A+D":
            cmd.extend(["--random", a, "--random", d])
        case "AA":
            cmd.extend(
                [
                    "--random",
                    a,
                    "--interaction",
                    "AA",
                    a,
                    a,
                ]
            )
        case "Full":
            cmd.extend(
                [
                    "--random",
                    a,
                    "--random",
                    d,
                    "--interaction",
                    "AA",
                    a,
                    a,
                    "--interaction",
                    "AD",
                    a,
                    d,
                    "--interaction",
                    "DD",
                    d,
                    d,
                ]
            )
    if pca is not None:
        file_dep.append(Path(pca))
        cmd.extend(["--fixed", f"{pca}:q"])
    if het is not None:
        file_dep.append(Path(het))
        cmd.extend(["--fixed", f"{het}:q"])
    if ridge is not None:
        file_dep.append(Path(ridge))
        cmd.extend(["--random", f"{ridge}:d"])

    return {
        "file_dep": file_dep,
        "targets": [Path(f"{out}.summary")],
        "actions": [
            (create_folder, [out.parent]),
            cmd,
        ],
        "clean": True,
    }
