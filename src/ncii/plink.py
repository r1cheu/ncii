"""PLINK binary file sets and operations on marker lists."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from doit.tools import config_changed, create_folder

__all__ = ["bfile_path", "plink_input", "extract", "clump"]


def bfile_path(prefix: Path | str) -> list[Path]:
    return [Path(f"{prefix}.{ext}") for ext in ("bed", "bim", "fam")]


def plink_input(bfile: Path | str, sample: Path | str | None) -> tuple[str, list[Path]]:
    cmd = f"plink2 --bfile {bfile}"
    file_dep = bfile_path(bfile)
    if sample is not None:
        cmd += f" --keep {sample}"
        file_dep.append(Path(sample))
    return cmd, file_dep


def extract(
    bfile: Path,
    markers: Path,
    output_prefix: Path,
    *,
    threads: int,
    sample: Path | None = None,
) -> dict[str, Any]:
    """Extract markers for training or prediction, reusing an existing SNP list."""
    plink, file_dep = plink_input(bfile, sample)
    file_dep.append(markers)

    def write_snps() -> None:
        if markers.suffix == ".bim":
            ids = pd.read_table(markers, header=None, usecols=[1], dtype=str)
        else:
            ids = pd.read_table(markers, usecols=["ID"], dtype=str)
        ids.to_csv(snps, index=False, header=False)

    snps = markers
    targets = bfile_path(output_prefix)
    setup: list[Any] = [(create_folder, [output_prefix.parent])]
    if markers.suffix != ".snps":
        snps = output_prefix.with_suffix(".snps")
        targets.append(snps)
        setup.append(write_snps)

    return {
        "file_dep": file_dep,
        "targets": targets,
        "actions": [
            *setup,
            f"{plink} --extract {snps} "
            f"--make-bed --threads {threads} --out {output_prefix}",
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
    clump_kb: int = 2000,
) -> dict[str, Any]:
    """Build a doit task dict for LD clumping via plink2."""
    if p_kind not in {"A", "D", "AD"}:
        raise ValueError("p_kind must be 'A', 'D' or 'AD'")
    assoc_paths = [Path(a) for a in assocs]
    out = Path(output_prefix)
    out_file = Path(f"{out}.clumps")
    plink, file_dep = plink_input(bfile, sample)
    assoc_files = ",".join(map(str, assoc_paths))
    cmd = (
        f"{plink} --clump {assoc_files} --clump-p-field P_{p_kind} "
        f"--clump-p1 {clump_p1} --clump-p2 {clump_p2} "
        f"--clump-r2 0.2 --clump-kb {clump_kb} --threads {threads} --out {out}"
    )
    return {
        "file_dep": [*file_dep, *assoc_paths],
        "uptodate": [
            config_changed(
                {
                    "p_kind": p_kind,
                    "clump_p1": clump_p1,
                    "clump_p2": clump_p2,
                    "clump_kb": clump_kb,
                }
            )
        ],
        "targets": [out_file],
        "actions": [
            (create_folder, [out_file.parent]),
            cmd,
        ],
        "clean": True,
    }
