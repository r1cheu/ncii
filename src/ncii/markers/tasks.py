"""Schedule PLINK clumping by trait."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from ncii import plink

from .clump import association_file


def tasks(
    prefixes: Mapping[str, Path],
    bfile: Path,
    gwas_dir: Path,
    *,
    p_kind: str,
    clump_p1: float,
    clump_p2: float,
    clump_kb: int,
    threads: int,
) -> Iterator[dict[str, Any]]:
    """Run one PLINK clump per trait."""
    for trait, prefix in prefixes.items():
        yield {
            "name": prefix.name,
            **plink.clump(
                bfile=bfile,
                assocs=[association_file(gwas_dir, trait)],
                output_prefix=prefix,
                p_kind=p_kind,
                clump_p1=clump_p1,
                clump_p2=clump_p2,
                clump_kb=clump_kb,
                threads=threads,
            ),
        }
