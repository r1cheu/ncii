"""Schedule PLINK clumping for groups sharing lead markers."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from ncii import plink

from .clump import association_file


def tasks(
    prefixes: Mapping[Path, list[str]],
    bfile: Path,
    gwas_dir: Path,
    *,
    sample: Path | None,
    p_kind: str,
    clump_p1: float,
    clump_p2: float,
    threads: int,
) -> Iterator[dict[str, Any]]:
    """Run one PLINK clump per set of traits sharing lead SNPs."""
    for prefix, traits in prefixes.items():
        yield {
            "name": prefix.name,
            **plink.clump(
                bfile=bfile,
                assocs=[association_file(gwas_dir, trait) for trait in traits],
                output_prefix=prefix,
                sample=sample,
                p_kind=p_kind,
                clump_p1=clump_p1,
                clump_p2=clump_p2,
                threads=threads,
            ),
        }
