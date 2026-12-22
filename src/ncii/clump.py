from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from ncii import genotype
from ncii.qtl import MarkerMode

__all__ = ["plan", "tasks", "lead_file", "resolve"]


def plan(
    traits: Iterable[str],
    group_by_trait: Mapping[str, str],
    out_dir: Path,
    *,
    marker_mode: MarkerMode,
    kind: str = "all",
) -> dict[Path, list[str]] | None:
    """Map PLINK output prefixes to traits, or skip clumping in genome mode."""
    if marker_mode == MarkerMode.GENOME:
        return None

    groups: dict[str, list[str]]
    match kind:
        case "all":
            groups = {"all": list(traits)}
        case "group":
            groups = {}
            for trait in traits:
                groups.setdefault(group_by_trait[trait], []).append(trait)
        case "per-trait":
            groups = {trait: [trait] for trait in traits}
        case _:
            raise ValueError("clump_kind must be 'all', 'group' or 'per-trait'")
    return {output_prefix(out_dir, name): members for name, members in groups.items()}


def output_prefix(out_dir: Path, name: str) -> Path:
    directory = out_dir / "clump"
    if name != "all":
        directory /= name
    return directory / name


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
            **genotype.clump(
                bfile=bfile,
                assocs=[gwas_dir / trait / "assoc.gwas.tsv" for trait in traits],
                output_prefix=prefix,
                sample=sample,
                p_kind=p_kind,
                clump_p1=clump_p1,
                clump_p2=clump_p2,
                threads=threads,
            ),
        }


def lead_file(prefix: Path) -> Path | None:
    """PLINK exits successfully without a .clumps file when no SNP passes P1."""
    markers = prefix.with_suffix(".clumps")
    if not markers.exists() and "No significant --clump results" in (
        prefix.with_suffix(".log").read_text()
    ):
        return None
    return markers


def resolve(
    prefixes: Mapping[Path, list[str]] | None,
    traits: Mapping[str, int],
) -> tuple[dict[str, int], dict[Path | None, list[str]]]:
    """Return eligible phenotype columns and the traits sharing each marker file."""
    if prefixes is None:
        return dict(traits), {None: list(traits)}

    sets: dict[Path | None, list[str]] = {}
    for prefix, members in prefixes.items():
        markers = lead_file(prefix)
        if markers is None:
            print(f"No lead SNPs, skipping {', '.join(members)}")
            continue
        sets[markers] = members

    active = {trait for members in sets.values() for trait in members}
    traits_to_fit = {t: col for t, col in traits.items() if t in active}
    if not traits_to_fit:
        raise ValueError("No lead SNPs for any trait at the configured clump_p1")
    return traits_to_fit, sets
