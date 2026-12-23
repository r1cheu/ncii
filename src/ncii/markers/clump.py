"""Group traits for LD clumping and resolve the resulting lead markers."""

from collections.abc import Iterable, Iterator, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any

import pandas as pd

from ncii.traits import source_name

from . import plink

__all__ = ["MarkerMode", "per_trait", "plan", "tasks", "trend_loci", "resolve"]


class MarkerMode(StrEnum):
    QTL = "qtl"
    GENOME = "genome"


def per_trait(traits: Iterable[str], out_dir: Path) -> dict[Path, list[str]]:
    """Plan one independent set of lead SNPs for each trait."""
    return {output_prefix(out_dir, trait): [trait] for trait in traits}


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
            return per_trait(traits, out_dir)
        case _:
            raise ValueError("clump_kind must be 'all', 'group' or 'per-trait'")
    return {output_prefix(out_dir, name): members for name, members in groups.items()}


def output_prefix(out_dir: Path, name: str) -> Path:
    directory = out_dir / "clump"
    if name != "all":
        directory /= name
    return directory / name


def association_file(gwas_dir: Path, trait: str) -> Path:
    return gwas_dir / source_name(trait) / "assoc.gwas.tsv"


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


def lead_files(
    prefixes: Mapping[Path, list[str]],
) -> Iterator[tuple[Path, list[str]]]:
    """PLINK exits successfully without a .clumps file when no SNP passes P1."""
    for prefix, members in prefixes.items():
        markers = prefix.with_suffix(".clumps")
        if not markers.exists() and "No significant --clump results" in (
            prefix.with_suffix(".log").read_text()
        ):
            print(f"No lead SNPs, skipping {', '.join(members)}")
            continue
        yield markers, members


def resolve(
    prefixes: Mapping[Path, list[str]] | None,
    traits: Mapping[str, int],
) -> tuple[dict[str, int], dict[Path | None, list[str]]]:
    """Return eligible phenotype columns and the traits sharing each marker file."""
    if prefixes is None:
        return dict(traits), {None: list(traits)}

    sets: dict[Path | None, list[str]] = dict(lead_files(prefixes))
    active = {trait for members in sets.values() for trait in members}
    traits_to_fit = {t: col for t, col in traits.items() if t in active}
    if not traits_to_fit:
        raise ValueError("No lead SNPs for any trait at the configured clump_p1")
    return traits_to_fit, sets


def trend_loci(
    plans: Mapping[str, Mapping[Path, list[str]]], gwas_dir: Path
) -> pd.DataFrame:
    """Read each GWAS once. A SNP can be a lead in both tests."""
    leads: dict[str, dict[str, pd.Series]] = {}
    for kind, plan in plans.items():
        for markers, (trait,) in lead_files(plan):
            ids = pd.read_table(markers, usecols=["ID"])["ID"]
            leads.setdefault(trait, {})[kind] = ids

    tables = []
    columns = ["SNP", "A1", "A2", "BETA_A", "P_A", "BETA_D", "P_D"]
    for trait, tests in leads.items():
        assoc = pd.read_table(association_file(gwas_dir, trait), usecols=columns)
        for kind, ids in tests.items():
            selected = assoc.loc[assoc["SNP"].isin(ids)]
            tables.append(selected.assign(trait=trait, kind=kind))
    return pd.concat(tables, ignore_index=True)
