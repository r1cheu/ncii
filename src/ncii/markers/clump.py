"""Select additive and dominance lead markers for each trait."""

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

__all__ = ["per_trait", "trend_loci"]


def per_trait(traits: Iterable[str], out_dir: Path) -> dict[str, Path]:
    """Map each trait to its PLINK output prefix."""
    return {trait: out_dir / "clump" / trait / trait for trait in traits}


def association_file(gwas_dir: Path, trait: str) -> Path:
    return gwas_dir / trait / "assoc.gwas.tsv"


def trend_loci(plans: Mapping[str, Mapping[str, Path]], gwas_dir: Path) -> pd.DataFrame:
    """Read each GWAS once. A SNP can be a lead in both tests."""
    leads: dict[str, dict[str, pd.Series]] = {}
    for kind, plan in plans.items():
        for trait, prefix in plan.items():
            markers = prefix.with_suffix(".clumps")
            # PLINK exits successfully without a .clumps file if no SNP passes P1.
            if not markers.exists() and "No significant --clump results" in (
                prefix.with_suffix(".log").read_text()
            ):
                continue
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
