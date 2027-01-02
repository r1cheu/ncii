"""F1 allele frequency and heterozygosity at additive and dominance GWAS leads."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from bed_reader import open_bed

__all__ = ["calculate_rates"]

IDS = ["FID", "IID"]


def calculate_rates(
    hybrids: pd.DataFrame,
    loci: pd.DataFrame,
    bfile: Path,
    traits: Iterable[str],
) -> pd.DataFrame:
    """Average allele dosage fractions or heterozygote indicators over called loci."""
    snps = loci["SNP"].unique()
    with open_bed(bfile.with_suffix(".bed"), count_A1=True) as bed:
        samples = pd.MultiIndex.from_arrays([bed.fid, bed.iid])
        rows = samples.get_indexer(pd.MultiIndex.from_frame(hybrids[IDS]))
        cols = pd.Index(bed.sid).get_indexer(snps)
        # A missing ID would silently use the last row or column of the BED.
        if (rows < 0).any() or (cols < 0).any():
            raise ValueError("Hybrid or lead SNP missing from the genotype file")
        alleles = pd.DataFrame(
            {"bed_a1": bed.allele_1[cols], "bed_a2": bed.allele_2[cols]}, index=snps
        )
        geno = pd.DataFrame(
            bed.read(index=(rows, cols)), index=hybrids.index, columns=snps
        )
    # The GWAS and BED are separate inputs. BETA_A is per GWAS A1 copy.
    additive = loci.loc[loci["kind"] == "A"].join(alleles, on="SNP")
    aligned = (additive["bed_a1"] == additive["A1"]) & (
        additive["bed_a2"] == additive["A2"]
    )
    if not aligned.all():
        raise ValueError("Additive lead A1/A2 order differs between GWAS and BED")
    dominance = loci.loc[loci["kind"] == "D"]
    het = geno.eq(1).astype(float).where(geno.notna())
    tables = []
    for trait in traits:
        data = hybrids.assign(trait=trait)
        a = additive.loc[additive["trait"] == trait].set_index("SNP")
        dosage = geno[a.index].copy()
        # A2 is the trait-increasing allele when the A1 effect is negative.
        increasing_a2 = a.index[a["BETA_A"] < 0]
        dosage[increasing_a2] = 2 - dosage[increasing_a2]
        data["n_additive"] = len(a)
        data["increasing"] = dosage.mean(axis=1) * 50
        effects = dominance.loc[dominance["trait"] == trait].set_index("SNP")["BETA_D"]
        for name, ids in (
            ("positive", effects.index[effects > 0]),
            ("negative", effects.index[effects < 0]),
        ):
            data[f"n_{name}"] = len(ids)
            data[name] = het[ids].mean(axis=1) * 100
        tables.append(data)
    return pd.concat(tables, ignore_index=True)
