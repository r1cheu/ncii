"""F1 heterozygosity at dominance GWAS leads and trends by parental breeding year."""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import statsmodels.formula.api as smf
from bed_reader import open_bed
from scipy.stats import false_discovery_control

from ncii import clump
from ncii.pheno import hybrid_samples

__all__ = ["read_loci", "read_hybrids", "calculate_rates", "summarize"]

IDS = ["FID", "IID"]
# Each trend clusters on the focal parent and controls for the other parent's ID.
PARENTS = {"maternal": ("Mother", "Father"), "paternal": ("Father", "Mother")}


def read_loci(plan: Mapping[Path, list[str]], gwas_dir: Path) -> pd.DataFrame:
    """Join each trait's clump leads to its dominance effects and p-values."""
    tables = []
    for prefix, (trait,) in plan.items():
        markers = clump.lead_file(prefix)
        if markers is None:
            continue
        ids = pd.read_table(markers, usecols=["ID"])["ID"]
        assoc = pd.read_table(
            gwas_dir / trait / "assoc.gwas.tsv", usecols=["SNP", "BETA_D", "P_D"]
        )
        leads = assoc.set_index("SNP").loc[ids].reset_index()
        leads.insert(0, "trait", trait)
        tables.append(leads)
    return pd.concat(tables, ignore_index=True)


def read_hybrids(
    sample_list: Path, phenotype: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return hybrids with a known year and counts that include missing years."""
    years = [f"{term}_breeding_year" for term in PARENTS]
    hybrids = hybrid_samples(sample_list, phenotype, ["Mother", "Father", *years])
    counts = {}
    for term, (parent, _) in PARENTS.items():
        counts[term] = hybrids.groupby(f"{term}_breeding_year", dropna=False).agg(
            n_parents=(parent, "nunique"), n_f1=("IID", "size")
        )
    year_counts = pd.concat(counts, names=["term", "breeding_year"])
    selected = hybrids.dropna(subset=years, how="all").reset_index(drop=True)
    return selected, year_counts


def calculate_rates(
    hybrids: pd.DataFrame, loci: pd.DataFrame, bfile: Path, traits: Iterable[str]
) -> pd.DataFrame:
    """Compute heterozygosity percentages by effect sign and their difference."""
    snps = loci["SNP"].unique()
    with open_bed(bfile.with_suffix(".bed")) as bed:
        samples = pd.MultiIndex.from_arrays([bed.fid, bed.iid])
        rows = samples.get_indexer(pd.MultiIndex.from_frame(hybrids[IDS]))
        cols = pd.Index(bed.sid).get_indexer(snps)
        # A missing ID would silently use the last row or column of the BED.
        if (rows < 0).any() or (cols < 0).any():
            raise ValueError("Hybrid or lead SNP missing from the genotype file")
        geno = pd.DataFrame(
            bed.read(index=(rows, cols)), index=hybrids.index, columns=snps
        )
    het = geno.eq(1).astype(float).where(geno.notna())
    tables = []
    for trait in traits:
        effects = loci.loc[loci["trait"] == trait].set_index("SNP")["BETA_D"]
        data = hybrids.assign(trait=trait)
        for name, ids in (
            ("positive", effects.index[effects > 0]),
            ("negative", effects.index[effects < 0]),
        ):
            data[f"n_{name}"] = len(ids)
            data[name] = het[ids].mean(axis=1) * 100
        data["gap"] = data["positive"] - data["negative"]
        tables.append(data)
    return pd.concat(tables, ignore_index=True)


def fit_trend(data: pd.DataFrame, measure: str, term: str) -> dict[str, Any]:
    parent, other = PARENTS[term]
    year = f"{term}_breeding_year"
    observed = data.dropna(subset=[measure, year])
    # Only crosses spanning multiple years within a fixed parent inform the slope.
    varied = observed.groupby(other)[year].transform("nunique") > 1
    observed = observed.loc[varied].copy()
    observed["decade"] = (observed[year] - observed[year].mean()) / 10
    result = {
        "term": term,
        "measure": measure,
        "n": len(observed),
        "n_mothers": observed["Mother"].nunique(),
        "n_fathers": observed["Father"].nunique(),
    }
    if observed.empty:
        return {**result, "status": "no_observations"}
    # With no within-parent variation, numerical noise can look significant.
    if observed.groupby(other)[measure].nunique().max() == 1:
        return {**result, "status": f"constant_within_{other.lower()}s"}
    fit = smf.ols(f"{measure} ~ decade + C({other})", data=observed).fit(
        cov_type="cluster", cov_kwds={"groups": observed[parent]}, use_t=True
    )
    low, high = fit.conf_int().loc["decade"]
    return {
        **result,
        "status": "ok",
        "beta_per_decade": fit.params["decade"],
        "se_per_decade": fit.bse["decade"],
        "ci_low": low,
        "ci_high": high,
        "pvalue": fit.pvalues["decade"],
    }


def summarize(rates: pd.DataFrame, group_by_trait: Mapping[str, str]) -> pd.DataFrame:
    """Fit parental trends and adjust p-values across traits per term and measure."""
    rows = []
    for trait, data in rates.groupby("trait", sort=False):
        info = {
            "trait": trait,
            "group": group_by_trait[str(trait)],
            "n_positive": data["n_positive"].iloc[0],
            "n_negative": data["n_negative"].iloc[0],
        }
        for term in PARENTS:
            for measure in ("positive", "negative", "gap"):
                rows.append({**info, **fit_trend(data, measure, term)})
    summary = pd.DataFrame(rows)
    tested = summary.dropna(subset=["pvalue"])
    summary["p_adj"] = tested.groupby(["term", "measure"])["pvalue"].transform(
        false_discovery_control, method="bh"
    )
    return summary
