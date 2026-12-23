"""Schedule trend analyses and write their reports."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ncii import markers, plink

from . import frequency_analysis, phenotypic
from .summary import summary_path


def phenotypic_task(
    observations: Mapping[str, Path],
    out_dir: Path,
    phenotype: Path,
    sample_list: Path,
    group_by_trait: Mapping[str, str],
) -> dict[str, Any]:
    target = summary_path(out_dir)

    def run() -> None:
        summary = phenotypic.summarize(
            sample_list, phenotype, observations, group_by_trait
        )
        summary.to_csv(target, sep="\t", index=False)

    return {
        "file_dep": [phenotype, sample_list, *observations.values()],
        "actions": [run],
        "targets": [target],
    }


def frequency_analysis_task(
    plans: Mapping[str, Mapping[str, Path]],
    gwas_dir: Path,
    bfile: Path,
    out_dir: Path,
    phenotype: Path,
    sample_list: Path,
    group_by_trait: Mapping[str, str],
) -> dict[str, Any]:
    years = out_dir / "years.tsv"
    loci_path = out_dir / "loci.tsv"
    rates = out_dir / "frequency_analysis.tsv"
    target = summary_path(out_dir)

    def run() -> None:
        loci = markers.trend_loci(plans, gwas_dir)
        results = frequency_analysis.analyze(
            loci, sample_list, phenotype, bfile, group_by_trait
        )
        loci.to_csv(loci_path, sep="\t", index=False)
        results.years.to_csv(years, sep="\t", na_rep="NA", float_format="%.0f")
        results.rates.to_csv(rates, sep="\t", index=False)
        results.summary.to_csv(target, sep="\t", index=False)

    return {
        "file_dep": [sample_list, phenotype, *plink.bfile_path(bfile)],
        "actions": [run],
        "targets": [years, loci_path, rates, target],
    }
