"""Schedule trend analyses and write their reports."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from doit.tools import create_folder

from ncii import markers, plink

from . import genetic, heterozygosity, phenotypic
from .summary import summary_path


def _write_regressions(
    predictions: Path, phenotype: Path, reports: Mapping[str, Path], f1: bool
) -> None:
    for formula, text, coefficients in genetic.fit_regressions(
        predictions, phenotype, f1=f1
    ):
        target = reports[formula]
        target.write_text(text)
        coefficients.to_csv(target.with_suffix(".tsv"), sep="\t", index_label="term")


def genetic_tasks(
    predictions: Mapping[str, Path],
    out_dir: Path,
    phenotype: Path,
    sample_list: Path,
    group_by_trait: Mapping[str, str],
    *,
    f1: bool,
) -> Iterator[dict[str, Any]]:
    """Schedule regressions and summarize the main effects from their reports."""
    formulas = genetic.formulas(f1=f1)
    rhs = genetic.summary_rhs(f1=f1)
    tables = {}
    for trait, prediction in predictions.items():
        directory = out_dir / trait
        reports = {
            formula: directory / f"{formula.replace('*', '×')}.txt"
            for formula in formulas
        }
        for effect in genetic.EFFECTS:
            tables[trait, effect] = reports[f"{effect} ~ {rhs}"].with_suffix(".tsv")
        yield {
            "basename": "regression",
            "name": trait,
            "file_dep": [prediction, phenotype],
            "actions": [
                (create_folder, [directory]),
                (_write_regressions, [prediction, phenotype, reports, f1]),
            ],
            "targets": [
                *reports.values(),
                *(path.with_suffix(".tsv") for path in reports.values()),
            ],
        }

    target = summary_path(out_dir)

    def run() -> None:
        summary = genetic.summarize(
            tables, phenotype, sample_list, group_by_trait, f1=f1
        )
        summary.to_csv(target, sep="\t", index=False)

    yield {
        "basename": "summary",
        "file_dep": [phenotype, sample_list, *tables.values()],
        "actions": [run],
        "targets": [target],
    }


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


def heterozygosity_task(
    plans: Mapping[str, Mapping[Path, list[str]]],
    gwas_dir: Path,
    bfile: Path,
    out_dir: Path,
    phenotype: Path,
    sample_list: Path,
    group_by_trait: Mapping[str, str],
) -> dict[str, Any]:
    years = out_dir / "years.tsv"
    loci_path = out_dir / "loci.tsv"
    rates = out_dir / "heterozygosity.tsv"
    target = summary_path(out_dir)

    def run() -> None:
        loci = markers.trend_loci(plans, gwas_dir)
        results = heterozygosity.analyze(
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
