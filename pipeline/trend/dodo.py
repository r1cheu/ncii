"""Train on NCII and test approval-year trends in commercial hybrids."""

from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import Any

import pandas as pd
import plot
from doit.tools import create_folder

from ncii import markers, plink, plotting, prediction, prep
from ncii.trends import commercial, posterior
from ncii.workflow import start_run

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
DOIT_CONFIG["default_tasks"] = ["plot"]
ROOT_DIR = Path(__file__).resolve().parents[2]
THREADS = CONFIG["resources"]["threads"]
TRAITS = CONFIG["traits"]
NCII = CONFIG["ncii"]
PHENOTYPE = ROOT_DIR / NCII["phenotype"]
GWAS = CONFIG["gwas"]
GWAS_DIR = ROOT_DIR / GWAS["directory"]
COMMERCIAL = CONFIG["commercial"]
BFILE = ROOT_DIR / COMMERCIAL["bfile"]

FREQUENCY_DIR = OUT_DIR / "frequency_analysis"
PLANS = {kind: markers.per_trait(TRAITS, FREQUENCY_DIR / kind) for kind in ("A", "D")}
NCII_LOCI = FREQUENCY_DIR / "loci.tsv"
BAYESC_DIR = OUT_DIR / "bayesc"
DEST = OUT_DIR / "commercial"
COUNTS = DEST / "genome.scount"
PANELS = {panel: ROOT_DIR / COMMERCIAL[panel] for panel in ("WA", "TL")}
SUMMARY = DEST / "summary.tsv"


def task_clump() -> Iterator[dict[str, Any]]:
    """Clump additive and dominance tests independently in NCII."""
    for kind, plan in PLANS.items():
        for task in markers.tasks(
            plan,
            ROOT_DIR / GWAS["clump_bfile"],
            GWAS_DIR,
            p_kind=kind,
            clump_p1=GWAS["clump_p1"],
            clump_p2=GWAS["clump_p2"],
            threads=THREADS,
        ):
            yield {**task, "name": f"{kind}_{task['name']}"}


def task_ncii_loci() -> dict[str, Any]:
    def run() -> None:
        markers.trend_loci(PLANS, GWAS_DIR).to_csv(NCII_LOCI, sep="\t", index=False)

    return {"task_dep": ["clump"], "actions": [run], "targets": [NCII_LOCI]}


def task_bayesc() -> Iterator[dict[str, Any]]:
    """Fit NCII BayesC AD and project each fitted model onto commercial F1s."""
    config = CONFIG["bayesc"]
    inputs = prep.PrepInputs(
        ROOT_DIR / NCII["sample_list"], PHENOTYPE, ROOT_DIR / NCII["bfile"]
    )
    options = prep.PrepOptions(min_geno_count=config["min_geno_count"], num_pc=None)
    training = prep.tasks(TRAITS, BAYESC_DIR, inputs, options, threads=THREADS)
    models = prediction.tasks(
        {trait: prep.outputs(BAYESC_DIR / trait, options) for trait in TRAITS},
        BAYESC_DIR,
        BFILE,
        clump=None,
        mcmc=config,
        threads=THREADS,
    )
    for task in chain(training, models):
        task["name"] = f"{task.pop('basename')}_{task['name']}"
        yield task


def task_heterozygosity() -> dict[str, Any]:
    """Count called genotypes across all shared SNPs."""
    return {
        "file_dep": plink.bfile_path(BFILE),
        "actions": [
            (create_folder, [DEST]),
            f"plink2 --bfile {BFILE} --sample-counts cols=fid,hom,het "
            f"--threads {THREADS} --out {DEST / 'genome'}",
        ],
        "targets": [COUNTS],
    }


def task_approval_year() -> dict[str, Any]:
    """Estimate continuous approval-year trends within WA and TL."""
    phenotype = ROOT_DIR / COMMERCIAL["phenotype"]
    predictions = {t: prediction.output_path(BAYESC_DIR / t) for t in TRAITS}
    training = {t: prep.phenotype_path(BAYESC_DIR / t) for t in TRAITS}
    adjust_het = COMMERCIAL["adjust_het"]
    slope_file = DEST / "posterior_slopes.tsv"
    posterior_summary = DEST / "posterior_summary.tsv"

    def run() -> None:
        loci = pd.read_table(NCII_LOCI)
        shared = pd.read_table(BFILE.with_suffix(".bim"), header=None, usecols=[1])[1]
        matched = loci.loc[loci.SNP.isin(shared)]
        matched.to_csv(DEST / "matched_loci.tsv", sep="\t", index=False)
        observations = commercial.observations(
            matched, BFILE, phenotype, PANELS, predictions, COUNTS
        )
        observations.to_csv(DEST / "observations.tsv", sep="\t", index=False)
        reference = commercial.training_summary(PHENOTYPE, training)
        reference.to_csv(DEST / "training.tsv", sep="\t", index=False)
        summary = commercial.summarize(observations, reference, adjust_het=adjust_het)
        summary.to_csv(SUMMARY, sep="\t", index=False)
        slopes = posterior.posterior_slopes(
            observations, BAYESC_DIR, adjust_het=adjust_het
        )
        slopes.to_csv(slope_file, sep="\t", index=False)
        posterior.summarize(slopes).to_csv(posterior_summary, sep="\t", index=False)

    return {
        "file_dep": [
            NCII_LOCI,
            COUNTS,
            PHENOTYPE,
            phenotype,
            *PANELS.values(),
            *plink.bfile_path(BFILE),
            *predictions.values(),
            *training.values(),
            *(p for t in TRAITS for p in posterior.model_files(BAYESC_DIR / t)),
        ],
        "actions": [run],
        "targets": [
            DEST / "matched_loci.tsv",
            DEST / "observations.tsv",
            DEST / "training.tsv",
            slope_file,
            posterior_summary,
            SUMMARY,
        ],
    }


def task_plot() -> dict[str, Any]:
    """Plot all six trends by trait and commercial panel."""
    source = ROOT_DIR / CONFIG["plot"].get("summary", SUMMARY)
    output = DEST / "approval_year"

    def run() -> None:
        plot.plot_trends(pd.read_table(source), CONFIG["plot"]["fdr"], output)

    return {
        "file_dep": [source, Path(plot.__file__), Path(plotting.__file__)],
        "actions": [(create_folder, [DEST]), run],
        "targets": plotting.figure_paths(output),
    }
