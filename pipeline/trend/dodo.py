"""Test restorer breeding-year trends within NCII hybrids."""

from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from typing import Any

import pandas as pd
import plot

from ncii import markers, plink, plotting, prediction, prep
from ncii.samples import read_samples
from ncii.trends import analysis, posterior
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
LD_BFILE = ROOT_DIR / GWAS["bfile"]
BFILE = ROOT_DIR / NCII["bfile"]
PANELS = {panel: ROOT_DIR / NCII[panel] for panel in ("WA", "TL")}
SAMPLES = OUT_DIR / "samples.tsv"
COUNTS = OUT_DIR / "genome.scount"
SUMMARY = OUT_DIR / "summary.tsv"

FREQUENCY_DIR = OUT_DIR / "frequency_analysis"
PLANS = {kind: markers.per_trait(TRAITS, FREQUENCY_DIR / kind) for kind in ("A", "D")}
NCII_LOCI = FREQUENCY_DIR / "loci.tsv"
BAYESC_DIR = OUT_DIR / "bayesc"


def task_clump() -> Iterator[dict[str, Any]]:
    """Clump additive and dominance tests independently in NCII."""
    for kind, plan in PLANS.items():
        for task in markers.tasks(
            plan,
            LD_BFILE,
            GWAS_DIR,
            p_kind=kind,
            clump_p1=GWAS["clump_p1"],
            clump_p2=GWAS["clump_p2"],
            clump_kb=GWAS["clump_kb"],
            threads=THREADS,
        ):
            yield {**task, "name": f"{kind}_{task['name']}"}


def task_ncii_loci() -> dict[str, Any]:
    def run() -> None:
        markers.trend_loci(PLANS, GWAS_DIR).to_csv(NCII_LOCI, sep="\t", index=False)

    return {"task_dep": ["clump"], "actions": [run], "targets": [NCII_LOCI]}


def task_samples() -> dict[str, Any]:
    """Include shared parents only once in the WA/TL genotype sample list."""

    def run() -> None:
        samples = pd.concat([read_samples(path) for path in PANELS.values()])
        samples.drop_duplicates().to_csv(SAMPLES, sep="\t", index=False)

    return {"file_dep": list(PANELS.values()), "actions": [run], "targets": [SAMPLES]}


def task_heterozygosity() -> dict[str, Any]:
    """Count called genotypes across the NCII genome."""
    command, inputs = plink.plink_input(BFILE, SAMPLES)
    return {
        "file_dep": inputs,
        "actions": [
            f"{command} --sample-counts cols=fid,hom,het "
            f"--threads {THREADS} --out {OUT_DIR / 'genome'}",
        ],
        "targets": [COUNTS],
    }


def task_bayesc() -> Iterator[dict[str, Any]]:
    """Fit and score BayesC AD within NCII."""
    config = CONFIG["bayesc"]
    if not config["enabled"]:
        return
    inputs = prep.PrepInputs(SAMPLES, PHENOTYPE, BFILE)
    options = prep.PrepOptions(min_geno_count=config["min_geno_count"], num_pc=None)
    training = prep.tasks(TRAITS, BAYESC_DIR, inputs, options, threads=THREADS)
    models = prediction.tasks(
        {trait: prep.outputs(BAYESC_DIR / trait, options) for trait in TRAITS},
        BAYESC_DIR,
        BFILE,
        sample=SAMPLES,
        clump=None,
        mcmc=config,
        threads=THREADS,
    )
    for task in chain(training, models):
        task["name"] = f"{task.pop('basename')}_{task['name']}"
        yield task


def task_breeding_year() -> dict[str, Any]:
    """Estimate trends by restorer breeding year separately in WA and TL."""
    adjust_het = NCII["adjust_het"]
    inputs = [
        NCII_LOCI,
        COUNTS,
        PHENOTYPE,
        *PANELS.values(),
        *plink.bfile_path(BFILE),
    ]
    observations = OUT_DIR / "observations.tsv"
    targets = [observations, SUMMARY]
    predictions = {}
    if CONFIG["bayesc"]["enabled"]:
        predictions = {t: prediction.output_path(BAYESC_DIR / t) for t in TRAITS}
        inputs.extend(predictions.values())
        for trait in TRAITS:
            inputs.extend(posterior.model_files(BAYESC_DIR / trait))
        slope_file = OUT_DIR / "posterior_slopes.tsv"
        posterior_summary = OUT_DIR / "posterior_summary.tsv"
        targets.extend([slope_file, posterior_summary])

    def run() -> None:
        data = analysis.observations(
            pd.read_table(NCII_LOCI),
            BFILE,
            PHENOTYPE,
            PANELS,
            TRAITS,
            COUNTS,
        )
        if predictions:
            data = analysis.add_scores(data, predictions)
            slopes = posterior.posterior_slopes(data, BAYESC_DIR, adjust_het=adjust_het)
            slopes.to_csv(slope_file, sep="\t", index=False)
            posterior.summarize(slopes).to_csv(posterior_summary, sep="\t", index=False)
        data.to_csv(observations, sep="\t", index=False)
        summary = analysis.summarize(data, adjust_het=adjust_het)
        summary.to_csv(SUMMARY, sep="\t", index=False)

    return {"file_dep": inputs, "actions": [run], "targets": targets}


def task_plot() -> dict[str, Any]:
    """Plot restorer breeding-year trends by trait and NCII panel."""
    source = ROOT_DIR / CONFIG["plot"].get("summary", SUMMARY)
    output = OUT_DIR / "breeding_year"

    def run() -> None:
        plot.plot_trends(pd.read_table(source), CONFIG["plot"]["fdr"], output)

    return {
        "file_dep": [source, Path(plot.__file__), Path(plotting.__file__)],
        "actions": [run],
        "targets": plotting.figure_paths(output),
    }
