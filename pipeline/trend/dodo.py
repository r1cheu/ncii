from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import plot
from doit import create_after, get_var
from doit.tools import create_folder

from ncii import markers, plotting, prediction, prep
from ncii.samples import hybrid_samples
from ncii.traits import group_by_trait
from ncii.trends import genetic_tasks, heterozygosity_task, phenotypic_task
from ncii.trends.combine import combine
from ncii.trends.summary import summary_path
from ncii.workflow import start_run

MODE = get_var("mode", "parent")
CONFIG_NAME = {"parent": "config.toml", "f1": "f1.toml"}[MODE]
if get_var("config") is not None or get_var("sample_list") is not None:
    raise ValueError(f"Edit pipeline/trend/{CONFIG_NAME} to change the inputs")

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__, CONFIG_NAME)
F1 = MODE == "f1"
DOIT_CONFIG["default_tasks"] = ["genetic"] if F1 else ["genetic", "plot"]
ROOT_DIR = Path(__file__).resolve().parents[2]
THREADS = CONFIG["resources"]["threads"]

INPUT = CONFIG["input"]
PHENOTYPE = ROOT_DIR / INPUT["phenotype"]
BFILE = ROOT_DIR / INPUT["bfile"]
GWAS_DIR = ROOT_DIR / INPUT["gwas_dir"]
SAMPLE_LIST = ROOT_DIR / INPUT["sample_list"]
TRAITS: dict[str, int] = CONFIG["traits"]
GROUP_BY_TRAIT = group_by_trait(CONFIG["trait_groups"])

GENETIC = CONFIG["genetic"]
GENETIC_DIR = OUT_DIR / "genetic"
GENETIC_PLAN = markers.plan(
    TRAITS,
    GROUP_BY_TRAIT,
    GENETIC_DIR,
    marker_mode=markers.MarkerMode(GENETIC["marker_mode"]),
    kind=GENETIC["clump_kind"],
)


def clump_tasks(plan: dict[Path, list[str]], kind: str) -> Iterator[dict[str, Any]]:
    return markers.tasks(
        plan,
        BFILE,
        GWAS_DIR,
        sample=SAMPLE_LIST if F1 else None,
        p_kind=kind,
        clump_p1=CONFIG["clump"]["clump_p1"],
        clump_p2=CONFIG["clump"]["clump_p2"],
        threads=THREADS,
    )


def task_genetic_clump() -> Iterator[dict[str, Any]]:
    if GENETIC_PLAN is not None:
        yield from clump_tasks(GENETIC_PLAN, GENETIC["p_kind"])


@create_after(
    executed="genetic_clump",
    creates=[
        "intersect_sample",
        "remove_outlier",
        "filter_geno_count",
        "ld_prune",
        "pca",
        "extract_genome",
        "extract_qtl",
        "filter_qtl",
        "train",
        "predict",
        "regression",
        "genetic",
    ],
)
def task_genetic() -> Iterator[dict[str, Any]]:
    """Fit genetic trends for traits with eligible markers."""
    traits_to_fit, marker_sets = markers.resolve(GENETIC_PLAN, TRAITS)
    inputs = prep.PrepInputs(sample=SAMPLE_LIST, phenotype=PHENOTYPE, bfile=BFILE)
    options = prep.PrepOptions(
        min_geno_count=GENETIC["min_geno_count"], num_pc=GENETIC["pca"]
    )
    yield from prep.tasks(traits_to_fit, GENETIC_DIR, inputs, options, threads=THREADS)
    for leads, traits in marker_sets.items():
        yield from prediction.tasks(
            {trait: prep.outputs(GENETIC_DIR / trait, options) for trait in traits},
            GENETIC_DIR,
            BFILE,
            clump=leads,
            sample=SAMPLE_LIST,
            mcmc=GENETIC["mcmc"],
            threads=THREADS,
        )
    yield from genetic_tasks(
        {trait: prediction.output_path(GENETIC_DIR / trait) for trait in traits_to_fit},
        GENETIC_DIR,
        PHENOTYPE,
        SAMPLE_LIST,
        GROUP_BY_TRAIT,
        f1=F1,
    )


if not F1:
    PHENOTYPIC_DIR = OUT_DIR / "phenotypic"
    HYBRIDS = PHENOTYPIC_DIR / "hybrids.tsv"
    HET_DIR = OUT_DIR / "heterozygosity"
    HET_PLANS = {kind: markers.per_trait(TRAITS, HET_DIR / kind) for kind in ("A", "D")}

    def task_hybrid_samples() -> dict[str, Any]:
        """Select hybrids before computing phenotypic outlier thresholds."""

        def select_hybrids() -> None:
            samples = hybrid_samples(SAMPLE_LIST, PHENOTYPE)
            samples[["FID", "IID"]].to_csv(HYBRIDS, sep="\t", index=False)

        return {
            "file_dep": [SAMPLE_LIST, PHENOTYPE],
            "actions": [(create_folder, [PHENOTYPIC_DIR]), select_hybrids],
            "targets": [HYBRIDS],
        }

    def task_phenotypic_prep() -> Iterator[dict[str, Any]]:
        inputs = prep.PrepInputs(sample=HYBRIDS, phenotype=PHENOTYPE, bfile=BFILE)
        for task in prep.phenotype_tasks(TRAITS, PHENOTYPIC_DIR, inputs):
            # Genetic preprocessing uses the full sample list for the same traits.
            task["basename"] = f"phenotypic_{task['basename']}"
            yield task

    def task_phenotypic() -> dict[str, Any]:
        return phenotypic_task(
            {trait: prep.phenotype_path(PHENOTYPIC_DIR / trait) for trait in TRAITS},
            PHENOTYPIC_DIR,
            PHENOTYPE,
            SAMPLE_LIST,
            GROUP_BY_TRAIT,
        )

    def task_heterozygosity_clump() -> Iterator[dict[str, Any]]:
        """Clump additive and dominance leads independently per trait."""
        for kind, plan in HET_PLANS.items():
            for task in clump_tasks(plan, kind):
                yield {**task, "name": f"{kind}_{task['name']}"}

    def task_heterozygosity() -> dict[str, Any]:
        return {
            "task_dep": ["heterozygosity_clump"],
            **heterozygosity_task(
                HET_PLANS,
                GWAS_DIR,
                BFILE,
                HET_DIR,
                PHENOTYPE,
                SAMPLE_LIST,
                GROUP_BY_TRAIT,
            ),
        }

    PLOT = CONFIG["plot"]
    COMBINED = OUT_DIR / "combined.tsv"
    PLOT_INPUTS = [
        [summary_path(ROOT_DIR / path) for path in run.values()]
        for run in PLOT.get(
            "input", [{"phenotype": PHENOTYPIC_DIR, "heterozygosity": HET_DIR}]
        )
    ]

    def task_combine() -> dict[str, Any]:
        def run() -> None:
            combine(PLOT_INPUTS).to_csv(COMBINED, sep="\t", index=False)

        return {
            "file_dep": [path for paths in PLOT_INPUTS for path in paths],
            "actions": [run],
            "targets": [COMBINED],
        }

    def task_plot() -> dict[str, Any]:
        figures = {}
        for run_id in range(1, len(PLOT_INPUTS) + 1):
            prefix = f"run_{run_id}_" if len(PLOT_INPUTS) > 1 else ""
            for term in ("paternal", "maternal"):
                figures[run_id, term] = OUT_DIR / f"{prefix}{term}"

        def run() -> None:
            data = pd.read_table(COMBINED)
            for (run_id, term), output in figures.items():
                plot.plot_trends(
                    data.loc[data["run"] == run_id], term, PLOT["fdr"], output
                )

        return {
            "file_dep": [COMBINED, Path(plot.__file__), Path(plotting.__file__)],
            "actions": [run],
            "targets": [
                path
                for output in figures.values()
                for path in plotting.figure_paths(output)
            ],
        }
