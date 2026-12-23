from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import plot
from doit import get_var
from doit.tools import create_folder

from ncii import markers, plotting, prep
from ncii.samples import hybrid_samples
from ncii.traits import group_by_trait
from ncii.trends import frequency_analysis_task, phenotypic_task
from ncii.trends.combine import combine
from ncii.trends.summary import summary_path
from ncii.workflow import start_run

if any(get_var(key) is not None for key in ("mode", "config", "sample_list")):
    raise ValueError("Edit pipeline/trend/config.toml to change the inputs")

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
DOIT_CONFIG["default_tasks"] = ["plot"]
ROOT_DIR = Path(__file__).resolve().parents[2]
THREADS = CONFIG["resources"]["threads"]

INPUT = CONFIG["input"]
PHENOTYPE = ROOT_DIR / INPUT["phenotype"]
BFILE = ROOT_DIR / INPUT["bfile"]
GWAS_DIR = ROOT_DIR / INPUT["gwas_dir"]
SAMPLE_LIST = ROOT_DIR / INPUT["sample_list"]
TRAITS: dict[str, int] = CONFIG["traits"]
GROUP_BY_TRAIT = group_by_trait(CONFIG["trait_groups"])

PHENOTYPIC_DIR = OUT_DIR / "phenotypic"
HYBRIDS = PHENOTYPIC_DIR / "hybrids.tsv"
FREQUENCY_DIR = OUT_DIR / "frequency_analysis"
FREQUENCY_PLANS = {
    kind: markers.per_trait(TRAITS, FREQUENCY_DIR / kind) for kind in ("A", "D")
}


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
    yield from prep.phenotype_tasks(TRAITS, PHENOTYPIC_DIR, inputs)


def task_phenotypic() -> dict[str, Any]:
    return phenotypic_task(
        {trait: prep.phenotype_path(PHENOTYPIC_DIR / trait) for trait in TRAITS},
        PHENOTYPIC_DIR,
        PHENOTYPE,
        SAMPLE_LIST,
        GROUP_BY_TRAIT,
    )


def task_frequency_analysis_clump() -> Iterator[dict[str, Any]]:
    """Clump additive and dominance leads independently per trait."""
    for kind, plan in FREQUENCY_PLANS.items():
        for task in markers.tasks(
            plan,
            BFILE,
            GWAS_DIR,
            p_kind=kind,
            clump_p1=CONFIG["clump"]["clump_p1"],
            clump_p2=CONFIG["clump"]["clump_p2"],
            threads=THREADS,
        ):
            yield {**task, "name": f"{kind}_{task['name']}"}


def task_frequency_analysis() -> dict[str, Any]:
    return {
        "task_dep": ["frequency_analysis_clump"],
        **frequency_analysis_task(
            FREQUENCY_PLANS,
            GWAS_DIR,
            BFILE,
            FREQUENCY_DIR,
            PHENOTYPE,
            SAMPLE_LIST,
            GROUP_BY_TRAIT,
        ),
    }


PLOT = CONFIG["plot"]
COMBINED = OUT_DIR / "combined.tsv"
CURRENT_RUN = {
    "phenotype": PHENOTYPIC_DIR,
    "frequency_analysis": FREQUENCY_DIR,
}
PLOT_INPUTS = [
    [summary_path(ROOT_DIR / run[key]) for key in CURRENT_RUN]
    for run in PLOT.get("input", [CURRENT_RUN])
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
            plot.plot_trends(data.loc[data["run"] == run_id], term, PLOT["fdr"], output)

    return {
        "file_dep": [COMBINED, Path(plot.__file__), Path(plotting.__file__)],
        "actions": [run],
        "targets": [
            path
            for output in figures.values()
            for path in plotting.figure_paths(output)
        ],
    }
