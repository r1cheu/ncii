from pathlib import Path
from typing import Any

import pandas as pd
import plot

from ncii import plotting
from ncii.trends.combine import combine, select_traits
from ncii.workflow import start_run

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
ROOT_DIR = Path(__file__).resolve().parents[3]
INPUTS = {
    population: {
        analysis: ROOT_DIR / directory / "summary.tsv"
        for analysis, directory in paths.items()
    }
    for population, paths in CONFIG["input"].items()
}
TERM = CONFIG["selection"]["term"]
FDR = CONFIG["selection"]["fdr"]
COMBINED = OUT_DIR / "combined.tsv"
SELECTED = OUT_DIR / "selected_traits.tsv"


def task_combine() -> dict[str, Any]:
    def run() -> None:
        data = combine(INPUTS)
        selected = select_traits(data, TERM, FDR)
        data.to_csv(COMBINED, sep="\t", index=False)
        selected.to_csv(SELECTED, sep="\t", index=False)

    return {
        "file_dep": [path for paths in INPUTS.values() for path in paths.values()],
        "actions": [run],
        "targets": [COMBINED, SELECTED],
    }


def task_plot() -> dict[str, Any]:
    main = OUT_DIR / "main"
    parents = [OUT_DIR / term for term in ("paternal", "maternal")]

    def run() -> None:
        data = pd.read_table(COMBINED)
        selected = pd.read_table(SELECTED)["trait"].tolist()
        traits = data.loc[data["measure"] == "phenotype", "trait"].unique().tolist()
        plot.plot_trends(data, selected, TERM, FDR, main)
        for prefix in parents:
            plot.plot_trends(data, traits, prefix.name, FDR, prefix)

    return {
        "file_dep": [COMBINED, SELECTED, Path(plot.__file__), Path(plotting.__file__)],
        "actions": [run],
        "targets": [
            path
            for prefix in (main, *parents)
            for path in plotting.figure_paths(prefix)
        ],
    }
