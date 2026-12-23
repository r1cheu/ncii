from pathlib import Path
from typing import Any

import pandas as pd
import plot

from ncii import plotting
from ncii.trends.combine import combine
from ncii.trends.summary import summary_path
from ncii.workflow import start_run

CONFIG, OUT_DIR, DOIT_CONFIG = start_run(__file__)
ROOT_DIR = Path(__file__).resolve().parents[3]
INPUTS = [
    [summary_path(ROOT_DIR / path) for path in run.values()] for run in CONFIG["input"]
]
FDR = CONFIG["plot"]["fdr"]
COMBINED = OUT_DIR / "combined.tsv"


def task_combine() -> dict[str, Any]:
    def run() -> None:
        combine(INPUTS).to_csv(COMBINED, sep="\t", index=False)

    return {
        "file_dep": [path for paths in INPUTS for path in paths],
        "actions": [run],
        "targets": [COMBINED],
    }


def task_plot() -> dict[str, Any]:
    figures = {}
    for run_id in range(1, len(INPUTS) + 1):
        prefix = f"run_{run_id}_" if len(INPUTS) > 1 else ""
        for term in ("paternal", "maternal"):
            figures[run_id, term] = OUT_DIR / f"{prefix}{term}"

    def run() -> None:
        data = pd.read_table(COMBINED)
        for (run_id, term), output in figures.items():
            plot.plot_trends(data.loc[data["run"] == run_id], term, FDR, output)

    return {
        "file_dep": [COMBINED, Path(plot.__file__), Path(plotting.__file__)],
        "actions": [run],
        "targets": [
            path
            for output in figures.values()
            for path in plotting.figure_paths(output)
        ],
    }
