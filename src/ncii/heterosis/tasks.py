"""Schedule out-of-fold evaluation and decomposition reports."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from doit.tools import create_folder

from .metrics import BetterParentMode
from .posterior import posterior_tables
from .summary import summary_tables
from .validation import FoldPredictions, out_of_fold_metrics

__all__ = ["evaluate_cv", "summarize"]


def evaluate_cv(
    predictions: Mapping[tuple[int, int], FoldPredictions],
    folds: Path,
    phenotype: Path,
    trait: str,
    output: Path,
    *,
    bph_mode: BetterParentMode = BetterParentMode.MAX,
) -> dict[str, Any]:
    """Pool out-of-fold contrasts after matching each F1 to its own fold's parents."""

    def run() -> None:
        metrics = out_of_fold_metrics(predictions, folds, phenotype, trait, bph_mode)
        metrics.to_csv(output, sep="\t", index=False)

    return {
        "file_dep": [
            folds,
            phenotype,
            *(path for pair in predictions.values() for path in pair),
        ],
        "targets": [output],
        "actions": [(create_folder, [output.parent]), run],
        "clean": True,
    }


def summarize(
    heterosis_paths: Mapping[str, Path], draw_paths: Mapping[str, Path], out_dir: Path
) -> dict[str, Any]:
    """Report CV diagnostics and full-sample posterior decompositions."""
    by_fold = out_dir / "heterosis_summary_by_fold.tsv"
    by_repeat = out_dir / "heterosis_summary_by_repeat.tsv"
    summary = out_dir / "heterosis_summary.tsv"
    mean = out_dir / "mean_decomposition.tsv"
    variance = out_dir / "variance_decomposition.tsv"

    def run() -> None:
        tables = summary_tables(heterosis_paths)
        tables.by_fold.to_csv(by_fold, sep="\t", index=False)
        tables.by_repeat.to_csv(by_repeat, sep="\t", index=False)
        tables.summary.to_csv(summary, sep="\t", index=False)

        means, variances = posterior_tables(draw_paths)
        means.to_csv(mean, sep="\t", index=False)
        variances.to_csv(variance, sep="\t", index=False)

    return {
        "file_dep": [*heterosis_paths.values(), *draw_paths.values()],
        "targets": [by_fold, by_repeat, summary, mean, variance],
        "actions": [(create_folder, [out_dir]), run],
        "clean": True,
    }
