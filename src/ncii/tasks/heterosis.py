from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from doit.tools import create_folder

from ncii.heterosis import (
    BetterParentMode,
    HeterosisMetric,
)
from ncii.heterosis import (
    compute_heterosis as _compute_heterosis,
)
from ncii.heterosis import (
    summarize_heterosis as _summarize_heterosis,
)


def heterosis(
    pred: Path | str,
    phenotype: Path | str,
    sample: Path | str,
    trait: str,
    output: Path | str,
    *,
    metrics: Sequence[HeterosisMetric] = tuple(HeterosisMetric),
    bph_mode: BetterParentMode = BetterParentMode.MAX,
    sep: str = "~",
) -> dict[str, Any]:
    """Build a doit task dict computing per-hybrid observed and predicted heterosis."""
    pred_path = Path(pred)
    pheno_path = Path(phenotype)
    sample_path = Path(sample)
    out = Path(output)

    def _run() -> None:
        df = _compute_heterosis(
            pred=pred_path,
            phenotype=pheno_path,
            sample=sample_path,
            trait=trait,
            metrics=metrics,
            bph_mode=bph_mode,
            sep=sep,
        )
        df.to_csv(out, sep="\t", index=False)

    return {
        "file_dep": [pred_path, pheno_path, sample_path],
        "targets": [out],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }


def summarize_heterosis(
    heterosis_paths: Mapping[str, Path | str],
    output: Path | str,
) -> dict[str, Any]:
    """Build a doit task dict summarizing heterosis evaluation across traits."""
    paths = {trait: Path(path) for trait, path in heterosis_paths.items()}
    out = Path(output)

    def _run() -> None:
        df = _summarize_heterosis(paths)
        df.to_csv(out, sep="\t", index=False)

    return {
        "file_dep": list(paths.values()),
        "targets": [out],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }
