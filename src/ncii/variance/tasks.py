"""Schedule GRMs, REML fits and profile-likelihood reports."""

import tempfile
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

from doit.tools import create_folder

from ncii.plink import bfile_path

from .formats import read_reml_summary
from .profile import profile_tables
from .reml import Model, RemlFit, grm_path
from .summary import variance_table

__all__ = ["grm", "reml_task", "profile_task", "summary_task"]


def grm(
    bfile: Path | str,
    output_prefix: Path | str,
    threads: int = 12,
) -> dict[str, Any]:
    """Build a doit task dict for generating gelex AD GRMs."""
    out = Path(output_prefix)
    return {
        "file_dep": bfile_path(bfile),
        "targets": grm_path(out),
        "actions": [
            (create_folder, [out.parent]),
            f"gelex grm --mode AD --gm NS --bfile {bfile} --out {out} -t {threads}",
        ],
        "clean": True,
    }


def reml_task(fit: RemlFit) -> dict[str, Any]:
    return {
        "file_dep": fit.dependencies(),
        "targets": [fit.summary, fit.vc_correlation],
        "actions": [
            (create_folder, [fit.prefix.parent]),
            fit.command(fit.prefix),
        ],
        "clean": True,
    }


def profile_task(fit: RemlFit, trait: str, output_prefix: Path) -> dict[str, Any]:
    """Write confidence intervals and evaluated likelihoods for one model."""
    ci_path = Path(f"{output_prefix}.ci.tsv")
    points_path = Path(f"{output_prefix}.points.tsv")

    def run() -> None:
        summary = read_reml_summary(fit.summary)
        with tempfile.TemporaryDirectory(prefix="ncii_profile_") as tmp:
            evaluate = partial(fit.profile_logl, Path(tmp))
            intervals, points = profile_tables(trait, summary, evaluate)
        intervals.to_csv(ci_path, sep="\t", index=False)
        points.to_csv(points_path, sep="\t", index=False)

    return {
        "file_dep": [fit.summary, *fit.dependencies()],
        "targets": [ci_path, points_path],
        "actions": [
            (create_folder, [output_prefix.parent]),
            run,
        ],
        "clean": True,
    }


def summary_task(
    model: Model,
    profile_summary: Path,
    reml_summaries: Mapping[str, Path],
    output: Path,
) -> dict[str, Any]:
    """Compute H² and per-component BH adjustments once before grouping traits."""

    def run() -> None:
        table = variance_table(profile_summary, reml_summaries, model)
        table.to_csv(output, sep="\t", index=False)

    return {
        "file_dep": [profile_summary, *reml_summaries.values()],
        "targets": [output],
        "actions": [(create_folder, [output.parent]), run],
        "clean": True,
    }
