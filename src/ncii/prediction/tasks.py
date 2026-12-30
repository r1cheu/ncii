"""Prepare training and scoring marker sets and run BayesC."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from ncii.plink import extract
from ncii.prep import PreparedTrait

from .bayesc import Mode, predict, train

__all__ = ["output_path", "tasks"]


def output_path(directory: Path, mode: Mode = "AD") -> Path:
    return directory / ("pred_A_only.tsv" if mode == "A" else "pred.tsv")


def tasks(
    prepared: Mapping[str, PreparedTrait],
    out_dir: Path,
    bfile: Path,
    *,
    clump: Path | None,
    mcmc: Mapping[str, int],
    threads: int,
    sample: Path | None = None,
    ridge: tuple[Path, float] | None = None,
    predict_mean: bool = True,
    modes: tuple[Mode, ...] = ("AD",),
) -> Iterator[dict[str, Any]]:
    """Prepare scoring genotypes, fit BayesC and optionally score posterior means."""
    qtl_bfile = None
    if clump is not None:
        qtl_bfile = clump.parent / "qtl"
        yield {
            "basename": "extract_qtl",
            "name": clump.stem,
            **extract(bfile, clump, qtl_bfile, sample=sample, threads=threads),
        }

    for trait, files in prepared.items():
        d = out_dir / trait
        if qtl_bfile is None:
            train_bfile = files.pruned
            pred_bfile = d / "genome"
            yield {
                "basename": "extract_genome",
                "name": trait,
                **extract(
                    bfile,
                    train_bfile.with_suffix(".bim"),
                    pred_bfile,
                    sample=sample,
                    threads=threads,
                ),
            }
        else:
            train_bfile = d / "qtl"
            pred_bfile = qtl_bfile
            yield {
                "basename": "filter_qtl",
                "name": trait,
                **extract(
                    files.filtered,
                    pred_bfile.with_suffix(".snps"),
                    train_bfile,
                    threads=threads,
                ),
            }

        # Both fits use the same prepared training and scoring genotypes.
        for mode in modes:
            suffix = "_A_only" if mode == "A" else ""
            prefix = d / f"mcmc{suffix}"
            yield {
                "basename": f"train{suffix}",
                "name": trait,
                **train(
                    prefix,
                    files.phenotype,
                    train_bfile,
                    files.covariates,
                    mcmc=mcmc,
                    mode=mode,
                    ridge=ridge,
                ),
            }
            if predict_mean:
                yield {
                    "basename": f"predict{suffix}",
                    "name": trait,
                    **predict(prefix, pred_bfile, output_path(d, mode), mode=mode),
                }
