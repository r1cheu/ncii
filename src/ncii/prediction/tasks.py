"""Prepare training and scoring marker sets and run BayesC."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from ncii.plink import extract
from ncii.prep import PreparedTrait

from .bayesc import predict, train

__all__ = ["output_path", "tasks"]


def output_path(directory: Path) -> Path:
    return directory / "pred.tsv"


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
) -> Iterator[dict[str, Any]]:
    """Fit and score BayesC using shared QTLs or each trait's pruned markers."""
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
        prefix = d / "mcmc"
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

        yield {
            "basename": "train",
            "name": trait,
            **train(
                prefix,
                files.phenotype,
                train_bfile,
                files.covariates,
                mcmc=mcmc,
                ridge=ridge,
            ),
        }
        yield {
            "basename": "predict",
            "name": trait,
            **predict(prefix, pred_bfile, output_path(d)),
        }
