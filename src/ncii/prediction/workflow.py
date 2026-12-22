"""Prepare training and scoring marker sets and run BayesC."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from ncii.markers import extract

from .bayesc import predict, train

__all__ = ["tasks"]


def tasks(
    traits: Iterable[str],
    out_dir: Path,
    bfile: Path,
    *,
    covariates: Callable[[Path], tuple[Path, ...]],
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

    for trait in traits:
        d = out_dir / trait
        if qtl_bfile is None:
            train_bfile = d / "pruned"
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
                    d / "filtered",
                    pred_bfile.with_suffix(".snps"),
                    train_bfile,
                    threads=threads,
                ),
            }

        yield {
            "basename": "train",
            "name": trait,
            **train(d, train_bfile, covariates(d), mcmc=mcmc, ridge=ridge),
        }
        yield {
            "basename": "predict",
            "name": trait,
            **predict(d, pred_bfile),
        }
