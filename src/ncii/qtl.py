from collections.abc import Iterable, Iterator, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any

import gelexy
import numpy as np
import pandas as pd
from bed_reader import open_bed
from doit.tools import create_folder

from ncii import genotype
from ncii.prep import PrepOptions


class MarkerMode(StrEnum):
    QTL = "qtl"
    GENOME = "genome"


def extract(
    bfile: Path,
    markers: Path,
    output_prefix: Path,
    *,
    threads: int,
    sample: Path | None = None,
) -> dict[str, Any]:
    """Extract markers for training or prediction, reusing an existing SNP list."""
    file_dep = [*genotype.bfile_path(bfile), markers]
    keep = []
    if sample is not None:
        file_dep.append(sample)
        keep = ["--keep", str(sample)]

    def _write_snps() -> None:
        if markers.suffix == ".bim":
            ids = pd.read_table(markers, header=None, usecols=[1], dtype=str)
        else:
            ids = pd.read_table(markers, usecols=["ID"], dtype=str)
        ids.to_csv(snps, index=False, header=False)

    snps = markers
    targets = genotype.bfile_path(output_prefix)
    setup: list[Any] = [(create_folder, [output_prefix.parent])]
    if markers.suffix != ".snps":
        snps = output_prefix.with_suffix(".snps")
        targets.append(snps)
        setup.append(_write_snps)

    return {
        "file_dep": file_dep,
        "targets": targets,
        "actions": [
            *setup,
            [
                "plink2",
                "--bfile",
                str(bfile),
                "--extract",
                str(snps),
                *keep,
                "--make-bed",
                "--threads",
                str(threads),
                "--out",
                str(output_prefix),
            ],
        ],
        "clean": True,
    }


def tasks(
    traits: Iterable[str],
    out_dir: Path,
    bfile: Path,
    options: PrepOptions,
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

    for trait in traits:
        d = out_dir / trait
        # Het uses the training set's pruned markers even for a QTL model.
        if qtl_bfile is None or options.include_het:
            yield {
                "basename": "extract_genome",
                "name": trait,
                **extract(
                    bfile,
                    d / "pruned.bim",
                    d / "genome",
                    sample=sample,
                    threads=threads,
                ),
            }
        if options.include_het:
            yield {
                "basename": "predict_het",
                "name": trait,
                **genotype.het(d / "genome", d / "pred", training_mean=d / "het.mean"),
            }

        if qtl_bfile is None:
            train_bfile = d / "pruned"
            pred_bfile = d / "genome"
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
            **train(d, train_bfile, options, mcmc=mcmc, ridge=ridge),
        }
        yield {
            "basename": "predict",
            "name": trait,
            **predict(d, pred_bfile, options),
        }


def train(
    d: Path,
    train_bfile: Path,
    options: PrepOptions,
    *,
    mcmc: Mapping[str, int],
    ridge: tuple[Path, float] | None = None,
) -> dict[str, Any]:
    """Fit BayesC using the trait's training genotypes and covariates."""
    pheno = d / "pheno.tsv"
    fixed = options.covariates(d)
    prefix = d / "mcmc"
    file_dep = [*genotype.bfile_path(train_bfile), pheno, *fixed]
    cmd = [
        "gelex",
        "mcmc",
        "-m",
        "C",
        "--gm",
        "NC",
        "--mode",
        "AD",
        "--bfile",
        str(train_bfile),
        "--pheno",
        str(pheno),
        "--out",
        str(prefix),
        "--iters",
        str(mcmc["iters"]),
        "--burn-in",
        str(mcmc["burn_in"]),
        "--thin",
        str(mcmc["thin"]),
        "--threads",
        "1",
    ]
    for covariate in fixed:
        cmd.extend(["--fixed", f"{covariate}:q"])
    if ridge is not None:
        path, pve = ridge
        file_dep.append(path)
        cmd.extend(["--random", f"{path}:d", "--random-pve", str(pve)])
    return {
        "file_dep": file_dep,
        "targets": [
            prefix.with_suffix(".effect"),
            prefix.with_suffix(".lut"),
            prefix.with_suffix(".summary"),
            prefix.with_suffix(".draws"),
            prefix.with_suffix(".draws.csc"),
            prefix.with_suffix(".id"),
        ],
        "actions": [cmd],
        "clean": True,
    }


def predict(d: Path, bfile: Path, options: PrepOptions) -> dict[str, Any]:
    """Score the prediction cohort using the fitted marker effects and coding."""
    effect = d / "mcmc.effect"
    lut = d / "mcmc.lut"
    output = d / "pred.tsv"
    file_dep = [*genotype.bfile_path(bfile), effect, lut]
    if options.include_het:
        file_dep.extend([d / "mcmc.summary", d / "pred.het"])
    return {
        "file_dep": file_dep,
        "targets": [output],
        "actions": [(_predict, [bfile, effect, lut, output, options])],
        "clean": True,
    }


def _het_contribution(d: Path, iid: np.ndarray) -> np.ndarray:
    # PrepOptions.covariates places Het last, after any PCs.
    summary = pd.read_table(d / "mcmc.summary")
    beta = summary.loc[summary["id"] == "fixed/coefficients", "mean"].iloc[-1]
    pred = pd.read_table(d / "pred.het", index_col="IID", dtype={"IID": str})["het"]
    return beta * pred.loc[iid].to_numpy()


def _predict(
    bfile: Path, effect: Path, lut: Path, output: Path, options: PrepOptions
) -> None:
    effects = pd.read_table(effect, dtype={"SNP": str, "A1": str, "A2": str})
    with open_bed(bfile.with_suffix(".bed")) as bed:
        # The LUT follows the effect rows, including their allele orientation.
        indices = pd.Index(bed.sid).get_indexer(effects["SNP"])
        if (indices < 0).any():
            raise ValueError(f"Missing BayesC markers in {bfile}")
        if not (
            np.array_equal(bed.allele_1[indices], effects["A1"])
            and np.array_equal(bed.allele_2[indices], effects["A2"])
        ):
            raise ValueError(f"Allele mismatch between {bfile} and {effect}")
        dosages = bed.read(np.s_[:, indices], dtype="float64")
        encoded = gelexy.encode(
            dosages, gelexy.GeneticMode.A | gelexy.GeneticMode.D, lut
        )
        dominance = encoded[gelexy.GeneticMode.D] @ effects["BETA_D"].to_numpy()
        if options.include_het:
            dominance += _het_contribution(output.parent, bed.iid)
        pd.DataFrame(
            {
                "FID": bed.fid,
                "IID": bed.iid,
                "A": encoded[gelexy.GeneticMode.A] @ effects["BETA_A"].to_numpy(),
                "D": dominance,
            }
        ).to_csv(output, sep="\t", index=False)
