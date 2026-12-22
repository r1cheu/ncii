"""Fit BayesC and score genotypes using the fitted coding and allele orientation."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gelexy
import numpy as np
import pandas as pd
from bed_reader import open_bed

from ncii.markers import bfile_path

__all__ = ["train", "predict"]


def train(
    d: Path,
    train_bfile: Path,
    fixed: tuple[Path, ...],
    *,
    mcmc: Mapping[str, int],
    ridge: tuple[Path, float] | None = None,
) -> dict[str, Any]:
    """Fit BayesC using the trait's training genotypes and covariates."""
    pheno = d / "pheno.tsv"
    prefix = d / "mcmc"
    file_dep = [*bfile_path(train_bfile), pheno, *fixed]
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


def predict(d: Path, bfile: Path) -> dict[str, Any]:
    """Score the prediction cohort using the fitted marker effects and coding."""
    effect = d / "mcmc.effect"
    lut = d / "mcmc.lut"
    output = d / "pred.tsv"
    return {
        "file_dep": [*bfile_path(bfile), effect, lut],
        "targets": [output],
        "actions": [(score_genotypes, [bfile, effect, lut, output])],
        "clean": True,
    }


def score_genotypes(bfile: Path, effect: Path, lut: Path, output: Path) -> None:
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
        pd.DataFrame(
            {
                "FID": bed.fid,
                "IID": bed.iid,
                "A": encoded[gelexy.GeneticMode.A] @ effects["BETA_A"].to_numpy(),
                "D": encoded[gelexy.GeneticMode.D] @ effects["BETA_D"].to_numpy(),
            }
        ).to_csv(output, sep="\t", index=False)
