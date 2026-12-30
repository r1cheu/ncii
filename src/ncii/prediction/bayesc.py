"""Fit BayesC and score genotypes using the fitted coding and allele orientation."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import gelexy
import numpy as np
import pandas as pd
from bed_reader import open_bed
from doit.tools import create_folder

from ncii.plink import bfile_path

__all__ = ["Mode", "train", "predict", "encoded_genotypes"]

type Mode = Literal["A", "AD"]


def train(
    prefix: Path,
    phenotype: Path,
    train_bfile: Path,
    fixed: tuple[Path, ...],
    *,
    mcmc: Mapping[str, int],
    mode: Mode = "AD",
    ridge: tuple[Path, float] | None = None,
) -> dict[str, Any]:
    """Fit BayesC using the trait's training genotypes and covariates."""
    file_dep = [*bfile_path(train_bfile), phenotype, *fixed]
    cmd = [
        "gelex",
        "mcmc",
        "-m",
        "C",
        "--gm",
        "NC",
        "--mode",
        mode,
        "--bfile",
        str(train_bfile),
        "--pheno",
        str(phenotype),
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
    if "seed" in mcmc:
        cmd.extend(["--seed", str(mcmc["seed"])])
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
        "actions": [(create_folder, [prefix.parent]), cmd],
        "clean": True,
    }


def predict(
    prefix: Path, bfile: Path, output: Path, *, mode: Mode = "AD"
) -> dict[str, Any]:
    """Score the prediction cohort using the fitted marker effects and coding."""
    effect = prefix.with_suffix(".effect")
    lut = prefix.with_suffix(".lut")
    return {
        "file_dep": [*bfile_path(bfile), effect, lut],
        "targets": [output],
        "actions": [(score_genotypes, [bfile, effect, lut, output, mode])],
        "clean": True,
    }


def encoded_genotypes(
    bfile: Path, effect: Path, lut: Path, *, mode: Mode = "AD"
) -> tuple[pd.DataFrame, pd.DataFrame, dict[gelexy.GeneticMode, np.ndarray]]:
    """Align genotypes to the NCII effect rows and reuse the fitted coding."""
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
        coding = gelexy.GeneticModeSet(gelexy.GeneticMode.A)
        if mode == "AD":
            coding = coding | gelexy.GeneticMode.D
        encoded = gelexy.encode(dosages, coding, lut)
        samples = pd.DataFrame({"FID": bed.fid, "IID": bed.iid})
    return samples, effects, encoded


def score_genotypes(
    bfile: Path, effect: Path, lut: Path, output: Path, mode: Mode = "AD"
) -> None:
    samples, effects, encoded = encoded_genotypes(bfile, effect, lut, mode=mode)
    samples["A"] = encoded[gelexy.GeneticMode.A] @ effects["BETA_A"].to_numpy()
    if mode == "AD":
        samples["D"] = encoded[gelexy.GeneticMode.D] @ effects["BETA_D"].to_numpy()
    samples.to_csv(output, sep="\t", index=False)
