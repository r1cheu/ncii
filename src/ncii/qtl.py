from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import gelexy
import numpy as np
import pandas as pd
from bed_reader import open_bed
from doit.tools import create_folder

from ncii import genotype
from ncii.prep import PrepOptions


def extract(
    bfile: Path,
    clump: Path,
    output_prefix: Path,
    *,
    threads: int,
    sample: Path | None = None,
) -> dict[str, Any]:
    """Keep joint clump leads for the entire prediction cohort."""
    snps = output_prefix.with_suffix(".snps")
    file_dep = [*genotype.bfile_path(bfile), clump]
    keep = []
    if sample is not None:
        file_dep.append(sample)
        keep = ["--keep", str(sample)]

    def _write_snps() -> None:
        ids = pd.read_table(clump, usecols=["ID"], dtype=str)
        ids.to_csv(snps, index=False, header=False)

    return {
        "file_dep": file_dep,
        "targets": [snps, *genotype.bfile_path(output_prefix)],
        "actions": [
            (create_folder, [output_prefix.parent]),
            _write_snps,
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


def train(
    traits: Iterable[str],
    out_dir: Path,
    bfile: Path,
    options: PrepOptions,
    *,
    mcmc: Mapping[str, int],
    threads: int,
    ridge: tuple[Path, float] | None = None,
) -> Iterator[dict[str, Any]]:
    """Fit BayesC on the filtered lead markers for each trait."""
    for trait in traits:
        d = out_dir / trait
        train_bfile = d / "qtl"
        yield {
            "basename": "filter_qtl",
            "name": trait,
            **genotype.filter_geno_count(
                bfile,
                train_bfile,
                sample=d / "sample.tsv",
                min_count=options.min_geno_count,
                threads=threads,
            ),
        }

        pheno = d / "pheno.tsv"
        fixed = options.covariates(d)
        prefix = d / "mcmc"
        effect = prefix.with_suffix(".effect")
        lut = prefix.with_suffix(".lut")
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
            str(threads),
        ]
        for covariate in fixed:
            cmd.extend(["--fixed", f"{covariate}:q"])
        if ridge is not None:
            path, pve = ridge
            file_dep.append(path)
            cmd.extend(["--random", f"{path}:d", "--random-pve", str(pve)])
        yield {
            "name": trait,
            "file_dep": file_dep,
            "targets": [
                effect,
                lut,
                prefix.with_suffix(".summary"),
                prefix.with_suffix(".draws"),
                prefix.with_suffix(".draws.csc"),
                prefix.with_suffix(".id"),
            ],
            "actions": [cmd],
            "clean": True,
        }


def _predict(bfile: Path, effect: Path, lut: Path, output: Path) -> None:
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


def predict(
    traits: Iterable[str], out_dir: Path, bfile: Path
) -> Iterator[dict[str, Any]]:
    """Score the prediction cohort using the fitted marker effects and coding."""
    for trait in traits:
        d = out_dir / trait
        effect = d / "mcmc.effect"
        lut = d / "mcmc.lut"
        output = d / "pred.tsv"
        yield {
            "name": trait,
            "file_dep": [*genotype.bfile_path(bfile), effect, lut],
            "targets": [output],
            "actions": [(_predict, [bfile, effect, lut, output])],
            "clean": True,
        }
