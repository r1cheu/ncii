from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from doit.tools import create_folder

from . import genotype, phenotype

__all__ = [
    "PrepInputs",
    "PrepOptions",
    "PreparedTrait",
    "outputs",
    "phenotype_path",
    "phenotype_tasks",
    "tasks",
]


@dataclass(frozen=True)
class PrepInputs:
    sample: Path
    phenotype: Path
    bfile: Path


@dataclass(frozen=True, kw_only=True)
class PrepOptions:
    min_geno_count: int = 10
    num_pc: int | None = 5
    include_het: bool = False


@dataclass(frozen=True)
class PreparedTrait:
    phenotype: Path
    filtered: Path
    pruned: Path
    covariates: tuple[Path, ...]


def phenotype_path(directory: Path) -> Path:
    return directory / "pheno.tsv"


def outputs(directory: Path, options: PrepOptions) -> PreparedTrait:
    """Files produced for one trait, including only enabled covariates."""
    covariates = []
    if options.num_pc:
        covariates.append(directory / "pca.eigenvec")
    if options.include_het:
        covariates.append(directory / "het.het")
    return PreparedTrait(
        phenotype=phenotype_path(directory),
        filtered=directory / "filtered",
        pruned=directory / "pruned",
        covariates=tuple(covariates),
    )


def phenotype_tasks(
    traits: Mapping[str, int],
    out_dir: Path | str,
    inputs: PrepInputs,
) -> Iterator[dict[str, Any]]:
    """Intersect samples and filter phenotype outliers separately for each trait."""
    fam = Path(f"{inputs.bfile}.fam")
    for trait, col in traits.items():
        d = Path(out_dir) / trait
        raw = d / "sample.raw.tsv"
        sample = d / "sample.tsv"
        observed = phenotype_path(d)
        yield {
            "basename": "intersect_sample",
            "name": trait,
            "file_dep": [inputs.sample, inputs.phenotype, fam],
            "targets": [raw],
            "actions": [
                (create_folder, [d]),
                (
                    phenotype.intersect_sample,
                    [inputs.sample, inputs.phenotype, fam, col, raw],
                ),
            ],
            "clean": True,
        }
        yield {
            "basename": "remove_outlier",
            "name": trait,
            "file_dep": [inputs.phenotype, raw],
            "targets": [observed, sample],
            "actions": [
                (create_folder, [d]),
                (
                    phenotype.remove_outlier,
                    [inputs.phenotype, col, raw, observed, sample],
                ),
            ],
            "clean": True,
        }


def tasks(
    traits: Mapping[str, int],
    out_dir: Path | str,
    inputs: PrepInputs,
    options: PrepOptions,
    *,
    threads: int = 6,
) -> Iterator[dict[str, Any]]:
    """Yield shared per-trait sample, phenotype, and genotype preprocessing tasks."""
    yield from phenotype_tasks(traits, out_dir, inputs)
    for trait in traits:
        d = Path(out_dir) / trait
        files = outputs(d, options)
        yield {
            "basename": "filter_geno_count",
            "name": trait,
            **genotype.filter_geno_count(
                inputs.bfile,
                files.filtered,
                sample=d / "sample.tsv",
                min_count=options.min_geno_count,
                threads=threads,
            ),
        }
        yield {
            "basename": "ld_prune",
            "name": trait,
            **genotype.ld_prune(files.filtered, files.pruned, threads=threads),
        }
        if options.num_pc:
            yield {
                "basename": "pca",
                "name": trait,
                **genotype.pca(
                    files.pruned, d / "pca", num_pc=options.num_pc, threads=threads
                ),
            }
        if options.include_het:
            yield {
                "basename": "het",
                "name": trait,
                **genotype.het(files.pruned, d / "het"),
            }
