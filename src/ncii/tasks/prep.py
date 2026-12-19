from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ncii.tasks.genotype import filter_geno_count, het, ld_prune, pca
from ncii.tasks.pheno import intersect_sample, remove_outlier


@dataclass(frozen=True)
class PrepInputs:
    sample: Path
    phenotype: Path
    bfile: Path


@dataclass(frozen=True, kw_only=True)
class PrepOptions:
    min_geno_count: int = 10
    num_pc: int | None = 5
    include_het: bool = True

    def covariates(self, directory: Path) -> tuple[Path, ...]:
        paths = []
        if self.num_pc:
            paths.append(directory / "pca.eigenvec")
        if self.include_het:
            paths.append(directory / "het.het")
        return tuple(paths)


def prep_tasks(
    traits: Mapping[str, int],
    out_dir: Path | str,
    inputs: PrepInputs,
    options: PrepOptions,
    *,
    threads: int = 6,
) -> Iterator[dict[str, Any]]:
    """Yield shared per-trait sample, phenotype, and genotype preprocessing tasks."""
    root = Path(out_dir)
    for trait, col in traits.items():
        d = root / trait
        yield {
            "basename": "intersect_sample",
            "name": trait,
            **intersect_sample(
                inputs.sample,
                inputs.phenotype,
                inputs.bfile,
                d / "sample.raw.tsv",
                col=col,
            ),
        }
        yield {
            "basename": "remove_outlier",
            "name": trait,
            **remove_outlier(
                inputs.phenotype,
                col,
                d / "pheno.tsv",
                sample=d / "sample.raw.tsv",
                sample_output=d / "sample.tsv",
            ),
        }
        yield {
            "basename": "filter_geno_count",
            "name": trait,
            **filter_geno_count(
                inputs.bfile,
                d / "filtered",
                sample=d / "sample.tsv",
                min_count=options.min_geno_count,
                threads=threads,
            ),
        }
        yield {
            "basename": "ld_prune",
            "name": trait,
            **ld_prune(d / "filtered", d / "pruned", threads=threads),
        }
        if options.num_pc:
            yield {
                "basename": "pca",
                "name": trait,
                **pca(d / "pruned", d / "pca", num_pc=options.num_pc, threads=threads),
            }
        if options.include_het:
            yield {
                "basename": "het",
                "name": trait,
                **het(d / "filtered", d / "het"),
            }
