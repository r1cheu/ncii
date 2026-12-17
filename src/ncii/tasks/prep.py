from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from ncii.tasks.genotype import filter_geno_count, het, ld_prune, pca
from ncii.tasks.pheno import intersect_sample, remove_outlier


def prep_tasks(
    *,
    traits: Mapping[str, int],
    out_dir: Path | str,
    sample_list: Path | str,
    phenotype: Path | str,
    bfile: Path | str,
    min_geno_count: int = 10,
    num_pc: int | None = 5,
    include_het: bool = True,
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
                sample_list,
                phenotype,
                bfile,
                d / "sample.raw.tsv",
                col=col,
            ),
        }
        yield {
            "basename": "remove_outlier",
            "name": trait,
            **remove_outlier(
                phenotype,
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
                bfile,
                d / "filtered",
                sample=d / "sample.tsv",
                min_count=min_geno_count,
                threads=threads,
            ),
        }
        yield {
            "basename": "ld_prune",
            "name": trait,
            **ld_prune(d / "filtered", d / "pruned", threads=threads),
        }
        if num_pc:
            yield {
                "basename": "pca",
                "name": trait,
                **pca(d / "pruned", d / "pca", num_pc=num_pc, threads=threads),
            }
        if include_het:
            yield {
                "basename": "het",
                "name": trait,
                **het(d / "filtered", d / "het"),
            }
