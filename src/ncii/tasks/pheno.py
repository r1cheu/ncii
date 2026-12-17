from pathlib import Path
from typing import Any

from doit.tools import create_folder

from ncii.pheno import filter_outliers, intersect_samples


def intersect_sample(
    sample: Path | str,
    phenotype: Path | str,
    bfile: Path | str,
    output: Path | str,
    col: int = 0,
) -> dict[str, Any]:
    """Build a doit task dict intersecting sample list, phenotype, and PLINK .fam."""
    sample_path = Path(sample)
    pheno_path = Path(phenotype)
    fam_path = Path(f"{bfile}.fam")
    out = Path(output)

    def _run() -> None:
        common = intersect_samples(sample_path, pheno_path, bfile, col=col)
        common.to_csv(out, sep="\t", index=False)

    return {
        "file_dep": [sample_path, pheno_path, fam_path],
        "targets": [out],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }


def remove_outlier(
    path: Path | str,
    col: int,
    output: Path | str,
    sample: Path | str | None = None,
    sample_output: Path | str | None = None,
) -> dict[str, Any]:
    """Build a doit task dict removing phenotype outliers (median +/- 4 MAD)."""
    pheno_path = Path(path)
    out = Path(output)
    file_dep = [pheno_path]
    targets = [out]
    sample_path: Path | None = None
    if sample is not None:
        sample_path = Path(sample)
        file_dep.append(sample_path)
    sample_out: Path | None = None
    if sample_output is not None:
        sample_out = Path(sample_output)
        if sample_path is not None and sample_path.resolve() == sample_out.resolve():
            raise ValueError("sample_output must differ from sample")
        targets.append(sample_out)

    def _run() -> None:
        df = filter_outliers(pheno_path, col, sample=sample_path)
        df.to_csv(out, sep="\t", index=False)
        if sample_out is not None:
            df[["FID", "IID"]].drop_duplicates(subset=["FID", "IID"]).to_csv(
                sample_out, sep="\t", index=False
            )

    actions: list[Any] = [(create_folder, [out.parent])]
    if sample_out is not None and sample_out.parent != out.parent:
        actions.append((create_folder, [sample_out.parent]))
    actions.append(_run)

    return {
        "file_dep": file_dep,
        "targets": targets,
        "actions": actions,
        "clean": True,
    }
