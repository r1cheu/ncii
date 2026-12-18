from pathlib import Path
from typing import Any

from doit.tools import create_folder

from ncii.qtl import encode_qtl as _encode_qtl
from ncii.qtl import predict_qtl as _predict_qtl
from ncii.tasks.genotype import bfile_path


def encode_qtl(
    clump: Path | str,
    bfile: Path | str,
    output_prefix: Path | str,
    sample: Path | str | None = None,
) -> dict[str, Any]:
    """Build a doit task dict encoding clumped SNPs and saving the LUT."""
    clump_path = Path(clump)
    out = Path(output_prefix)
    tsv_path = Path(f"{out}.tsv")
    lut_path = Path(f"{out}.lut")
    file_dep = [clump_path, *bfile_path(bfile)]
    sample_path = Path(sample) if sample is not None else None
    if sample_path is not None:
        file_dep.append(sample_path)

    def _run() -> None:
        df = _encode_qtl(bfile, clump=clump_path, lut_path=lut_path, sample=sample_path)
        df.to_csv(tsv_path, sep="\t", index=False)

    return {
        "file_dep": file_dep,
        "targets": [tsv_path, lut_path],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }


def predict_qtl(
    bfile: Path | str,
    clump: Path | str,
    summary: Path | str,
    lut: Path | str,
    output: Path | str,
    sample: Path | str | None = None,
) -> dict[str, Any]:
    """Build a doit task dict predicting additive and dominance GEBVs."""
    out = Path(output)
    lut_path = Path(lut)
    clump_path = Path(clump)
    summary_path = Path(summary)
    file_dep = [*bfile_path(bfile), summary_path, lut_path, clump_path]
    sample_path = Path(sample) if sample is not None else None
    if sample_path is not None:
        file_dep.append(sample_path)

    def _run() -> None:
        df = _predict_qtl(
            bfile=bfile,
            clump=clump_path,
            summary=summary_path,
            lut=lut_path,
            sample=sample_path,
        )
        df.to_csv(out, sep="\t", index=False)

    return {
        "file_dep": file_dep,
        "targets": [out],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }
