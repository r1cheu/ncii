import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from doit.tools import create_folder

from ncii.io import read_reml_summary
from ncii.profile import compute_profile_ci
from ncii.tasks.genotype import bfile_path

Model = Literal["A+D", "AA", "Full"]


def grm_path(prefix: Path | str) -> list[Path]:
    return [
        Path(f"{prefix}.{effect}.{ext}")
        for effect in ("A", "D")
        for ext in ("bin", "id")
    ]


def grm(
    bfile: Path | str,
    output_prefix: Path | str,
    threads: int = 12,
) -> dict[str, Any]:
    """Build a doit task dict for generating gelex AD GRMs."""
    out = Path(output_prefix)
    return {
        "file_dep": bfile_path(bfile),
        "targets": grm_path(out),
        "actions": [
            (create_folder, [out.parent]),
            [
                "gelex",
                "grm",
                "--mode",
                "AD",
                "--gm",
                "NS",
                "--bfile",
                str(bfile),
                "--out",
                str(out),
                "-t",
                str(threads),
            ],
        ],
        "clean": True,
    }


def _reml_deps(
    grm_prefix: Path | str | None,
    phenotype: Path | str,
    qtl: Path | str | None = None,
    het: Path | str | None = None,
    pca: Path | str | None = None,
    ridge: Path | str | None = None,
) -> list[Path]:
    deps: list[Path] = [Path(phenotype)]
    if grm_prefix is not None:
        deps.extend(grm_path(grm_prefix))
    if qtl is not None:
        deps.append(Path(qtl))
    if pca is not None:
        deps.append(Path(pca))
    if het is not None:
        deps.append(Path(het))
    if ridge is not None:
        deps.append(Path(ridge))
    return deps


def reml_cmd(
    phenotype: Path | str,
    output_prefix: Path | str,
    grm_prefix: Path | str | None = None,
    qtl: Path | str | None = None,
    het: Path | str | None = None,
    pca: Path | str | None = None,
    ridge: Path | str | None = None,
    model: Model | None = None,
    transform: str | None = "iint",
    tol: str | None = "1e-4",
    threads: int = 12,
    fix_varcmp: Mapping[str, float] | None = None,
) -> list[str]:
    """Build the gelex reml command shared by reml and profile_ci tasks."""
    cmd = [
        "gelex",
        "reml",
        "--pheno",
        str(phenotype),
        "--out",
        str(output_prefix),
    ]
    if grm_prefix is not None:
        if model is None:
            raise ValueError("model is required when grm_prefix is provided")
        a = f"{grm_prefix}.A:g"
        d = f"{grm_prefix}.D:g"
        match model:
            case "A+D":
                cmd.extend(["--random", a, "--random", d])
            case "AA":
                cmd.extend(
                    [
                        "--random",
                        a,
                        "--random",
                        d,
                        "--interaction",
                        "AA",
                        a,
                        a,
                    ]
                )
            case "Full":
                cmd.extend(
                    [
                        "--random",
                        a,
                        "--random",
                        d,
                        "--interaction",
                        "AA",
                        a,
                        a,
                        "--interaction",
                        "AD",
                        a,
                        d,
                        "--interaction",
                        "DD",
                        d,
                        d,
                    ]
                )
            case _:
                raise ValueError(f"Unknown model: {model!r}")
    if qtl is not None:
        cmd.extend(["--fixed", f"{qtl}:q"])
    if pca is not None:
        cmd.extend(["--fixed", f"{pca}:q"])
    if het is not None:
        cmd.extend(["--fixed", f"{het}:q"])
    if ridge is not None:
        cmd.extend(["--random", f"{ridge}:d"])
    if transform is not None:
        cmd.extend(["--transform", transform])
    if tol is not None:
        cmd.extend(["--tol", tol])
    if fix_varcmp:
        for term, value in fix_varcmp.items():
            cmd.extend(["--fix-varcmp", f"{term}={value:.12g}"])
    cmd.extend(["-t", str(threads)])
    return cmd


def reml(
    phenotype: Path | str,
    output_prefix: Path | str,
    grm_prefix: Path | str | None = None,
    qtl: Path | str | None = None,
    het: Path | str | None = None,
    pca: Path | str | None = None,
    ridge: Path | str | None = None,
    model: Model = "A+D",
    transform: str | None = "iint",
    tol: str | None = "1e-4",
    threads: int = 12,
) -> dict[str, Any]:
    """Build a doit task dict for running gelex REML."""
    out = Path(output_prefix)
    cmd = reml_cmd(
        grm_prefix=grm_prefix,
        phenotype=phenotype,
        output_prefix=out,
        qtl=qtl,
        het=het,
        pca=pca,
        ridge=ridge,
        model=model,
        transform=transform,
        tol=tol,
        threads=threads,
    )
    return {
        "file_dep": _reml_deps(
            grm_prefix, phenotype, qtl=qtl, het=het, pca=pca, ridge=ridge
        ),
        "targets": [Path(f"{out}.summary")],
        "actions": [
            (create_folder, [out.parent]),
            cmd,
        ],
        "clean": True,
    }


def profile_ci(
    summary: Path | str,
    grm_prefix: Path | str,
    phenotype: Path | str,
    output_prefix: Path | str,
    trait: str,
    het: Path | str | None = None,
    pca: Path | str | None = None,
    ridge: Path | str | None = None,
    model: Model = "A+D",
    transform: str | None = "iint",
    tol: str | None = "1e-4",
    threads: int = 12,
) -> dict[str, Any]:
    """Build a doit task dict computing 95% profile-likelihood CIs via gelex REML."""
    summary_path = Path(summary)
    out = Path(output_prefix)
    ci_path = Path(f"{out}.ci.tsv")
    points_path = Path(f"{out}.points.tsv")

    def _run() -> None:
        full_summary = read_reml_summary(summary_path)
        logl_max = full_summary.log_likelihood

        ci_rows: list[dict[str, float | str]] = []
        point_rows: list[dict[str, float | str]] = []
        with tempfile.TemporaryDirectory(prefix="ncii_profile_") as tmp:
            tmp_dir = Path(tmp)
            for component, est in full_summary.variances.items():
                if component == "Residual":
                    continue

                def eval_logl(
                    variance_value: float,
                    comp_name: str = component,
                    scratch_dir: Path = tmp_dir,
                ) -> float:
                    suffix = "zero" if variance_value == 0.0 else "eval"
                    eval_prefix = scratch_dir / f"{comp_name}_{suffix}"
                    cmd = reml_cmd(
                        grm_prefix=grm_prefix,
                        phenotype=phenotype,
                        output_prefix=eval_prefix,
                        qtl=None,
                        het=het,
                        pca=pca,
                        ridge=ridge,
                        model=model,
                        transform=transform,
                        tol=tol,
                        threads=threads,
                        fix_varcmp={comp_name: variance_value},
                    )
                    res = subprocess.run(cmd, capture_output=True, text=True)
                    if res.returncode != 0:
                        msg = res.stderr or res.stdout
                        raise RuntimeError(
                            f"gelex reml failed ({res.returncode}):\n{msg}"
                        )
                    return read_reml_summary(
                        Path(f"{eval_prefix}.summary")
                    ).log_likelihood

                ci = compute_profile_ci(eval_logl, logl_max, est)
                ci_rows.append(
                    {
                        "trait": trait,
                        "component": component,
                        "estimate": est.value,
                        "ci_low": ci.low,
                        "ci_high": ci.high,
                        "lrt": ci.lrt,
                        "pval": ci.pval,
                    }
                )
                for pt in ci.points:
                    point_rows.append(
                        {
                            "trait": trait,
                            "component": component,
                            "value": pt.value,
                            "logl": pt.logl,
                        }
                    )

        pd.DataFrame(ci_rows).to_csv(ci_path, sep="\t", index=False)
        pd.DataFrame(
            point_rows, columns=["trait", "component", "value", "logl"]
        ).to_csv(points_path, sep="\t", index=False)

    return {
        "file_dep": [
            summary_path,
            *_reml_deps(grm_prefix, phenotype, qtl=None, het=het, pca=pca, ridge=ridge),
        ],
        "targets": [ci_path, points_path],
        "actions": [
            (create_folder, [out.parent]),
            _run,
        ],
        "clean": True,
    }
