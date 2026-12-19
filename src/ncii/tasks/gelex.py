import subprocess
import tempfile
from dataclasses import KW_ONLY, dataclass
from functools import partial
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


@dataclass(frozen=True)
class RemlFit:
    """One model and output prefix shared by REML and its profile fits."""

    phenotype: Path
    prefix: Path
    _: KW_ONLY
    grm: tuple[Path, Model] | None = None
    fixed: tuple[Path, ...] = ()
    random_discrete: tuple[Path, ...] = ()
    transform: str | None = "iint"
    tol: str | None = "1e-4"
    threads: int = 12

    @property
    def summary(self) -> Path:
        return Path(f"{self.prefix}.summary")

    def _dependencies(self) -> list[Path]:
        grms = grm_path(self.grm[0]) if self.grm else []
        return [self.phenotype, *grms, *self.fixed, *self.random_discrete]

    def _command(
        self, prefix: Path, *, fix_varcmp: tuple[str, float] | None = None
    ) -> list[str]:
        cmd = ["gelex", "reml", "--pheno", str(self.phenotype), "--out", str(prefix)]
        if self.grm is not None:
            grm_prefix, model = self.grm
            a = f"{grm_prefix}.A:g"
            d = f"{grm_prefix}.D:g"
            cmd.extend(["--random", a, "--random", d])
            if model not in ("A+D", "AA", "Full"):
                raise ValueError(f"Unknown model: {model!r}")
            if model in ("AA", "Full"):
                cmd.extend(["--interaction", "AA", a, a])
            if model == "Full":
                cmd.extend(["--interaction", "AD", a, d, "--interaction", "DD", d, d])
        for covar in self.fixed:
            cmd.extend(["--fixed", f"{covar}:q"])
        for effect in self.random_discrete:
            cmd.extend(["--random", f"{effect}:d"])
        if self.transform is not None:
            cmd.extend(["--transform", self.transform])
        if self.tol is not None:
            cmd.extend(["--tol", self.tol])
        if fix_varcmp is not None:
            term, value = fix_varcmp
            cmd.extend(["--fix-varcmp", f"{term}={value:.12g}"])
        cmd.extend(["-t", str(self.threads)])
        return cmd

    def task(self) -> dict[str, Any]:
        return {
            "file_dep": self._dependencies(),
            "targets": [self.summary, Path(f"{self.prefix}.vc.cor")],
            "actions": [
                (create_folder, [self.prefix.parent]),
                self._command(self.prefix),
            ],
            "clean": True,
        }

    def _profile_logl(self, scratch: Path, component: str, value: float) -> float:
        suffix = "zero" if value == 0.0 else "eval"
        prefix = scratch / f"{component}_{suffix}"
        cmd = self._command(prefix, fix_varcmp=(component, value))
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            msg = res.stderr or res.stdout
            raise RuntimeError(f"gelex reml failed ({res.returncode}):\n{msg}")
        return read_reml_summary(Path(f"{prefix}.summary")).log_likelihood

    def profile_task(self, trait: str, output_prefix: Path) -> dict[str, Any]:
        """Compute 95% profile-likelihood intervals for non-residual components."""
        if self.grm is None:
            raise ValueError("Profile CI requires a GRM")
        ci_path = Path(f"{output_prefix}.ci.tsv")
        points_path = Path(f"{output_prefix}.points.tsv")

        def _run() -> None:
            full_summary = read_reml_summary(self.summary)
            logl_max = full_summary.log_likelihood

            ci_rows: list[dict[str, float | str]] = []
            point_rows: list[dict[str, float | str]] = []
            with tempfile.TemporaryDirectory(prefix="ncii_profile_") as tmp:
                tmp_dir = Path(tmp)
                for component, est in full_summary.variances.items():
                    if component == "Residual":
                        continue

                    eval_logl = partial(self._profile_logl, tmp_dir, component)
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
            "file_dep": [self.summary, *self._dependencies()],
            "targets": [ci_path, points_path],
            "actions": [
                (create_folder, [output_prefix.parent]),
                _run,
            ],
            "clean": True,
        }
