"""Specify a gelex REML model and evaluate constrained fits."""

import subprocess
from dataclasses import KW_ONLY, dataclass
from pathlib import Path
from typing import Literal

from .formats import read_reml_summary

__all__ = ["Model", "grm_path", "RemlFit"]

Model = Literal["A+D", "AA", "Full"]


def grm_path(prefix: Path | str) -> list[Path]:
    return [
        Path(f"{prefix}.{effect}.{ext}")
        for effect in ("A", "D")
        for ext in ("bin", "id")
    ]


@dataclass(frozen=True)
class RemlFit:
    """One model and output prefix shared by REML and its profile fits."""

    phenotype: Path
    prefix: Path
    _: KW_ONLY
    grm: tuple[Path, Model]
    fixed: tuple[Path, ...] = ()
    random_discrete: tuple[Path, ...] = ()
    transform: str | None = "iint"
    tol: str | None = "1e-4"
    threads: int = 12

    @property
    def summary(self) -> Path:
        return Path(f"{self.prefix}.summary")

    def dependencies(self) -> list[Path]:
        grms = grm_path(self.grm[0])
        return [self.phenotype, *grms, *self.fixed, *self.random_discrete]

    def command(
        self, prefix: Path, *, fix_varcmp: tuple[str, float] | None = None
    ) -> list[str]:
        cmd = ["gelex", "reml", "--pheno", str(self.phenotype), "--out", str(prefix)]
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

    def profile_logl(self, scratch: Path, component: str, value: float) -> float:
        suffix = "zero" if value == 0.0 else "eval"
        prefix = scratch / f"{component}_{suffix}"
        cmd = self.command(prefix, fix_varcmp=(component, value))
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            msg = res.stderr or res.stdout
            raise RuntimeError(f"gelex reml failed ({res.returncode}):\n{msg}")
        return read_reml_summary(Path(f"{prefix}.summary")).log_likelihood
