"""Specify a gelex REML model and evaluate constrained fits."""

import subprocess
from dataclasses import KW_ONLY, dataclass
from pathlib import Path
from typing import Literal

from .formats import read_reml_summary

__all__ = ["Model", "model_terms", "grm_path", "RemlFit"]

Model = Literal["A+D", "AA", "Full"]

_KERNELS = ("A", "D")
_INTERACTIONS: dict[Model, tuple[str, ...]] = {
    "A+D": (),
    "AA": ("AA",),
    "Full": ("AA", "AD", "DD"),
}


def model_terms(model: Model) -> dict[str, str]:
    """Map genetic component keys to gelex terms in fit order."""
    terms = {key: f"grm.{key}" for key in _KERNELS}
    terms.update({key: key for key in _INTERACTIONS[model]})
    return terms


def grm_path(prefix: Path | str) -> list[Path]:
    return [
        Path(f"{prefix}.{effect}.{ext}") for effect in _KERNELS for ext in ("bin", "id")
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

    @property
    def vc_correlation(self) -> Path:
        return Path(f"{self.prefix}.vc.cor")

    def dependencies(self) -> list[Path]:
        grms = grm_path(self.grm[0])
        return [self.phenotype, *grms, *self.fixed, *self.random_discrete]

    def command(
        self, prefix: Path, *, fix_varcmp: tuple[str, float] | None = None
    ) -> list[str]:
        cmd = ["gelex", "reml", "--pheno", str(self.phenotype), "--out", str(prefix)]
        grm_prefix, model = self.grm
        kernels = {key: f"{grm_prefix}.{key}:g" for key in _KERNELS}
        for kernel in kernels.values():
            cmd.extend(["--random", kernel])
        for interaction in _INTERACTIONS[model]:
            left, right = interaction
            cmd.extend(["--interaction", interaction, kernels[left], kernels[right]])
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
