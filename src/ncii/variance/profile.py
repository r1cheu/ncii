import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import pandas as pd
from scipy.optimize import brentq
from scipy.stats import chi2

from .formats import Estimate, RemlSummary

__all__ = ["ProfilePoint", "ProfileCI", "compute_profile_ci", "profile_tables"]

DELTA_LOGL_95 = float(chi2.ppf(0.95, df=1) / 2.0)  # 1.920729410347062
BRENTQ_XTOL = 1e-4
BRENTQ_RTOL = 1e-4
BRENTQ_MAXITER = 25
UPPER_LIMIT = 5.0
MIN_STEP = 0.05


@dataclass(frozen=True)
class ProfilePoint:
    value: float
    logl: float


@dataclass(frozen=True)
class ProfileCI:
    low: float
    high: float
    lrt: float
    pval: float
    points: list[ProfilePoint]


def compute_profile_ci(
    eval_logl: Callable[[float], float],
    logl_max: float,
    estimate: Estimate,
) -> ProfileCI:
    """Compute 95% profile-likelihood CI and boundary LRT via Brent root-finding."""
    target = logl_max - DELTA_LOGL_95
    logl_zero = eval_logl(0.0)
    zero_obj = logl_zero - target
    lrt = max(0.0, 2.0 * (logl_max - logl_zero))
    # Boundary LRT follows a 0.5*chi2(0) + 0.5*chi2(1) mixture (Self & Liang, 1987).
    pval = 1.0 if lrt == 0.0 else 0.5 * float(chi2.sf(lrt, df=1))

    est = estimate.value
    cache: dict[float, float] = {0.0: zero_obj, est: DELTA_LOGL_95}

    def objective(value: float) -> float:
        if value not in cache:
            cache[value] = eval_logl(value) - target
        return cache[value]

    if est == 0.0 or zero_obj >= 0.0:
        low = 0.0
    else:
        low = float(
            brentq(
                objective,
                0.0,
                est,
                xtol=BRENTQ_XTOL,
                rtol=BRENTQ_RTOL,
                maxiter=BRENTQ_MAXITER,
            )
        )

    lower = est
    step = max(2.0 * estimate.se, MIN_STEP) if math.isfinite(estimate.se) else MIN_STEP

    while True:
        upper = min(lower + step, UPPER_LIMIT)
        if objective(upper) < 0.0:
            high = float(
                brentq(
                    objective,
                    lower,
                    upper,
                    xtol=BRENTQ_XTOL,
                    rtol=BRENTQ_RTOL,
                    maxiter=BRENTQ_MAXITER,
                )
            )
            break
        if upper >= UPPER_LIMIT:
            raise RuntimeError(
                f"Profile CI upper bound exceeded {UPPER_LIMIT} (estimate={est})"
            )
        lower = upper
        step *= 2.0

    points = [
        ProfilePoint(value=val, logl=target + obj) for val, obj in sorted(cache.items())
    ]
    return ProfileCI(
        low=low,
        high=high,
        lrt=lrt,
        pval=pval,
        points=points,
    )


def profile_tables(
    trait: str,
    summary: RemlSummary,
    evaluate: Callable[[str, float], float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Profile all non-residual components against the same unconstrained fit."""
    ci_rows: list[dict[str, float | str]] = []
    point_rows: list[dict[str, float | str]] = []
    for component, est in summary.variances.items():
        if component == "Residual":
            continue

        eval_logl = partial(evaluate, component)
        ci = compute_profile_ci(eval_logl, summary.log_likelihood, est)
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

    points = pd.DataFrame(point_rows, columns=["trait", "component", "value", "logl"])
    return pd.DataFrame(ci_rows), points
