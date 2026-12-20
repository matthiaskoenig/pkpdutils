"""Tail probabilities and quantiles shared by the parameter analyses.

The native kernel evaluates upper tails directly. A browser build with only
the NCA entry point uses the standard normal distribution and defers the
Student distribution to the optional statistical package.
"""

import math
from collections.abc import Callable
from statistics import NormalDist

from pkpdutils._optional import require_scipy


def _kernel(name: str) -> Callable[..., float] | None:
    """Look up optional functions only after the NCA engine has initialized."""
    from pkpdutils.nca import engine

    return getattr(engine.pkpdutils_core, name, None)


def normal_isf(p: float) -> float:
    """Return the upper-tail normal quantile without rounding 1 - p."""
    kernel = _kernel("normal_isf")
    if kernel is not None:
        return float(kernel(p))
    if p == 0:
        return math.inf
    if p == 1:
        return -math.inf
    if not 0 < p < 1:
        return math.nan
    return -NormalDist().inv_cdf(p)


def normal_sf(z: float) -> float:
    """Return the normal survival probability, retaining small upper tails."""
    return math.erfc(z / math.sqrt(2.0)) / 2.0


def student_t_isf(p: float, df: float) -> float:
    """Return the Student upper quantile, including fractional degrees of freedom."""
    if not df > 0:
        return math.nan
    kernel = _kernel("student_t_isf")
    if kernel is not None and df >= 1:
        return float(kernel(p, df))
    # The kernel's domain begins at one degree of freedom.
    require_scipy()
    from scipy.stats import t

    return float(t.isf(p, df))


def student_t_sf(t: float, df: float) -> float:
    """Return the Student survival probability, retaining small upper tails."""
    if not df > 0:
        return math.nan
    kernel = _kernel("student_t_sf")
    if kernel is not None and df >= 1:
        return float(kernel(t, df))
    require_scipy()
    from scipy.stats import t as distribution

    return float(distribution.sf(t, df))
