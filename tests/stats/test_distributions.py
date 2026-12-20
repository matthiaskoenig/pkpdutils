"""Tail probabilities when SciPy or the PyO3 distribution bindings are absent."""

import math
import sys

import numpy as np
import pytest

from pkpdutils.nca import engine
from pkpdutils.stats import ParameterSample, TestMethod, compare
from pkpdutils.stats._distributions import (
    normal_isf,
    normal_sf,
    student_t_isf,
    student_t_sf,
)


def test_native_tails_without_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing optional dependency must not disable scalar t tests."""
    monkeypatch.setitem(sys.modules, "scipy", None)
    a = ParameterSample(values=np.array([1.0, 2.0, 4.0]))
    b = ParameterSample(values=np.array([2.0, 4.0, 8.0]))
    test = compare(a, b)
    assert test.p_value == pytest.approx(0.2878641347266908)
    assert test.ci_low < test.effect < test.ci_high
    with pytest.raises(ImportError, match=r"pkpdutils\[stats\]"):
        compare(a, b, test=TestMethod.MANN_WHITNEY)


@pytest.mark.parametrize("df", [1.0, 2.125, 16.0, 1e6])
@pytest.mark.parametrize("tail", [1e-20, 1e-6, 0.025, 0.9])
def test_student_roundtrip(df: float, tail: float) -> None:
    """Compute tiny upper tails directly instead of subtracting from one."""
    assert student_t_sf(student_t_isf(tail, df), df) == pytest.approx(
        tail, rel=1e-10, abs=0
    )


def test_browser_binding_without_quantiles(monkeypatch: pytest.MonkeyPatch) -> None:
    """The WASM NCA kernel does not export the distribution functions."""
    monkeypatch.setattr(engine, "pkpdutils_core", object())
    assert normal_isf(0.0) == math.inf
    assert normal_isf(1.0) == -math.inf
    assert math.isnan(normal_isf(-1.0))
    assert normal_sf(normal_isf(1e-100)) == pytest.approx(1e-100, rel=1e-12, abs=0)
    assert student_t_isf(0.25, 1.0) == pytest.approx(1.0)
    assert student_t_sf(-1.0, 1.0) == pytest.approx(0.75)


def test_student_outside_kernel_domain() -> None:
    """Positive sub-unit degrees of freedom retain their SciPy values."""
    assert student_t_sf(1.0, 0.5) == pytest.approx(0.301121610841322)
    assert student_t_isf(0.301121610841322, 0.5) == pytest.approx(1.0)
    assert math.isnan(student_t_isf(0.25, 0))
    assert math.isnan(student_t_sf(0.25, math.nan))
