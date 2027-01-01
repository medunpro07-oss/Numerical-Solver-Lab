"""Student verification tests for Exercise 1 (explicit fixed-step ODE solvers).

Run with: pytest learning/tests/test_ex01_explicit.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from learning.exercises import ex01_explicit_solvers as ex01


def _fit_order(hs: list[float], errs: list[float]) -> float:
    slope, _ = np.polyfit(np.log(hs), np.log(errs), 1)
    return float(slope)


def test_build_time_grid_exact_and_clipped():
    g_exact = ex01.build_time_grid((0.0, 1.0), 0.25)
    np.testing.assert_allclose(g_exact, [0.0, 0.25, 0.5, 0.75, 1.0], atol=1e-14)

    g_clip = ex01.build_time_grid((0.0, 1.0), 0.3)
    np.testing.assert_allclose(g_clip, [0.0, 0.3, 0.6, 0.9, 1.0], atol=1e-14)


@pytest.mark.parametrize(
    "fn_name,expected_order",
    [
        ("forward_euler", 1),
        ("heun_method", 2),
        ("midpoint_method", 2),
        ("rk4", 4),
    ],
)
def test_scalar_decay_convergence(fn_name: str, expected_order: int):
    solver = getattr(ex01, fn_name)
    lam = 2.0
    rhs = lambda t, y: -lam * y  # noqa: E731
    hs = [0.1, 0.05, 0.025, 0.0125]
    errs = []
    for h in hs:
        t, y = solver(rhs, (0.0, 2.0), 1.0, h)
        assert t.ndim == 1 and y.ndim == 1 and t.size == y.size
        assert t[0] == pytest.approx(0.0) and t[-1] == pytest.approx(2.0)
        errs.append(float(np.max(np.abs(y - np.exp(-lam * t)))))
    order = _fit_order(hs, errs)
    assert abs(order - expected_order) < 0.12


def test_vector_harmonic_oscillator_rk4():
    omega = 2.0
    rhs = lambda t, y: np.array([y[1], -(omega**2) * y[0]])  # noqa: E731
    t, y = ex01.rk4(rhs, (0.0, 5.0), np.array([1.0, 0.0]), 0.05)
    assert y.shape == (t.size, 2)
    x_exact = np.cos(omega * t)
    v_exact = -omega * np.sin(omega * t)
    assert np.max(np.abs(y[:, 0] - x_exact)) < 1e-4
    assert np.max(np.abs(y[:, 1] - v_exact)) < 2e-4
