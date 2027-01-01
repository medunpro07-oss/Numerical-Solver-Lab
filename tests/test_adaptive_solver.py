"""Tests for adaptive Dormand-Prince 5(4) Runge-Kutta ODE solver."""

from __future__ import annotations

import numpy as np
import pytest

from numerical_solver_lab import (
    dormand_prince_54,
    max_abs_error,
    solve_scipy_reference,
)
from numerical_solver_lab.problems import (
    exponential_decay,
    harmonic_oscillator,
    monod_batch_bioreactor,
)
from numerical_solver_lab.solvers import DP54_A, DP54_B4, DP54_B5, DP54_C


def test_dp54_butcher_tableau_order_conditions():
    # Row-sum consistency: sum_j A_{ij} = c_i
    np.testing.assert_allclose(np.sum(DP54_A, axis=1), DP54_C, atol=1e-15)
    # FSAL property: last row of A equals B5
    np.testing.assert_allclose(DP54_A[6], DP54_B5, atol=1e-15)

    # Order conditions up to order 5 for B5 and order 4 for B4.
    for b, max_p in [(DP54_B5, 5), (DP54_B4, 4)]:
        assert np.isclose(np.sum(b), 1.0, atol=1e-15)
        for q in range(2, max_p + 1):
            assert np.isclose(b @ (DP54_C ** (q - 1)), 1.0 / q, atol=1e-14)
        # Order 3 bush condition: b^T A c = 1/6
        assert np.isclose(b @ (DP54_A @ DP54_C), 1.0 / 6.0, atol=1e-14)
        # Order 4 conditions
        assert np.isclose(b @ (DP54_C * (DP54_A @ DP54_C)), 1.0 / 8.0, atol=1e-14)
        assert np.isclose(b @ (DP54_A @ (DP54_C**2)), 1.0 / 12.0, atol=1e-14)
        assert np.isclose(b @ (DP54_A @ (DP54_A @ DP54_C)), 1.0 / 24.0, atol=1e-14)


def test_tolerance_error_monotonicity():
    prob = exponential_decay(lam=2.0, y0=1.0, t_span=(0.0, 5.0))
    assert prob.exact_solution is not None
    rtols = [1e-3, 1e-5, 1e-7, 1e-9]
    errs = []
    for rtol in rtols:
        sol = dormand_prince_54(prob.rhs, prob.t_span, prob.y0, rtol=rtol, atol=rtol * 1e-3)
        assert sol.success
        assert sol.t[0] == prob.t_span[0] and sol.t[-1] == prob.t_span[1]
        errs.append(max_abs_error(sol.y, prob.exact_solution(sol.t)))

    for i in range(len(errs) - 1):
        assert errs[i + 1] < errs[i]
    assert errs[-1] < 1e-8


def test_adaptive_step_modulation_on_monod_depletion_knee():
    prob = monod_batch_bioreactor()
    sol = dormand_prince_54(prob.rhs, prob.t_span, prob.y0, rtol=1e-7, atol=1e-10)
    assert sol.success
    assert sol.step_sizes is not None and sol.error_estimates is not None
    assert sol.step_sizes.size == sol.n_steps
    # Step size should vary meaningfully across lag/exponential/depletion/stationary phases.
    assert np.max(sol.step_sizes) / np.min(sol.step_sizes) > 2.0

    # Compare against independent SciPy RK45 integration at the exact same grid points.
    ref = solve_scipy_reference(
        prob.rhs, prob.t_span, prob.y0, t_eval=sol.t, method="RK45", rtol=1e-10, atol=1e-13
    )
    assert ref.success
    assert max_abs_error(sol.y, ref.y) < 1e-5


def test_adaptive_rejections_and_endpoint_accuracy():
    prob = harmonic_oscillator(omega=3.0, t_span=(0.0, 15.0))
    assert prob.exact_solution is not None
    # Intentionally large initial step forces immediate rejections and step reduction.
    sol = dormand_prince_54(prob.rhs, prob.t_span, prob.y0, rtol=1e-7, atol=1e-10, h0=2.0)
    assert sol.success
    assert sol.n_rejected >= 1
    assert sol.t[-1] == pytest.approx(15.0, abs=1e-14)
    assert max_abs_error(sol.y, prob.exact_solution(sol.t)) < 5e-5


def test_adaptive_termination_conditions():
    def rapid_osc(t: float, y: float) -> float:
        _ = y
        return 1e5 * np.cos(1e5 * t)

    sol_steps = dormand_prince_54(rapid_osc, (0.0, 1.0), 0.0, rtol=1e-6, atol=1e-9, max_steps=15)
    assert not sol_steps.success
    assert sol_steps.status == "max_steps_exceeded"

    sol_hmin = dormand_prince_54(
        rapid_osc, (0.0, 1.0), 0.0, rtol=1e-10, atol=1e-12, h0=1e-2, h_min=1e-3, max_steps=100
    )
    assert not sol_hmin.success
    assert sol_hmin.status == "step_size_too_small"


def test_adaptive_invalid_inputs():
    f = lambda t, y: -y  # noqa: E731
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, rtol=-1e-6)
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, atol=0.0)
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, safety=1.0)
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, h_min=1.0, h_max=0.5)
