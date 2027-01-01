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
    """Verify algebraic Butcher rooted-tree order conditions in float64.

    Checks row-sum consistency, FSAL equality, all 17 order 1-5 conditions for
    DP54_B5, and all 8 order 1-4 conditions for DP54_B4 (plus verifies DP54_B4
    does not satisfy order 5). Note: numerical floating-point verification of
    algebraic tableau equations is distinct from a formal symbolic proof of
    nonlinear convergence for arbitrary ODEs.
    """
    # Row-sum consistency: sum_j A_{ij} = c_i
    np.testing.assert_allclose(np.sum(DP54_A, axis=1), DP54_C, atol=1e-15)
    # FSAL property: last row of A equals B5
    np.testing.assert_allclose(DP54_A[6], DP54_B5, atol=1e-15)

    a_mat, c = DP54_A, DP54_C
    ac = a_mat @ c
    ac2 = a_mat @ (c**2)
    ac3 = a_mat @ (c**3)
    a2c = a_mat @ ac
    a2c2 = a_mat @ ac2
    a3c = a_mat @ a2c
    ac_ac = a_mat @ (c * ac)

    order_1_to_4 = [
        (np.ones_like(c), 1.0),
        (c, 1.0 / 2.0),
        (c**2, 1.0 / 3.0),
        (ac, 1.0 / 6.0),
        (c**3, 1.0 / 4.0),
        (c * ac, 1.0 / 8.0),
        (ac2, 1.0 / 12.0),
        (a2c, 1.0 / 24.0),
    ]
    order_5 = [
        (c**4, 1.0 / 5.0),
        ((c**2) * ac, 1.0 / 10.0),
        (c * ac2, 1.0 / 15.0),
        (c * a2c, 1.0 / 30.0),
        (ac**2, 1.0 / 20.0),
        (ac3, 1.0 / 20.0),
        (ac_ac, 1.0 / 40.0),
        (a2c2, 1.0 / 60.0),
        (a3c, 1.0 / 120.0),
    ]

    for vec, target in order_1_to_4 + order_5:
        assert np.isclose(DP54_B5 @ vec, target, atol=1e-14)
    for vec, target in order_1_to_4:
        assert np.isclose(DP54_B4 @ vec, target, atol=1e-14)
    # Embedded 4th-order weights must NOT satisfy all 5th-order conditions.
    b4_ord5_max_res = max(abs(float(DP54_B4 @ vec) - target) for vec, target in order_5)
    assert b4_ord5_max_res > 1e-4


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


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_adaptive_rejects_nonfinite_controller_parameters(bad_val: float):
    f = lambda t, y: -y  # noqa: E731
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, max_factor=bad_val)
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, min_factor=bad_val)
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, safety=bad_val)
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, rtol=bad_val)
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, atol=bad_val)
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, h0=bad_val)
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, h_min=bad_val)
    with pytest.raises(ValueError):
        dormand_prince_54(f, (0.0, 1.0), 1.0, h_max=bad_val)


def test_adaptive_large_absolute_time_short_interval_regression():
    t0 = 1e12
    t_end = t0 + 1e-3
    sol = dormand_prince_54(lambda t, y: 1.0, (t0, t_end), 0.0)
    assert sol.success
    assert sol.n_steps >= 1
    assert sol.t.size == sol.n_steps + 1
    assert sol.t[0] == t0
    assert sol.t[-1] == t_end
    assert np.all(np.diff(sol.t) > 0.0)
    assert sol.step_sizes is not None
    assert sol.step_sizes.size == sol.n_steps
    assert np.all(sol.step_sizes > 0.0)
    assert sol.y[-1] == pytest.approx(t_end - t0, rel=1e-12)


def test_adaptive_unrepresentable_step_fails_explicitly():
    t0 = 1e12
    t_end = t0 + 1e-3
    # ULP at 1e12 in float64 is ~1.22e-4; h_max=1e-5 cannot advance t0.
    sol = dormand_prince_54(
        lambda t, y: 1.0,
        (t0, t_end),
        0.0,
        h0=1e-5,
        h_min=1e-12,
        h_max=1e-5,
    )
    assert not sol.success
    assert sol.status == "step_size_too_small"


@pytest.mark.parametrize(
    "t_span,h_max",
    [
        ((0.0, 1.0 + 1e-15), 0.5),
        ((1e12, 1e12 + 5e-3), 1e-3),
    ],
)
def test_adaptive_endpoint_clipping_respects_h_max(t_span: tuple[float, float], h_max: float):
    sol = dormand_prince_54(lambda t, y: 1.0, t_span, 0.0, h0=h_max, h_max=h_max)
    assert sol.success
    assert sol.t[0] == t_span[0]
    assert sol.t[-1] == t_span[1]
    assert sol.n_steps >= 1
    assert np.all(np.diff(sol.t) > 0.0)
    assert sol.step_sizes is not None
    assert np.all(sol.step_sizes <= h_max)
