"""Tests for explicit fixed-step ODE solvers."""

from __future__ import annotations

import numpy as np
import pytest

from numerical_solver_lab import (
    estimate_convergence_order,
    forward_euler,
    heun_method,
    max_abs_error,
    midpoint_method,
    rk4,
)
from numerical_solver_lab.problems import (
    consecutive_reactions,
    exponential_decay,
    harmonic_oscillator,
    logistic_growth,
)

EXPLICIT_METHODS = [
    ("forward_euler", forward_euler, 1, 1),
    ("heun_method", heun_method, 2, 2),
    ("midpoint_method", midpoint_method, 2, 2),
    ("rk4", rk4, 4, 4),
]


@pytest.mark.parametrize("name,solver,expected_order,stages", EXPLICIT_METHODS)
def test_scalar_exponential_decay_convergence(name: str, solver, expected_order: int, stages: int):
    prob = exponential_decay(lam=2.0, y0=1.0, t_span=(0.0, 2.0))
    assert prob.exact_solution is not None

    if expected_order == 4:
        step_sizes = np.array([0.1, 0.05, 0.025, 0.0125])
    else:
        step_sizes = np.array([0.1, 0.05, 0.025, 0.0125])

    errors = []
    for h in step_sizes:
        sol = solver(prob.rhs, prob.t_span, prob.y0, h)
        assert sol.success, f"{name} failed for h={h}: {sol.message}"
        assert sol.y.ndim == 1
        assert sol.t[0] == pytest.approx(prob.t_span[0])
        assert sol.t[-1] == pytest.approx(prob.t_span[1])
        assert sol.nfev == sol.n_steps * stages
        y_exact = prob.exact_solution(sol.t)
        errors.append(max_abs_error(sol.y, y_exact))

    est = estimate_convergence_order(step_sizes, errors)
    assert abs(est["order"] - expected_order) < 0.08, (
        f"{name} order {est['order']:.4f} deviated from {expected_order}"
    )
    assert est["r_squared"] > 0.999


@pytest.mark.parametrize("name,solver,expected_order,_stages", EXPLICIT_METHODS)
def test_vector_consecutive_reactions_convergence(
    name: str, solver, expected_order: int, _stages: int
):
    prob = consecutive_reactions(k1=1.0, k2=0.4, t_span=(0.0, 5.0))
    assert prob.exact_solution is not None

    step_sizes = np.array([0.1, 0.05, 0.025, 0.0125])
    errors = []
    for h in step_sizes:
        sol = solver(prob.rhs, prob.t_span, prob.y0, h)
        assert sol.success
        assert sol.y.shape == (sol.t.size, 3)
        y_exact = prob.exact_solution(sol.t)
        errors.append(max_abs_error(sol.y, y_exact))
        # Linear invariants are preserved up to roundoff by all RK methods.
        totals = np.sum(sol.y, axis=1)
        assert np.max(np.abs(totals - 1.0)) < 1e-13

    est = estimate_convergence_order(step_sizes, errors)
    assert abs(est["order"] - expected_order) < 0.08


def test_forward_euler_stability_boundary_on_exponential_decay():
    # For y' = -2 y, critical Forward Euler step size is h_crit = 2 / 2 = 1.0.
    prob = exponential_decay(lam=2.0, y0=1.0, t_span=(0.0, 20.0))
    sol_stable = forward_euler(prob.rhs, prob.t_span, prob.y0, h=0.95)
    sol_boundary = forward_euler(prob.rhs, prob.t_span, prob.y0, h=1.0)
    sol_unstable = forward_euler(prob.rhs, prob.t_span, prob.y0, h=1.05)

    assert sol_stable.success and abs(sol_stable.y[-1]) < 1e-1
    # At h = 1.0, amplification factor is 1 - 2*1 = -1 -> alternating +/- 1.
    assert np.allclose(np.abs(sol_boundary.y), 1.0, atol=1e-14)
    assert sol_unstable.success and abs(sol_unstable.y[-1]) > 5.0


def test_endpoint_clipping_for_non_divisible_step_size():
    prob = logistic_growth(t_span=(0.0, 1.0))
    sol = rk4(prob.rhs, prob.t_span, prob.y0, h=0.3)
    assert sol.success
    assert np.allclose(sol.t, [0.0, 0.3, 0.6, 0.9, 1.0], atol=1e-15)
    assert sol.step_sizes is not None
    assert np.allclose(sol.step_sizes, [0.3, 0.3, 0.3, 0.1], atol=1e-15)
    assert sol.t[-1] == 1.0


def test_nonfinite_detection_and_clean_stop():
    def blowup(t: float, y: float) -> float:
        _ = t
        return float(y) ** 4

    sol = forward_euler(blowup, (0.0, 10.0), 2.0, h=0.1)
    assert not sol.success
    assert sol.status == "nonfinite"
    assert np.all(np.isfinite(sol.y))
    assert sol.t.size == sol.y.size
    assert sol.n_steps == sol.t.size - 1


def test_invalid_inputs_raise_value_error():
    f = lambda t, y: -y  # noqa: E731
    with pytest.raises(ValueError):
        forward_euler(f, (1.0, 1.0), 1.0, 0.1)
    with pytest.raises(ValueError):
        forward_euler(f, (2.0, 1.0), 1.0, 0.1)
    with pytest.raises(ValueError):
        forward_euler(f, (0.0, 1.0), 1.0, 0.0)
    with pytest.raises(ValueError):
        forward_euler(f, (0.0, 1.0), 1.0, -0.1)
    with pytest.raises(ValueError):
        rk4(f, (0.0, 1.0), np.nan, 0.1)
    with pytest.raises(ValueError):
        rk4(f, (0.0, 1.0), np.zeros((2, 2)), 0.1)
    with pytest.raises(ValueError):
        heun_method(f, (0.0, 1.0), [], 0.1)


def test_max_steps_exceeded():
    prob = exponential_decay()
    sol = forward_euler(prob.rhs, prob.t_span, prob.y0, h=0.01, max_steps=10)
    assert not sol.success
    assert sol.status == "max_steps_exceeded"


def test_reproducibility():
    prob = harmonic_oscillator()
    s1 = rk4(prob.rhs, prob.t_span, prob.y0, h=0.05)
    s2 = rk4(prob.rhs, prob.t_span, prob.y0, h=0.05)
    assert np.array_equal(s1.t, s2.t)
    assert np.array_equal(s1.y, s2.y)
    assert s1.nfev == s2.nfev


def _assert_endpoint_contract(sol, t0: float, t_end: float) -> None:
    assert sol.success
    assert sol.t.size >= 2
    assert sol.n_steps == sol.t.size - 1
    assert sol.n_steps >= 1
    assert sol.t[0] == t0
    assert sol.t[-1] == t_end
    assert np.all(np.diff(sol.t) > 0.0)
    assert sol.step_sizes is not None
    assert sol.step_sizes.size == sol.n_steps
    assert np.all(sol.step_sizes > 0.0)
    assert np.all(np.isfinite(sol.y))


@pytest.mark.parametrize("name,solver,_order,_stages", EXPLICIT_METHODS)
def test_explicit_large_time_short_interval_contract(name: str, solver, _order: int, _stages: int):
    t0 = 1e12
    t_end = t0 + 1e-3
    sol = solver(lambda t, y: 1.0, (t0, t_end), 0.0, h=1.0)
    _assert_endpoint_contract(sol, t0, t_end)
    assert sol.n_steps == 1, f"{name} expected single clipped step"
    assert sol.y[-1] == pytest.approx(t_end - t0, rel=1e-12)

    sol_multi = solver(lambda t, y: 1.0, (t0, t_end), 0.0, h=2e-4)
    _assert_endpoint_contract(sol_multi, t0, t_end)
    assert sol_multi.y[-1] == pytest.approx(t_end - t0, rel=1e-12)


@pytest.mark.parametrize("name,solver,_order,_stages", EXPLICIT_METHODS)
@pytest.mark.parametrize("h_bad", [1e-5, 1e-4])
def test_explicit_unrepresentable_step_fails_explicitly(
    name: str, solver, _order: int, _stages: int, h_bad: float
):
    t0 = 1e12
    t_end = t0 + 1e-3
    sol = solver(lambda t, y: 1.0, (t0, t_end), 0.0, h=h_bad)
    assert not sol.success, f"{name} silently succeeded with unrepresentable h={h_bad}"
    assert sol.status == "step_size_too_small"


def test_fixed_and_custom_grid_resolution_guards():
    from numerical_solver_lab.solvers.base import (
        StepSizeResolutionError,
        build_fixed_time_grid,
        validate_time_grid,
    )

    t0 = 1e12
    t_end = t0 + 1e-3
    g_single = build_fixed_time_grid(t0, t_end, 1.0, 100)
    np.testing.assert_array_equal(g_single, np.array([t0, t_end], dtype=np.float64))

    with pytest.raises(StepSizeResolutionError):
        build_fixed_time_grid(t0, t_end, 1e-5, 100_000)

    # Endpoint normalization must never collapse adjacent points or widen tolerance past span.
    with pytest.raises(ValueError):
        validate_time_grid([1e12, 1e12 + 0.2, 1e12 + 0.5], 1e12 + 0.2, 1e12 + 0.5)
    with pytest.raises(ValueError):
        validate_time_grid([0.0, 1e-13, 1.0], 1e-13, 1.0)
