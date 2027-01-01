"""Tests for implicit ODE solvers (Backward Euler and Implicit Trapezoidal)."""

from __future__ import annotations

import numpy as np
import pytest

from numerical_solver_lab import (
    backward_euler,
    conservation_residual,
    estimate_convergence_order,
    implicit_trapezoidal,
    max_abs_error,
)
from numerical_solver_lab.problems import (
    consecutive_reactions,
    exponential_decay,
    harmonic_oscillator,
    stiff_linear_ode,
)


@pytest.mark.parametrize(
    "name,solver,expected_order",
    [
        ("backward_euler", backward_euler, 1),
        ("implicit_trapezoidal", implicit_trapezoidal, 2),
    ],
)
def test_implicit_convergence_orders_analytical_and_fd(name: str, solver, expected_order: int):
    prob = exponential_decay(lam=2.0, y0=1.0, t_span=(0.0, 2.0))
    assert prob.exact_solution is not None
    step_sizes = np.array([0.1, 0.05, 0.025, 0.0125])

    errs_ana = []
    errs_fd = []
    for h in step_sizes:
        s_ana = solver(prob.rhs, prob.t_span, prob.y0, h=h, jac=prob.jacobian, newton_tol=1e-13)
        s_fd = solver(prob.rhs, prob.t_span, prob.y0, h=h, jac=None, newton_tol=1e-13)
        assert s_ana.success and s_fd.success
        np.testing.assert_allclose(s_ana.y, s_fd.y, atol=1e-11)
        y_exact = prob.exact_solution(s_ana.t)
        errs_ana.append(max_abs_error(s_ana.y, y_exact))
        errs_fd.append(max_abs_error(s_fd.y, y_exact))

    est = estimate_convergence_order(step_sizes, errs_ana)
    assert abs(est["order"] - expected_order) < 0.08, f"{name} order={est['order']:.4f}"
    assert est["r_squared"] > 0.999
    assert abs(estimate_convergence_order(step_sizes, errs_fd)["order"] - expected_order) < 0.08


def test_stiff_stability_and_l_vs_a_stability_contrast():
    # Benchmark D with lambda=1000 and step h=0.02 (|h*lambda| = 20 >> explicit stability limit).
    prob = stiff_linear_ode(lam=1000.0, y0=2.0, t_span=(0.0, 1.0))
    assert prob.exact_solution is not None

    s_be = backward_euler(prob.rhs, prob.t_span, prob.y0, h=0.02, jac=prob.jacobian)
    s_tr = implicit_trapezoidal(prob.rhs, prob.t_span, prob.y0, h=0.02, jac=prob.jacobian)
    assert s_be.success and s_tr.success

    y_exact = prob.exact_solution(s_be.t)
    # After the transient, Backward Euler (L-stable) damps strongly without oscillation.
    assert abs(s_be.y[1] - np.cos(0.02)) < 0.06
    # Implicit Trapezoidal (A-stable, not L-stable) has R(-20) = -9/11 ~ -0.818,
    # causing slowly decaying sign-alternating transient oscillations around cos(t).
    assert (s_tr.y[1] - np.cos(0.02)) < -0.5
    assert (s_tr.y[2] - np.cos(0.04)) > 0.3
    # Yet both remain bounded and track the smooth solution at t = 1.0.
    assert abs(s_be.y[-1] - y_exact[-1]) < 1e-3
    assert abs(s_tr.y[-1] - y_exact[-1]) < 1e-2


def test_implicit_trapezoidal_exact_harmonic_energy_conservation():
    # For a linear Hamiltonian system, Implicit Trapezoidal (a symplectic/Gauss-Legendre
    # member for quadratic invariants) preserves mechanical energy exactly up to Newton/roundoff.
    prob = harmonic_oscillator(omega=2.0, x0=1.0, v0=0.0, t_span=(0.0, 50.0))
    assert prob.invariant is not None
    sol = implicit_trapezoidal(
        prob.rhs,
        prob.t_span,
        prob.y0,
        h=0.1,
        jac=prob.jacobian,
        newton_tol=1e-13,
        newton_xtol=1e-14,
    )
    assert sol.success
    drift = conservation_residual(prob.invariant(sol.y))
    assert drift["max_abs_drift"] < 1e-12


def test_nonuniform_custom_time_grid_and_vector_system():
    prob = consecutive_reactions(k1=1.0, k2=0.4, t_span=(0.0, 10.0))
    assert prob.exact_solution is not None
    t_grid = np.concatenate([[0.0], np.geomspace(1e-3, 10.0, 80)])

    s_be = backward_euler(prob.rhs, prob.t_span, prob.y0, t_grid=t_grid, jac=prob.jacobian)
    s_tr = implicit_trapezoidal(prob.rhs, prob.t_span, prob.y0, t_grid=t_grid, jac=prob.jacobian)
    assert s_be.success and s_tr.success
    assert np.allclose(s_be.t, t_grid)
    assert s_tr.nfev > 0 and s_tr.njeval > 0 and s_tr.n_nonlinear_iters > 0
    assert max_abs_error(s_tr.y, prob.exact_solution(t_grid)) < 5e-3


def test_implicit_rejects_ambiguous_grid_args():
    prob = exponential_decay()
    with pytest.raises(ValueError):
        backward_euler(prob.rhs, prob.t_span, prob.y0)
    with pytest.raises(ValueError):
        backward_euler(prob.rhs, prob.t_span, prob.y0, h=0.1, t_grid=[0.0, 2.5, 5.0])
    with pytest.raises(ValueError):
        implicit_trapezoidal(prob.rhs, prob.t_span, prob.y0, t_grid=[0.0, 3.0, 2.0, 5.0])


def test_implicit_newton_failure_reported_cleanly():
    # Stiff-ish blowup ODE where Newton fails in 1 iteration with tiny max_iter.
    def f(t: float, y: float) -> float:
        _ = t
        return float(y) ** 3

    sol = backward_euler(f, (0.0, 1.0), 1.0, h=0.5, newton_max_iter=1, damping=False)
    assert not sol.success
    assert sol.status == "newton_failure"


@pytest.mark.parametrize(
    "name,solver",
    [
        ("backward_euler", backward_euler),
        ("implicit_trapezoidal", implicit_trapezoidal),
    ],
)
def test_implicit_large_time_and_unrepresentable_step(name: str, solver):
    t0 = 1e12
    t_end = t0 + 1e-3
    sol = solver(lambda t, y: 1.0, (t0, t_end), 0.0, h=1.0)
    assert sol.success
    assert sol.n_steps == 1
    assert sol.t[0] == t0 and sol.t[-1] == t_end
    assert np.all(np.diff(sol.t) > 0.0)
    assert sol.step_sizes is not None and np.all(sol.step_sizes > 0.0)
    assert sol.y[-1] == pytest.approx(t_end - t0, rel=1e-12)

    sol_multi = solver(lambda t, y: 1.0, (t0, t_end), 0.0, h=2e-4)
    assert sol_multi.success and sol_multi.n_steps >= 2
    assert sol_multi.t[0] == t0 and sol_multi.t[-1] == t_end
    assert np.all(np.diff(sol_multi.t) > 0.0)
    assert sol_multi.y[-1] == pytest.approx(t_end - t0, rel=1e-12)

    for h_bad in [1e-5, 1e-4]:
        sol_bad = solver(lambda t, y: 1.0, (t0, t_end), 0.0, h=h_bad)
        assert not sol_bad.success, f"{name} silently succeeded with h={h_bad}"
        assert sol_bad.status == "step_size_too_small"

    with pytest.raises(ValueError):
        solver(
            lambda t, y: 1.0,
            (1e12 + 0.2, 1e12 + 0.5),
            0.0,
            t_grid=[1e12, 1e12 + 0.2, 1e12 + 0.5],
        )
