"""Tests for finite-difference Jacobians and damped Newton-Raphson solver."""

from __future__ import annotations

import numpy as np
import pytest

from numerical_solver_lab import newton_raphson, numerical_jacobian, ode_jacobian
from numerical_solver_lab.problems import get_all_benchmarks


def test_numerical_jacobian_matches_analytical_all_benchmarks():
    benchmarks = get_all_benchmarks()
    test_states = {
        "A": (0.5, 1.3),
        "B": (1.2, 3.7),
        "C": (0.8, np.array([0.7, -1.2])),
        "D": (0.3, 1.4),
        "E": (1.0, np.array([0.85, 2.0e-5, 0.14998])),
        "F": (1.5, np.array([0.3, 0.45, 0.25])),
        "G": (5.0, np.array([2.2, 4.8])),
    }

    for bid, prob in benchmarks.items():
        assert prob.jacobian is not None
        t_val, y_val = test_states[bid]
        j_exact = np.asarray(prob.jacobian(t_val, y_val), dtype=np.float64)
        if np.ndim(y_val) == 0:
            j_exact = j_exact.reshape(1, 1)

        j_central = ode_jacobian(prob.rhs, t_val, y_val, method="central")
        j_forward = ode_jacobian(prob.rhs, t_val, y_val, method="forward")

        # Central FD cancels the quadratic Robertson term and matches to high accuracy.
        np.testing.assert_allclose(j_central, j_exact, rtol=1e-6, atol=1e-7)
        if bid == "E":
            # Forward FD with delta = eps_mach^(1/2)*max(1, |y2|) incurs truncation error
            # k2 * delta = 3e7 * 1.49e-8 = 0.447 on the quadratic term k2 * y2^2 (rtol ~ 3.7e-4).
            np.testing.assert_allclose(j_forward, j_exact, rtol=5e-4, atol=1e-5)
        else:
            np.testing.assert_allclose(j_forward, j_exact, rtol=1e-4, atol=1e-5)


def test_central_more_accurate_than_forward_jacobian():
    def g(x: np.ndarray) -> np.ndarray:
        return np.array([np.sin(x[0]) * np.exp(x[1]), x[0] ** 3 - np.cos(x[1])])

    x = np.array([0.7, -0.4])
    j_exact = np.array(
        [
            [np.cos(x[0]) * np.exp(x[1]), np.sin(x[0]) * np.exp(x[1])],
            [3.0 * x[0] ** 2, np.sin(x[1])],
        ]
    )
    err_c = np.max(np.abs(numerical_jacobian(g, x, method="central", eps=1e-3) - j_exact))
    err_f = np.max(np.abs(numerical_jacobian(g, x, method="forward", eps=1e-3) - j_exact))
    assert err_c < 1e-2 * err_f


def test_newton_scalar_quadratic_convergence():
    res_fn = lambda x: x**2 - 2.0  # noqa: E731
    jac_fn = lambda x: 2.0 * x  # noqa: E731

    sol_ana = newton_raphson(res_fn, 1.5, jac=jac_fn, tol=1e-13)
    sol_fd = newton_raphson(res_fn, 1.5, jac=None, tol=1e-13, fd_method="central")

    assert sol_ana.converged and isinstance(sol_ana.x, float)
    assert abs(sol_ana.x - np.sqrt(2.0)) < 1e-13
    assert sol_ana.iterations <= 5

    assert sol_fd.converged and isinstance(sol_fd.x, float)
    assert abs(sol_fd.x - np.sqrt(2.0)) < 1e-13
    assert sol_fd.iterations <= 6


def test_newton_vector_system():
    def residual(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] ** 2 + x[1] ** 2 - 4.0, np.exp(x[0]) + x[1] - 1.0])

    def jac(x: np.ndarray) -> np.ndarray:
        return np.array([[2.0 * x[0], 2.0 * x[1]], [np.exp(x[0]), 1.0]])

    sol = newton_raphson(residual, np.array([1.0, -1.7]), jac=jac, tol=1e-12)
    assert sol.converged
    assert isinstance(sol.x, np.ndarray) and sol.x.shape == (2,)
    assert np.max(np.abs(residual(sol.x))) < 1e-12

    sol_fd = newton_raphson(residual, np.array([1.0, -1.7]), jac=None, tol=1e-12)
    assert sol_fd.converged
    np.testing.assert_allclose(sol_fd.x, sol.x, atol=1e-11)


def test_newton_damping_stabilizes_challenging_start():
    # arctan(x) = 0 diverges for undamped Newton starting at x0 = 2.0,
    # whereas damped Newton converges cleanly to 0.
    res_fn = lambda x: float(np.arctan(x))  # noqa: E731
    jac_fn = lambda x: 1.0 / (1.0 + float(x) ** 2)  # noqa: E731

    sol_undamped = newton_raphson(res_fn, 2.0, jac=jac_fn, damping=False, max_iter=20)
    sol_damped = newton_raphson(res_fn, 2.0, jac=jac_fn, damping=True, tol=1e-12, max_iter=20)

    assert not sol_undamped.converged
    assert sol_damped.converged
    assert abs(float(sol_damped.x)) < 1e-12


def test_newton_failure_modes():
    # Singular Jacobian at x = 0 for x^2 + 1 = 0
    sol_sing = newton_raphson(lambda x: x**2 + 1.0, 0.0, jac=lambda x: 2.0 * x)
    assert not sol_sing.converged
    assert sol_sing.status == "singular_jacobian"

    # Max iterations exceeded (no real root)
    sol_max = newton_raphson(lambda x: x**2 + 1.0, 1.0, jac=lambda x: 2.0 * x, max_iter=5)
    assert not sol_max.converged
    assert sol_max.status in {"max_iter_exceeded", "line_search_failed", "singular_jacobian"}

    # Nonfinite initial residual
    sol_nf = newton_raphson(lambda x: np.log(-1.0) + x, 1.0)
    assert not sol_nf.converged
    assert sol_nf.status == "nonfinite"


def test_newton_and_jacobian_invalid_inputs():
    with pytest.raises(ValueError):
        numerical_jacobian(lambda x: x, 1.0, method="invalid")
    with pytest.raises(ValueError):
        numerical_jacobian(lambda x: x, 1.0, eps=-1e-5)
    with pytest.raises(ValueError):
        newton_raphson(lambda x: x, 1.0, tol=0.0)
    with pytest.raises(ValueError):
        newton_raphson(lambda x: x, 1.0, max_iter=0)
