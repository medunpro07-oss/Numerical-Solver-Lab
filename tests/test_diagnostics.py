"""Tests for diagnostics, error metrics, convergence estimation, and stability functions."""

from __future__ import annotations

import numpy as np
import pytest

from numerical_solver_lab import (
    absolute_error,
    collect_environment_metadata,
    compute_error_metrics,
    compute_stability_region,
    conservation_residual,
    estimate_convergence_order,
    max_abs_error,
    positivity_violation,
    relative_error,
    rmse,
    solve_scipy_reference,
    stability_function,
)


def test_error_metrics_exact_values():
    y_ref = np.array([1.0, 2.0, 4.0])
    y_num = np.array([1.1, 1.8, 4.0])
    np.testing.assert_allclose(absolute_error(y_num, y_ref), [0.1, 0.2, 0.0], atol=1e-15)
    np.testing.assert_allclose(relative_error(y_num, y_ref), [0.1, 0.1, 0.0], atol=1e-15)
    assert max_abs_error(y_num, y_ref) == pytest.approx(0.2)
    assert rmse(y_num, y_ref) == pytest.approx(np.sqrt((0.01 + 0.04) / 3.0))

    summary = compute_error_metrics(y_num, y_ref)
    assert summary["endpoint_abs_error"] == pytest.approx(0.0)
    assert summary["max_rel_error"] == pytest.approx(0.1)
    assert summary["rel_max_error"] == pytest.approx(0.2 / 4.0)
    assert summary["rel_l2_error"] == pytest.approx(np.sqrt(0.05 / 21.0))


def test_solve_scipy_reference_reports_true_internal_steps():
    t_eval = np.linspace(0.0, 5.0, 201)
    sol = solve_scipy_reference(
        lambda t, y: -2.0 * y,
        (0.0, 5.0),
        1.0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-6,
        atol=1e-9,
    )
    assert sol.success
    np.testing.assert_array_equal(sol.t, t_eval)
    assert sol.y.shape == t_eval.shape
    # RK45 takes far fewer than 200 internal steps on smooth exponential decay.
    assert 0 < sol.n_steps < 50
    assert sol.metadata["step_count_source"] == "internal_solver_grid"
    assert np.max(np.abs(sol.y - np.exp(-2.0 * t_eval))) < 1e-5


def test_convergence_order_regression():
    h = np.array([0.2, 0.1, 0.05, 0.025])
    e = 3.5 * h**2.0
    res = estimate_convergence_order(h, e)
    assert res["order"] == pytest.approx(2.0, abs=1e-12)
    assert res["r_squared"] == pytest.approx(1.0, abs=1e-12)
    assert all(abs(p - 2.0) < 1e-12 for p in res["pairwise_orders"])

    with pytest.raises(ValueError):
        estimate_convergence_order([0.1, 0.05], [0.0, 1e-3])
    with pytest.raises(ValueError):
        estimate_convergence_order([0.1], [1e-2])


def test_stability_functions_analytical_properties():
    z = np.array([0.0, -1.0, -2.0, 1.0j, -100.0])
    np.testing.assert_allclose(stability_function("forward_euler", z), 1.0 + z)
    np.testing.assert_allclose(stability_function("heun_method", z), 1.0 + z + 0.5 * z**2)
    np.testing.assert_allclose(stability_function("midpoint_method", z), 1.0 + z + 0.5 * z**2)
    np.testing.assert_allclose(
        stability_function("rk4", z),
        1.0 + z + 0.5 * z**2 + z**3 / 6.0 + z**4 / 24.0,
    )
    np.testing.assert_allclose(stability_function("backward_euler", z), 1.0 / (1.0 - z))
    np.testing.assert_allclose(
        stability_function("implicit_trapezoidal", z), (1.0 + 0.5 * z) / (1.0 - 0.5 * z)
    )

    # A-stability: |R(iy)| == 1 for Implicit Trapezoidal, <= 1 for Backward Euler
    imag_axis = 1j * np.linspace(-50.0, 50.0, 50)
    np.testing.assert_allclose(np.abs(stability_function("implicit_trapezoidal", imag_axis)), 1.0)
    assert np.all(np.abs(stability_function("backward_euler", imag_axis)) <= 1.0 + 1e-15)
    # L-stability contrast at z = -1000
    assert abs(stability_function("backward_euler", -1000.0)) < 2e-3
    assert abs(stability_function("implicit_trapezoidal", -1000.0)) > 0.99

    xx, yy, mag = compute_stability_region("rk4", (-4.0, 1.0), (-3.5, 3.5), resolution=50)
    assert xx.shape == yy.shape == mag.shape == (50, 50)


def test_conservation_positivity_and_metadata():
    c = conservation_residual(np.array([1.0, 1.0001, 0.9998]), reference_value=1.0)
    assert c["max_abs_drift"] == pytest.approx(2e-4)
    p = positivity_violation(np.array([[1.0, -0.02], [0.5, -0.05]]))
    assert p["min_value"] == pytest.approx(-0.05)
    assert p["num_negative_entries"] == 2
    meta = collect_environment_metadata()
    assert "numpy" in meta["packages"] and "scipy" in meta["packages"]
