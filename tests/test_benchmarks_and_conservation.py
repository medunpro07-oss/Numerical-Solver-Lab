"""Symbolic SymPy verification and regression tests for Benchmarks A-G."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from numerical_solver_lab import (
    backward_euler,
    conservation_residual,
    dormand_prince_54,
    implicit_trapezoidal,
    max_abs_error,
    positivity_violation,
    rk4,
    solve_scipy_reference,
)
from numerical_solver_lab.problems import (
    consecutive_reactions,
    exponential_decay,
    get_all_benchmarks,
    harmonic_oscillator,
    logistic_growth,
    monod_batch_bioreactor,
    monod_implicit_time,
    robertson_eigenvalues,
    robertson_kinetics,
    stiff_linear_ode,
)


def test_sympy_verify_analytical_solutions_and_jacobians():
    t = sp.Symbol("t", real=True)
    lam, y0, r, K, omega, k1, k2, ca0, cb0, cc0 = sp.symbols(
        "lam y0 r K omega k1 k2 ca0 cb0 cc0", positive=True
    )

    # Benchmark A: exponential decay
    y_a = y0 * sp.exp(-lam * t)
    assert sp.simplify(sp.diff(y_a, t) - (-lam * y_a)) == 0

    # Benchmark B: logistic growth
    y_b = K / (1 + ((K - y0) / y0) * sp.exp(-r * t))
    assert sp.simplify(sp.diff(y_b, t) - r * y_b * (1 - y_b / K)) == 0

    # Benchmark C: harmonic oscillator
    v0, x0 = sp.symbols("v0 x0", real=True)
    x_c = x0 * sp.cos(omega * t) + (v0 / omega) * sp.sin(omega * t)
    v_c = -x0 * omega * sp.sin(omega * t) + v0 * sp.cos(omega * t)
    assert sp.simplify(sp.diff(x_c, t) - v_c) == 0
    assert sp.simplify(sp.diff(v_c, t) + omega**2 * x_c) == 0

    # Benchmark D: Prothero-Robinson stiff linear ODE
    y_d = sp.cos(t) + (y0 - 1) * sp.exp(-lam * t)
    assert sp.simplify(sp.diff(y_d, t) - (-lam * (y_d - sp.cos(t)) - sp.sin(t))) == 0

    # Benchmark F: consecutive reactions A -> B -> C (distinct k1 != k2 and degenerate k1 == k2)
    ca = ca0 * sp.exp(-k1 * t)
    cb = cb0 * sp.exp(-k2 * t) + ca0 * (k1 / (k2 - k1)) * (sp.exp(-k1 * t) - sp.exp(-k2 * t))
    cc = ca0 + cb0 + cc0 - ca - cb
    assert sp.simplify(sp.diff(ca, t) + k1 * ca) == 0
    assert sp.simplify(sp.diff(cb, t) - (k1 * ca - k2 * cb)) == 0
    assert sp.simplify(sp.diff(cc, t) - k2 * cb) == 0

    cb_deg = (cb0 + k1 * ca0 * t) * sp.exp(-k1 * t)
    assert sp.simplify(sp.diff(cb_deg, t) - (k1 * ca - k1 * cb_deg)) == 0

    # Benchmark G: Monod implicit time derivative d(t(S))/dS == 1 / (dS/dt)
    mu_max, Ks, Yxs, X0, S0 = sp.symbols("mu_max Ks Yxs X0 S0", positive=True)
    S = sp.Symbol("S", positive=True)
    M = X0 + Yxs * S0
    X_of_S = M - Yxs * S
    coeff = (Ks * Yxs) / M
    t_of_S = (1 / mu_max) * ((1 + coeff) * sp.log(X_of_S / X0) - coeff * sp.log(S / S0))
    ds_dt = -(mu_max * S / (Ks + S)) * X_of_S / Yxs
    assert sp.simplify(sp.diff(t_of_S, S) * ds_dt - 1) == 0

    # Symbolic Jacobian verification for Benchmarks B, C, E, F, G (plus A, D)
    y_sym = sp.Symbol("y", real=True)
    assert sp.simplify(sp.diff(-lam * y_sym, y_sym) - (-lam)) == 0
    assert sp.simplify(sp.diff(r * y_sym * (1 - y_sym / K), y_sym) - r * (1 - 2 * y_sym / K)) == 0
    assert sp.simplify(sp.diff(-lam * (y_sym - sp.cos(t)) - sp.sin(t), y_sym) - (-lam)) == 0

    x_s, v_s = sp.symbols("x_s v_s", real=True)
    j_c = sp.Matrix([v_s, -(omega**2) * x_s]).jacobian([x_s, v_s])
    assert j_c == sp.Matrix([[0, 1], [-(omega**2), 0]])

    k3, y1, y2, y3 = sp.symbols("k3 y1 y2 y3", positive=True)
    j_e = sp.Matrix(
        [
            -k1 * y1 + k3 * y2 * y3,
            k1 * y1 - sp.Symbol("k2", positive=True) * y2**2 - k3 * y2 * y3,
            sp.Symbol("k2", positive=True) * y2**2,
        ]
    ).jacobian([y1, y2, y3])
    k2_s = sp.Symbol("k2", positive=True)
    expected_j_e = sp.Matrix(
        [
            [-k1, k3 * y3, k3 * y2],
            [k1, -2 * k2_s * y2 - k3 * y3, -k3 * y2],
            [0, 2 * k2_s * y2, 0],
        ]
    )
    assert sp.simplify(j_e - expected_j_e) == sp.zeros(3, 3)

    ca_s, cb_s, cc_s = sp.symbols("ca_s cb_s cc_s", real=True)
    j_f = sp.Matrix([-k1 * ca_s, k1 * ca_s - k2 * cb_s, k2 * cb_s]).jacobian([ca_s, cb_s, cc_s])
    assert j_f == sp.Matrix([[-k1, 0, 0], [k1, -k2, 0], [0, k2, 0]])

    x_b, s_b = sp.symbols("x_b s_b", positive=True)
    mu_s = mu_max * s_b / (Ks + s_b)
    dmu_ds = mu_max * Ks / (Ks + s_b) ** 2
    j_g = sp.Matrix([mu_s * x_b, -(mu_s / Yxs) * x_b]).jacobian([x_b, s_b])
    expected_j_g = sp.Matrix([[mu_s, x_b * dmu_ds], [-mu_s / Yxs, -(x_b / Yxs) * dmu_ds]])
    assert sp.simplify(j_g - expected_j_g) == sp.zeros(2, 2)


def test_consecutive_reactions_degenerate_case():
    prob = consecutive_reactions(k1=0.7, k2=0.7, c_a0=1.2, c_b0=0.3, c_c0=0.1, t_span=(0.0, 6.0))
    assert prob.exact_solution is not None
    sol = rk4(prob.rhs, prob.t_span, prob.y0, h=0.05)
    assert sol.success
    assert max_abs_error(sol.y, prob.exact_solution(sol.t)) < 1e-6


def test_robertson_conservation_positivity_and_reference_agreement():
    prob = robertson_kinetics(t_span=(0.0, 40.0))
    assert prob.invariant is not None
    t_grid = np.concatenate([[0.0], np.geomspace(1e-5, 40.0, 300)])

    s_be = backward_euler(
        prob.rhs, prob.t_span, prob.y0, t_grid=t_grid, jac=prob.jacobian, newton_tol=1e-13
    )
    s_tr = implicit_trapezoidal(
        prob.rhs, prob.t_span, prob.y0, t_grid=t_grid, jac=prob.jacobian, newton_tol=1e-13
    )
    ref = solve_scipy_reference(
        prob.rhs,
        prob.t_span,
        prob.y0,
        t_eval=t_grid,
        method="Radau",
        jac=prob.jacobian,
        rtol=1e-11,
        atol=[1e-14, 1e-18, 1e-14],
    )

    assert s_be.success and s_tr.success and ref.success
    # Conservation of total mass y1 + y2 + y3 = 1
    assert conservation_residual(prob.invariant(s_be.y), 1.0)["max_abs_drift"] < 1e-12
    assert conservation_residual(prob.invariant(s_tr.y), 1.0)["max_abs_drift"] < 1e-12
    # Positivity and agreement with SciPy Radau
    assert positivity_violation(s_be.y)["min_value"] >= -1e-12
    assert positivity_violation(s_tr.y)["min_value"] >= -1e-12
    assert max_abs_error(s_tr.y, ref.y) < 5e-4
    assert max_abs_error(s_be.y, ref.y) < 5e-3

    # Stiffness ratio at t = 40 should exceed 1e5.
    _, stiffness_ratio = robertson_eigenvalues(ref.y[-1])
    assert stiffness_ratio > 1e5


def test_monod_stoichiometry_and_implicit_exact_time():
    prob = monod_batch_bioreactor()
    assert prob.invariant is not None
    sol = dormand_prince_54(prob.rhs, prob.t_span, prob.y0, rtol=1e-9, atol=1e-12)
    assert sol.success
    assert prob.parameter_provenance == "illustrative_textbook"

    # Stoichiometric balance X + Y_xs * S = const
    m0 = float(prob.parameters["X0"] + prob.parameters["Y_xs"] * prob.parameters["S0"])
    drift = conservation_residual(prob.invariant(sol.y), m0)
    assert drift["max_abs_drift"] < 1e-10

    # Cross-check against exact implicit analytical time t(S) where S is resolved
    # well above the solver's absolute tolerance floor (atol=1e-12); for S ~ atol,
    # ln(S/S0) amplifies O(atol) rounding error into O(1) hour shifts.
    s_vals = sol.y[:, 1]
    resolved = s_vals > 1e-4
    assert np.sum(resolved) > 50
    t_analytical = monod_implicit_time(
        s_vals[resolved],
        mu_max=prob.parameters["mu_max"],
        K_s=prob.parameters["K_s"],
        Y_xs=prob.parameters["Y_xs"],
        X0=prob.parameters["X0"],
        S0=prob.parameters["S0"],
    )
    assert np.max(np.abs(t_analytical - sol.t[resolved])) < 1e-7
    # Substrate strictly positive and depleted by t=20h
    assert np.all(s_vals > 0.0)
    assert s_vals[-1] < 1e-10


def test_all_seven_benchmarks_registered():
    bms = get_all_benchmarks()
    assert set(bms.keys()) == {"A", "B", "C", "D", "E", "F", "G"}
    # Spot check constructors explicitly
    assert exponential_decay().id == "A"
    assert logistic_growth().id == "B"
    assert harmonic_oscillator().id == "C"
    assert stiff_linear_ode().id == "D"
    assert robertson_kinetics().id == "E"
    assert consecutive_reactions().id == "F"
    assert monod_batch_bioreactor().id == "G"
    # Verify exact solutions work on endpoints without error
    for p in bms.values():
        if p.exact_solution is not None:
            t_pts = np.linspace(p.t_span[0], p.t_span[1], 10)
            y_ex = p.exact_solution(t_pts)
            assert np.all(np.isfinite(y_ex))
            assert np.allclose(y_ex[0], p.y0, atol=1e-14)


@pytest.mark.parametrize("bad_param", [0.0, -1.0])
def test_benchmark_parameter_validation(bad_param: float):
    with pytest.raises(ValueError):
        exponential_decay(lam=bad_param)
    with pytest.raises(ValueError):
        logistic_growth(r=bad_param)
    with pytest.raises(ValueError):
        harmonic_oscillator(omega=bad_param)
    with pytest.raises(ValueError):
        stiff_linear_ode(lam=bad_param)
    with pytest.raises(ValueError):
        consecutive_reactions(k1=bad_param)
    with pytest.raises(ValueError):
        monod_batch_bioreactor(Y_xs=bad_param)
