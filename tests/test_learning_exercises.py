"""Meta-tests ensuring learning exercises stay solution-free and student tests pass."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from numerical_solver_lab import (
    backward_euler,
    dormand_prince_54,
    forward_euler,
    heun_method,
    implicit_trapezoidal,
    midpoint_method,
    newton_raphson,
    numerical_jacobian,
    rk4,
)
from numerical_solver_lab.problems import consecutive_reactions, monod_batch_bioreactor
from numerical_solver_lab.solvers.base import build_fixed_time_grid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_exercises_do_not_import_reference_package():
    ex_dir = ROOT / "learning" / "exercises"
    py_files = sorted(ex_dir.glob("*.py"))
    assert len(py_files) == 5
    for path in py_files:
        text = path.read_text()
        assert "from numerical_solver_lab" not in text
        assert "import numerical_solver_lab" not in text
        assert "NotImplementedError" in text


def test_exercises_raise_not_implemented_out_of_the_box():
    ex01 = importlib.import_module("learning.exercises.ex01_explicit_solvers")
    ex02 = importlib.import_module("learning.exercises.ex02_jacobian_and_newton")
    ex03 = importlib.import_module("learning.exercises.ex03_implicit_solvers")
    ex04 = importlib.import_module("learning.exercises.ex04_adaptive_rk")
    ex05 = importlib.import_module("learning.exercises.ex05_bioprocess_models")

    with pytest.raises(NotImplementedError):
        ex01.build_time_grid((0.0, 1.0), 0.1)
    with pytest.raises(NotImplementedError):
        ex01.forward_euler(lambda t, y: -y, (0.0, 1.0), 1.0, 0.1)
    with pytest.raises(NotImplementedError):
        ex01.heun_method(lambda t, y: -y, (0.0, 1.0), 1.0, 0.1)
    with pytest.raises(NotImplementedError):
        ex01.midpoint_method(lambda t, y: -y, (0.0, 1.0), 1.0, 0.1)
    with pytest.raises(NotImplementedError):
        ex01.rk4(lambda t, y: -y, (0.0, 1.0), 1.0, 0.1)

    with pytest.raises(NotImplementedError):
        ex02.numerical_jacobian(lambda x: x, 1.0)
    with pytest.raises(NotImplementedError):
        ex02.newton_raphson(lambda x: x, 1.0)

    with pytest.raises(NotImplementedError):
        ex03.backward_euler(lambda t, y: -y, (0.0, 1.0), 1.0, 0.1)
    with pytest.raises(NotImplementedError):
        ex03.implicit_trapezoidal(lambda t, y: -y, (0.0, 1.0), 1.0, 0.1)

    with pytest.raises(NotImplementedError):
        ex04.scaled_error_norm(np.array([1.0]), np.array([1.0]), np.array([1.0]), 1e-6, 1e-9)
    with pytest.raises(NotImplementedError):
        ex04.compute_next_step_size(0.1, 0.5)
    with pytest.raises(NotImplementedError):
        ex04.dormand_prince_54(lambda t, y: -y, (0.0, 1.0), 1.0)

    with pytest.raises(NotImplementedError):
        ex05.consecutive_reactions_rhs(0.0, np.array([1.0, 0.0, 0.0]))
    with pytest.raises(NotImplementedError):
        ex05.consecutive_reactions_exact(np.array([0.0, 1.0]))
    with pytest.raises(NotImplementedError):
        ex05.monod_rhs(0.0, np.array([0.1, 10.0]))
    with pytest.raises(NotImplementedError):
        ex05.monod_jacobian(0.0, np.array([0.1, 10.0]))
    with pytest.raises(NotImplementedError):
        ex05.monod_stoichiometric_invariant(np.array([[0.1, 10.0]]))


def test_student_verification_tests_pass_against_reference(monkeypatch: pytest.MonkeyPatch):
    """Sanity-check that all five student test suites have zero bugs when solved."""
    ex01 = importlib.import_module("learning.exercises.ex01_explicit_solvers")
    ex02 = importlib.import_module("learning.exercises.ex02_jacobian_and_newton")
    ex03 = importlib.import_module("learning.exercises.ex03_implicit_solvers")
    ex04 = importlib.import_module("learning.exercises.ex04_adaptive_rk")
    ex05 = importlib.import_module("learning.exercises.ex05_bioprocess_models")

    monkeypatch.setattr(
        ex01, "build_time_grid", lambda span, h: build_fixed_time_grid(span[0], span[1], h, 100_000)
    )
    for name, fn in [
        ("forward_euler", forward_euler),
        ("heun_method", heun_method),
        ("midpoint_method", midpoint_method),
        ("rk4", rk4),
    ]:
        monkeypatch.setattr(
            ex01,
            name,
            lambda f, span, y0, h, _fn=fn: (_fn(f, span, y0, h).t, _fn(f, span, y0, h).y),
        )

    monkeypatch.setattr(ex02, "numerical_jacobian", numerical_jacobian)
    monkeypatch.setattr(
        ex02,
        "newton_raphson",
        lambda res, x0, jac=None, tol=1e-10, xtol=1e-12, max_iter=50, damping=True: (
            (
                s := newton_raphson(
                    res, x0, jac=jac, tol=tol, xtol=xtol, max_iter=max_iter, damping=damping
                )
            ).x,
            s.converged,
            s.iterations,
        ),
    )

    monkeypatch.setattr(
        ex03,
        "backward_euler",
        lambda f, span, y0, h, jac=None, newton_tol=1e-10: (
            (s := backward_euler(f, span, y0, h=h, jac=jac, newton_tol=newton_tol)).t,
            s.y,
        ),
    )
    monkeypatch.setattr(
        ex03,
        "implicit_trapezoidal",
        lambda f, span, y0, h, jac=None, newton_tol=1e-10: (
            (s := implicit_trapezoidal(f, span, y0, h=h, jac=jac, newton_tol=newton_tol)).t,
            s.y,
        ),
    )

    def _ref_err_norm(err_vec, y_old, y_new, rtol, atol):
        scale = atol + rtol * np.maximum(np.abs(y_old), np.abs(y_new))
        return float(np.sqrt(np.mean((err_vec / scale) ** 2)))

    def _ref_next_h(
        h, err_norm, order=4, safety=0.9, min_factor=0.2, max_factor=5.0, prev_rejected=False
    ):
        if err_norm == 0.0:
            factor = max_factor
        else:
            factor = min(max_factor, max(min_factor, safety * err_norm ** (-1.0 / (order + 1))))
        if prev_rejected:
            factor = min(factor, 1.0)
        return h * factor

    monkeypatch.setattr(ex04, "scaled_error_norm", _ref_err_norm)
    monkeypatch.setattr(ex04, "compute_next_step_size", _ref_next_h)
    monkeypatch.setattr(
        ex04,
        "dormand_prince_54",
        lambda f, span, y0, rtol=1e-6, atol=1e-9, h0=None, max_steps=100_000: (
            (
                s := dormand_prince_54(
                    f, span, y0, rtol=rtol, atol=atol, h0=h0, max_steps=max_steps
                )
            ).t,
            s.y,
        ),
    )

    monkeypatch.setattr(
        ex05,
        "consecutive_reactions_rhs",
        lambda t, y, k1=1.0, k2=0.4: consecutive_reactions(k1=k1, k2=k2).rhs(t, y),
    )
    monkeypatch.setattr(
        ex05,
        "consecutive_reactions_exact",
        lambda t, k1=1.0, k2=0.4, c_a0=1.0, c_b0=0.0, c_c0=0.0: consecutive_reactions(
            k1=k1, k2=k2, c_a0=c_a0, c_b0=c_b0, c_c0=c_c0
        ).exact_solution(t),
    )
    monkeypatch.setattr(
        ex05,
        "monod_rhs",
        lambda t, y, mu_max=0.4, K_s=0.5, Y_xs=0.5: monod_batch_bioreactor(
            mu_max=mu_max, K_s=K_s, Y_xs=Y_xs
        ).rhs(t, y),
    )
    monkeypatch.setattr(
        ex05,
        "monod_jacobian",
        lambda t, y, mu_max=0.4, K_s=0.5, Y_xs=0.5: monod_batch_bioreactor(
            mu_max=mu_max, K_s=K_s, Y_xs=Y_xs
        ).jacobian(t, y),
    )
    monkeypatch.setattr(
        ex05,
        "monod_stoichiometric_invariant",
        lambda y, Y_xs=0.5: monod_batch_bioreactor(Y_xs=Y_xs).invariant(y),
    )

    t1 = importlib.import_module("learning.tests.test_ex01_explicit")
    t2 = importlib.import_module("learning.tests.test_ex02_nonlinear")
    t3 = importlib.import_module("learning.tests.test_ex03_implicit")
    t4 = importlib.import_module("learning.tests.test_ex04_adaptive")
    t5 = importlib.import_module("learning.tests.test_ex05_bioprocess")

    t1.test_build_time_grid_exact_and_clipped()
    for name, order in [
        ("forward_euler", 1),
        ("heun_method", 2),
        ("midpoint_method", 2),
        ("rk4", 4),
    ]:
        t1.test_scalar_decay_convergence(name, order)
    t1.test_vector_harmonic_oscillator_rk4()

    t2.test_numerical_jacobian_scalar_and_vector()
    t2.test_newton_scalar_and_vector()

    t3.test_implicit_decay_accuracy_and_orders()
    t3.test_stiff_prothero_robinson_stability()

    t4.test_scaled_error_norm()
    t4.test_step_size_controller()
    t4.test_dormand_prince_54_decay_and_oscillator()

    t5.test_consecutive_reactions_distinct_and_equal()
    t5.test_monod_model_and_jacobian()
