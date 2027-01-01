"""Unified benchmark suite runner for accuracy, work-precision, harmonic, and Monod analyses."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from numerical_solver_lab import (
    backward_euler,
    compute_error_metrics,
    conservation_residual,
    dormand_prince_54,
    forward_euler,
    heun_method,
    implicit_trapezoidal,
    midpoint_method,
    positivity_violation,
    rk4,
    solve_scipy_reference,
)
from numerical_solver_lab.problems import (
    consecutive_reactions,
    exponential_decay,
    harmonic_oscillator,
    harmonic_phase_error,
    logistic_growth,
    monod_batch_bioreactor,
    monod_implicit_time,
    robertson_kinetics,
    stiff_linear_ode,
)


def _median_runtime(fn, repeats: int = 5):
    """Run ``fn()`` multiple times and return ``(last_result, median_runtime_s)``."""
    times: list[float] = []
    res = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    return res, float(np.median(times))


def run_benchmark_summary() -> pd.DataFrame:
    """Run a clean baseline comparison across all seven benchmarks (A through G)."""
    rows: list[dict] = []

    nonstiff = [
        exponential_decay(),
        logistic_growth(),
        harmonic_oscillator(),
        consecutive_reactions(),
        monod_batch_bioreactor(),
    ]
    for prob in nonstiff:
        # Compare custom solvers + SciPy reference on a common time grid or adaptive trace.
        ref_t = np.linspace(prob.t_span[0], prob.t_span[1], 401)
        if prob.exact_solution is not None:
            ref_y_grid = prob.exact_solution(ref_t)
            ref_label = "analytical_exact"
        else:
            ref_sol_grid = solve_scipy_reference(
                prob.rhs,
                prob.t_span,
                prob.y0,
                t_eval=ref_t,
                method="DOP853",
                rtol=1e-13,
                atol=1e-15,
            )
            ref_y_grid = ref_sol_grid.y
            ref_label = "scipy_DOP853_rtol1e-13"

        h_fixed = (prob.t_span[1] - prob.t_span[0]) / 400.0
        solvers = [
            ("forward_euler", lambda p=prob, h=h_fixed: forward_euler(p.rhs, p.t_span, p.y0, h)),
            ("heun_method", lambda p=prob, h=h_fixed: heun_method(p.rhs, p.t_span, p.y0, h)),
            (
                "midpoint_method",
                lambda p=prob, h=h_fixed: midpoint_method(p.rhs, p.t_span, p.y0, h),
            ),
            ("rk4", lambda p=prob, h=h_fixed: rk4(p.rhs, p.t_span, p.y0, h)),
            (
                "backward_euler",
                lambda p=prob, h=h_fixed: backward_euler(
                    p.rhs, p.t_span, p.y0, h=h, jac=p.jacobian
                ),
            ),
            (
                "implicit_trapezoidal",
                lambda p=prob, h=h_fixed: implicit_trapezoidal(
                    p.rhs, p.t_span, p.y0, h=h, jac=p.jacobian
                ),
            ),
            (
                "dormand_prince_54",
                lambda p=prob: dormand_prince_54(p.rhs, p.t_span, p.y0, rtol=1e-8, atol=1e-11),
            ),
        ]

        for name, factory in solvers:
            sol, med_t = _median_runtime(factory, repeats=5)
            if name == "dormand_prince_54":
                if prob.exact_solution is not None:
                    y_cmp = prob.exact_solution(sol.t)
                else:
                    y_cmp = solve_scipy_reference(
                        prob.rhs,
                        prob.t_span,
                        prob.y0,
                        t_eval=sol.t,
                        method="DOP853",
                        rtol=1e-13,
                        atol=1e-15,
                    ).y
            else:
                y_cmp = ref_y_grid

            metrics = compute_error_metrics(sol.y, y_cmp)
            cons_drift = float("nan")
            if prob.invariant is not None:
                cons_drift = conservation_residual(prob.invariant(sol.y))["max_abs_drift"]

            rows.append(
                {
                    "benchmark_id": prob.id,
                    "benchmark_name": prob.name,
                    "method": name,
                    "reference": ref_label,
                    "success": sol.success,
                    "n_steps": sol.n_steps,
                    "n_rejected": sol.n_rejected,
                    "nfev": sol.nfev,
                    "njeval": sol.njeval,
                    "n_nonlinear_iters": sol.n_nonlinear_iters,
                    "median_runtime_s": med_t,
                    "max_abs_error": metrics["max_abs_error"],
                    "rmse": metrics["rmse"],
                    "rel_l2_error": metrics["rel_l2_error"],
                    "rel_max_error": metrics["rel_max_error"],
                    "max_conservation_drift": cons_drift,
                }
            )

    # Stiff Benchmarks D and E representative summaries
    prob_d = stiff_linear_ode()
    assert prob_d.exact_solution is not None
    for name, fn in [
        (
            "backward_euler_h=0.02",
            lambda: backward_euler(
                prob_d.rhs, prob_d.t_span, prob_d.y0, h=0.02, jac=prob_d.jacobian
            ),
        ),
        (
            "implicit_trapezoidal_h=0.02",
            lambda: implicit_trapezoidal(
                prob_d.rhs, prob_d.t_span, prob_d.y0, h=0.02, jac=prob_d.jacobian
            ),
        ),
        (
            "scipy_Radau_rtol=1e-8",
            lambda: solve_scipy_reference(
                prob_d.rhs,
                prob_d.t_span,
                prob_d.y0,
                t_eval=np.linspace(0, 1, 51),
                method="Radau",
                jac=prob_d.jacobian,
                rtol=1e-8,
                atol=1e-11,
            ),
        ),
    ]:
        sol, med_t = _median_runtime(fn, repeats=5)
        metrics = compute_error_metrics(sol.y, prob_d.exact_solution(sol.t))
        rows.append(
            {
                "benchmark_id": "D",
                "benchmark_name": prob_d.name,
                "method": name,
                "reference": "analytical_exact",
                "success": sol.success,
                "n_steps": sol.n_steps,
                "n_rejected": sol.n_rejected,
                "nfev": sol.nfev,
                "njeval": sol.njeval,
                "n_nonlinear_iters": sol.n_nonlinear_iters,
                "median_runtime_s": med_t,
                "max_abs_error": metrics["max_abs_error"],
                "rmse": metrics["rmse"],
                "rel_l2_error": metrics["rel_l2_error"],
                "rel_max_error": metrics["rel_max_error"],
                "max_conservation_drift": float("nan"),
            }
        )

    prob_e = robertson_kinetics(t_span=(0.0, 40.0))
    assert prob_e.invariant is not None
    t_rob = np.concatenate([[0.0], np.geomspace(1e-5, 40.0, 300)])
    ref_e = solve_scipy_reference(
        prob_e.rhs,
        prob_e.t_span,
        prob_e.y0,
        t_eval=t_rob,
        method="Radau",
        jac=prob_e.jacobian,
        rtol=1e-12,
        atol=[1e-14, 1e-18, 1e-14],
    )
    for name, fn in [
        (
            "backward_euler_log300",
            lambda: backward_euler(
                prob_e.rhs,
                prob_e.t_span,
                prob_e.y0,
                t_grid=t_rob,
                jac=prob_e.jacobian,
                newton_tol=1e-13,
            ),
        ),
        (
            "implicit_trapezoidal_log300",
            lambda: implicit_trapezoidal(
                prob_e.rhs,
                prob_e.t_span,
                prob_e.y0,
                t_grid=t_rob,
                jac=prob_e.jacobian,
                newton_tol=1e-13,
            ),
        ),
        (
            "scipy_Radau_rtol=1e-8",
            lambda: solve_scipy_reference(
                prob_e.rhs,
                prob_e.t_span,
                prob_e.y0,
                t_eval=t_rob,
                method="Radau",
                jac=prob_e.jacobian,
                rtol=1e-8,
                atol=[1e-10, 1e-14, 1e-10],
            ),
        ),
    ]:
        sol, med_t = _median_runtime(fn, repeats=5)
        metrics = compute_error_metrics(sol.y, ref_e.y, rel_floor=1e-12)
        cons = conservation_residual(prob_e.invariant(sol.y), 1.0)["max_abs_drift"]
        rows.append(
            {
                "benchmark_id": "E",
                "benchmark_name": prob_e.name,
                "method": name,
                "reference": "scipy_Radau_rtol1e-12",
                "success": sol.success,
                "n_steps": sol.n_steps,
                "n_rejected": sol.n_rejected,
                "nfev": sol.nfev,
                "njeval": sol.njeval,
                "n_nonlinear_iters": sol.n_nonlinear_iters,
                "median_runtime_s": med_t,
                "max_abs_error": metrics["max_abs_error"],
                "rmse": metrics["rmse"],
                "rel_l2_error": metrics["rel_l2_error"],
                "rel_max_error": metrics["rel_max_error"],
                "max_conservation_drift": cons,
            }
        )

    return pd.DataFrame(rows)


def run_work_precision_experiment() -> pd.DataFrame:
    """Measure median wall-clock runtime and function evaluations vs accuracy on Benchmark F."""
    prob = consecutive_reactions(k1=1.0, k2=0.4, t_span=(0.0, 10.0))
    assert prob.exact_solution is not None
    rows: list[dict] = []

    fixed_methods = [
        ("forward_euler", forward_euler, [0.1, 0.05, 0.025, 0.0125, 0.005, 0.002]),
        ("heun_method", heun_method, [0.2, 0.1, 0.05, 0.025, 0.01, 0.005]),
        ("midpoint_method", midpoint_method, [0.2, 0.1, 0.05, 0.025, 0.01, 0.005]),
        ("rk4", rk4, [0.5, 0.25, 0.1, 0.05, 0.025, 0.0125]),
    ]
    for name, fn, hs in fixed_methods:
        for h in hs:
            sol, med_t = _median_runtime(
                lambda _fn=fn, _h=h: _fn(prob.rhs, prob.t_span, prob.y0, _h), repeats=7
            )
            err = compute_error_metrics(sol.y, prob.exact_solution(sol.t))
            rows.append(
                {
                    "method": name,
                    "parameter": f"h={h}",
                    "n_steps": sol.n_steps,
                    "nfev": sol.nfev,
                    "median_runtime_s": med_t,
                    "max_abs_error": err["max_abs_error"],
                    "rmse": err["rmse"],
                }
            )

    for name, fn, hs in [
        ("backward_euler", backward_euler, [0.2, 0.1, 0.05, 0.025, 0.01]),
        ("implicit_trapezoidal", implicit_trapezoidal, [0.25, 0.1, 0.05, 0.025, 0.01]),
    ]:
        for h in hs:
            sol, med_t = _median_runtime(
                lambda _fn=fn, _h=h: _fn(
                    prob.rhs, prob.t_span, prob.y0, h=_h, jac=prob.jacobian, newton_tol=1e-12
                ),
                repeats=7,
            )
            err = compute_error_metrics(sol.y, prob.exact_solution(sol.t))
            rows.append(
                {
                    "method": name,
                    "parameter": f"h={h}",
                    "n_steps": sol.n_steps,
                    "nfev": sol.nfev,
                    "median_runtime_s": med_t,
                    "max_abs_error": err["max_abs_error"],
                    "rmse": err["rmse"],
                }
            )

    for rtol in [1e-3, 1e-4, 1e-6, 1e-8, 1e-10]:
        sol, med_t = _median_runtime(
            lambda _r=rtol: dormand_prince_54(
                prob.rhs, prob.t_span, prob.y0, rtol=_r, atol=_r * 1e-3
            ),
            repeats=7,
        )
        err = compute_error_metrics(sol.y, prob.exact_solution(sol.t))
        rows.append(
            {
                "method": "dormand_prince_54",
                "parameter": f"rtol={rtol:.0e}",
                "n_steps": sol.n_steps,
                "nfev": sol.nfev,
                "median_runtime_s": med_t,
                "max_abs_error": err["max_abs_error"],
                "rmse": err["rmse"],
            }
        )

    t_eval = np.linspace(0.0, 10.0, 201)
    for rtol in [1e-3, 1e-6, 1e-9]:
        sol, med_t = _median_runtime(
            lambda _r=rtol: solve_scipy_reference(
                prob.rhs,
                prob.t_span,
                prob.y0,
                t_eval=t_eval,
                method="RK45",
                rtol=_r,
                atol=_r * 1e-3,
            ),
            repeats=7,
        )
        err = compute_error_metrics(sol.y, prob.exact_solution(sol.t))
        rows.append(
            {
                "method": "scipy_RK45",
                "parameter": f"rtol={rtol:.0e}",
                "n_steps": sol.n_steps,
                "nfev": sol.nfev,
                "median_runtime_s": med_t,
                "max_abs_error": err["max_abs_error"],
                "rmse": err["rmse"],
            }
        )

    return pd.DataFrame(rows)


def run_harmonic_long_time() -> pd.DataFrame:
    """Analyze long-time energy drift and phase error on Benchmark C over [0, 100]."""
    prob = harmonic_oscillator(omega=2.0, x0=1.0, v0=0.0, t_span=(0.0, 100.0))
    assert prob.exact_solution is not None and prob.invariant is not None
    h = 0.05
    e0 = float(prob.invariant(np.array([prob.y0]))[0])
    rows: list[dict] = []

    configs = [
        ("forward_euler", lambda: forward_euler(prob.rhs, prob.t_span, prob.y0, h)),
        ("heun_method", lambda: heun_method(prob.rhs, prob.t_span, prob.y0, h)),
        ("midpoint_method", lambda: midpoint_method(prob.rhs, prob.t_span, prob.y0, h)),
        ("rk4", lambda: rk4(prob.rhs, prob.t_span, prob.y0, h)),
        (
            "backward_euler",
            lambda: backward_euler(
                prob.rhs, prob.t_span, prob.y0, h=h, jac=prob.jacobian, newton_tol=1e-13
            ),
        ),
        (
            "implicit_trapezoidal",
            lambda: implicit_trapezoidal(
                prob.rhs,
                prob.t_span,
                prob.y0,
                h=h,
                jac=prob.jacobian,
                newton_tol=1e-13,
                newton_xtol=1e-14,
            ),
        ),
        (
            "dormand_prince_54_rtol1e-7",
            lambda: dormand_prince_54(prob.rhs, prob.t_span, prob.y0, rtol=1e-7, atol=1e-10),
        ),
    ]
    for name, fn in configs:
        sol = fn()
        energy = prob.invariant(sol.y)
        cons = conservation_residual(energy, e0)
        phase_err = harmonic_phase_error(sol.t, sol.y, omega=2.0, x0=1.0, v0=0.0)
        err = compute_error_metrics(sol.y, prob.exact_solution(sol.t))
        rows.append(
            {
                "method": name,
                "h_or_tol": f"h={h}" if "dormand" not in name else "rtol=1e-7",
                "n_steps": sol.n_steps,
                "nfev": sol.nfev,
                "initial_energy": e0,
                "final_energy": float(energy[-1]),
                "signed_final_energy_drift": float(energy[-1] - e0),
                "max_abs_energy_drift": cons["max_abs_drift"],
                "max_rel_energy_drift": cons["max_rel_drift"],
                "final_phase_error_rad": float(phase_err[-1]),
                "max_abs_phase_error_rad": float(np.max(np.abs(phase_err))),
                "max_abs_state_error": err["max_abs_error"],
            }
        )
    return pd.DataFrame(rows)


def run_monod_and_tolerance_experiments() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze Benchmark G (Monod bioreactor) and solver tolerance sensitivities."""
    prob = monod_batch_bioreactor()
    assert prob.invariant is not None
    m0 = float(prob.parameters["X0"] + prob.parameters["Y_xs"] * prob.parameters["S0"])

    monod_rows: list[dict] = []
    configs = [
        ("forward_euler", "h=0.1", lambda: forward_euler(prob.rhs, prob.t_span, prob.y0, 0.1)),
        ("heun_method", "h=0.1", lambda: heun_method(prob.rhs, prob.t_span, prob.y0, 0.1)),
        ("rk4", "h=0.1", lambda: rk4(prob.rhs, prob.t_span, prob.y0, 0.1)),
        (
            "backward_euler",
            "h=0.1",
            lambda: backward_euler(
                prob.rhs, prob.t_span, prob.y0, h=0.1, jac=prob.jacobian, newton_tol=1e-12
            ),
        ),
        (
            "implicit_trapezoidal",
            "h=0.1",
            lambda: implicit_trapezoidal(
                prob.rhs, prob.t_span, prob.y0, h=0.1, jac=prob.jacobian, newton_tol=1e-12
            ),
        ),
        (
            "dormand_prince_54",
            "rtol=1e-8",
            lambda: dormand_prince_54(prob.rhs, prob.t_span, prob.y0, rtol=1e-8, atol=1e-11),
        ),
    ]
    for name, cfg, fn in configs:
        sol = fn()
        ref = solve_scipy_reference(
            prob.rhs, prob.t_span, prob.y0, t_eval=sol.t, method="DOP853", rtol=1e-13, atol=1e-15
        )
        err = compute_error_metrics(sol.y, ref.y)
        cons = conservation_residual(prob.invariant(sol.y), m0)
        pos = positivity_violation(sol.y)
        s_vals = sol.y[:, 1]
        resolved = s_vals > 1e-4
        max_t_err = float("nan")
        if np.any(resolved):
            t_ex = monod_implicit_time(
                s_vals[resolved],
                mu_max=prob.parameters["mu_max"],
                K_s=prob.parameters["K_s"],
                Y_xs=prob.parameters["Y_xs"],
                X0=prob.parameters["X0"],
                S0=prob.parameters["S0"],
            )
            max_t_err = float(np.max(np.abs(t_ex - sol.t[resolved])))
        monod_rows.append(
            {
                "method": name,
                "config": cfg,
                "n_steps": sol.n_steps,
                "nfev": sol.nfev,
                "final_X_g_L": float(sol.y[-1, 0]),
                "final_S_g_L": float(sol.y[-1, 1]),
                "max_abs_err_vs_dop853": err["max_abs_error"],
                "rmse_vs_dop853": err["rmse"],
                "max_stoich_drift": cons["max_abs_drift"],
                "min_concentration": pos["min_value"],
                "max_implicit_time_err_h_Sgt1e-4": max_t_err,
            }
        )

    # Tolerance sensitivity sweep on Monod (DP54) and Robertson (Implicit Trapezoidal Newton tol).
    tol_rows: list[dict] = []
    for rtol in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]:
        sol = dormand_prince_54(prob.rhs, prob.t_span, prob.y0, rtol=rtol, atol=rtol * 1e-3)
        ref = solve_scipy_reference(
            prob.rhs, prob.t_span, prob.y0, t_eval=sol.t, method="DOP853", rtol=1e-13, atol=1e-15
        )
        err = compute_error_metrics(sol.y, ref.y)
        cons = conservation_residual(prob.invariant(sol.y), m0)
        tol_rows.append(
            {
                "benchmark": "G_Monod",
                "method": "dormand_prince_54",
                "tolerance_type": "rtol (atol=rtol*1e-3)",
                "tolerance_value": rtol,
                "n_steps": sol.n_steps,
                "n_rejected": sol.n_rejected,
                "nfev": sol.nfev,
                "n_nonlinear_iters": 0,
                "max_abs_error": err["max_abs_error"],
                "rmse": err["rmse"],
                "max_conservation_drift": cons["max_abs_drift"],
            }
        )

    prob_r = robertson_kinetics(t_span=(0.0, 40.0))
    assert prob_r.invariant is not None
    t_rob = np.concatenate([[0.0], np.geomspace(1e-5, 40.0, 300)])
    ref_r = solve_scipy_reference(
        prob_r.rhs,
        prob_r.t_span,
        prob_r.y0,
        t_eval=t_rob,
        method="Radau",
        jac=prob_r.jacobian,
        rtol=1e-12,
        atol=[1e-14, 1e-18, 1e-14],
    )
    for ntol in [1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14]:
        sol = implicit_trapezoidal(
            prob_r.rhs,
            prob_r.t_span,
            prob_r.y0,
            t_grid=t_rob,
            jac=prob_r.jacobian,
            newton_tol=ntol,
            newton_xtol=min(1e-12, ntol * 0.1),
        )
        err = compute_error_metrics(sol.y, ref_r.y, rel_floor=1e-12)
        cons = conservation_residual(prob_r.invariant(sol.y), 1.0)
        tol_rows.append(
            {
                "benchmark": "E_Robertson",
                "method": "implicit_trapezoidal",
                "tolerance_type": "newton_tol",
                "tolerance_value": ntol,
                "n_steps": sol.n_steps,
                "n_rejected": 0,
                "nfev": sol.nfev,
                "n_nonlinear_iters": sol.n_nonlinear_iters,
                "max_abs_error": err["max_abs_error"],
                "rmse": err["rmse"],
                "max_conservation_drift": cons["max_abs_drift"],
            }
        )

    return pd.DataFrame(monod_rows), pd.DataFrame(tol_rows)
