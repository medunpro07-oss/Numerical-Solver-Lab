"""Stiffness experiments for Benchmark D (Prothero-Robinson) and Benchmark E (Robertson)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from numerical_solver_lab import (
    backward_euler,
    compute_error_metrics,
    conservation_residual,
    dormand_prince_54,
    forward_euler,
    implicit_trapezoidal,
    positivity_violation,
    rk4,
    solve_scipy_reference,
)
from numerical_solver_lab.problems import (
    robertson_eigenvalues,
    robertson_kinetics,
    stiff_linear_ode,
)


def run_benchmark_d_stiffness() -> pd.DataFrame:
    """Evaluate explicit instability thresholds, adaptive choking, and implicit stability."""
    prob = stiff_linear_ode(lam=1000.0, y0=2.0, t_span=(0.0, 1.0))
    assert prob.exact_solution is not None
    rows: list[dict] = []

    # Forward Euler sweep across theoretical stability boundary h_crit = 2/lambda = 0.002.
    for h in [0.001, 0.0019, 0.002, 0.0021, 0.0025, 0.005]:
        sol = forward_euler(prob.rhs, prob.t_span, prob.y0, h)
        if sol.success:
            y_ex = prob.exact_solution(sol.t)
            metrics = compute_error_metrics(sol.y, y_ex)
            max_err = metrics["max_abs_error"]
            end_err = metrics["endpoint_abs_error"]
            max_abs_y = float(np.max(np.abs(sol.y)))
        else:
            max_err = float("inf")
            end_err = float("inf")
            max_abs_y = float("inf")
        rows.append(
            {
                "method": "forward_euler",
                "config": f"h={h}",
                "h": h,
                "h_lambda": h * 1000.0,
                "success": sol.success,
                "status": sol.status,
                "n_steps": sol.n_steps,
                "n_rejected": sol.n_rejected,
                "nfev": sol.nfev,
                "njeval": sol.njeval,
                "n_nonlinear_iters": sol.n_nonlinear_iters,
                "runtime_s": sol.runtime_s,
                "max_abs_error": max_err,
                "endpoint_abs_error": end_err,
                "max_abs_y": max_abs_y,
            }
        )

    # RK4 sweep across real-axis stability limit h_crit ~ 2.7853 / 1000.
    for h in [0.002, 0.0027, 0.0028, 0.003, 0.005]:
        sol = rk4(prob.rhs, prob.t_span, prob.y0, h)
        if sol.success:
            y_ex = prob.exact_solution(sol.t)
            metrics = compute_error_metrics(sol.y, y_ex)
            max_err = metrics["max_abs_error"]
            end_err = metrics["endpoint_abs_error"]
            max_abs_y = float(np.max(np.abs(sol.y)))
        else:
            max_err = float("inf")
            end_err = float("inf")
            max_abs_y = float("inf")
        rows.append(
            {
                "method": "rk4",
                "config": f"h={h}",
                "h": h,
                "h_lambda": h * 1000.0,
                "success": sol.success,
                "status": sol.status,
                "n_steps": sol.n_steps,
                "n_rejected": sol.n_rejected,
                "nfev": sol.nfev,
                "njeval": sol.njeval,
                "n_nonlinear_iters": sol.n_nonlinear_iters,
                "runtime_s": sol.runtime_s,
                "max_abs_error": max_err,
                "endpoint_abs_error": end_err,
                "max_abs_y": max_abs_y,
            }
        )

    # Adaptive explicit DP54 (demonstrates step-size choking on stiff modes).
    for rtol in [1e-4, 1e-6]:
        sol = dormand_prince_54(prob.rhs, prob.t_span, prob.y0, rtol=rtol, atol=rtol * 1e-3)
        y_ex = prob.exact_solution(sol.t)
        metrics = compute_error_metrics(sol.y, y_ex)
        rows.append(
            {
                "method": "dormand_prince_54",
                "config": f"rtol={rtol:.0e}",
                "h": float(np.median(sol.step_sizes))
                if sol.step_sizes is not None and sol.step_sizes.size
                else float("nan"),
                "h_lambda": (
                    float(np.median(sol.step_sizes)) * 1000.0
                    if sol.step_sizes is not None and sol.step_sizes.size
                    else float("nan")
                ),
                "success": sol.success,
                "status": sol.status,
                "n_steps": sol.n_steps,
                "n_rejected": sol.n_rejected,
                "nfev": sol.nfev,
                "njeval": sol.njeval,
                "n_nonlinear_iters": sol.n_nonlinear_iters,
                "runtime_s": sol.runtime_s,
                "max_abs_error": metrics["max_abs_error"],
                "endpoint_abs_error": metrics["endpoint_abs_error"],
                "max_abs_y": float(np.max(np.abs(sol.y))),
            }
        )

    # Implicit methods at large step sizes h >> 2/lambda.
    for h in [0.05, 0.02, 0.01, 0.002]:
        for name, fn in [
            ("backward_euler", backward_euler),
            ("implicit_trapezoidal", implicit_trapezoidal),
        ]:
            sol = fn(prob.rhs, prob.t_span, prob.y0, h=h, jac=prob.jacobian)
            y_ex = prob.exact_solution(sol.t)
            metrics = compute_error_metrics(sol.y, y_ex)
            rows.append(
                {
                    "method": name,
                    "config": f"h={h} (analytical jac)",
                    "h": h,
                    "h_lambda": h * 1000.0,
                    "success": sol.success,
                    "status": sol.status,
                    "n_steps": sol.n_steps,
                    "n_rejected": sol.n_rejected,
                    "nfev": sol.nfev,
                    "njeval": sol.njeval,
                    "n_nonlinear_iters": sol.n_nonlinear_iters,
                    "runtime_s": sol.runtime_s,
                    "max_abs_error": metrics["max_abs_error"],
                    "endpoint_abs_error": metrics["endpoint_abs_error"],
                    "max_abs_y": float(np.max(np.abs(sol.y))),
                }
            )

    # SciPy stiff reference solvers (Radau, BDF)
    t_eval = np.linspace(0.0, 1.0, 101)
    for sc_method in ["Radau", "BDF"]:
        sol = solve_scipy_reference(
            prob.rhs,
            prob.t_span,
            prob.y0,
            t_eval=t_eval,
            method=sc_method,
            jac=prob.jacobian,
            rtol=1e-6,
            atol=1e-9,
        )
        metrics = compute_error_metrics(sol.y, prob.exact_solution(sol.t))
        rows.append(
            {
                "method": f"scipy_{sc_method}",
                "config": "rtol=1e-6, atol=1e-9",
                "h": float("nan"),
                "h_lambda": float("nan"),
                "success": sol.success,
                "status": sol.status,
                "n_steps": sol.n_steps,
                "n_rejected": 0,
                "nfev": sol.nfev,
                "njeval": sol.njeval,
                "n_nonlinear_iters": 0,
                "runtime_s": sol.runtime_s,
                "max_abs_error": metrics["max_abs_error"],
                "endpoint_abs_error": metrics["endpoint_abs_error"],
                "max_abs_y": float(np.max(np.abs(sol.y))),
            }
        )

    return pd.DataFrame(rows)


def run_robertson_experiments() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Benchmark E (Robertson) on [0, 40] and [0, 1e5], plus eigenvalue spectrum."""
    # --- Part 1: [0, 40] comparison including explicit failure/choking vs implicit ---
    prob_40 = robertson_kinetics(t_span=(0.0, 40.0))
    assert prob_40.invariant is not None
    t_eval_40 = np.concatenate([[0.0], np.geomspace(1e-5, 40.0, 300)])

    ref_40 = solve_scipy_reference(
        prob_40.rhs,
        prob_40.t_span,
        prob_40.y0,
        t_eval=t_eval_40,
        method="Radau",
        jac=prob_40.jacobian,
        rtol=1e-12,
        atol=[1e-14, 1e-18, 1e-14],
    )
    assert ref_40.success

    def _record_rob(sol, ref_y: np.ndarray, label: str) -> dict:
        if sol.success and sol.y.shape == ref_y.shape:
            err = compute_error_metrics(sol.y, ref_y, rel_floor=1e-12)
            cons = conservation_residual(prob_40.invariant(sol.y), 1.0)
            pos = positivity_violation(sol.y)
            max_err = err["max_abs_error"]
            rmse_val = err["rmse"]
            max_drift = cons["max_abs_drift"]
            min_y = pos["min_value"]
            n_neg = pos["num_negative_entries"]
        else:
            max_err = float("nan")
            rmse_val = float("nan")
            max_drift = (
                conservation_residual(prob_40.invariant(sol.y), 1.0)["max_abs_drift"]
                if sol.y.ndim == 2 and sol.y.shape[0] > 0
                else float("nan")
            )
            pos = (
                positivity_violation(sol.y)
                if sol.y.size > 0
                else {"min_value": float("nan"), "num_negative_entries": 0}
            )
            min_y = pos["min_value"]
            n_neg = pos["num_negative_entries"]
        return {
            "method": label,
            "success": sol.success,
            "status": sol.status,
            "n_steps": sol.n_steps,
            "n_rejected": sol.n_rejected,
            "nfev": sol.nfev,
            "njeval": sol.njeval,
            "n_nonlinear_iters": sol.n_nonlinear_iters,
            "runtime_s": sol.runtime_s,
            "max_abs_err_vs_radau_ref": max_err,
            "rmse_vs_radau_ref": rmse_val,
            "max_mass_drift": max_drift,
            "min_species_value": min_y,
            "num_negative_entries": n_neg,
        }

    rows_40: list[dict] = []
    # Explicit RK4 at a moderate fixed step fails (blows up -> nonfinite).
    sol_rk4_fail = rk4(prob_40.rhs, prob_40.t_span, prob_40.y0, h=0.01)
    rows_40.append(_record_rob(sol_rk4_fail, ref_40.y, "rk4_h=0.01"))

    # Explicit adaptive DP54 capped at max_steps=10000 to illustrate stiffness choking.
    sol_dp_choke = dormand_prince_54(
        prob_40.rhs,
        prob_40.t_span,
        prob_40.y0,
        rtol=1e-6,
        atol=[1e-9, 1e-13, 1e-9],
        max_steps=10_000,
    )
    rows_40.append(_record_rob(sol_dp_choke, ref_40.y, "dormand_prince_54_cap10k"))

    # Custom implicit solvers on log-spaced grid with analytical and central-FD Jacobians.
    s_be_ana = backward_euler(
        prob_40.rhs,
        prob_40.t_span,
        prob_40.y0,
        t_grid=t_eval_40,
        jac=prob_40.jacobian,
        newton_tol=1e-13,
    )
    s_be_fd = backward_euler(
        prob_40.rhs,
        prob_40.t_span,
        prob_40.y0,
        t_grid=t_eval_40,
        jac=None,
        fd_method="central",
        newton_tol=1e-13,
    )
    s_tr_ana = implicit_trapezoidal(
        prob_40.rhs,
        prob_40.t_span,
        prob_40.y0,
        t_grid=t_eval_40,
        jac=prob_40.jacobian,
        newton_tol=1e-13,
    )
    s_tr_fd = implicit_trapezoidal(
        prob_40.rhs,
        prob_40.t_span,
        prob_40.y0,
        t_grid=t_eval_40,
        jac=None,
        fd_method="central",
        newton_tol=1e-13,
    )
    rows_40.append(_record_rob(s_be_ana, ref_40.y, "backward_euler_loggrid_ana_jac"))
    rows_40.append(_record_rob(s_be_fd, ref_40.y, "backward_euler_loggrid_fd_jac"))
    rows_40.append(_record_rob(s_tr_ana, ref_40.y, "implicit_trapezoidal_loggrid_ana_jac"))
    rows_40.append(_record_rob(s_tr_fd, ref_40.y, "implicit_trapezoidal_loggrid_fd_jac"))

    # Also test uniform fixed step h = 0.1 on [0, 40] (400 steps)
    s_be_fix = backward_euler(
        prob_40.rhs, prob_40.t_span, prob_40.y0, h=0.1, jac=prob_40.jacobian, newton_tol=1e-13
    )
    ref_40_fix = solve_scipy_reference(
        prob_40.rhs,
        prob_40.t_span,
        prob_40.y0,
        t_eval=s_be_fix.t,
        method="Radau",
        jac=prob_40.jacobian,
        rtol=1e-12,
        atol=[1e-14, 1e-18, 1e-14],
    )
    rows_40.append(_record_rob(s_be_fix, ref_40_fix.y, "backward_euler_h=0.1_ana_jac"))

    # SciPy Radau & BDF at standard tolerances vs tight Radau reference
    for sc_method in ["Radau", "BDF"]:
        sol_sc = solve_scipy_reference(
            prob_40.rhs,
            prob_40.t_span,
            prob_40.y0,
            t_eval=t_eval_40,
            method=sc_method,
            jac=prob_40.jacobian,
            rtol=1e-8,
            atol=[1e-10, 1e-14, 1e-10],
        )
        rows_40.append(_record_rob(sol_sc, ref_40.y, f"scipy_{sc_method}_rtol=1e-8"))

    # --- Part 2: Multi-decade stiff Robertson [0, 1e5] on logarithmic grid ---
    prob_long = robertson_kinetics(t_span=(0.0, 1.0e5))
    t_log = np.concatenate([[0.0], np.geomspace(1e-6, 1.0e5, 600)])
    ref_long = solve_scipy_reference(
        prob_long.rhs,
        prob_long.t_span,
        prob_long.y0,
        t_eval=t_log,
        method="Radau",
        jac=prob_long.jacobian,
        rtol=1e-12,
        atol=[1e-14, 1e-18, 1e-14],
    )
    assert ref_long.success

    rows_long: list[dict] = []
    for label, fn, use_jac in [
        ("backward_euler_ana_jac", backward_euler, True),
        ("backward_euler_fd_jac", backward_euler, False),
        ("implicit_trapezoidal_ana_jac", implicit_trapezoidal, True),
        ("implicit_trapezoidal_fd_jac", implicit_trapezoidal, False),
    ]:
        sol = fn(
            prob_long.rhs,
            prob_long.t_span,
            prob_long.y0,
            t_grid=t_log,
            jac=prob_long.jacobian if use_jac else None,
            newton_tol=1e-13,
            newton_xtol=1e-14,
            newton_max_iter=80,
        )
        rows_long.append(_record_rob(sol, ref_long.y, label))

    for sc_method in ["Radau", "BDF"]:
        sol_sc = solve_scipy_reference(
            prob_long.rhs,
            prob_long.t_span,
            prob_long.y0,
            t_eval=t_log,
            method=sc_method,
            jac=prob_long.jacobian,
            rtol=1e-8,
            atol=[1e-10, 1e-14, 1e-10],
        )
        rows_long.append(_record_rob(sol_sc, ref_long.y, f"scipy_{sc_method}_rtol=1e-8"))

    # --- Part 3: Jacobian eigenvalues & stiffness ratio along the trajectory ---
    sample_times = [0.0, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 40.0, 1e3, 1e4, 1e5]
    eig_rows: list[dict] = []
    for ts in sample_times:
        idx = int(np.argmin(np.abs(t_log - ts)))
        y_pt = ref_long.y[idx]
        eigvals, ratio = robertson_eigenvalues(y_pt)
        eig_rows.append(
            {
                "t_s": float(t_log[idx]),
                "y1": float(y_pt[0]),
                "y2": float(y_pt[1]),
                "y3": float(y_pt[2]),
                "eig_1_real": float(np.real(eigvals[0])),
                "eig_2_real": float(np.real(eigvals[1])),
                "eig_3_real": float(np.real(eigvals[2])),
                "stiffness_ratio": ratio,
            }
        )

    return pd.DataFrame(rows_40), pd.DataFrame(rows_long), pd.DataFrame(eig_rows)
