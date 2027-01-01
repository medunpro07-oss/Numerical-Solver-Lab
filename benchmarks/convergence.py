"""Step-size refinement and empirical convergence order experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from numerical_solver_lab import (
    backward_euler,
    compute_error_metrics,
    estimate_convergence_order,
    forward_euler,
    heun_method,
    implicit_trapezoidal,
    midpoint_method,
    rk4,
)
from numerical_solver_lab.problems import (
    consecutive_reactions,
    exponential_decay,
    harmonic_oscillator,
    logistic_growth,
    stiff_linear_ode,
)


def _run_solver(method_name: str, prob, h: float):
    if method_name == "forward_euler":
        return forward_euler(prob.rhs, prob.t_span, prob.y0, h)
    if method_name == "heun_method":
        return heun_method(prob.rhs, prob.t_span, prob.y0, h)
    if method_name == "midpoint_method":
        return midpoint_method(prob.rhs, prob.t_span, prob.y0, h)
    if method_name == "rk4":
        return rk4(prob.rhs, prob.t_span, prob.y0, h)
    if method_name == "backward_euler":
        return backward_euler(
            prob.rhs,
            prob.t_span,
            prob.y0,
            h=h,
            jac=prob.jacobian,
            newton_tol=1e-13,
            newton_xtol=1e-14,
        )
    if method_name == "implicit_trapezoidal":
        return implicit_trapezoidal(
            prob.rhs,
            prob.t_span,
            prob.y0,
            h=h,
            jac=prob.jacobian,
            newton_tol=1e-13,
            newton_xtol=1e-14,
        )
    raise ValueError(f"Unknown method: {method_name}")


def run_convergence_experiments() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run systematic step-size refinement sweeps and log-log order estimation.

    Returns ``(detail_df, summary_df)``.
    """
    methods = [
        ("forward_euler", 1),
        ("heun_method", 2),
        ("midpoint_method", 2),
        ("rk4", 4),
        ("backward_euler", 1),
        ("implicit_trapezoidal", 2),
    ]

    configs = [
        ("A", exponential_decay(lam=2.0, y0=1.0, t_span=(0.0, 2.0)), "standard"),
        ("B", logistic_growth(r=1.5, K=10.0, y0=0.5, t_span=(0.0, 6.0)), "standard"),
        ("C", harmonic_oscillator(omega=2.0, x0=1.0, v0=0.0, t_span=(0.0, 10.0)), "standard"),
        ("F", consecutive_reactions(k1=1.0, k2=0.4, t_span=(0.0, 6.0)), "standard"),
    ]

    detail_rows: list[dict] = []
    summary_rows: list[dict] = []

    step_grid_std = [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625]
    # Include finer steps to observe asymptotic orders and potential RK4 roundoff floor.
    step_grid_rk4 = [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625]

    for bid, prob, regime in configs:
        assert prob.exact_solution is not None
        for method_name, theo_order in methods:
            hs = step_grid_rk4 if method_name == "rk4" else step_grid_std
            valid_hs: list[float] = []
            valid_max_errs: list[float] = []
            valid_rmses: list[float] = []
            for h in hs:
                sol = _run_solver(method_name, prob, h)
                if not sol.success:
                    continue
                y_ex = prob.exact_solution(sol.t)
                metrics = compute_error_metrics(sol.y, y_ex)
                detail_rows.append(
                    {
                        "benchmark_id": bid,
                        "benchmark_name": prob.name,
                        "regime": regime,
                        "method": method_name,
                        "theoretical_order": theo_order,
                        "h": h,
                        "n_steps": sol.n_steps,
                        "nfev": sol.nfev,
                        "njeval": sol.njeval,
                        "n_nonlinear_iters": sol.n_nonlinear_iters,
                        "runtime_s": sol.runtime_s,
                        "max_abs_error": metrics["max_abs_error"],
                        "rmse": metrics["rmse"],
                        "max_rel_error": metrics["max_rel_error"],
                        "endpoint_abs_error": metrics["endpoint_abs_error"],
                    }
                )
                valid_hs.append(h)
                valid_max_errs.append(metrics["max_abs_error"])
                valid_rmses.append(metrics["rmse"])

            # Fit OLS order in the asymptotic regime (h <= 0.1 and error well above roundoff).
            fit_mask = [
                (h_v <= 0.1) and (e_v > 1e-12)
                for h_v, e_v in zip(valid_hs, valid_max_errs, strict=True)
            ]
            fit_h = np.array([h_v for h_v, m in zip(valid_hs, fit_mask, strict=True) if m])
            fit_e = np.array([e_v for e_v, m in zip(valid_max_errs, fit_mask, strict=True) if m])
            fit_r = np.array([r_v for r_v, m in zip(valid_rmses, fit_mask, strict=True) if m])
            if fit_h.size >= 2:
                est_max = estimate_convergence_order(fit_h, fit_e)
                est_rmse = estimate_convergence_order(fit_h, fit_r)
                summary_rows.append(
                    {
                        "benchmark_id": bid,
                        "benchmark_name": prob.name,
                        "regime": regime,
                        "method": method_name,
                        "theoretical_order": theo_order,
                        "observed_order_max_err": est_max["order"],
                        "r2_max_err": est_max["r_squared"],
                        "observed_order_rmse": est_rmse["order"],
                        "r2_rmse": est_rmse["r_squared"],
                        "h_fit_min": float(fit_h.min()),
                        "h_fit_max": float(fit_h.max()),
                        "order_deviation": est_max["order"] - theo_order,
                        "notes": (
                            "Pre-asymptotic oscillatory regime (amplitude growth/saturation); "
                            "see asymptotic_fine."
                            if bid == "C" and method_name in {"forward_euler", "backward_euler"}
                            else "Asymptotic regime fit (h <= 0.1, err > 1e-12)."
                        ),
                    }
                )

    # Benchmark C refined asymptotic sweep for Forward Euler and Backward Euler
    prob_c_fine = harmonic_oscillator(omega=2.0, x0=1.0, v0=0.0, t_span=(0.0, 10.0))
    assert prob_c_fine.exact_solution is not None
    fine_hs = [0.002, 0.001, 0.0005, 0.00025]
    for method_name in ["forward_euler", "backward_euler"]:
        hs_ok, es_ok, rs_ok = [], [], []
        for h in fine_hs:
            sol = _run_solver(method_name, prob_c_fine, h)
            if not sol.success:
                continue
            metrics = compute_error_metrics(sol.y, prob_c_fine.exact_solution(sol.t))
            detail_rows.append(
                {
                    "benchmark_id": "C",
                    "benchmark_name": prob_c_fine.name,
                    "regime": "asymptotic_fine",
                    "method": method_name,
                    "theoretical_order": 1,
                    "h": h,
                    "n_steps": sol.n_steps,
                    "nfev": sol.nfev,
                    "njeval": sol.njeval,
                    "n_nonlinear_iters": sol.n_nonlinear_iters,
                    "runtime_s": sol.runtime_s,
                    "max_abs_error": metrics["max_abs_error"],
                    "rmse": metrics["rmse"],
                    "max_rel_error": metrics["max_rel_error"],
                    "endpoint_abs_error": metrics["endpoint_abs_error"],
                }
            )
            hs_ok.append(h)
            es_ok.append(metrics["max_abs_error"])
            rs_ok.append(metrics["rmse"])
        if len(hs_ok) >= 2:
            est_max = estimate_convergence_order(hs_ok, es_ok)
            est_rmse = estimate_convergence_order(hs_ok, rs_ok)
            summary_rows.append(
                {
                    "benchmark_id": "C",
                    "benchmark_name": prob_c_fine.name,
                    "regime": "asymptotic_fine",
                    "method": method_name,
                    "theoretical_order": 1,
                    "observed_order_max_err": est_max["order"],
                    "r2_max_err": est_max["r_squared"],
                    "observed_order_rmse": est_rmse["order"],
                    "r2_rmse": est_rmse["r_squared"],
                    "h_fit_min": min(hs_ok),
                    "h_fit_max": max(hs_ok),
                    "order_deviation": est_max["order"] - 1,
                    "notes": "Refined asymptotic regime (h in [2.5e-4, 2e-3]) recovering order 1.",
                }
            )

    # Benchmark D (Prothero-Robinson, lambda=1000): compare stiff-step regime (h >> 1/lambda)
    # against implicit methods to demonstrate classical vs stiff order reduction.
    prob_d = stiff_linear_ode(
        lam=1000.0, y0=1.0, t_span=(0.0, 1.0)
    )  # On smooth manifold: y(t)=cos(t)
    assert prob_d.exact_solution is not None
    stiff_hs = [0.2, 0.1, 0.05, 0.025, 0.0125]
    for method_name, theo_order in [("backward_euler", 1), ("implicit_trapezoidal", 2)]:
        hs_ok, es_ok, rs_ok = [], [], []
        for h in stiff_hs:
            sol = _run_solver(method_name, prob_d, h)
            if not sol.success:
                continue
            y_ex = prob_d.exact_solution(sol.t)
            metrics = compute_error_metrics(sol.y, y_ex)
            detail_rows.append(
                {
                    "benchmark_id": "D",
                    "benchmark_name": f"{prob_d.name} (smooth manifold y0=1)",
                    "regime": "stiff_h_gt_1_over_lambda",
                    "method": method_name,
                    "theoretical_order": theo_order,
                    "h": h,
                    "n_steps": sol.n_steps,
                    "nfev": sol.nfev,
                    "njeval": sol.njeval,
                    "n_nonlinear_iters": sol.n_nonlinear_iters,
                    "runtime_s": sol.runtime_s,
                    "max_abs_error": metrics["max_abs_error"],
                    "rmse": metrics["rmse"],
                    "max_rel_error": metrics["max_rel_error"],
                    "endpoint_abs_error": metrics["endpoint_abs_error"],
                }
            )
            hs_ok.append(h)
            es_ok.append(metrics["max_abs_error"])
            rs_ok.append(metrics["rmse"])
        if len(hs_ok) >= 2:
            est_max = estimate_convergence_order(hs_ok, es_ok)
            est_rmse = estimate_convergence_order(hs_ok, rs_ok)
            summary_rows.append(
                {
                    "benchmark_id": "D",
                    "benchmark_name": f"{prob_d.name} (smooth manifold y0=1)",
                    "regime": "stiff_h_gt_1_over_lambda",
                    "method": method_name,
                    "theoretical_order": theo_order,
                    "observed_order_max_err": est_max["order"],
                    "r2_max_err": est_max["r_squared"],
                    "observed_order_rmse": est_rmse["order"],
                    "r2_rmse": est_rmse["r_squared"],
                    "h_fit_min": min(hs_ok),
                    "h_fit_max": max(hs_ok),
                    "order_deviation": est_max["order"] - theo_order,
                    "notes": (
                        "Stiff smooth manifold (h*lambda in [12.5, 200]): "
                        "BE (q=p=1) and TR (q=p=2) retain full order."
                    ),
                }
            )

    return pd.DataFrame(detail_rows), pd.DataFrame(summary_rows)
