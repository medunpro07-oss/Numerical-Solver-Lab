"""Generate publication-quality PNG and SVG figures from reproducible experiments."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from numerical_solver_lab import (  # noqa: E402
    absolute_error,
    backward_euler,
    compute_stability_region,
    dormand_prince_54,
    forward_euler,
    heun_method,
    implicit_trapezoidal,
    midpoint_method,
    rk4,
    solve_scipy_reference,
)
from numerical_solver_lab.problems import (  # noqa: E402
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

FIG_DIR = ROOT / "results" / "figures"
TABLES_DIR = ROOT / "results" / "tables"

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "forward_euler": "#D55E00",
    "heun_method": "#E69F00",
    "midpoint_method": "#CC79A7",
    "rk4": "#0072B2",
    "dormand_prince_54": "#009E73",
    "backward_euler": "#56B4E9",
    "implicit_trapezoidal": "#332288",
    "scipy_RK45": "#777777",
    "scipy_Radau": "#111111",
}

LABELS = {
    "forward_euler": "Forward Euler (p=1)",
    "heun_method": "Heun's Method (p=2)",
    "midpoint_method": "Midpoint (p=2)",
    "rk4": "Classical RK4 (p=4)",
    "dormand_prince_54": "Dormand-Prince 5(4)",
    "backward_euler": "Backward Euler (p=1)",
    "implicit_trapezoidal": "Implicit Trapezoidal (p=2)",
    "scipy_RK45": "SciPy RK45 (ref)",
    "scipy_Radau": "SciPy Radau (ref)",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.svg")
    plt.close(fig)


def fig01_solutions_analytical_comparison() -> None:
    """Compare numerical vs exact analytical solutions on Benchmarks A, B, C, and F."""
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
    fig.suptitle(
        "Figure 1: Numerical vs. Analytical Solutions Across Non-Stiff Benchmarks",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )

    # Panel A: Exponential Decay
    prob_a = exponential_decay(lam=2.0, y0=1.0, t_span=(0.0, 3.0))
    t_fine = np.linspace(0.0, 3.0, 300)
    s_fe = forward_euler(prob_a.rhs, prob_a.t_span, prob_a.y0, 0.2)
    s_rk = rk4(prob_a.rhs, prob_a.t_span, prob_a.y0, 0.2)
    s_be = backward_euler(prob_a.rhs, prob_a.t_span, prob_a.y0, h=0.2, jac=prob_a.jacobian)
    ax = axes[0, 0]
    ax.plot(t_fine, prob_a.exact_solution(t_fine), "k-", lw=1.8, label="Exact analytical")
    ax.plot(
        s_fe.t,
        s_fe.y,
        "o--",
        color=PALETTE["forward_euler"],
        ms=4,
        lw=1.0,
        label="Forward Euler (h=0.2)",
    )
    ax.plot(
        s_be.t,
        s_be.y,
        "s:",
        color=PALETTE["backward_euler"],
        ms=3.5,
        lw=1.0,
        label="Backward Euler (h=0.2)",
    )
    ax.plot(s_rk.t, s_rk.y, "^", color=PALETTE["rk4"], ms=4, label="RK4 (h=0.2)")
    ax.set_title("(A) Exponential Decay (λ = 2 s⁻¹)")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Concentration y (mol/L)")
    ax.legend(frameon=True)

    # Panel B: Logistic Growth
    prob_b = logistic_growth(r=1.5, K=10.0, y0=0.5, t_span=(0.0, 8.0))
    t_fine = np.linspace(0.0, 8.0, 300)
    s_fe = forward_euler(prob_b.rhs, prob_b.t_span, prob_b.y0, 0.4)
    s_hn = heun_method(prob_b.rhs, prob_b.t_span, prob_b.y0, 0.4)
    s_dp = dormand_prince_54(prob_b.rhs, prob_b.t_span, prob_b.y0, rtol=1e-7, atol=1e-10)
    ax = axes[0, 1]
    ax.plot(t_fine, prob_b.exact_solution(t_fine), "k-", lw=1.8, label="Exact analytical")
    ax.plot(
        s_fe.t,
        s_fe.y,
        "o--",
        color=PALETTE["forward_euler"],
        ms=3.5,
        lw=1.0,
        label="Forward Euler (h=0.4)",
    )
    ax.plot(
        s_hn.t, s_hn.y, "d:", color=PALETTE["heun_method"], ms=3.5, lw=1.0, label="Heun (h=0.4)"
    )
    ax.plot(s_dp.t, s_dp.y, "x", color=PALETTE["dormand_prince_54"], ms=5, label="DP5(4) adaptive")
    ax.axhline(10.0, color="#888888", ls="--", lw=0.8, label="Carrying capacity K = 10 g/L")
    ax.set_title("(B) Logistic Growth (r = 1.5 h⁻¹, K = 10 g/L)")
    ax.set_xlabel("Time t (h)")
    ax.set_ylabel("Biomass y (g/L)")
    ax.legend(frameon=True, loc="lower right")

    # Panel C: Harmonic Oscillator position x(t)
    prob_c = harmonic_oscillator(omega=2.0, x0=1.0, v0=0.0, t_span=(0.0, 12.0))
    t_fine = np.linspace(0.0, 12.0, 500)
    y_ex_c = prob_c.exact_solution(t_fine)
    s_tr = implicit_trapezoidal(prob_c.rhs, prob_c.t_span, prob_c.y0, h=0.2, jac=prob_c.jacobian)
    s_rk = rk4(prob_c.rhs, prob_c.t_span, prob_c.y0, 0.2)
    ax = axes[1, 0]
    ax.plot(t_fine, y_ex_c[:, 0], "k-", lw=1.6, label="Exact x(t)")
    ax.plot(
        s_tr.t,
        s_tr.y[:, 0],
        "--",
        color=PALETTE["implicit_trapezoidal"],
        lw=1.2,
        label="Implicit Trapezoidal (h=0.2)",
    )
    ax.plot(s_rk.t, s_rk.y[:, 0], "o", color=PALETTE["rk4"], ms=2.5, alpha=0.8, label="RK4 (h=0.2)")
    ax.set_title("(C) Harmonic Oscillator (ω = 2 rad/s)")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Displacement x (m)")
    ax.set_ylim(-1.15, 1.52)
    ax.legend(frameon=True, loc="upper center", ncol=3, fontsize=7.2)

    # Panel D: Consecutive Reactions A -> B -> C
    prob_f = consecutive_reactions(k1=1.0, k2=0.4, t_span=(0.0, 10.0))
    t_fine = np.linspace(0.0, 10.0, 300)
    y_ex_f = prob_f.exact_solution(t_fine)
    s_rk = rk4(prob_f.rhs, prob_f.t_span, prob_f.y0, 0.5)
    ax = axes[1, 1]
    colors_sp = ["#0072B2", "#E69F00", "#009E73"]
    names_sp = ["C_A (exact)", "C_B (exact)", "C_C (exact)"]
    for i in range(3):
        ax.plot(t_fine, y_ex_f[:, i], "-", color=colors_sp[i], lw=1.8, label=names_sp[i])
        ax.plot(
            s_rk.t,
            s_rk.y[:, i],
            "o",
            color=colors_sp[i],
            ms=4,
            mfc="white",
            label=f"RK4 (h=0.5) sp. {['A', 'B', 'C'][i]}",
        )
    ax.set_title("(F) Consecutive Reactions A → B → C (k₁ = 1.0, k₂ = 0.4 min⁻¹)")
    ax.set_xlabel("Time t (min)")
    ax.set_ylabel("Concentration (mol/L)")
    ax.legend(frameon=True, ncol=2, fontsize=7.3)

    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.text(
        0.5,
        0.004,
        (
            "Caption: Fixed-step and adaptive custom solvers agree with exact analytical solutions "
            "across scalar and vector benchmarks (A, B, C, F)."
        ),
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    _save(fig, "fig01_solutions_analytical_comparison")


def fig02_error_vs_time() -> None:
    """Plot pointwise absolute error vs time on Benchmark B and Benchmark F."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    fig.suptitle(
        "Figure 2: Pointwise Absolute Error Evolution Over Time",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )

    prob_b = logistic_growth(r=1.5, K=10.0, y0=0.5, t_span=(0.0, 8.0))
    prob_f = consecutive_reactions(k1=1.0, k2=0.4, t_span=(0.0, 10.0))
    h = 0.05

    for ax, prob, xlabel, title in [
        (axes[0], prob_b, "Time t (h)", "(B) Logistic Growth (h = 0.05 h)"),
        (axes[1], prob_f, "Time t (min)", "(F) Consecutive Reactions A → B → C (h = 0.05 min)"),
    ]:
        for name, fn in [
            ("forward_euler", lambda p=prob: forward_euler(p.rhs, p.t_span, p.y0, h)),
            (
                "backward_euler",
                lambda p=prob: backward_euler(
                    p.rhs, p.t_span, p.y0, h=h, jac=p.jacobian, newton_tol=1e-13
                ),
            ),
            ("heun_method", lambda p=prob: heun_method(p.rhs, p.t_span, p.y0, h)),
            ("midpoint_method", lambda p=prob: midpoint_method(p.rhs, p.t_span, p.y0, h)),
            (
                "implicit_trapezoidal",
                lambda p=prob: implicit_trapezoidal(
                    p.rhs, p.t_span, p.y0, h=h, jac=p.jacobian, newton_tol=1e-13
                ),
            ),
            ("rk4", lambda p=prob: rk4(p.rhs, p.t_span, p.y0, h)),
        ]:
            sol = fn()
            err = absolute_error(sol.y, prob.exact_solution(sol.t))
            if err.ndim == 2:
                err = np.max(err, axis=1)
            # Replace exact zeros (at t=0) with NaN for clean log-scale plotting.
            err_plot = np.where(err > 0.0, err, np.nan)
            ax.semilogy(sol.t, err_plot, color=PALETTE[name], lw=1.5, label=LABELS[name])
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Max pointwise absolute error (units of y)")
        ax.grid(True, which="both", alpha=0.25)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=7.8,
        bbox_to_anchor=(0.5, 0.055),
    )
    fig.tight_layout(rect=[0, 0.14, 1, 0.96])
    fig.text(
        0.5,
        0.012,
        (
            "Caption: Error peaks during the maximum-curvature logistic inflection (~t = 2 h) "
            "and fast initial A→B transient, then decays for dissipative modes."
        ),
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    _save(fig, "fig02_error_vs_time")


def fig03_convergence_loglog() -> None:
    """Plot log-log step-size refinement convergence curves from convergence_detail.csv."""
    detail = pd.read_csv(TABLES_DIR / "convergence_detail.csv")
    orders = pd.read_csv(TABLES_DIR / "convergence_orders.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0))
    fig.suptitle(
        "Figure 3: Log-Log Step-Size Refinement and Observed Convergence Orders",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )

    panels = [
        (axes[0, 0], "A", "standard", "(A) Exponential Decay (Non-Stiff)"),
        (axes[0, 1], "B", "standard", "(B) Logistic Growth (Non-Stiff)"),
        (axes[1, 0], "C", "standard", "(C) Harmonic Oscillator (Non-Stiff)"),
        (axes[1, 1], "F", "standard", "(F) Consecutive Reactions A → B → C"),
    ]
    markers = {
        "forward_euler": "o",
        "backward_euler": "s",
        "heun_method": "^",
        "midpoint_method": "v",
        "implicit_trapezoidal": "D",
        "rk4": "P",
    }

    for ax, bid, regime, title in panels:
        sub = detail[(detail["benchmark_id"] == bid) & (detail["regime"] == regime)]
        ord_sub = orders[(orders["benchmark_id"] == bid) & (orders["regime"] == regime)]
        fine_sub = detail[(detail["benchmark_id"] == bid) & (detail["regime"] == "asymptotic_fine")]
        fine_ord = orders[(orders["benchmark_id"] == bid) & (orders["regime"] == "asymptotic_fine")]
        for method in [
            "forward_euler",
            "backward_euler",
            "heun_method",
            "midpoint_method",
            "implicit_trapezoidal",
            "rk4",
        ]:
            m_df = sub[sub["method"] == method].sort_values("h")
            if m_df.empty:
                continue
            o_row = ord_sub[ord_sub["method"] == method]
            f_df = fine_sub[fine_sub["method"] == method].sort_values("h")
            f_row = fine_ord[fine_ord["method"] == method]
            if not f_df.empty and not f_row.empty and not o_row.empty:
                slope_txt = (
                    f" (pre {o_row['observed_order_max_err'].iloc[0]:.2f}"
                    f" → fine {f_row['observed_order_max_err'].iloc[0]:.2f})"
                )
                combined_h = np.concatenate([f_df["h"].to_numpy(), m_df["h"].to_numpy()])
                combined_e = np.concatenate(
                    [f_df["max_abs_error"].to_numpy(), m_df["max_abs_error"].to_numpy()]
                )
            else:
                slope_txt = (
                    f" (obs. {o_row['observed_order_max_err'].iloc[0]:.2f})"
                    if not o_row.empty
                    else ""
                )
                combined_h = m_df["h"].to_numpy()
                combined_e = m_df["max_abs_error"].to_numpy()
            ax.loglog(
                combined_h,
                combined_e,
                marker=markers[method],
                color=PALETTE[method],
                lw=1.5,
                ms=4.5,
                label=f"{LABELS[method]}{slope_txt}",
            )

        # Reference guide slopes O(h), O(h^2), O(h^4)
        h_ref = np.array([0.0005, 0.08]) if bid == "C" else np.array([0.008, 0.08])
        ax.loglog(h_ref, 0.4 * h_ref, "k:", lw=0.8, alpha=0.5)
        h_ref_hi = np.array([0.008, 0.08])
        ax.loglog(h_ref_hi, 0.08 * h_ref_hi**2, "k--", lw=0.8, alpha=0.5)
        ax.loglog(h_ref_hi, 0.02 * h_ref_hi**4, "k-.", lw=0.8, alpha=0.5)
        ax.set_title(title)
        ax.set_xlabel("Step size h")
        ax.set_ylabel("Max absolute error")
        ax.grid(True, which="both", alpha=0.22)
        ax.legend(frameon=True, fontsize=6.5 if bid == "C" else 6.9, loc="lower right")

    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.text(
        0.5,
        0.006,
        (
            "Caption: Empirical OLS slopes match theoretical orders p = 1, 2, 4. On (C), FE/BE "
            "extend to h = 2.5×10⁻⁴ to show recovery of slope 1 from pre-asymptotic curvature."
        ),
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    _save(fig, "fig03_convergence_loglog")


def fig04_stability_regions() -> None:
    """Plot absolute stability regions |R(z)| <= 1 in the complex z = h*lambda plane."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    fig.suptitle(
        "Figure 4: Absolute Stability Regions in the Complex Plane (|R(hλ)| ≤ 1)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )

    # Panel 1: Explicit methods (bounded regions)
    ax = axes[0]
    for method, ls in [
        ("forward_euler", "-"),
        ("heun_method", "--"),
        ("rk4", "-"),
        ("dormand_prince_54", ":"),
    ]:
        xx, yy, mag = compute_stability_region(method, (-4.2, 1.2), (-3.8, 3.8), resolution=420)
        ax.contourf(xx, yy, mag, levels=[0.0, 1.0], colors=[PALETTE[method]], alpha=0.14)
        cs = ax.contour(
            xx, yy, mag, levels=[1.0], colors=[PALETTE[method]], linewidths=1.8, linestyles=[ls]
        )
        cs.collections if hasattr(cs, "collections") else None
        ax.plot([], [], color=PALETTE[method], lw=2.0, ls=ls, label=LABELS[method])
    ax.axhline(0, color="#333333", lw=0.7)
    ax.axvline(0, color="#333333", lw=0.7)
    ax.set_aspect("equal")
    ax.set_xlim(-4.2, 1.2)
    ax.set_ylim(-3.8, 3.8)
    ax.set_title("Explicit Methods (Bounded Stability)")
    ax.set_xlabel("Re(z) = Re(hλ)")
    ax.set_ylabel("Im(z) = Im(hλ)")
    ax.legend(frameon=True, loc="upper left", fontsize=7.8)

    # Panel 2: Implicit methods (A-stable left half-plane)
    ax = axes[1]
    xx, yy, mag_be = compute_stability_region(
        "backward_euler", (-4.0, 4.0), (-3.5, 3.5), resolution=360
    )
    _, _, mag_tr = compute_stability_region(
        "implicit_trapezoidal", (-4.0, 4.0), (-3.5, 3.5), resolution=360
    )
    ax.contourf(
        xx, yy, mag_tr, levels=[0.0, 1.0], colors=[PALETTE["implicit_trapezoidal"]], alpha=0.16
    )
    ax.contourf(xx, yy, mag_be, levels=[0.0, 1.0], colors=[PALETTE["backward_euler"]], alpha=0.16)
    ax.contour(
        xx, yy, mag_tr, levels=[1.0], colors=[PALETTE["implicit_trapezoidal"]], linewidths=2.0
    )
    ax.contour(
        xx,
        yy,
        mag_be,
        levels=[1.0],
        colors=[PALETTE["backward_euler"]],
        linewidths=1.8,
        linestyles="--",
    )
    ax.plot(
        [],
        [],
        color=PALETTE["backward_euler"],
        lw=2.0,
        ls="--",
        label="Backward Euler (A- & L-stable; |R|≤1 outside circle)",
    )
    ax.plot(
        [],
        [],
        color=PALETTE["implicit_trapezoidal"],
        lw=2.0,
        label="Implicit Trapezoidal (A-stable; entire Re(z)≤0)",
    )
    ax.axhline(0, color="#333333", lw=0.7)
    ax.axvline(0, color="#333333", lw=0.7)
    ax.set_aspect("equal")
    ax.set_xlim(-4.0, 4.0)
    ax.set_ylim(-3.5, 3.5)
    ax.set_title("Implicit Methods (Unbounded Left Half-Plane)")
    ax.set_xlabel("Re(z) = Re(hλ)")
    ax.set_ylabel("Im(z) = Im(hλ)")
    ax.legend(frameon=True, loc="upper right", fontsize=7.2)

    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.text(
        0.5,
        0.01,
        (
            "Caption: Note Heun and Midpoint share identical R(z) = 1 + z + z²/2. Backward Euler "
            "is stable everywhere outside |z - 1| < 1 (and R(z)→0 as Re(z)→−∞)."
        ),
        ha="center",
        fontsize=8.1,
        color="#444444",
    )
    _save(fig, "fig04_stability_regions")


def fig05_work_precision_runtime() -> None:
    """Plot work-precision diagrams: runtime vs accuracy and nfev vs accuracy (Benchmark F)."""
    df = pd.read_csv(TABLES_DIR / "work_precision.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    fig.suptitle(
        "Figure 5: Work-Precision Efficiency on Consecutive Reactions (Benchmark F)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )

    order_methods = [
        "forward_euler",
        "heun_method",
        "midpoint_method",
        "rk4",
        "backward_euler",
        "implicit_trapezoidal",
        "dormand_prince_54",
        "scipy_RK45",
    ]
    markers = ["o", "^", "v", "P", "s", "D", "*", "X"]

    for m, mk in zip(order_methods, markers, strict=True):
        sub = df[df["method"] == m].sort_values("max_abs_error")
        if sub.empty:
            continue
        ls = "--" if m == "scipy_RK45" else "-"
        axes[0].loglog(
            sub["max_abs_error"],
            sub["median_runtime_s"] * 1e3,
            marker=mk,
            ls=ls,
            color=PALETTE[m],
            lw=1.5,
            ms=6,
            label=LABELS[m],
        )
        axes[1].loglog(
            sub["max_abs_error"],
            sub["nfev"],
            marker=mk,
            ls=ls,
            color=PALETTE[m],
            lw=1.5,
            ms=6,
            label=LABELS[m],
        )

    axes[0].set_title("Wall-Clock Runtime vs. Accuracy")
    axes[0].set_xlabel("Max absolute error (mol/L)")
    axes[0].set_ylabel("Median runtime (ms, 7 repeats)")
    axes[0].invert_xaxis()
    axes[0].grid(True, which="both", alpha=0.25)

    axes[1].set_title("Function Evaluations vs. Accuracy")
    axes[1].set_xlabel("Max absolute error (mol/L)")
    axes[1].set_ylabel("RHS evaluations (nfev)")
    axes[1].invert_xaxis()
    axes[1].grid(True, which="both", alpha=0.25)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        fontsize=7.6,
        bbox_to_anchor=(0.5, 0.055),
    )
    fig.tight_layout(rect=[0, 0.14, 1, 0.96])
    fig.text(
        0.5,
        0.012,
        (
            "Caption: Lower-right is better (high accuracy at low cost). Higher-order RK4 and "
            "adaptive DP5(4) achieve orders-of-magnitude fewer evaluations on smooth non-stiff "
            "ODEs."
        ),
        ha="center",
        fontsize=8.1,
        color="#444444",
    )
    _save(fig, "fig05_work_precision_runtime")


def fig06_stiff_explicit_vs_implicit() -> None:
    """Visualize explicit instability vs implicit L/A-stability on Benchmark D (lambda=1000)."""
    prob = stiff_linear_ode(lam=1000.0, y0=2.0, t_span=(0.0, 1.0))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    fig.suptitle(
        "Figure 6: Explicit Instability vs. Implicit Stability on Stiff Linear ODE (λ = 1000)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )

    # Panel A: Early-time blow-up vs stability (t in [0, 0.035])
    ax = axes[0]
    t_fine = np.linspace(0.0, 0.035, 400)
    ax.plot(t_fine, prob.exact_solution(t_fine), "k-", lw=2.0, label="Exact analytical")
    s_fe_ok = forward_euler(prob.rhs, (0.0, 0.035), prob.y0, 0.0019)
    s_fe_bad = forward_euler(prob.rhs, (0.0, 0.035), prob.y0, 0.0021)
    ax.plot(
        s_fe_ok.t,
        s_fe_ok.y,
        "o-",
        color=PALETTE["dormand_prince_54"],
        ms=3,
        lw=1.1,
        label="Forward Euler h=0.0019 (hλ=1.9)",
    )
    ax.plot(
        s_fe_bad.t,
        s_fe_bad.y,
        "s--",
        color=PALETTE["forward_euler"],
        ms=3,
        lw=1.2,
        label="Forward Euler h=0.0021 (hλ=2.1, unstable)",
    )
    ax.set_ylim(-2.5, 4.5)
    ax.set_title("Explicit Stability Threshold (h_crit = 2/λ = 0.002 s)")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("State y(t)")
    ax.legend(frameon=True, fontsize=7.6, loc="lower left")

    # Panel B: Implicit L-stability (BE) vs A-stability (Trapezoidal) at h = 0.02 (hλ = 20)
    ax = axes[1]
    t_fine_full = np.linspace(0.0, 0.4, 500)
    s_be = backward_euler(prob.rhs, (0.0, 0.4), prob.y0, h=0.02, jac=prob.jacobian)
    s_tr = implicit_trapezoidal(prob.rhs, (0.0, 0.4), prob.y0, h=0.02, jac=prob.jacobian)
    ax.plot(t_fine_full, prob.exact_solution(t_fine_full), "k-", lw=2.0, label="Exact analytical")
    ax.plot(
        s_be.t,
        s_be.y,
        "s-",
        color=PALETTE["backward_euler"],
        ms=4,
        lw=1.4,
        label="Backward Euler h=0.02 (L-stable)",
    )
    ax.plot(
        s_tr.t,
        s_tr.y,
        "D--",
        color=PALETTE["implicit_trapezoidal"],
        ms=3.5,
        lw=1.2,
        label="Implicit Trapezoidal h=0.02 (A-stable)",
    )
    ax.set_title("Large-Step Implicit Integration (h = 0.02 s, hλ = 20)")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("State y(t)")
    ax.legend(frameon=True, fontsize=7.6, loc="upper right")

    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.text(
        0.5,
        0.01,
        (
            "Caption: Forward Euler blows up for h > 2/λ. Both implicit solvers stay bounded "
            "at hλ = 20; Trapezoidal rings with R(-20) ≈ -0.82 while L-stable Backward Euler "
            "damps immediately."
        ),
        ha="center",
        fontsize=8.0,
        color="#444444",
    )
    _save(fig, "fig06_stiff_explicit_vs_implicit")


def fig07_harmonic_oscillator_phase_energy() -> None:
    """Plot phase portrait, energy drift, and phase error for Benchmark C."""
    prob = harmonic_oscillator(omega=2.0, x0=1.0, v0=0.0, t_span=(0.0, 60.0))
    h = 0.08
    e0 = float(prob.invariant(np.array([prob.y0]))[0])
    s_fe = forward_euler(prob.rhs, prob.t_span, prob.y0, h)
    s_be = backward_euler(prob.rhs, prob.t_span, prob.y0, h=h, jac=prob.jacobian, newton_tol=1e-13)
    s_rk = rk4(prob.rhs, prob.t_span, prob.y0, h)
    s_tr = implicit_trapezoidal(
        prob.rhs, prob.t_span, prob.y0, h=h, jac=prob.jacobian, newton_tol=1e-13, newton_xtol=1e-14
    )
    theta = np.linspace(0, 2 * np.pi, 300)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    fig.suptitle(
        "Figure 7: Harmonic Oscillator Phase Portrait, Energy Drift, and Phase Error "
        "(ω = 2 rad/s, h = 0.08 s)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )

    # Panel 1: Phase portrait (limit to first 12 s for clarity of spirals)
    ax = axes[0]
    mask = s_fe.t <= 12.0
    ax.plot(np.cos(theta), 2.0 * np.sin(theta), "k-", lw=1.6, label="Exact ellipse")
    ax.plot(
        s_fe.y[mask, 0],
        s_fe.y[mask, 1],
        color=PALETTE["forward_euler"],
        lw=1.2,
        alpha=0.85,
        label="Forward Euler (spirals out)",
    )
    ax.plot(
        s_be.y[mask, 0],
        s_be.y[mask, 1],
        color=PALETTE["backward_euler"],
        lw=1.2,
        alpha=0.85,
        label="Backward Euler (spirals in)",
    )
    ax.plot(
        s_tr.y[mask, 0],
        s_tr.y[mask, 1],
        "--",
        color=PALETTE["implicit_trapezoidal"],
        lw=1.3,
        label="Implicit Trapezoidal",
    )
    ax.set_title("Phase Portrait (t ≤ 12 s)")
    ax.set_xlabel("Displacement x (m)")
    ax.set_ylabel("Velocity v (m/s)")
    ax.legend(frameon=True, fontsize=7.0, loc="upper right")

    # Panel 2: Relative energy drift |E(t) - E0| / E0
    ax = axes[1]
    for name, sol in [
        ("forward_euler", s_fe),
        ("backward_euler", s_be),
        ("rk4", s_rk),
        ("implicit_trapezoidal", s_tr),
    ]:
        drift = np.abs(prob.invariant(sol.y) - e0) / e0
        drift_p = np.where(drift > 0, drift, 1e-16)
        ax.semilogy(sol.t, drift_p, color=PALETTE[name], lw=1.5, label=LABELS[name])
    ax.set_title("Relative Mechanical Energy Drift")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("|E(t) − E₀| / E₀")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, fontsize=7.1, loc="lower right")

    # Panel 3: Cumulative phase error (rad)
    ax = axes[2]
    for name, sol in [
        ("rk4", s_rk),
        ("implicit_trapezoidal", s_tr),
        ("forward_euler", s_fe),
        ("backward_euler", s_be),
    ]:
        pe = harmonic_phase_error(sol.t, sol.y, omega=2.0, x0=1.0, v0=0.0)
        ax.plot(sol.t, pe, color=PALETTE[name], lw=1.4, label=LABELS[name])
    ax.set_title("Unwrapped Phase Error")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("θ_num(t) − θ_exact(t) (rad)")
    ax.legend(frameon=True, fontsize=7.1, loc="best")

    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.text(
        0.5,
        0.01,
        (
            "Caption: Forward Euler injects artificial energy (|R(iωh)| > 1), Backward Euler "
            "dissipates energy, RK4 slowly decays, and Implicit Trapezoidal conserves quadratic "
            "energy near machine precision despite phase lag."
        ),
        ha="center",
        fontsize=7.9,
        color="#444444",
    )
    _save(fig, "fig07_harmonic_oscillator_phase_energy")


def fig08_robertson_dynamics() -> None:
    """Plot Robertson chemical kinetics species dynamics across [1e-5, 1e5] s."""
    prob = robertson_kinetics(t_span=(0.0, 1.0e5))
    t_log = np.concatenate([[0.0], np.geomspace(1e-6, 1.0e5, 600)])
    s_tr = implicit_trapezoidal(
        prob.rhs,
        prob.t_span,
        prob.y0,
        t_grid=t_log,
        jac=prob.jacobian,
        newton_tol=1e-13,
        newton_xtol=1e-14,
    )
    s_be = backward_euler(
        prob.rhs,
        prob.t_span,
        prob.y0,
        t_grid=t_log,
        jac=prob.jacobian,
        newton_tol=1e-13,
        newton_xtol=1e-14,
    )
    ref = solve_scipy_reference(
        prob.rhs,
        prob.t_span,
        prob.y0,
        t_eval=t_log,
        method="Radau",
        jac=prob.jacobian,
        rtol=1e-12,
        atol=[1e-14, 1e-18, 1e-14],
    )
    eig_df = pd.read_csv(TABLES_DIR / "robertson_eigenvalues.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))
    fig.suptitle(
        "Figure 8: Robertson Stiff Chemical Kinetics Over 11 Decades (0 ≤ t ≤ 10⁵ s)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )

    t_pos = t_log[1:]
    # Panel 1: y1 and y3
    ax = axes[0]
    ax.semilogx(t_pos, ref.y[1:, 0], "k-", lw=2.0, label="y₁ (SciPy Radau ref)")
    ax.semilogx(t_pos, ref.y[1:, 2], "k--", lw=1.8, label="y₃ (SciPy Radau ref)")
    ax.semilogx(
        t_pos[::12],
        s_tr.y[1::12, 0],
        "o",
        color=PALETTE["implicit_trapezoidal"],
        ms=3.5,
        mfc="white",
        label="y₁ (Impl. Trap.)",
    )
    ax.semilogx(
        t_pos[::12],
        s_tr.y[1::12, 2],
        "s",
        color=PALETTE["dormand_prince_54"],
        ms=3.2,
        mfc="white",
        label="y₃ (Impl. Trap.)",
    )
    ax.set_title("Major Species (y₁, y₃)")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Concentration (dimensionless)")
    ax.legend(frameon=True, fontsize=7.4)

    # Panel 2: Trace intermediate y2 (multiplied by 1e4 for classic Robertson plot)
    ax = axes[1]
    ax.semilogx(t_pos, ref.y[1:, 1] * 1e4, "k-", lw=2.0, label="SciPy Radau (ref)")
    ax.semilogx(
        t_pos,
        s_tr.y[1:, 1] * 1e4,
        "--",
        color=PALETTE["implicit_trapezoidal"],
        lw=1.6,
        label="Implicit Trapezoidal",
    )
    ax.semilogx(
        t_pos,
        s_be.y[1:, 1] * 1e4,
        ":",
        color=PALETTE["backward_euler"],
        lw=1.8,
        label="Backward Euler",
    )
    ax.set_title("Trace Intermediate Species (10⁴ × y₂)")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("10⁴ × y₂ (dimensionless)")
    ax.legend(frameon=True, fontsize=7.5)

    # Panel 3: Jacobian stiffness ratio & mass conservation drift
    ax = axes[2]
    ed = eig_df[eig_df["t_s"] > 0]
    ax.loglog(
        ed["t_s"],
        ed["stiffness_ratio"],
        "o-",
        color=PALETTE["forward_euler"],
        lw=1.7,
        ms=5,
        label="Stiffness ratio |λ_max|/|λ_min,nz|",
    )
    ax.set_title("Local Stiffness Ratio Along Trajectory")
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Stiffness ratio (dimensionless)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True, fontsize=7.4, loc="lower right")

    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.text(
        0.5,
        0.01,
        (
            "Caption: Custom implicit solvers on a 600-point logarithmic grid track SciPy Radau "
            "across 11 decades while conserving y₁+y₂+y₃ = 1. Local stiffness reaches ~5.4×10⁸ "
            "at t = 10⁵ s."
        ),
        ha="center",
        fontsize=7.9,
        color="#444444",
    )
    _save(fig, "fig08_robertson_dynamics")


def fig09_monod_bioreactor() -> None:
    """Plot Monod batch bioreactor biomass/substrate trajectories, stoichiometry, and step sizes."""
    prob = monod_batch_bioreactor()
    p = prob.parameters
    sol = dormand_prince_54(prob.rhs, prob.t_span, prob.y0, rtol=1e-8, atol=1e-11)
    ref = solve_scipy_reference(
        prob.rhs, prob.t_span, prob.y0, t_eval=sol.t, method="DOP853", rtol=1e-13, atol=1e-15
    )

    s_curve = np.geomspace(1e-3, p["S0"], 200)
    t_curve = monod_implicit_time(
        s_curve, mu_max=p["mu_max"], K_s=p["K_s"], Y_xs=p["Y_xs"], X0=p["X0"], S0=p["S0"]
    )
    m0 = p["X0"] + p["Y_xs"] * p["S0"]
    x_curve = m0 - p["Y_xs"] * s_curve

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    fig.suptitle(
        "Figure 9: Monod Batch Bioreactor Model (Illustrative Textbook Parameters)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )

    # Panel 1: Biomass X and Substrate S
    ax = axes[0]
    ax.plot(
        t_curve,
        x_curve,
        "-",
        color=PALETTE["dormand_prince_54"],
        lw=1.9,
        label="Biomass X (implicit exact)",
    )
    ax.plot(
        t_curve, s_curve, "-", color=PALETTE["rk4"], lw=1.9, label="Substrate S (implicit exact)"
    )
    ax.plot(
        sol.t[::6],
        sol.y[::6, 0],
        "o",
        color=PALETTE["dormand_prince_54"],
        ms=3.5,
        mfc="white",
        label="X (DP5(4))",
    )
    ax.plot(
        sol.t[::6],
        sol.y[::6, 1],
        "s",
        color=PALETTE["rk4"],
        ms=3.5,
        mfc="white",
        label="S (DP5(4))",
    )
    ax.set_title("Biomass & Substrate Trajectories")
    ax.set_xlabel("Time t (h)")
    ax.set_ylabel("Concentration (g/L)")
    ax.legend(frameon=True, fontsize=7.4)

    # Panel 2: Specific growth rate mu(S) and stoichiometric invariant drift
    ax = axes[1]
    mu_t = p["mu_max"] * sol.y[:, 1] / (p["K_s"] + sol.y[:, 1])
    ax.plot(
        sol.t,
        mu_t,
        color=PALETTE["implicit_trapezoidal"],
        lw=1.8,
        label="Specific growth rate μ(S)",
    )
    ax.axhline(p["mu_max"], color="#888888", ls="--", lw=0.9, label=f"μ_max = {p['mu_max']} h⁻¹")
    ax.set_title("Specific Growth Rate Evolution")
    ax.set_xlabel("Time t (h)")
    ax.set_ylabel("Specific growth rate μ (h⁻¹)")
    ax.legend(frameon=True, fontsize=7.6)

    # Panel 3: Adaptive step size h(t) and error vs DOP853
    ax = axes[2]
    ax.plot(
        sol.t[:-1],
        sol.step_sizes,
        "o-",
        color=PALETTE["heun_method"],
        ms=3,
        lw=1.3,
        label="DP5(4) step size h (h)",
    )
    ax.set_title("Adaptive Step-Size Modulation")
    ax.set_xlabel("Time t (h)")
    ax.set_ylabel("Accepted step size h (h)")
    ax.set_ylim(0.0, float(np.max(sol.step_sizes)) * 1.18)
    ax.legend(frameon=True, fontsize=7.6, loc="upper left")
    max_stoich = np.max(np.abs(prob.invariant(sol.y) - m0))
    max_ref_err = np.max(np.abs(sol.y - ref.y))
    ax.text(
        0.04,
        0.08,
        f"Max |X+YₛS − M₀| = {max_stoich:.1e} g/L\nMax |y − DOP853| = {max_ref_err:.1e} g/L",
        transform=ax.transAxes,
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )

    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.text(
        0.5,
        0.01,
        (
            "Caption: Illustrative parameters (μ_max=0.4 h⁻¹, K_s=0.5 g/L, Y_{X/S}=0.5 g/g; "
            "not experimentally validated). Adaptive DP5(4) tightens steps sharply around "
            "the substrate-depletion knee (~t = 10–14 h)."
        ),
        ha="center",
        fontsize=7.8,
        color="#444444",
    )
    _save(fig, "fig09_monod_bioreactor")


def main() -> None:
    """Generate all 9 scientific figures in PNG (300 DPI) and SVG formats."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _configure_style()
    generators = [
        ("fig01_solutions_analytical_comparison", fig01_solutions_analytical_comparison),
        ("fig02_error_vs_time", fig02_error_vs_time),
        ("fig03_convergence_loglog", fig03_convergence_loglog),
        ("fig04_stability_regions", fig04_stability_regions),
        ("fig05_work_precision_runtime", fig05_work_precision_runtime),
        ("fig06_stiff_explicit_vs_implicit", fig06_stiff_explicit_vs_implicit),
        ("fig07_harmonic_oscillator_phase_energy", fig07_harmonic_oscillator_phase_energy),
        ("fig08_robertson_dynamics", fig08_robertson_dynamics),
        ("fig09_monod_bioreactor", fig09_monod_bioreactor),
    ]
    for name, fn in generators:
        print(f"Generating {name}.{{png,svg}}...")
        fn()
    print(f"All 9 figure pairs saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
