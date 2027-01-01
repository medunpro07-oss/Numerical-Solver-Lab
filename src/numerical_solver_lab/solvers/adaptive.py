"""Adaptive embedded Dormand-Prince 5(4) Runge-Kutta ODE solver from first principles."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from numerical_solver_lab.solvers.base import (
    ArrayLike,
    ODESolution,
    format_solution_y,
    normalize_initial_state,
    validate_max_steps,
    validate_t_span,
    wrap_rhs,
)

# Dormand-Prince 5(4) Butcher tableau (exact rational constants).
DP54_C = np.array(
    [0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0],
    dtype=np.float64,
)

DP54_A = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0],
        [
            19372.0 / 6561.0,
            -25360.0 / 2187.0,
            64448.0 / 6561.0,
            -212.0 / 729.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            9017.0 / 3168.0,
            -355.0 / 33.0,
            46732.0 / 5247.0,
            49.0 / 176.0,
            -5103.0 / 18656.0,
            0.0,
            0.0,
        ],
        [
            35.0 / 384.0,
            0.0,
            500.0 / 1113.0,
            125.0 / 192.0,
            -2187.0 / 6784.0,
            11.0 / 84.0,
            0.0,
        ],
    ],
    dtype=np.float64,
)

DP54_B5 = np.array(
    [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0],
    dtype=np.float64,
)

DP54_B4 = np.array(
    [
        5179.0 / 57600.0,
        0.0,
        7571.0 / 16695.0,
        393.0 / 640.0,
        -92097.0 / 339200.0,
        187.0 / 2100.0,
        1.0 / 40.0,
    ],
    dtype=np.float64,
)

DP54_E = DP54_B5 - DP54_B4


def _normalize_atol(atol: ArrayLike, dim: int) -> np.ndarray:
    arr = np.asarray(atol, dtype=np.float64)
    if arr.ndim == 0:
        vec = np.full(dim, float(arr), dtype=np.float64)
    elif arr.shape == (dim,):
        vec = arr.copy()
    else:
        raise ValueError(f"atol must be a positive scalar or array of shape ({dim},).")
    if not np.all(np.isfinite(vec)) or np.any(vec <= 0.0):
        raise ValueError("atol entries must be finite and strictly positive.")
    return vec


def _select_initial_step(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    t0: float,
    y0: np.ndarray,
    f0: np.ndarray,
    rtol: float,
    atol_vec: np.ndarray,
    h_min: float,
    h_max: float,
) -> float:
    """Select an initial step size using Hairer-Norsett-Wanner Algorithm II.4."""
    dim = y0.size
    scale = atol_vec + np.abs(y0) * rtol
    d0 = float(np.sqrt(np.mean((y0 / scale) ** 2)))
    d1 = float(np.sqrt(np.mean((f0 / scale) ** 2)))

    if d0 < 1e-5 or d1 < 1e-5:
        h0 = 1e-6
    else:
        h0 = 0.01 * (d0 / d1)
    h0 = min(h0, h_max)

    y1 = y0 + h0 * f0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        f1 = rhs(t0 + h0, y1)
    if not np.all(np.isfinite(f1)):
        return float(np.clip(h0 * 0.1, h_min, h_max))

    d2 = float(np.sqrt(np.mean(((f1 - f0) / scale) ** 2))) / h0
    max_d1_d2 = max(d1, d2)
    if max_d1_d2 <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        # Order p = 4 for the embedded error estimator (p + 1 = 5).
        h1 = (0.01 / max_d1_d2) ** (1.0 / 5.0)

    h = min(100.0 * h0, h1, h_max)
    # Guard against degenerate zero-step for dim >= 1.
    _ = dim
    return float(max(h, h_min))


def dormand_prince_54(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: ArrayLike,
    *,
    rtol: float = 1e-6,
    atol: ArrayLike = 1e-9,
    h0: float | None = None,
    h_min: float = 1e-12,
    h_max: float | None = None,
    safety: float = 0.9,
    min_factor: float = 0.2,
    max_factor: float = 5.0,
    max_steps: int = 100_000,
) -> ODESolution:
    """Integrate ``dy/dt = f(t, y)`` using adaptive Dormand-Prince 5(4) (FSAL)."""
    t0, t_end = validate_t_span(t_span)
    y0_vec, is_scalar = normalize_initial_state(y0)
    max_s = validate_max_steps(max_steps)
    dim = y0_vec.size

    rtol_val = float(rtol)
    if not np.isfinite(rtol_val) or rtol_val <= 0.0:
        raise ValueError(f"rtol must be finite and strictly positive, got {rtol_val}.")
    atol_vec = _normalize_atol(atol, dim)

    h_min_val = float(h_min)
    if not np.isfinite(h_min_val) or h_min_val <= 0.0:
        raise ValueError(f"h_min must be finite and strictly positive, got {h_min_val}.")

    span = t_end - t0
    h_max_val = span if h_max is None else float(h_max)
    if not np.isfinite(h_max_val) or h_max_val <= 0.0:
        raise ValueError(f"h_max must be finite and strictly positive, got {h_max_val}.")
    if h_min_val > h_max_val:
        raise ValueError(f"h_min ({h_min_val}) cannot exceed h_max ({h_max_val}).")

    safety_val = float(safety)
    if not np.isfinite(safety_val) or not (0.0 < safety_val < 1.0):
        raise ValueError(f"safety must be finite and lie in (0, 1), got {safety}.")
    min_factor_val = float(min_factor)
    if not np.isfinite(min_factor_val) or not (0.0 < min_factor_val < 1.0):
        raise ValueError(f"min_factor must be finite and lie in (0, 1), got {min_factor}.")
    max_factor_val = float(max_factor)
    if not np.isfinite(max_factor_val) or max_factor_val <= 1.0:
        raise ValueError(f"max_factor must be finite and > 1, got {max_factor}.")

    rhs, counters = wrap_rhs(f, dim, is_scalar)
    start_time = time.perf_counter()

    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            k1 = rhs(t0, y0_vec)
    except OverflowError:
        k1 = np.full(dim, np.nan, dtype=np.float64)
    if not np.all(np.isfinite(k1)):
        return ODESolution(
            t=np.array([t0], dtype=np.float64),
            y=format_solution_y(y0_vec.reshape(1, -1), is_scalar),
            method="dormand_prince_54",
            success=False,
            status="nonfinite",
            message="Initial derivative evaluation f(t0, y0) produced nonfinite values.",
            nfev=counters["nfev"],
            n_steps=0,
            n_rejected=0,
            step_sizes=np.array([], dtype=np.float64),
            error_estimates=np.array([], dtype=np.float64),
            runtime_s=time.perf_counter() - start_time,
            metadata={"order": 5, "embedded_order": 4, "rtol": rtol_val},
        )

    if h0 is None:
        h = _select_initial_step(rhs, t0, y0_vec, k1, rtol_val, atol_vec, h_min_val, h_max_val)
        if t0 + h <= t0:
            # Lift heuristic initial step above float64 ULP at large |t0| if h_max permits.
            h = min(h_max_val, span, max(h, 4.0 * float(np.spacing(t0))))
    else:
        h = float(h0)
        if not np.isfinite(h) or h <= 0.0:
            raise ValueError(f"h0 must be finite and strictly positive, got {h}.")
        h = min(h, h_max_val)

    t = t0
    y = y0_vec.copy()
    t_hist: list[float] = [t0]
    y_hist: list[np.ndarray] = [y0_vec.copy()]
    step_sizes: list[float] = []
    err_ests: list[float] = []

    n_steps = 0
    n_rejected = 0
    prev_rejected = False
    stages = np.empty((7, dim), dtype=np.float64)

    while t < t_end:
        if n_steps + n_rejected >= max_s:
            return ODESolution(
                t=np.asarray(t_hist, dtype=np.float64),
                y=format_solution_y(np.vstack(y_hist), is_scalar),
                method="dormand_prince_54",
                success=False,
                status="max_steps_exceeded",
                message=(
                    f"Exceeded max_steps={max_s} (accepted={n_steps}, rejected={n_rejected}) "
                    f"at t={t:.6g}."
                ),
                nfev=counters["nfev"],
                n_steps=n_steps,
                n_rejected=n_rejected,
                step_sizes=np.asarray(step_sizes, dtype=np.float64),
                error_estimates=np.asarray(err_ests, dtype=np.float64),
                runtime_s=time.perf_counter() - start_time,
                metadata={"order": 5, "embedded_order": 4, "rtol": rtol_val},
            )

        remaining = t_end - t
        h_trial = min(h, h_max_val, remaining)

        if remaining <= h_max_val and (h_trial == remaining or t + h_trial >= t_end):
            t_cand = t_end
            hitting_end = True
        else:
            t_cand = t + h_trial
            hitting_end = False
            if t_cand > t_end:
                t_cand = float(np.nextafter(t_end, t)) if remaining > h_max_val else t_end
                hitting_end = t_cand == t_end

        # Guarantee strict h_max compliance even after float64 rounding at large |t|.
        if t_cand - t > h_max_val:
            t_cand = float(np.nextafter(t_cand, t))
            hitting_end = t_cand == t_end

        h_actual = t_cand - t
        if t_cand <= t or h_actual <= 0.0:
            return ODESolution(
                t=np.asarray(t_hist, dtype=np.float64),
                y=format_solution_y(np.vstack(y_hist), is_scalar),
                method="dormand_prince_54",
                success=False,
                status="step_size_too_small",
                message=(
                    f"Step size h={h_trial:.3e} cannot advance float64 time at t={t!r} "
                    f"(ULP={float(np.spacing(t)):.3e})."
                ),
                nfev=counters["nfev"],
                n_steps=n_steps,
                n_rejected=n_rejected,
                step_sizes=np.asarray(step_sizes, dtype=np.float64),
                error_estimates=np.asarray(err_ests, dtype=np.float64),
                runtime_s=time.perf_counter() - start_time,
                metadata={"order": 5, "embedded_order": 4, "rtol": rtol_val},
            )

        if h_actual < h_min_val and not hitting_end:
            return ODESolution(
                t=np.asarray(t_hist, dtype=np.float64),
                y=format_solution_y(np.vstack(y_hist), is_scalar),
                method="dormand_prince_54",
                success=False,
                status="step_size_too_small",
                message=(
                    f"Required step size h={h_actual:.3e} dropped below "
                    f"h_min={h_min_val:.3e} at t={t:.6g}."
                ),
                nfev=counters["nfev"],
                n_steps=n_steps,
                n_rejected=n_rejected,
                step_sizes=np.asarray(step_sizes, dtype=np.float64),
                error_estimates=np.asarray(err_ests, dtype=np.float64),
                runtime_s=time.perf_counter() - start_time,
                metadata={"order": 5, "embedded_order": 4, "rtol": rtol_val},
            )

        stages[0] = k1
        stage_ok = True
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for s_idx in range(1, 7):
                y_stage = y + h_actual * (DP54_A[s_idx, :s_idx] @ stages[:s_idx])
                if not np.all(np.isfinite(y_stage)):
                    stage_ok = False
                    break
                try:
                    k_stage = rhs(t + DP54_C[s_idx] * h_actual, y_stage)
                except OverflowError:
                    stage_ok = False
                    break
                if not np.all(np.isfinite(k_stage)):
                    stage_ok = False
                    break
                stages[s_idx] = k_stage

        if not stage_ok:
            n_rejected += 1
            prev_rejected = True
            h_new = h_actual * min_factor_val
            if h_new < h_min_val or t + h_new <= t:
                return ODESolution(
                    t=np.asarray(t_hist, dtype=np.float64),
                    y=format_solution_y(np.vstack(y_hist), is_scalar),
                    method="dormand_prince_54",
                    success=False,
                    status="nonfinite",
                    message=(
                        f"Nonfinite stage evaluation could not be recovered above "
                        f"h_min={h_min_val:.3e} at t={t:.6g}."
                    ),
                    nfev=counters["nfev"],
                    n_steps=n_steps,
                    n_rejected=n_rejected,
                    step_sizes=np.asarray(step_sizes, dtype=np.float64),
                    error_estimates=np.asarray(err_ests, dtype=np.float64),
                    runtime_s=time.perf_counter() - start_time,
                    metadata={"order": 5, "embedded_order": 4, "rtol": rtol_val},
                )
            h = h_new
            continue

        # 5th-order candidate solution (FSAL: stages[6] = f(t + h_actual, y5)).
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            y_new = y + h_actual * (DP54_B5 @ stages)
            err_vec = h_actual * (DP54_E @ stages)

        if not (np.all(np.isfinite(y_new)) and np.all(np.isfinite(err_vec))):
            n_rejected += 1
            prev_rejected = True
            h = h_actual * min_factor_val
            continue

        scale = atol_vec + rtol_val * np.maximum(np.abs(y), np.abs(y_new))
        err_norm = float(np.sqrt(np.mean((err_vec / scale) ** 2)))

        if err_norm <= 1.0:
            # Accept step and reuse stages[6] as next step's k1 (FSAL).
            t = t_cand
            y = y_new
            k1 = stages[6].copy()
            n_steps += 1
            t_hist.append(t)
            y_hist.append(y.copy())
            step_sizes.append(h_actual)
            err_ests.append(err_norm)

            if err_norm == 0.0:
                factor = max_factor_val
            else:
                factor = min(max_factor_val, max(min_factor_val, safety_val * err_norm ** (-0.2)))
            if prev_rejected:
                factor = min(factor, 1.0)
            prev_rejected = False
            h = min(h_actual * factor, h_max_val)
        else:
            # Reject step; DO NOT update k1 (must keep f(t, y) at current state).
            n_rejected += 1
            prev_rejected = True
            factor = max(min_factor_val, safety_val * err_norm ** (-0.2))
            h_new = h_actual * factor
            if h_new < h_min_val or t + h_new <= t:
                return ODESolution(
                    t=np.asarray(t_hist, dtype=np.float64),
                    y=format_solution_y(np.vstack(y_hist), is_scalar),
                    method="dormand_prince_54",
                    success=False,
                    status="step_size_too_small",
                    message=(
                        f"Rejected step shrunk h={h_new:.3e} below h_min={h_min_val:.3e} "
                        f"or float64 ULP={float(np.spacing(t)):.3e} "
                        f"at t={t:.6g} (err_norm={err_norm:.3e})."
                    ),
                    nfev=counters["nfev"],
                    n_steps=n_steps,
                    n_rejected=n_rejected,
                    step_sizes=np.asarray(step_sizes, dtype=np.float64),
                    error_estimates=np.asarray(err_ests, dtype=np.float64),
                    runtime_s=time.perf_counter() - start_time,
                    metadata={"order": 5, "embedded_order": 4, "rtol": rtol_val},
                )
            h = h_new

    if n_steps < 1 or t_hist[-1] != t_end:
        return ODESolution(
            t=np.asarray(t_hist, dtype=np.float64),
            y=format_solution_y(np.vstack(y_hist), is_scalar),
            method="dormand_prince_54",
            success=False,
            status="step_size_too_small",
            message=f"Integration terminated at t={t_hist[-1]!r} without reaching t_end={t_end!r}.",
            nfev=counters["nfev"],
            n_steps=n_steps,
            n_rejected=n_rejected,
            step_sizes=np.asarray(step_sizes, dtype=np.float64),
            error_estimates=np.asarray(err_ests, dtype=np.float64),
            runtime_s=time.perf_counter() - start_time,
            metadata={"order": 5, "embedded_order": 4, "rtol": rtol_val},
        )

    return ODESolution(
        t=np.asarray(t_hist, dtype=np.float64),
        y=format_solution_y(np.vstack(y_hist), is_scalar),
        method="dormand_prince_54",
        success=True,
        status="success",
        message=f"Integration completed in {n_steps} accepted and {n_rejected} rejected steps.",
        nfev=counters["nfev"],
        n_steps=n_steps,
        n_rejected=n_rejected,
        step_sizes=np.asarray(step_sizes, dtype=np.float64),
        error_estimates=np.asarray(err_ests, dtype=np.float64),
        runtime_s=time.perf_counter() - start_time,
        metadata={
            "order": 5,
            "embedded_order": 4,
            "rtol": rtol_val,
            "atol": atol_vec.tolist() if dim > 1 else float(atol_vec[0]),
            "fsal": True,
        },
    )


rk45_adaptive = dormand_prince_54
