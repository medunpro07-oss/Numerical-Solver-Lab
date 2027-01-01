"""Explicit fixed-step Runge-Kutta ODE integrators implemented from first principles."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from numerical_solver_lab.solvers.base import (
    ArrayLike,
    ODESolution,
    StepSizeResolutionError,
    build_fixed_time_grid,
    format_solution_y,
    normalize_initial_state,
    validate_max_steps,
    validate_t_span,
    wrap_rhs,
)


def _run_explicit_fixed_step(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: ArrayLike,
    h: float,
    *,
    method_name: str,
    order: int,
    step_fn: Callable[
        [Callable[[float, np.ndarray], np.ndarray], float, np.ndarray, float], np.ndarray
    ],
    max_steps: int = 1_000_000,
) -> ODESolution:
    """Shared driver for explicit fixed-step ODE methods."""
    t0, t_end = validate_t_span(t_span)
    y0_vec, is_scalar = normalize_initial_state(y0)
    max_s = validate_max_steps(max_steps)
    rhs, counters = wrap_rhs(f, y0_vec.size, is_scalar)

    start_time = time.perf_counter()
    try:
        t_grid = build_fixed_time_grid(t0, t_end, h, max_s)
    except (OverflowError, StepSizeResolutionError) as exc:
        runtime_s = time.perf_counter() - start_time
        status = (
            "step_size_too_small"
            if isinstance(exc, StepSizeResolutionError)
            else "max_steps_exceeded"
        )
        return ODESolution(
            t=np.array([t0], dtype=np.float64),
            y=format_solution_y(y0_vec.reshape(1, -1), is_scalar),
            method=method_name,
            success=False,
            status=status,
            message=str(exc),
            nfev=0,
            n_steps=0,
            step_sizes=np.array([], dtype=np.float64),
            runtime_s=runtime_s,
            metadata={"order": order, "requested_h": float(h)},
        )

    n_total = t_grid.size - 1
    d = y0_vec.size
    y_hist = np.empty((n_total + 1, d), dtype=np.float64)
    y_hist[0] = y0_vec
    step_sizes = np.diff(t_grid)

    for n in range(n_total):
        t_n = float(t_grid[n])
        h_n = float(step_sizes[n])
        y_n = y_hist[n]
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                y_next = step_fn(rhs, t_n, y_n, h_n)
        except OverflowError:
            y_next = np.full(d, np.nan, dtype=np.float64)

        if not np.all(np.isfinite(y_next)):
            runtime_s = time.perf_counter() - start_time
            return ODESolution(
                t=t_grid[: n + 1].copy(),
                y=format_solution_y(y_hist[: n + 1], is_scalar),
                method=method_name,
                success=False,
                status="nonfinite",
                message=(
                    f"Nonfinite value encountered at step {n + 1} "
                    f"(t={t_grid[n + 1]:.6g}, h={h_n:.6g})."
                ),
                nfev=counters["nfev"],
                n_steps=n,
                step_sizes=step_sizes[:n].copy(),
                runtime_s=runtime_s,
                metadata={"order": order, "requested_h": float(h)},
            )
        y_hist[n + 1] = y_next

    runtime_s = time.perf_counter() - start_time
    return ODESolution(
        t=t_grid,
        y=format_solution_y(y_hist, is_scalar),
        method=method_name,
        success=True,
        status="success",
        message=f"Integration completed in {n_total} fixed steps.",
        nfev=counters["nfev"],
        n_steps=n_total,
        step_sizes=step_sizes,
        runtime_s=runtime_s,
        metadata={"order": order, "requested_h": float(h)},
    )


def _euler_step(
    rhs: Callable[[float, np.ndarray], np.ndarray], t: float, y: np.ndarray, h: float
) -> np.ndarray:
    k1 = rhs(t, y)
    return y + h * k1


def _heun_step(
    rhs: Callable[[float, np.ndarray], np.ndarray], t: float, y: np.ndarray, h: float
) -> np.ndarray:
    k1 = rhs(t, y)
    k2 = rhs(t + h, y + h * k1)
    return y + 0.5 * h * (k1 + k2)


def _midpoint_step(
    rhs: Callable[[float, np.ndarray], np.ndarray], t: float, y: np.ndarray, h: float
) -> np.ndarray:
    k1 = rhs(t, y)
    k2 = rhs(t + 0.5 * h, y + 0.5 * h * k1)
    return y + h * k2


def _rk4_step(
    rhs: Callable[[float, np.ndarray], np.ndarray], t: float, y: np.ndarray, h: float
) -> np.ndarray:
    k1 = rhs(t, y)
    k2 = rhs(t + 0.5 * h, y + 0.5 * h * k1)
    k3 = rhs(t + 0.5 * h, y + 0.5 * h * k2)
    k4 = rhs(t + h, y + h * k3)
    return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def forward_euler(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: ArrayLike,
    h: float,
    *,
    max_steps: int = 1_000_000,
) -> ODESolution:
    """Integrate ``dy/dt = f(t, y)`` using the first-order Forward Euler method."""
    return _run_explicit_fixed_step(
        f,
        t_span,
        y0,
        h,
        method_name="forward_euler",
        order=1,
        step_fn=_euler_step,
        max_steps=max_steps,
    )


def heun_method(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: ArrayLike,
    h: float,
    *,
    max_steps: int = 1_000_000,
) -> ODESolution:
    """Integrate ``dy/dt = f(t, y)`` using Heun's second-order predictor-corrector method."""
    return _run_explicit_fixed_step(
        f,
        t_span,
        y0,
        h,
        method_name="heun_method",
        order=2,
        step_fn=_heun_step,
        max_steps=max_steps,
    )


def midpoint_method(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: ArrayLike,
    h: float,
    *,
    max_steps: int = 1_000_000,
) -> ODESolution:
    """Integrate ``dy/dt = f(t, y)`` using the explicit second-order midpoint method."""
    return _run_explicit_fixed_step(
        f,
        t_span,
        y0,
        h,
        method_name="midpoint_method",
        order=2,
        step_fn=_midpoint_step,
        max_steps=max_steps,
    )


def rk4(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: ArrayLike,
    h: float,
    *,
    max_steps: int = 1_000_000,
) -> ODESolution:
    """Integrate ``dy/dt = f(t, y)`` using the classical fourth-order Runge-Kutta method."""
    return _run_explicit_fixed_step(
        f,
        t_span,
        y0,
        h,
        method_name="rk4",
        order=4,
        step_fn=_rk4_step,
        max_steps=max_steps,
    )
