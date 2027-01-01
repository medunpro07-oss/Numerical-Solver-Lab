"""Implicit ODE integrators (Backward Euler and Implicit Trapezoidal) using Newton-Raphson."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from numerical_solver_lab.nonlinear import newton_raphson
from numerical_solver_lab.solvers.base import (
    ArrayLike,
    ODESolution,
    StepSizeResolutionError,
    build_fixed_time_grid,
    format_solution_y,
    normalize_initial_state,
    validate_max_steps,
    validate_t_span,
    validate_time_grid,
    wrap_jacobian,
    wrap_rhs,
)


def _resolve_time_grid(
    t0: float,
    t_end: float,
    h: float | None,
    t_grid: Sequence[float] | np.ndarray | None,
    max_steps: int,
) -> np.ndarray:
    if (h is None) == (t_grid is None):
        raise ValueError("Specify exactly one of step size 'h' or custom time grid 't_grid'.")
    if t_grid is not None:
        grid = validate_time_grid(t_grid, t0, t_end)
        if grid.size - 1 > max_steps:
            raise OverflowError(
                f"Custom t_grid requires {grid.size - 1} steps, exceeding max_steps={max_steps}."
            )
        return grid
    assert h is not None
    return build_fixed_time_grid(t0, t_end, h, max_steps)


def backward_euler(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: ArrayLike,
    h: float | None = None,
    *,
    t_grid: Sequence[float] | np.ndarray | None = None,
    jac: Callable[[float, Any], Any] | None = None,
    newton_tol: float = 1e-10,
    newton_xtol: float = 1e-12,
    newton_max_iter: int = 50,
    fd_method: str = "central",
    damping: bool = True,
    max_steps: int = 1_000_000,
) -> ODESolution:
    """Integrate ``dy/dt = f(t, y)`` using the L-stable Backward Euler method.

    Solves ``G(z) = z - y_n - h_n * f(t_{n+1}, z) = 0`` at each step via damped
    Newton-Raphson iteration, with optional user-supplied analytical Jacobian.
    """
    t0, t_end = validate_t_span(t_span)
    y0_vec, is_scalar = normalize_initial_state(y0)
    max_s = validate_max_steps(max_steps)
    dim = y0_vec.size
    rhs, f_counts = wrap_rhs(f, dim, is_scalar)
    jac_wrap, j_counts = (
        wrap_jacobian(jac, dim, is_scalar) if jac is not None else (None, {"njeval": 0})
    )
    eye = np.eye(dim, dtype=np.float64)

    start_time = time.perf_counter()
    try:
        grid = _resolve_time_grid(t0, t_end, h, t_grid, max_s)
    except (OverflowError, StepSizeResolutionError) as exc:
        status = (
            "step_size_too_small"
            if isinstance(exc, StepSizeResolutionError)
            else "max_steps_exceeded"
        )
        return ODESolution(
            t=np.array([t0], dtype=np.float64),
            y=format_solution_y(y0_vec.reshape(1, -1), is_scalar),
            method="backward_euler",
            success=False,
            status=status,
            message=str(exc),
            nfev=0,
            n_steps=0,
            step_sizes=np.array([], dtype=np.float64),
            runtime_s=time.perf_counter() - start_time,
            metadata={"order": 1, "analytical_jac": jac is not None},
        )

    n_total = grid.size - 1
    y_hist = np.empty((n_total + 1, dim), dtype=np.float64)
    y_hist[0] = y0_vec
    step_sizes = np.diff(grid)

    total_iters = 0
    total_njeval = 0
    total_nlu = 0

    for n in range(n_total):
        t_next = float(grid[n + 1])
        h_n = float(step_sizes[n])
        y_n = y_hist[n]

        def residual(
            z: np.ndarray, *, _y_n: np.ndarray = y_n, _h: float = h_n, _tn: float = t_next
        ) -> np.ndarray:
            return z - _y_n - _h * rhs(_tn, z)

        jac_g: Callable[[np.ndarray], np.ndarray] | None = None
        if jac_wrap is not None:

            def jac_g_fn(z: np.ndarray, *, _h: float = h_n, _tn: float = t_next) -> np.ndarray:
                return eye - _h * jac_wrap(_tn, z)

            jac_g = jac_g_fn

        sol = newton_raphson(
            residual,
            y_n,
            jac=jac_g,
            tol=newton_tol,
            xtol=newton_xtol,
            max_iter=newton_max_iter,
            fd_method=fd_method,
            damping=damping,
        )
        total_iters += sol.iterations
        total_njeval += sol.njeval
        total_nlu += sol.nlu

        if not sol.converged or not np.all(np.isfinite(np.asarray(sol.x, dtype=np.float64))):
            return ODESolution(
                t=grid[: n + 1].copy(),
                y=format_solution_y(y_hist[: n + 1], is_scalar),
                method="backward_euler",
                success=False,
                status="newton_failure",
                message=(
                    f"Newton-Raphson failed at step {n + 1} (t={t_next:.6g}, h={h_n:.6g}): "
                    f"{sol.status} - {sol.message}"
                ),
                nfev=f_counts["nfev"],
                njeval=j_counts["njeval"] if jac_wrap is not None else total_njeval,
                nlu=total_nlu,
                n_steps=n,
                n_nonlinear_iters=total_iters,
                step_sizes=step_sizes[:n].copy(),
                runtime_s=time.perf_counter() - start_time,
                metadata={
                    "order": 1,
                    "analytical_jac": jac is not None,
                    "newton_status": sol.status,
                },
            )

        y_hist[n + 1] = np.asarray(sol.x, dtype=np.float64).reshape(dim)

    return ODESolution(
        t=grid,
        y=format_solution_y(y_hist, is_scalar),
        method="backward_euler",
        success=True,
        status="success",
        message=f"Integration completed in {n_total} steps ({total_iters} Newton iterations).",
        nfev=f_counts["nfev"],
        njeval=j_counts["njeval"] if jac_wrap is not None else total_njeval,
        nlu=total_nlu,
        n_steps=n_total,
        n_nonlinear_iters=total_iters,
        step_sizes=step_sizes,
        runtime_s=time.perf_counter() - start_time,
        metadata={
            "order": 1,
            "analytical_jac": jac is not None,
            "newton_tol": newton_tol,
            "fd_method": None if jac is not None else fd_method,
            "grid_type": "custom" if t_grid is not None else "fixed",
        },
    )


def implicit_trapezoidal(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: ArrayLike,
    h: float | None = None,
    *,
    t_grid: Sequence[float] | np.ndarray | None = None,
    jac: Callable[[float, Any], Any] | None = None,
    newton_tol: float = 1e-10,
    newton_xtol: float = 1e-12,
    newton_max_iter: int = 50,
    fd_method: str = "central",
    damping: bool = True,
    max_steps: int = 1_000_000,
) -> ODESolution:
    """Integrate ``dy/dt = f(t, y)`` using the A-stable Implicit Trapezoidal method.

    Solves ``G(z) = z - y_n - (h_n / 2) * (f(t_n, y_n) + f(t_{n+1}, z)) = 0`` at
    each step via damped Newton-Raphson iteration and reuses ``f(t_{n+1}, y_{n+1})``
    on the following step.
    """
    t0, t_end = validate_t_span(t_span)
    y0_vec, is_scalar = normalize_initial_state(y0)
    max_s = validate_max_steps(max_steps)
    dim = y0_vec.size
    rhs, f_counts = wrap_rhs(f, dim, is_scalar)
    jac_wrap, j_counts = (
        wrap_jacobian(jac, dim, is_scalar) if jac is not None else (None, {"njeval": 0})
    )
    eye = np.eye(dim, dtype=np.float64)

    start_time = time.perf_counter()
    try:
        grid = _resolve_time_grid(t0, t_end, h, t_grid, max_s)
    except (OverflowError, StepSizeResolutionError) as exc:
        status = (
            "step_size_too_small"
            if isinstance(exc, StepSizeResolutionError)
            else "max_steps_exceeded"
        )
        return ODESolution(
            t=np.array([t0], dtype=np.float64),
            y=format_solution_y(y0_vec.reshape(1, -1), is_scalar),
            method="implicit_trapezoidal",
            success=False,
            status=status,
            message=str(exc),
            nfev=0,
            n_steps=0,
            step_sizes=np.array([], dtype=np.float64),
            runtime_s=time.perf_counter() - start_time,
            metadata={"order": 2, "analytical_jac": jac is not None},
        )

    n_total = grid.size - 1
    y_hist = np.empty((n_total + 1, dim), dtype=np.float64)
    y_hist[0] = y0_vec
    step_sizes = np.diff(grid)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        f_curr = rhs(float(grid[0]), y0_vec)
    if not np.all(np.isfinite(f_curr)):
        return ODESolution(
            t=np.array([t0], dtype=np.float64),
            y=format_solution_y(y0_vec.reshape(1, -1), is_scalar),
            method="implicit_trapezoidal",
            success=False,
            status="nonfinite",
            message="Initial derivative evaluation f(t0, y0) produced nonfinite values.",
            nfev=f_counts["nfev"],
            n_steps=0,
            step_sizes=np.array([], dtype=np.float64),
            runtime_s=time.perf_counter() - start_time,
            metadata={"order": 2, "analytical_jac": jac is not None},
        )

    total_iters = 0
    total_njeval = 0
    total_nlu = 0

    for n in range(n_total):
        t_next = float(grid[n + 1])
        h_n = float(step_sizes[n])
        y_n = y_hist[n]
        half_h = 0.5 * h_n
        f_n = f_curr

        def residual(
            z: np.ndarray,
            *,
            _y_n: np.ndarray = y_n,
            _f_n: np.ndarray = f_n,
            _hh: float = half_h,
            _tn: float = t_next,
        ) -> np.ndarray:
            return z - _y_n - _hh * (_f_n + rhs(_tn, z))

        jac_g: Callable[[np.ndarray], np.ndarray] | None = None
        if jac_wrap is not None:

            def jac_g_fn(z: np.ndarray, *, _hh: float = half_h, _tn: float = t_next) -> np.ndarray:
                return eye - _hh * jac_wrap(_tn, z)

            jac_g = jac_g_fn

        sol = newton_raphson(
            residual,
            y_n,
            jac=jac_g,
            tol=newton_tol,
            xtol=newton_xtol,
            max_iter=newton_max_iter,
            fd_method=fd_method,
            damping=damping,
        )
        total_iters += sol.iterations
        total_njeval += sol.njeval
        total_nlu += sol.nlu

        if not sol.converged or not np.all(np.isfinite(np.asarray(sol.x, dtype=np.float64))):
            return ODESolution(
                t=grid[: n + 1].copy(),
                y=format_solution_y(y_hist[: n + 1], is_scalar),
                method="implicit_trapezoidal",
                success=False,
                status="newton_failure",
                message=(
                    f"Newton-Raphson failed at step {n + 1} (t={t_next:.6g}, h={h_n:.6g}): "
                    f"{sol.status} - {sol.message}"
                ),
                nfev=f_counts["nfev"],
                njeval=j_counts["njeval"] if jac_wrap is not None else total_njeval,
                nlu=total_nlu,
                n_steps=n,
                n_nonlinear_iters=total_iters,
                step_sizes=step_sizes[:n].copy(),
                runtime_s=time.perf_counter() - start_time,
                metadata={
                    "order": 2,
                    "analytical_jac": jac is not None,
                    "newton_status": sol.status,
                },
            )

        y_next = np.asarray(sol.x, dtype=np.float64).reshape(dim)
        y_hist[n + 1] = y_next
        if n < n_total - 1:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                f_curr = rhs(t_next, y_next)
            if not np.all(np.isfinite(f_curr)):
                return ODESolution(
                    t=grid[: n + 2].copy(),
                    y=format_solution_y(y_hist[: n + 2], is_scalar),
                    method="implicit_trapezoidal",
                    success=False,
                    status="nonfinite",
                    message=f"Derivative evaluation produced nonfinite values at t={t_next:.6g}.",
                    nfev=f_counts["nfev"],
                    njeval=j_counts["njeval"] if jac_wrap is not None else total_njeval,
                    nlu=total_nlu,
                    n_steps=n + 1,
                    n_nonlinear_iters=total_iters,
                    step_sizes=step_sizes[: n + 1].copy(),
                    runtime_s=time.perf_counter() - start_time,
                    metadata={"order": 2, "analytical_jac": jac is not None},
                )

    return ODESolution(
        t=grid,
        y=format_solution_y(y_hist, is_scalar),
        method="implicit_trapezoidal",
        success=True,
        status="success",
        message=f"Integration completed in {n_total} steps ({total_iters} Newton iterations).",
        nfev=f_counts["nfev"],
        njeval=j_counts["njeval"] if jac_wrap is not None else total_njeval,
        nlu=total_nlu,
        n_steps=n_total,
        n_nonlinear_iters=total_iters,
        step_sizes=step_sizes,
        runtime_s=time.perf_counter() - start_time,
        metadata={
            "order": 2,
            "analytical_jac": jac is not None,
            "newton_tol": newton_tol,
            "fd_method": None if jac is not None else fd_method,
            "grid_type": "custom" if t_grid is not None else "fixed",
        },
    )
