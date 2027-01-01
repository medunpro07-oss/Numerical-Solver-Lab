"""Shared data structures, validation helpers, and normalization utilities for ODE solvers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ArrayLike = float | int | np.floating[Any] | Sequence[float] | np.ndarray


@dataclass
class ODESolution:
    """Container for numerical ODE integration results and diagnostics."""

    t: np.ndarray
    y: np.ndarray
    method: str
    success: bool
    status: str
    message: str
    nfev: int
    njeval: int = 0
    nlu: int = 0
    n_steps: int = 0
    n_rejected: int = 0
    n_nonlinear_iters: int = 0
    step_sizes: np.ndarray | None = None
    error_estimates: np.ndarray | None = None
    runtime_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_t_span(t_span: Sequence[float] | tuple[float, float]) -> tuple[float, float]:
    """Validate integration interval ``(t0, t_end)`` and return finite floats."""
    if isinstance(t_span, (str, bytes)) or len(t_span) != 2:
        raise ValueError("t_span must be a sequence of exactly two values (t0, t_end).")
    try:
        t0 = float(t_span[0])
        t_end = float(t_span[1])
    except (TypeError, ValueError) as exc:
        raise ValueError("t_span entries must be convertible to float.") from exc
    if not (np.isfinite(t0) and np.isfinite(t_end)):
        raise ValueError("t_span entries must be finite.")
    if t_end <= t0:
        raise ValueError(f"t_end must be strictly greater than t0, got ({t0}, {t_end}).")
    return t0, t_end


def normalize_initial_state(y0: ArrayLike) -> tuple[np.ndarray, bool]:
    """Normalize scalar or 1D vector initial state into a 1D float64 ndarray.

    Returns ``(y0_vec, is_scalar)`` where ``y0_vec`` has shape ``(d,)``.
    """
    try:
        arr = np.asarray(y0, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("y0 must be a real scalar or 1D sequence of real numbers.") from exc

    if arr.ndim == 0:
        vec = arr.reshape(1).copy()
        is_scalar = True
    elif arr.ndim == 1:
        if arr.size == 0:
            raise ValueError("y0 must be non-empty.")
        vec = arr.copy()
        is_scalar = False
    else:
        raise ValueError(f"y0 must be a scalar or 1D array, got shape {arr.shape}.")

    if not np.all(np.isfinite(vec)):
        raise ValueError("y0 must contain only finite values.")
    return vec, is_scalar


def validate_step_size(h: float) -> float:
    """Validate a positive finite fixed step size."""
    try:
        h_val = float(h)
    except (TypeError, ValueError) as exc:
        raise ValueError("Step size h must be a real number.") from exc
    if not np.isfinite(h_val) or h_val <= 0.0:
        raise ValueError(f"Step size h must be finite and strictly positive, got {h_val}.")
    return h_val


def validate_max_steps(max_steps: int) -> int:
    """Validate maximum allowed integration steps."""
    if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)):
        raise ValueError("max_steps must be an integer.")
    val = int(max_steps)
    if val < 1:
        raise ValueError(f"max_steps must be at least 1, got {val}.")
    return val


def wrap_rhs(
    f: Callable[[float, Any], Any],
    dim: int,
    is_scalar: bool,
) -> tuple[Callable[[float, np.ndarray], np.ndarray], dict[str, int]]:
    """Wrap an ODE right-hand side to normalize I/O and count evaluations."""
    if not callable(f):
        raise ValueError("ODE right-hand side f must be callable.")
    counters = {"nfev": 0}

    def wrapped(t: float, y_vec: np.ndarray) -> np.ndarray:
        counters["nfev"] += 1
        arg = float(y_vec[0]) if is_scalar else y_vec.copy()
        raw = f(float(t), arg)
        try:
            out = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("f(t, y) must return a real scalar or 1D array.") from exc
        if is_scalar:
            if out.ndim == 0:
                return out.reshape(1)
            if out.shape == (1,):
                return out.copy()
            raise ValueError(f"Scalar ODE f(t, y) returned incompatible shape {out.shape}.")
        if out.shape != (dim,):
            raise ValueError(f"Vector ODE f(t, y) must return shape ({dim},), got {out.shape}.")
        return out.copy()

    return wrapped, counters


def wrap_jacobian(
    jac: Callable[[float, Any], Any],
    dim: int,
    is_scalar: bool,
) -> tuple[Callable[[float, np.ndarray], np.ndarray], dict[str, int]]:
    """Wrap a user-supplied ODE Jacobian df/dy to normalize shape to (dim, dim)."""
    if not callable(jac):
        raise ValueError("Jacobian jac must be callable.")
    counters = {"njeval": 0}

    def wrapped(t: float, y_vec: np.ndarray) -> np.ndarray:
        counters["njeval"] += 1
        arg = float(y_vec[0]) if is_scalar else y_vec.copy()
        raw = jac(float(t), arg)
        try:
            out = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("jac(t, y) must return a real scalar or (d, d) array.") from exc
        if dim == 1:
            if out.ndim == 0:
                return out.reshape(1, 1)
            if out.shape == (1,):
                return out.reshape(1, 1)
            if out.shape == (1, 1):
                return out.copy()
            raise ValueError(f"1D Jacobian jac(t, y) returned incompatible shape {out.shape}.")
        if out.shape != (dim, dim):
            raise ValueError(
                f"Jacobian jac(t, y) must return shape ({dim}, {dim}), got {out.shape}."
            )
        return out.copy()

    return wrapped, counters


class StepSizeResolutionError(ValueError):
    """Raised when a step size cannot produce strictly increasing float64 time points."""


def build_fixed_time_grid(t0: float, t_end: float, h: float, max_steps: int) -> np.ndarray:
    """Build a strictly increasing float64 time grid from ``t0`` to ``t_end``.

    If ``h >= t_end - t0``, returns the single advancing step ``[t0, t_end]``.
    Otherwise, creates either an exact uniform grid (when ``(t_end - t0) / h`` is
    within ``1e-12`` relative tolerance of an integer) or ``floor((t_end - t0) / h)``
    steps of ``h`` plus a clipped final step hitting ``t_end`` exactly.

    Raises ``StepSizeResolutionError`` if floating-point rounding causes duplicate
    timestamps, missing endpoints, or non-increasing steps.
    """
    h_val = validate_step_size(h)
    max_s = validate_max_steps(max_steps)
    span = t_end - t0

    if h_val >= span:
        t_grid = np.array([t0, t_end], dtype=np.float64)
    else:
        ratio = span / h_val
        nearest = round(ratio)
        if nearest >= 1 and abs(ratio - nearest) <= 1e-12 * nearest:
            n_steps = int(nearest)
            if n_steps > max_s:
                raise OverflowError(
                    f"Requested grid requires {n_steps} steps, exceeding max_steps={max_s}."
                )
            t_grid = np.linspace(t0, t_end, n_steps + 1, dtype=np.float64)
            t_grid[0] = t0
            t_grid[-1] = t_end
        else:
            n_full = int(np.floor(ratio))
            if n_full > max_s:
                raise OverflowError(
                    f"Requested grid requires {n_full} steps, exceeding max_steps={max_s}."
                )
            t_full = t0 + np.arange(n_full + 1, dtype=np.float64) * h_val
            t_full[0] = t0
            if t_full[-1] >= t_end or (t_end - t_full[-1]) <= 1e-12 * h_val:
                t_full[-1] = t_end
                t_grid = t_full
            else:
                total_steps = n_full + 1
                if total_steps > max_s:
                    raise OverflowError(
                        f"Requested grid requires {total_steps} steps, exceeding max_steps={max_s}."
                    )
                t_grid = np.concatenate([t_full, np.array([t_end], dtype=np.float64)])

    if (
        t_grid.size < 2
        or t_grid[0] != t0
        or t_grid[-1] != t_end
        or not np.all(np.diff(t_grid) > 0.0)
    ):
        raise StepSizeResolutionError(
            f"Step size h={h_val:.3e} cannot produce a strictly increasing float64 grid "
            f"on [{t0!r}, {t_end!r}]."
        )
    return t_grid


def validate_time_grid(t_grid: Sequence[float] | np.ndarray, t0: float, t_end: float) -> np.ndarray:
    """Validate a custom strictly increasing finite time grid matching ``[t0, t_end]``."""
    arr = np.asarray(t_grid, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("t_grid must be a 1D array with at least two points.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("t_grid must contain only finite values.")
    if not np.all(np.diff(arr) > 0.0):
        raise ValueError("t_grid must be strictly increasing.")
    span = t_end - t0
    tol0 = 1e-12 * min(span, max(1.0, abs(t0)))
    tol1 = 1e-12 * min(span, max(1.0, abs(t_end)))
    if abs(arr[0] - t0) > tol0 or abs(arr[-1] - t_end) > tol1:
        raise ValueError(
            f"t_grid endpoints ({arr[0]}, {arr[-1]}) must match t_span ({t0}, {t_end})."
        )
    out = arr.copy()
    out[0] = t0
    out[-1] = t_end
    if not np.all(np.diff(out) > 0.0):
        raise ValueError("t_grid is not strictly increasing after endpoint normalization.")
    return out


def format_solution_y(y_hist: np.ndarray, is_scalar: bool) -> np.ndarray:
    """Convert internal ``(N, d)`` state history to public ``(N,)`` or ``(N, d)`` layout."""
    if is_scalar:
        return y_hist[:, 0].copy()
    return y_hist.copy()
