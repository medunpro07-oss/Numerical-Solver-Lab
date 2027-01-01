"""Damped Newton-Raphson nonlinear system solver from first principles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from numerical_solver_lab.jacobian import numerical_jacobian
from numerical_solver_lab.solvers.base import ArrayLike, normalize_initial_state


@dataclass
class NonlinearResult:
    """Result and diagnostic counters for a nonlinear solve."""

    x: float | np.ndarray
    converged: bool
    iterations: int
    residual_norm: float
    step_norm: float
    nfev: int
    njeval: int
    nlu: int
    status: str
    message: str


def _pack_x(x_vec: np.ndarray, is_scalar: bool) -> float | np.ndarray:
    return float(x_vec[0]) if is_scalar else x_vec.copy()


def newton_raphson(
    residual: Callable[[Any], Any],
    x0: ArrayLike,
    *,
    jac: Callable[[Any], Any] | None = None,
    tol: float = 1e-10,
    xtol: float = 1e-12,
    max_iter: int = 50,
    fd_method: str = "central",
    damping: bool = True,
    min_alpha: float = 1e-4,
) -> NonlinearResult:
    """Solve ``residual(x) = 0`` using damped Newton-Raphson iteration.

    Supports both scalar and 1D vector-valued systems. When ``jac`` is omitted,
    a finite-difference Jacobian is computed via :func:`numerical_jacobian`.
    """
    if not callable(residual):
        raise ValueError("residual must be callable.")
    if jac is not None and not callable(jac):
        raise ValueError("jac must be callable when provided.")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and strictly positive, got {tol}.")
    if not np.isfinite(xtol) or xtol <= 0.0:
        raise ValueError(f"xtol must be finite and strictly positive, got {xtol}.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter}.")
    if fd_method not in {"central", "forward"}:
        raise ValueError(f"Unknown fd_method '{fd_method}'. Use 'central' or 'forward'.")
    if not np.isfinite(min_alpha) or min_alpha <= 0.0 or min_alpha > 1.0:
        raise ValueError(f"min_alpha must lie in (0, 1], got {min_alpha}.")

    x, is_scalar = normalize_initial_state(x0)
    d = x.size
    nfev = 0
    njeval = 0
    nlu = 0
    armijo_c = 1e-4

    def eval_residual(x_vec: np.ndarray) -> np.ndarray:
        nonlocal nfev
        nfev += 1
        arg = float(x_vec[0]) if is_scalar else x_vec.copy()
        out = np.asarray(residual(arg), dtype=np.float64)
        if is_scalar:
            if out.ndim == 0:
                return out.reshape(1)
            if out.shape == (1,):
                return out.copy()
            raise ValueError(f"Scalar residual returned incompatible shape {out.shape}.")
        if out.shape != (d,):
            raise ValueError(f"Residual must return shape ({d},), got {out.shape}.")
        return out.copy()

    def eval_jacobian(x_vec: np.ndarray) -> np.ndarray:
        nonlocal njeval, nfev
        if jac is not None:
            njeval += 1
            arg = float(x_vec[0]) if is_scalar else x_vec.copy()
            j_raw = np.asarray(jac(arg), dtype=np.float64)
            if d == 1:
                if j_raw.ndim == 0 or j_raw.shape == (1,):
                    return j_raw.reshape(1, 1).copy()
                if j_raw.shape == (1, 1):
                    return j_raw.copy()
                raise ValueError(f"1D Jacobian returned incompatible shape {j_raw.shape}.")
            if j_raw.shape != (d, d):
                raise ValueError(f"Jacobian must return shape ({d}, {d}), got {j_raw.shape}.")
            return j_raw.copy()

        # Finite-difference Jacobian counts its own residual evaluations.
        # Always pass the 1D array x_vec so eval_residual receives indexable input.
        njeval += 1
        j_mat = numerical_jacobian(eval_residual, x_vec, method=fd_method)
        return j_mat

    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            r = eval_residual(x)
    except OverflowError:
        r = np.array([np.nan], dtype=np.float64)

    if not np.all(np.isfinite(r)):
        return NonlinearResult(
            x=_pack_x(x, is_scalar),
            converged=False,
            iterations=0,
            residual_norm=float("nan"),
            step_norm=0.0,
            nfev=nfev,
            njeval=njeval,
            nlu=nlu,
            status="nonfinite",
            message="Initial residual evaluation produced nonfinite values.",
        )

    res_norm = float(np.max(np.abs(r)))
    if res_norm <= tol:
        return NonlinearResult(
            x=_pack_x(x, is_scalar),
            converged=True,
            iterations=0,
            residual_norm=res_norm,
            step_norm=0.0,
            nfev=nfev,
            njeval=njeval,
            nlu=nlu,
            status="converged",
            message="Initial guess satisfied residual tolerance.",
        )

    step_norm = float("inf")
    for it in range(1, int(max_iter) + 1):
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                j_mat = eval_jacobian(x)
        except OverflowError:
            j_mat = np.full((d, d), np.nan, dtype=np.float64)

        if not np.all(np.isfinite(j_mat)):
            return NonlinearResult(
                x=_pack_x(x, is_scalar),
                converged=False,
                iterations=it,
                residual_norm=res_norm,
                step_norm=step_norm,
                nfev=nfev,
                njeval=njeval,
                nlu=nlu,
                status="nonfinite",
                message="Jacobian evaluation produced nonfinite values.",
            )

        nlu += 1
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                dx = np.linalg.solve(j_mat, -r)
        except np.linalg.LinAlgError:
            return NonlinearResult(
                x=_pack_x(x, is_scalar),
                converged=False,
                iterations=it,
                residual_norm=res_norm,
                step_norm=step_norm,
                nfev=nfev,
                njeval=njeval,
                nlu=nlu,
                status="singular_jacobian",
                message=f"Jacobian matrix is singular at iteration {it}.",
            )

        if not np.all(np.isfinite(dx)):
            return NonlinearResult(
                x=_pack_x(x, is_scalar),
                converged=False,
                iterations=it,
                residual_norm=res_norm,
                step_norm=float("nan"),
                nfev=nfev,
                njeval=njeval,
                nlu=nlu,
                status="singular_jacobian",
                message=f"Linear solve produced nonfinite Newton step at iteration {it}.",
            )

        if damping:
            alpha = 1.0
            accepted = False
            x_next = x
            r_next = r
            res_next = res_norm
            while alpha >= min_alpha:
                x_trial = x + alpha * dx
                if np.all(np.isfinite(x_trial)):
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        r_trial = eval_residual(x_trial)
                    if np.all(np.isfinite(r_trial)):
                        res_trial = float(np.max(np.abs(r_trial)))
                        if res_trial < (1.0 - armijo_c * alpha) * res_norm or res_trial <= tol:
                            x_next = x_trial
                            r_next = r_trial
                            res_next = res_trial
                            accepted = True
                            break
                alpha *= 0.5

            if not accepted:
                # Try the smallest damped step if it is finite; otherwise report nonfinite/failure.
                x_trial = x + min_alpha * dx
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    r_trial = (
                        eval_residual(x_trial)
                        if np.all(np.isfinite(x_trial))
                        else np.array([np.nan])
                    )
                if not np.all(np.isfinite(r_trial)):
                    return NonlinearResult(
                        x=_pack_x(x, is_scalar),
                        converged=False,
                        iterations=it,
                        residual_norm=res_norm,
                        step_norm=float(np.max(np.abs(min_alpha * dx))),
                        nfev=nfev,
                        njeval=njeval,
                        nlu=nlu,
                        status="nonfinite",
                        message=f"Backtracking produced nonfinite residual at iteration {it}.",
                    )
                res_trial = float(np.max(np.abs(r_trial)))
                if res_trial >= res_norm:
                    return NonlinearResult(
                        x=_pack_x(x, is_scalar),
                        converged=False,
                        iterations=it,
                        residual_norm=res_norm,
                        step_norm=float(np.max(np.abs(min_alpha * dx))),
                        nfev=nfev,
                        njeval=njeval,
                        nlu=nlu,
                        status="line_search_failed",
                        message=(
                            "Backtracking line search failed to decrease residual "
                            f"at iteration {it}."
                        ),
                    )
                x_next = x_trial
                r_next = r_trial
                res_next = res_trial
                step_norm = float(np.max(np.abs(min_alpha * dx)))
            else:
                step_norm = float(np.max(np.abs(alpha * dx)))
            x = x_next
            r = r_next
            res_norm = res_next
        else:
            x = x + dx
            step_norm = float(np.max(np.abs(dx)))
            if not np.all(np.isfinite(x)):
                return NonlinearResult(
                    x=_pack_x(x, is_scalar),
                    converged=False,
                    iterations=it,
                    residual_norm=res_norm,
                    step_norm=step_norm,
                    nfev=nfev,
                    njeval=njeval,
                    nlu=nlu,
                    status="nonfinite",
                    message=f"Undamped Newton step produced nonfinite iterate at iteration {it}.",
                )
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                r = eval_residual(x)
            if not np.all(np.isfinite(r)):
                return NonlinearResult(
                    x=_pack_x(x, is_scalar),
                    converged=False,
                    iterations=it,
                    residual_norm=float("nan"),
                    step_norm=step_norm,
                    nfev=nfev,
                    njeval=njeval,
                    nlu=nlu,
                    status="nonfinite",
                    message=f"Residual became nonfinite at iteration {it}.",
                )
            res_norm = float(np.max(np.abs(r)))

        scale = 1.0 + float(np.max(np.abs(x)))
        if res_norm <= tol or (step_norm <= xtol * scale and res_norm <= 10.0 * tol):
            return NonlinearResult(
                x=_pack_x(x, is_scalar),
                converged=True,
                iterations=it,
                residual_norm=res_norm,
                step_norm=step_norm,
                nfev=nfev,
                njeval=njeval,
                nlu=nlu,
                status="converged",
                message=f"Converged in {it} Newton iteration(s).",
            )

    return NonlinearResult(
        x=_pack_x(x, is_scalar),
        converged=False,
        iterations=int(max_iter),
        residual_norm=res_norm,
        step_norm=step_norm,
        nfev=nfev,
        njeval=njeval,
        nlu=nlu,
        status="max_iter_exceeded",
        message=f"Failed to converge within {max_iter} iterations (||r||_inf={res_norm:.3e}).",
    )
