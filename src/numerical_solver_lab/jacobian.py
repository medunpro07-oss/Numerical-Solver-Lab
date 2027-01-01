"""Finite-difference Jacobian approximations for scalar and vector-valued mappings."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from numerical_solver_lab.solvers.base import ArrayLike

_EPS_MACH = float(np.finfo(np.float64).eps)


def _eval_vec(
    g: Callable[[Any], Any], x_vec: np.ndarray, is_scalar: bool, dim_expected: int | None
) -> np.ndarray:
    """Evaluate mapping ``g`` with scalar/vector input normalization."""
    arg = float(x_vec[0]) if is_scalar else x_vec.copy()
    raw = g(arg)
    out = np.asarray(raw, dtype=np.float64)
    if is_scalar and out.ndim == 0:
        out = out.reshape(1)
    elif out.ndim == 0:
        out = out.reshape(1)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(f"Mapping g(x) must return a scalar or 1D array, got shape {out.shape}.")
    if dim_expected is not None and out.size != dim_expected:
        raise ValueError(f"Inconsistent output dimension: expected {dim_expected}, got {out.size}.")
    return out.copy()


def numerical_jacobian(
    g: Callable[[Any], Any],
    x: ArrayLike,
    *,
    method: str = "central",
    eps: float | None = None,
) -> np.ndarray:
    """Approximate the Jacobian matrix dg/dx using finite differences.

    Parameters
    ----------
    g : callable
        Function mapping scalar or 1D array ``x`` to scalar or 1D array ``g(x)``.
    x : float or 1D array-like
        Point at which to evaluate the Jacobian.
    method : {"central", "forward"}, default "central"
        Central differences (O(eps^2) truncation error, 2d evaluations) or
        forward differences (O(eps) truncation error, d+1 evaluations).
    eps : float or None, default None
        Relative perturbation factor. Defaults to ``eps_mach**(1/3)`` for central
        differences and ``eps_mach**(1/2)`` for forward differences, scaled by
        ``max(1.0, abs(x_j))`` along each coordinate.

    Returns
    -------
    np.ndarray
        Jacobian matrix of shape ``(m, d)`` where ``m = len(g(x))`` and ``d = len(x)``.
    """
    if not callable(g):
        raise ValueError("g must be callable.")
    if method not in {"central", "forward"}:
        raise ValueError(
            f"Unknown finite-difference method '{method}'. Use 'central' or 'forward'."
        )

    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 0:
        x_vec = x_arr.reshape(1).copy()
        is_scalar = True
    elif x_arr.ndim == 1 and x_arr.size > 0:
        x_vec = x_arr.copy()
        is_scalar = False
    else:
        raise ValueError(f"x must be a scalar or non-empty 1D array, got shape {x_arr.shape}.")

    if not np.all(np.isfinite(x_vec)):
        raise ValueError("x must contain only finite values.")

    if eps is None:
        base_eps = _EPS_MACH ** (1.0 / 3.0) if method == "central" else _EPS_MACH**0.5
    else:
        base_eps = float(eps)
        if not np.isfinite(base_eps) or base_eps <= 0.0:
            raise ValueError(f"eps must be finite and strictly positive, got {base_eps}.")

    d = x_vec.size
    if method == "forward":
        g0 = _eval_vec(g, x_vec, is_scalar, None)
        m = g0.size
        jac = np.empty((m, d), dtype=np.float64)
        for j in range(d):
            delta = base_eps * max(1.0, abs(x_vec[j]))
            x_pert = x_vec.copy()
            x_pert[j] += delta
            actual_delta = x_pert[j] - x_vec[j]
            g_pert = _eval_vec(g, x_pert, is_scalar, m)
            jac[:, j] = (g_pert - g0) / actual_delta
        return jac

    # Central difference
    jac_opt: np.ndarray | None = None
    m_dim: int | None = None
    for j in range(d):
        delta = base_eps * max(1.0, abs(x_vec[j]))
        x_plus = x_vec.copy()
        x_minus = x_vec.copy()
        x_plus[j] += delta
        x_minus[j] -= delta
        actual_step = x_plus[j] - x_minus[j]
        g_plus = _eval_vec(g, x_plus, is_scalar, m_dim)
        if jac_opt is None:
            m_dim = g_plus.size
            jac_opt = np.empty((m_dim, d), dtype=np.float64)
        g_minus = _eval_vec(g, x_minus, is_scalar, m_dim)
        jac_opt[:, j] = (g_plus - g_minus) / actual_step

    assert jac_opt is not None
    return jac_opt


def ode_jacobian(
    f: Callable[[float, Any], Any],
    t: float,
    y: ArrayLike,
    *,
    method: str = "central",
    eps: float | None = None,
) -> np.ndarray:
    """Approximate the ODE Jacobian matrix df(t, y)/dy at state ``(t, y)``."""
    t_val = float(t)
    if not np.isfinite(t_val):
        raise ValueError("t must be finite.")
    return numerical_jacobian(lambda state: f(t_val, state), y, method=method, eps=eps)
