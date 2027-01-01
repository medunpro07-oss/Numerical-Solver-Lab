"""Diagnostics, error metrics, stability functions, and independent SciPy reference wrapper."""

from __future__ import annotations

import platform
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from numerical_solver_lab.solvers.adaptive import DP54_A, DP54_B5
from numerical_solver_lab.solvers.base import (
    ArrayLike,
    ODESolution,
    normalize_initial_state,
    validate_t_span,
)


def absolute_error(y_num: np.ndarray, y_ref: np.ndarray) -> np.ndarray:
    """Compute pointwise absolute error ``|y_num - y_ref|``."""
    a = np.asarray(y_num, dtype=np.float64)
    b = np.asarray(y_ref, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: y_num {a.shape} vs y_ref {b.shape}.")
    return np.abs(a - b)


def relative_error(y_num: np.ndarray, y_ref: np.ndarray, *, floor: float = 1e-15) -> np.ndarray:
    """Compute pointwise relative error ``|y_num - y_ref| / max(|y_ref|, floor)``."""
    a = np.asarray(y_num, dtype=np.float64)
    b = np.asarray(y_ref, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: y_num {a.shape} vs y_ref {b.shape}.")
    if floor <= 0.0 or not np.isfinite(floor):
        raise ValueError(f"floor must be finite and strictly positive, got {floor}.")
    denom = np.maximum(np.abs(b), floor)
    return np.abs(a - b) / denom


def max_abs_error(y_num: np.ndarray, y_ref: np.ndarray) -> float:
    """Return global maximum absolute error across all times and components."""
    return float(np.max(absolute_error(y_num, y_ref)))


def rmse(y_num: np.ndarray, y_ref: np.ndarray) -> float:
    """Return root mean squared error across all times and components."""
    diff = np.asarray(y_num, dtype=np.float64) - np.asarray(y_ref, dtype=np.float64)
    return float(np.sqrt(np.mean(diff**2)))


def compute_error_metrics(
    y_num: np.ndarray, y_ref: np.ndarray, *, rel_floor: float = 1e-15
) -> dict[str, float]:
    """Compute summary absolute, relative, RMSE, norm-relative, and endpoint errors."""
    abs_err = absolute_error(y_num, y_ref)
    rel_err = relative_error(y_num, y_ref, floor=rel_floor)
    ref_arr = np.asarray(y_ref, dtype=np.float64)
    endpoint_err = float(np.max(abs_err[-1])) if abs_err.ndim >= 1 else float(abs_err)
    max_abs = float(np.max(abs_err))
    if np.isfinite(max_abs) and max_abs > 0.0:
        rmse_val = max_abs * float(np.sqrt(np.mean((abs_err / max_abs) ** 2)))
        err_l2 = max_abs * float(np.sqrt(np.sum((abs_err / max_abs) ** 2)))
    elif max_abs == 0.0:
        rmse_val = 0.0
        err_l2 = 0.0
    else:
        rmse_val = max_abs
        err_l2 = max_abs

    ref_max = float(np.max(np.abs(ref_arr)))
    if np.isfinite(ref_max) and ref_max > 0.0:
        ref_l2 = ref_max * float(np.sqrt(np.sum((np.abs(ref_arr) / ref_max) ** 2)))
    else:
        ref_l2 = 0.0

    rel_l2_error = err_l2 / max(ref_l2, rel_floor) if np.isfinite(err_l2) else err_l2
    rel_max_error = max_abs / max(ref_max, rel_floor) if np.isfinite(max_abs) else max_abs
    return {
        "max_abs_error": max_abs,
        "mean_abs_error": float(np.mean(abs_err)),
        "rmse": rmse_val,
        "max_rel_error": float(np.max(rel_err)),
        "rel_l2_error": float(rel_l2_error),
        "rel_max_error": float(rel_max_error),
        "endpoint_abs_error": endpoint_err,
    }


def estimate_convergence_order(
    step_sizes: Sequence[float] | np.ndarray,
    errors: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Estimate empirical convergence order via ordinary least squares on log-log axes.

    Fits ``log(E) = p * log(h) + c`` and returns slope ``order = p``, ``intercept = c``,
    coefficient of determination ``r_squared``, and adjacent ``pairwise_orders``.
    """
    h = np.asarray(step_sizes, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    if h.ndim != 1 or e.ndim != 1 or h.size != e.size:
        raise ValueError("step_sizes and errors must be 1D arrays of equal length.")
    if h.size < 2:
        raise ValueError("At least two (h, error) pairs are required to estimate order.")
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(e))):
        raise ValueError("step_sizes and errors must be finite.")
    if np.any(h <= 0.0) or np.any(e <= 0.0):
        raise ValueError("step_sizes and errors must be strictly positive for log-log regression.")

    log_h = np.log(h)
    log_e = np.log(e)
    design = np.column_stack([log_h, np.ones_like(log_h)])
    coeffs, _, _, _ = np.linalg.lstsq(design, log_e, rcond=None)
    slope = float(coeffs[0])
    intercept = float(coeffs[1])

    pred = slope * log_h + intercept
    ss_res = float(np.sum((log_e - pred) ** 2))
    ss_tot = float(np.sum((log_e - np.mean(log_e)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0

    # Pairwise slopes ordered from coarse (largest h) to fine (smallest h).
    idx = np.argsort(h)[::-1]
    h_sorted = h[idx]
    e_sorted = e[idx]
    pairwise = [
        float(np.log(e_sorted[i] / e_sorted[i + 1]) / np.log(h_sorted[i] / h_sorted[i + 1]))
        for i in range(h_sorted.size - 1)
    ]

    return {
        "order": slope,
        "intercept": intercept,
        "r_squared": r_squared,
        "pairwise_orders": pairwise,
    }


def _explicit_rk_stability(a_mat: np.ndarray, b_vec: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Compute exact stability polynomial R(z) = 1 + sum_{k=1}^s (b^T A^{k-1} 1) z^k."""
    s = b_vec.size
    ones = np.ones(s, dtype=np.float64)
    vec = ones.copy()
    r = np.ones_like(z, dtype=np.complex128)
    z_pow = z.astype(np.complex128)
    for _ in range(s):
        coeff = float(b_vec @ vec)
        r = r + coeff * z_pow
        vec = a_mat @ vec
        z_pow = z_pow * z
    return r


def stability_function(method: str, z: ArrayLike | complex | np.ndarray) -> np.ndarray:
    """Evaluate the linear stability function ``R(z)`` for a supported ODE method.

    For explicit Runge-Kutta methods, ``R(z)`` is computed directly from the Butcher
    tableau ``(A, b)``.
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    name = method.lower()

    if name == "forward_euler":
        a_mat = np.zeros((1, 1), dtype=np.float64)
        b_vec = np.array([1.0], dtype=np.float64)
        return _explicit_rk_stability(a_mat, b_vec, z_arr)
    if name == "heun_method":
        a_mat = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        b_vec = np.array([0.5, 0.5], dtype=np.float64)
        return _explicit_rk_stability(a_mat, b_vec, z_arr)
    if name == "midpoint_method":
        a_mat = np.array([[0.0, 0.0], [0.5, 0.0]], dtype=np.float64)
        b_vec = np.array([0.0, 1.0], dtype=np.float64)
        return _explicit_rk_stability(a_mat, b_vec, z_arr)
    if name == "rk4":
        a_mat = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        b_vec = np.array([1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0], dtype=np.float64)
        return _explicit_rk_stability(a_mat, b_vec, z_arr)
    if name in {"dormand_prince_54", "dp54", "rk45"}:
        return _explicit_rk_stability(DP54_A, DP54_B5, z_arr)
    if name == "backward_euler":
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / (1.0 - z_arr)
    if name == "implicit_trapezoidal":
        with np.errstate(divide="ignore", invalid="ignore"):
            return (1.0 + 0.5 * z_arr) / (1.0 - 0.5 * z_arr)

    raise ValueError(f"Unsupported method '{method}' for stability function evaluation.")


def compute_stability_region(
    method: str,
    re_lim: tuple[float, float] = (-5.0, 2.0),
    im_lim: tuple[float, float] = (-4.0, 4.0),
    resolution: int = 400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute grid ``(X, Y, |R(X + iY)|)`` for plotting absolute stability regions."""
    if resolution < 10:
        raise ValueError("resolution must be at least 10.")
    re_vals = np.linspace(re_lim[0], re_lim[1], resolution)
    im_vals = np.linspace(im_lim[0], im_lim[1], resolution)
    xx, yy = np.meshgrid(re_vals, im_vals)
    zz = xx + 1j * yy
    mag = np.abs(stability_function(method, zz))
    return xx, yy, mag


def conservation_residual(
    values: np.ndarray, reference_value: float | None = None
) -> dict[str, float]:
    """Compute absolute and relative drift of a conserved scalar quantity over time."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty 1D array.")
    ref = float(arr[0]) if reference_value is None else float(reference_value)
    drift = np.abs(arr - ref)
    max_abs = float(np.max(drift))
    denom = max(abs(ref), 1e-15)
    return {
        "reference": ref,
        "final": float(arr[-1]),
        "max_abs_drift": max_abs,
        "max_rel_drift": max_abs / denom,
        "final_abs_drift": float(drift[-1]),
    }


def positivity_violation(y: np.ndarray) -> dict[str, float | int]:
    """Quantify negative excursions below zero for non-negative physical quantities."""
    arr = np.asarray(y, dtype=np.float64)
    min_val = float(np.min(arr))
    neg_mask = arr < 0.0
    return {
        "min_value": min_val,
        "max_negativity": float(max(0.0, -min_val)),
        "num_negative_entries": int(np.sum(neg_mask)),
    }


def solve_scipy_reference(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: ArrayLike,
    *,
    t_eval: Sequence[float] | np.ndarray | None = None,
    method: str = "DOP853",
    jac: Callable[[float, Any], Any] | None = None,
    rtol: float = 1e-12,
    atol: float | Sequence[float] = 1e-14,
) -> ODESolution:
    """Run SciPy's ``solve_ivp`` strictly as an external comparison reference.

    Note: SciPy reference integrations are high-accuracy numerical approximations,
    not exact analytical ground truth.
    """
    t0, t_end = validate_t_span(t_span)
    y0_vec, is_scalar = normalize_initial_state(y0)

    def fun_scipy(t: float, y_arr: np.ndarray) -> np.ndarray:
        arg = float(y_arr[0]) if is_scalar else y_arr
        out = np.asarray(f(t, arg), dtype=np.float64)
        return out.reshape(y0_vec.size)

    jac_scipy = None
    if jac is not None and method in {"Radau", "BDF", "LSODA"}:

        def _jac_wrap(t: float, y_arr: np.ndarray) -> np.ndarray:
            arg = float(y_arr[0]) if is_scalar else y_arr
            j_out = np.asarray(jac(t, arg), dtype=np.float64)
            return j_out.reshape(y0_vec.size, y0_vec.size)

        jac_scipy = _jac_wrap

    t_eval_arr = None if t_eval is None else np.asarray(t_eval, dtype=np.float64)
    ivp_kwargs: dict[str, Any] = {
        "method": method,
        "rtol": rtol,
        "atol": atol,
    }
    if t_eval_arr is not None:
        ivp_kwargs["dense_output"] = True
    if jac_scipy is not None:
        ivp_kwargs["jac"] = jac_scipy

    start = time.perf_counter()
    res = solve_ivp(fun_scipy, (t0, t_end), y0_vec, **ivp_kwargs)
    if t_eval_arr is not None and res.success and res.sol is not None:
        y_mat = res.sol(t_eval_arr).T.copy()
        t_out = t_eval_arr.copy()
    else:
        y_mat = res.y.T.copy()
        t_out = res.t.copy()
    runtime_s = time.perf_counter() - start

    # Transpose SciPy (d, N) output into repository convention (N,) or (N, d).
    y_out = y_mat[:, 0].copy() if is_scalar else y_mat
    return ODESolution(
        t=t_out,
        y=y_out,
        method=f"scipy_{method}",
        success=bool(res.success),
        status="success" if res.success else "scipy_failure",
        message=str(res.message),
        nfev=int(res.nfev),
        njeval=int(res.njev),
        nlu=int(res.nlu),
        n_steps=max(0, int(res.t.size - 1)),
        runtime_s=runtime_s,
        metadata={
            "rtol": rtol,
            "atol": atol,
            "reference_only": True,
            "step_count_source": "internal_solver_grid",
        },
    )


def collect_environment_metadata() -> dict[str, Any]:
    """Collect Python, OS, and scientific package versions for reproducible records."""
    import matplotlib
    import pandas
    import scipy
    import sympy

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "sympy": sympy.__version__,
            "pandas": pandas.__version__,
        },
    }
