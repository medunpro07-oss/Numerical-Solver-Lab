"""Exercise 1: Explicit fixed-step ODE solvers from first principles.

Rules:
- Use only NumPy and the Python standard library.
- Do NOT import from ``numerical_solver_lab``.
- Every solver must accept scalar OR 1D vector ``y0`` and return ``(t, y)`` where:
  - ``t`` has shape ``(N,)`` with ``t[0] == t_span[0]`` and ``t[-1] == t_span[1]``.
  - ``y`` has shape ``(N,)`` for scalar ``y0`` and ``(N, d)`` for vector ``y0``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def build_time_grid(t_span: tuple[float, float], h: float) -> np.ndarray:
    """Build time grid from ``t_span[0]`` to ``t_span[1]`` with fixed step ``h``.

    Clip the final step so that ``t[-1] == t_span[1]`` exactly when ``(t_end - t0)``
    is not an integer multiple of ``h``.
    """
    # TODO: Validate t_span and h > 0, then construct the 1D float64 time array.
    raise NotImplementedError("TODO: Implement build_time_grid")


def forward_euler(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: float | np.ndarray,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    """First-order Forward Euler method: y_{n+1} = y_n + h_n * f(t_n, y_n)."""
    # TODO: Implement scalar and vector Forward Euler integration.
    raise NotImplementedError("TODO: Implement forward_euler")


def heun_method(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: float | np.ndarray,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Second-order Heun's method (explicit trapezoidal / improved Euler)."""
    # TODO: Implement predictor-corrector stages k1, k2 and update y_{n+1}.
    raise NotImplementedError("TODO: Implement heun_method")


def midpoint_method(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: float | np.ndarray,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Second-order explicit midpoint method."""
    # TODO: Evaluate slope at midpoint (t_n + h/2, y_n + h/2 * k1) and step across h.
    raise NotImplementedError("TODO: Implement midpoint_method")


def rk4(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: float | np.ndarray,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Classical fourth-order Runge-Kutta (RK4) method."""
    # TODO: Compute k1, k2, k3, k4 and combine using weights (1, 2, 2, 1) / 6.
    raise NotImplementedError("TODO: Implement rk4")
