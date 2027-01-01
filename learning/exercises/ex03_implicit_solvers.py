"""Exercise 3: Implicit ODE integrators (Backward Euler & Implicit Trapezoidal).

Rules:
- Use only NumPy, the Python standard library, and your own ``ex02_jacobian_and_newton``.
- Do NOT import from ``numerical_solver_lab``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def backward_euler(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: float | np.ndarray,
    h: float,
    *,
    jac: Callable[[float, Any], Any] | None = None,
    newton_tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate ``dy/dt = f(t, y)`` using Backward Euler.

    At each step, formulate the residual G(z) = z - y_n - h_n * f(t_{n+1}, z) = 0
    and its Jacobian J_G(z) = I - h_n * J_f(t_{n+1}, z) when ``jac`` is given.
    """
    # TODO: Build time grid, loop over steps, and solve G(z) = 0 with Newton-Raphson.
    raise NotImplementedError("TODO: Implement backward_euler")


def implicit_trapezoidal(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: float | np.ndarray,
    h: float,
    *,
    jac: Callable[[float, Any], Any] | None = None,
    newton_tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate ``dy/dt = f(t, y)`` using the Implicit Trapezoidal rule (Crank-Nicolson).

    At each step, solve G(z) = z - y_n - (h_n / 2) * (f_n + f(t_{n+1}, z)) = 0.
    Reuse the converged derivative f(t_{n+1}, y_{n+1}) as f_n on the next step.
    """
    # TODO: Implement Implicit Trapezoidal stepping with analytical or FD Jacobian.
    raise NotImplementedError("TODO: Implement implicit_trapezoidal")
