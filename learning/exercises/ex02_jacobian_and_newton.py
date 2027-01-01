"""Exercise 2: Finite-difference Jacobians and damped Newton-Raphson solver.

Rules:
- Use only NumPy and the Python standard library.
- Do NOT import from ``numerical_solver_lab``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def numerical_jacobian(
    g: Callable[[Any], Any],
    x: float | np.ndarray,
    *,
    method: str = "central",
    eps: float | None = None,
) -> np.ndarray:
    """Approximate Jacobian matrix J_{ij} = dg_i / dx_j with shape ``(m, d)``.

    Hints:
    - Choose default step scale from IEEE-754 float64 machine epsilon:
      central -> eps_mach**(1/3), forward -> eps_mach**(1/2).
    - Scale each coordinate perturbation by ``max(1.0, abs(x_j))``.
    - Return a 2D array of shape ``(m, d)`` even for scalar inputs ``(1, 1)``.
    """
    # TODO: Implement forward and central finite-difference Jacobian calculation.
    raise NotImplementedError("TODO: Implement numerical_jacobian")


def newton_raphson(
    residual: Callable[[Any], Any],
    x0: float | np.ndarray,
    *,
    jac: Callable[[Any], Any] | None = None,
    tol: float = 1e-10,
    xtol: float = 1e-12,
    max_iter: int = 50,
    damping: bool = True,
) -> tuple[float | np.ndarray, bool, int]:
    """Solve ``residual(x) = 0`` via Newton-Raphson iteration.

    Returns ``(x, converged, iterations)`` where ``x`` matches the dimensionality
    of ``x0`` (``float`` for scalar, 1D ``np.ndarray`` for vector).
    """
    # TODO: Implement loop solving J * dx = -r with np.linalg.solve,
    # optional backtracking damping, singularity check, and convergence test.
    raise NotImplementedError("TODO: Implement newton_raphson")
