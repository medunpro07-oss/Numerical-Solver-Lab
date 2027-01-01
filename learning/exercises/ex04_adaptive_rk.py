"""Exercise 4: Adaptive embedded Runge-Kutta solver (Dormand-Prince 5(4)).

Rules:
- Use only NumPy and the Python standard library.
- Do NOT import from ``numerical_solver_lab``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def scaled_error_norm(
    err_vec: np.ndarray,
    y_old: np.ndarray,
    y_new: np.ndarray,
    rtol: float,
    atol: float,
) -> float:
    """Compute the scaled RMS local error norm used for adaptive step acceptance.

    scale_i = atol + rtol * max(|y_old_i|, |y_new_i|)
    err = sqrt(mean((err_vec / scale)**2))
    """
    # TODO: Implement scaled RMS norm.
    raise NotImplementedError("TODO: Implement scaled_error_norm")


def compute_next_step_size(
    h: float,
    err_norm: float,
    *,
    order: int = 4,
    safety: float = 0.9,
    min_factor: float = 0.2,
    max_factor: float = 5.0,
    prev_rejected: bool = False,
) -> float:
    """Compute proposed next step size from the embedded error estimate.

    Hints:
    - Optimal scaling exponent is -1 / (order + 1) = -0.2 for a 5(4) pair.
    - Clamp factor to [min_factor, max_factor]; handle err_norm == 0 carefully.
    - When ``prev_rejected`` is True, cap factor <= 1.0 to prevent oscillation.
    """
    # TODO: Implement step-size controller update.
    raise NotImplementedError("TODO: Implement compute_next_step_size")


def dormand_prince_54(
    f: Callable[[float, Any], Any],
    t_span: tuple[float, float],
    y0: float | np.ndarray,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    h0: float | None = None,
    max_steps: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive Dormand-Prince 5(4) integrator with FSAL stage reuse.

    Remember:
    - Reuse k7 as next step's k1 ONLY when the step is ACCEPTED.
    - Never reuse k7 after a rejected step.
    - Clip the final step so t[-1] == t_span[1] exactly.
    """
    # TODO: Define Butcher tableau (Dormand & Prince, 1980) and implement adaptive loop.
    raise NotImplementedError("TODO: Implement dormand_prince_54")
