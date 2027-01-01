"""Exercise 5: Chemical reaction kinetics and Monod batch bioreactor modeling.

Rules:
- Use only NumPy and the Python standard library.
- Do NOT import from ``numerical_solver_lab``.
"""

from __future__ import annotations

import numpy as np


def consecutive_reactions_rhs(
    t: float, y: np.ndarray, *, k1: float = 1.0, k2: float = 0.4
) -> np.ndarray:
    """Right-hand side d[C_A, C_B, C_C]/dt for series reaction A -> B -> C."""
    # TODO: Implement mass balances for species A, B, and C.
    raise NotImplementedError("TODO: Implement consecutive_reactions_rhs")


def consecutive_reactions_exact(
    t: np.ndarray,
    *,
    k1: float = 1.0,
    k2: float = 0.4,
    c_a0: float = 1.0,
    c_b0: float = 0.0,
    c_c0: float = 0.0,
) -> np.ndarray:
    """Analytical solution for A -> B -> C returning shape ``(len(t), 3)``.

    Must handle both distinct rates (k1 != k2) and equal rates (k1 == k2).
    """
    # TODO: Derive and implement exact concentrations [C_A(t), C_B(t), C_C(t)].
    raise NotImplementedError("TODO: Implement consecutive_reactions_exact")


def monod_rhs(
    t: float,
    y: np.ndarray,
    *,
    mu_max: float = 0.4,
    K_s: float = 0.5,
    Y_xs: float = 0.5,
) -> np.ndarray:
    """Batch bioreactor ODE for state y = [X, S] using Monod growth kinetics."""
    # TODO: Compute specific growth rate mu(S) and return [dX/dt, dS/dt].
    raise NotImplementedError("TODO: Implement monod_rhs")


def monod_jacobian(
    t: float,
    y: np.ndarray,
    *,
    mu_max: float = 0.4,
    K_s: float = 0.5,
    Y_xs: float = 0.5,
) -> np.ndarray:
    """Analytical 2x2 Jacobian df/dy for the Monod batch bioreactor model."""
    # TODO: Differentiate dX/dt and dS/dt with respect to X and S.
    raise NotImplementedError("TODO: Implement monod_jacobian")


def monod_stoichiometric_invariant(y: np.ndarray, *, Y_xs: float = 0.5) -> np.ndarray:
    """Return conserved combination M(t) = X(t) + Y_xs * S(t) along trajectory ``y``."""
    # TODO: Compute conserved total equivalent biomass for array y of shape (N, 2).
    raise NotImplementedError("TODO: Implement monod_stoichiometric_invariant")
