"""Student verification tests for Exercise 5 (chemical kinetics & Monod bioreactor).

Run with: pytest learning/tests/test_ex05_bioprocess.py -v
"""

from __future__ import annotations

import numpy as np

from learning.exercises import ex05_bioprocess_models as ex05


def test_consecutive_reactions_distinct_and_equal():
    t = np.linspace(0.0, 5.0, 21)
    y = ex05.consecutive_reactions_exact(t, k1=1.0, k2=0.4, c_a0=1.0, c_b0=0.0, c_c0=0.0)
    assert y.shape == (21, 3)
    np.testing.assert_allclose(np.sum(y, axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(
        ex05.consecutive_reactions_rhs(0.0, y[0], k1=1.0, k2=0.4), [-1.0, 1.0, 0.0], atol=1e-14
    )

    y_eq = ex05.consecutive_reactions_exact(t, k1=0.7, k2=0.7, c_a0=1.0, c_b0=0.0, c_c0=0.0)
    np.testing.assert_allclose(np.sum(y_eq, axis=1), 1.0, atol=1e-14)
    assert np.all(np.isfinite(y_eq))
    # Peak of B occurs at t = 1 / k = 1 / 0.7 with value exp(-1).
    cb_peak = ex05.consecutive_reactions_exact(np.array([1.0 / 0.7]), k1=0.7, k2=0.7)[0, 1]
    assert abs(cb_peak - np.exp(-1.0)) < 1e-12


def test_monod_model_and_jacobian():
    y = np.array([1.2, 3.5])
    rhs = ex05.monod_rhs(0.0, y, mu_max=0.4, K_s=0.5, Y_xs=0.5)
    assert rhs.shape == (2,)
    assert rhs[0] > 0.0 and rhs[1] < 0.0
    assert abs(rhs[0] + 0.5 * rhs[1]) < 1e-14

    j_ana = ex05.monod_jacobian(0.0, y, mu_max=0.4, K_s=0.5, Y_xs=0.5)
    assert j_ana.shape == (2, 2)
    eps = 1e-7
    j_fd = np.zeros((2, 2))
    for col in range(2):
        dy = np.zeros(2)
        dy[col] = eps
        j_fd[:, col] = (
            ex05.monod_rhs(0.0, y + dy, mu_max=0.4, K_s=0.5, Y_xs=0.5)
            - ex05.monod_rhs(0.0, y - dy, mu_max=0.4, K_s=0.5, Y_xs=0.5)
        ) / (2.0 * eps)
    np.testing.assert_allclose(j_ana, j_fd, rtol=1e-7, atol=1e-9)

    inv = ex05.monod_stoichiometric_invariant(np.array([[0.1, 10.0], [2.6, 5.0]]), Y_xs=0.5)
    np.testing.assert_allclose(inv, [5.1, 5.1], atol=1e-14)
