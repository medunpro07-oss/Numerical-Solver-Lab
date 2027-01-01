"""Student verification tests for Exercise 2 (FD Jacobians & Newton-Raphson).

Run with: pytest learning/tests/test_ex02_nonlinear.py -v
"""

from __future__ import annotations

import numpy as np

from learning.exercises import ex02_jacobian_and_newton as ex02


def test_numerical_jacobian_scalar_and_vector():
    j_s = ex02.numerical_jacobian(lambda x: x**3, 2.0, method="central")
    assert j_s.shape == (1, 1)
    assert abs(j_s[0, 0] - 12.0) < 1e-7

    def g(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] * x[1], np.sin(x[0]) + x[1] ** 2])

    x0 = np.array([1.2, -0.5])
    j_exact = np.array([[x0[1], x0[0]], [np.cos(x0[0]), 2.0 * x0[1]]])
    j_cen = ex02.numerical_jacobian(g, x0, method="central")
    j_fwd = ex02.numerical_jacobian(g, x0, method="forward")
    np.testing.assert_allclose(j_cen, j_exact, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(j_fwd, j_exact, rtol=1e-5, atol=1e-6)


def test_newton_scalar_and_vector():
    x_root, ok, iters = ex02.newton_raphson(lambda x: x**2 - 2.0, 1.5, jac=lambda x: 2.0 * x)
    assert ok and isinstance(x_root, float)
    assert abs(x_root - np.sqrt(2.0)) < 1e-10
    assert iters <= 6

    x_fd, ok_fd, _ = ex02.newton_raphson(lambda x: x**2 - 2.0, 1.5, jac=None)
    assert ok_fd and abs(float(x_fd) - np.sqrt(2.0)) < 1e-10

    def res(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] ** 2 + x[1] ** 2 - 4.0, np.exp(x[0]) + x[1] - 1.0])

    xv, okv, _ = ex02.newton_raphson(res, np.array([1.0, -1.7]))
    assert okv and isinstance(xv, np.ndarray) and xv.shape == (2,)
    assert np.max(np.abs(res(xv))) < 1e-9
