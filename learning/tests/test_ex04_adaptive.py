"""Student verification tests for Exercise 4 (adaptive Dormand-Prince 5(4)).

Run with: pytest learning/tests/test_ex04_adaptive.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from learning.exercises import ex04_adaptive_rk as ex04


def test_scaled_error_norm():
    err = ex04.scaled_error_norm(
        np.array([1e-6, 0.0]), np.array([1.0, 1.0]), np.array([1.0, 1.0]), rtol=1e-6, atol=0.0
    )
    assert err == pytest.approx(np.sqrt(0.5), rel=1e-12)


def test_step_size_controller():
    h_grow = ex04.compute_next_step_size(0.1, 0.01, order=4, safety=0.9)
    assert h_grow > 0.1
    h_capped = ex04.compute_next_step_size(0.1, 1e-10, order=4, max_factor=5.0)
    assert h_capped == pytest.approx(0.5)
    h_after_rej = ex04.compute_next_step_size(0.1, 0.01, order=4, prev_rejected=True)
    assert h_after_rej <= 0.1 + 1e-15


def test_dormand_prince_54_decay_and_oscillator():
    t, y = ex04.dormand_prince_54(lambda t, y: -2.0 * y, (0.0, 4.0), 1.0, rtol=1e-7, atol=1e-10)
    assert t[0] == pytest.approx(0.0) and t[-1] == pytest.approx(4.0)
    assert np.max(np.abs(y - np.exp(-2.0 * t))) < 5e-6

    rhs = lambda t, s: np.array([s[1], -4.0 * s[0]])  # noqa: E731
    t2, y2 = ex04.dormand_prince_54(rhs, (0.0, 10.0), np.array([1.0, 0.0]), rtol=1e-7, atol=1e-10)
    assert y2.shape == (t2.size, 2)
    assert np.max(np.abs(y2[:, 0] - np.cos(2.0 * t2))) < 5e-5
