"""Student verification tests for Exercise 3 (implicit ODE solvers).

Run with: pytest learning/tests/test_ex03_implicit.py -v
"""

from __future__ import annotations

import numpy as np

from learning.exercises import ex03_implicit_solvers as ex03


def test_implicit_decay_accuracy_and_orders():
    lam = 2.0
    rhs = lambda t, y: -lam * y  # noqa: E731
    jac = lambda t, y: -lam  # noqa: E731
    hs = [0.1, 0.05, 0.025, 0.0125]

    be_errs, tr_errs = [], []
    for h in hs:
        t1, y1 = ex03.backward_euler(rhs, (0.0, 2.0), 1.0, h, jac=jac, newton_tol=1e-12)
        t2, y2 = ex03.implicit_trapezoidal(rhs, (0.0, 2.0), 1.0, h, jac=jac, newton_tol=1e-12)
        be_errs.append(float(np.max(np.abs(y1 - np.exp(-lam * t1)))))
        tr_errs.append(float(np.max(np.abs(y2 - np.exp(-lam * t2)))))

    slope_be, _ = np.polyfit(np.log(hs), np.log(be_errs), 1)
    slope_tr, _ = np.polyfit(np.log(hs), np.log(tr_errs), 1)
    assert abs(slope_be - 1.0) < 0.12
    assert abs(slope_tr - 2.0) < 0.12


def test_stiff_prothero_robinson_stability():
    lam = 1000.0
    rhs = lambda t, y: -lam * (y - np.cos(t)) - np.sin(t)  # noqa: E731
    jac = lambda t, y: -lam  # noqa: E731
    t_be, y_be = ex03.backward_euler(rhs, (0.0, 1.0), 2.0, 0.02, jac=jac)
    t_tr, y_tr = ex03.implicit_trapezoidal(rhs, (0.0, 1.0), 2.0, 0.02, jac=jac)
    assert abs(y_be[-1] - np.cos(t_be[-1])) < 1e-3
    assert abs(y_tr[-1] - np.cos(t_tr[-1])) < 1e-2
    assert abs(y_be[1] - np.cos(0.02)) < 0.06
