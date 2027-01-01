"""First-principles ODE solver implementations."""

from numerical_solver_lab.solvers.adaptive import (
    DP54_A,
    DP54_B4,
    DP54_B5,
    DP54_C,
    DP54_E,
    dormand_prince_54,
    rk45_adaptive,
)
from numerical_solver_lab.solvers.base import ODESolution, StepSizeResolutionError
from numerical_solver_lab.solvers.explicit import (
    forward_euler,
    heun_method,
    midpoint_method,
    rk4,
)
from numerical_solver_lab.solvers.implicit import (
    backward_euler,
    implicit_trapezoidal,
)

__all__ = [
    "DP54_A",
    "DP54_B4",
    "DP54_B5",
    "DP54_C",
    "DP54_E",
    "ODESolution",
    "StepSizeResolutionError",
    "backward_euler",
    "dormand_prince_54",
    "forward_euler",
    "heun_method",
    "implicit_trapezoidal",
    "midpoint_method",
    "rk4",
    "rk45_adaptive",
]
