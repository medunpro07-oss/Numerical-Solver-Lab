"""Numerical Solver Laboratory: first-principles ODE methods and benchmarks."""

from numerical_solver_lab.diagnostics import (
    absolute_error,
    collect_environment_metadata,
    compute_error_metrics,
    compute_stability_region,
    conservation_residual,
    estimate_convergence_order,
    max_abs_error,
    positivity_violation,
    relative_error,
    rmse,
    solve_scipy_reference,
    stability_function,
)
from numerical_solver_lab.jacobian import numerical_jacobian, ode_jacobian
from numerical_solver_lab.nonlinear import NonlinearResult, newton_raphson
from numerical_solver_lab.solvers import (
    ODESolution,
    backward_euler,
    dormand_prince_54,
    forward_euler,
    heun_method,
    implicit_trapezoidal,
    midpoint_method,
    rk4,
    rk45_adaptive,
)

__version__ = "0.1.0"

__all__ = [
    "NonlinearResult",
    "ODESolution",
    "__version__",
    "absolute_error",
    "backward_euler",
    "collect_environment_metadata",
    "compute_error_metrics",
    "compute_stability_region",
    "conservation_residual",
    "dormand_prince_54",
    "estimate_convergence_order",
    "forward_euler",
    "heun_method",
    "implicit_trapezoidal",
    "max_abs_error",
    "midpoint_method",
    "newton_raphson",
    "numerical_jacobian",
    "ode_jacobian",
    "positivity_violation",
    "relative_error",
    "rk4",
    "rk45_adaptive",
    "rmse",
    "solve_scipy_reference",
    "stability_function",
]
