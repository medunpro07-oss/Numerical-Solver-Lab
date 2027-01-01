"""Scientific ODE benchmark suite."""

from numerical_solver_lab.problems.base import ODEProblem
from numerical_solver_lab.problems.benchmarks import (
    consecutive_reactions,
    exponential_decay,
    get_all_benchmarks,
    harmonic_oscillator,
    harmonic_phase_error,
    logistic_growth,
    monod_batch_bioreactor,
    monod_implicit_time,
    robertson_eigenvalues,
    robertson_kinetics,
    stiff_linear_ode,
)

__all__ = [
    "ODEProblem",
    "consecutive_reactions",
    "exponential_decay",
    "get_all_benchmarks",
    "harmonic_oscillator",
    "harmonic_phase_error",
    "logistic_growth",
    "monod_batch_bioreactor",
    "monod_implicit_time",
    "robertson_eigenvalues",
    "robertson_kinetics",
    "stiff_linear_ode",
]
