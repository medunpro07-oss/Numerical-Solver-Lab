"""Data structures for scientific ODE benchmark problems."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ODEProblem:
    """Self-contained definition of an initial value problem benchmark."""

    id: str
    name: str
    description: str
    t_span: tuple[float, float]
    y0: float | np.ndarray
    rhs: Callable[[float, Any], Any]
    jacobian: Callable[[float, Any], Any] | None = None
    exact_solution: Callable[[np.ndarray], np.ndarray] | None = None
    invariant: Callable[[np.ndarray], np.ndarray] | None = None
    invariant_name: str | None = None
    parameters: dict[str, float] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    species_names: list[str] = field(default_factory=list)
    is_stiff: bool = False
    stiffness_notes: str = ""
    reference_method: str = "DOP853"
    parameter_provenance: str = "mathematical_benchmark"
