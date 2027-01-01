"""Scientific ODE benchmark suite (Benchmarks A through G)."""

from __future__ import annotations

import numpy as np

from numerical_solver_lab.problems.base import ODEProblem


def exponential_decay(
    lam: float = 2.0,
    y0: float = 1.0,
    t_span: tuple[float, float] = (0.0, 5.0),
) -> ODEProblem:
    """Benchmark A: First-order linear exponential decay ``dy/dt = -lambda * y``."""
    if lam <= 0.0:
        raise ValueError(f"Decay constant lam must be positive, got {lam}.")

    def rhs(t: float, y: float) -> float:
        _ = t
        return -lam * float(y)

    def jacobian(t: float, y: float) -> float:
        _ = (t, y)
        return -lam

    def exact(t: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=np.float64)
        return y0 * np.exp(-lam * (t_arr - t_span[0]))

    return ODEProblem(
        id="A",
        name="Exponential Decay",
        description="Scalar linear first-order decay dy/dt = -lambda * y with exact solution.",
        t_span=t_span,
        y0=float(y0),
        rhs=rhs,
        jacobian=jacobian,
        exact_solution=exact,
        parameters={"lam": float(lam), "y0": float(y0)},
        units={"t": "s", "y": "mol/L", "lam": "1/s"},
        species_names=["y"],
        is_stiff=False,
        stiffness_notes=(
            f"Single eigenvalue -lambda = {-lam}; non-stiff for modest lambda * T. "
            f"Forward Euler stability requires h <= 2/lambda = {2.0 / lam:.4g} s."
        ),
        reference_method="DOP853",
        parameter_provenance="mathematical_benchmark",
    )


def logistic_growth(
    r: float = 1.5,
    K: float = 10.0,
    y0: float = 0.5,
    t_span: tuple[float, float] = (0.0, 10.0),
) -> ODEProblem:
    """Benchmark B: Logistic growth ``dy/dt = r * y * (1 - y / K)``."""
    if r <= 0.0 or K <= 0.0 or y0 <= 0.0:
        raise ValueError("Parameters r, K, and y0 must be strictly positive.")

    def rhs(t: float, y: float) -> float:
        _ = t
        y_val = float(y)
        return r * y_val * (1.0 - y_val / K)

    def jacobian(t: float, y: float) -> float:
        _ = t
        y_val = float(y)
        return r * (1.0 - 2.0 * y_val / K)

    def exact(t: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=np.float64)
        ratio = (K - y0) / y0
        return K / (1.0 + ratio * np.exp(-r * (t_arr - t_span[0])))

    return ODEProblem(
        id="B",
        name="Logistic Growth",
        description="Nonlinear scalar population/biomass growth with carrying capacity K.",
        t_span=t_span,
        y0=float(y0),
        rhs=rhs,
        jacobian=jacobian,
        exact_solution=exact,
        parameters={"r": float(r), "K": float(K), "y0": float(y0)},
        units={"t": "h", "y": "g/L", "r": "1/h", "K": "g/L"},
        species_names=["y"],
        is_stiff=False,
        stiffness_notes="Non-stiff smooth sigmoid transitioning from exponential phase to K.",
        reference_method="DOP853",
        parameter_provenance="illustrative_biological_model",
    )


def harmonic_oscillator(
    omega: float = 2.0,
    x0: float = 1.0,
    v0: float = 0.0,
    t_span: tuple[float, float] = (0.0, 20.0),
) -> ODEProblem:
    """Benchmark C: Undamped harmonic oscillator ``x'' + omega^2 * x = 0``."""
    if omega <= 0.0:
        raise ValueError(f"Angular frequency omega must be positive, got {omega}.")

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        _ = t
        x, v = float(y[0]), float(y[1])
        return np.array([v, -(omega**2) * x], dtype=np.float64)

    def jacobian(t: float, y: np.ndarray) -> np.ndarray:
        _ = (t, y)
        return np.array([[0.0, 1.0], [-(omega**2), 0.0]], dtype=np.float64)

    def exact(t: np.ndarray) -> np.ndarray:
        dt = np.asarray(t, dtype=np.float64) - t_span[0]
        c = np.cos(omega * dt)
        s = np.sin(omega * dt)
        x = x0 * c + (v0 / omega) * s
        v = -x0 * omega * s + v0 * c
        return np.column_stack([x, v])

    def energy(y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64)
        return 0.5 * (arr[:, 1] ** 2 + (omega**2) * arr[:, 0] ** 2)

    return ODEProblem(
        id="C",
        name="Harmonic Oscillator",
        description=(
            "Undamped second-order oscillator converted to a 2D Hamiltonian first-order system "
            "dx/dt = v, dv/dt = -omega^2 * x."
        ),
        t_span=t_span,
        y0=np.array([x0, v0], dtype=np.float64),
        rhs=rhs,
        jacobian=jacobian,
        exact_solution=exact,
        invariant=energy,
        invariant_name="Mechanical Energy 0.5*(v^2 + omega^2*x^2)",
        parameters={"omega": float(omega), "x0": float(x0), "v0": float(v0)},
        units={"t": "s", "x": "m", "v": "m/s", "omega": "rad/s", "energy": "m^2/s^2"},
        species_names=["x", "v"],
        is_stiff=False,
        stiffness_notes=(
            f"Purely imaginary eigenvalues +/- {omega}i; tests phase accuracy and energy drift. "
            "Forward Euler has |R(ih*omega)| > 1 for every h > 0 and always gains energy."
        ),
        reference_method="DOP853",
        parameter_provenance="mathematical_benchmark",
    )


def harmonic_phase_error(
    t: np.ndarray,
    y: np.ndarray,
    omega: float = 2.0,
    x0: float = 1.0,
    v0: float = 0.0,
    t0: float = 0.0,
) -> np.ndarray:
    """Compute unwrapped phase error theta_num(t) - theta_exact(t) in radians."""
    arr = np.asarray(y, dtype=np.float64)
    theta_num = np.unwrap(np.arctan2(-arr[:, 1] / omega, arr[:, 0]))
    theta_0 = float(np.arctan2(-v0 / omega, x0))
    theta_exact = theta_0 + omega * (np.asarray(t, dtype=np.float64) - t0)
    return theta_num - theta_exact


def stiff_linear_ode(
    lam: float = 1000.0,
    y0: float = 2.0,
    t_span: tuple[float, float] = (0.0, 1.0),
) -> ODEProblem:
    """Benchmark D: Prothero-Robinson stiff linear ODE.

    ``dy/dt = -lambda * (y - cos(t)) - sin(t)`` with exact solution
    ``y(t) = cos(t) + (y0 - 1) * exp(-lambda * t)`` (for ``t0 = 0``).
    """
    if lam <= 0.0:
        raise ValueError(f"Stiffness parameter lam must be positive, got {lam}.")
    t0 = t_span[0]
    c_init = y0 - float(np.cos(t0))

    def rhs(t: float, y: float) -> float:
        return -lam * (float(y) - float(np.cos(t))) - float(np.sin(t))

    def jacobian(t: float, y: float) -> float:
        _ = (t, y)
        return -lam

    def exact(t: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=np.float64)
        return np.cos(t_arr) + c_init * np.exp(-lam * (t_arr - t0))

    return ODEProblem(
        id="D",
        name="Stiff Linear ODE (Prothero-Robinson)",
        description=(
            "Stiff scalar linear ODE dy/dt = -lambda*(y - cos(t)) - sin(t) combining "
            "an O(1/lambda) fast transient with an O(1) smooth forced manifold."
        ),
        t_span=t_span,
        y0=float(y0),
        rhs=rhs,
        jacobian=jacobian,
        exact_solution=exact,
        parameters={"lam": float(lam), "y0": float(y0)},
        units={"t": "s", "y": "dimensionless", "lam": "1/s"},
        species_names=["y"],
        is_stiff=True,
        stiffness_notes=(
            f"Eigenvalue -lambda = {-lam}. Explicit stability limits are severe: "
            f"Forward Euler h <= {2.0 / lam:.3e}, RK4 h <= {2.7852935634 / lam:.3e}. "
            "Also exhibits Prothero-Robinson stiff order reduction for fixed h >> 1/lambda."
        ),
        reference_method="Radau",
        parameter_provenance="classic_literature_prothero_robinson_1974",
    )


def robertson_kinetics(
    k1: float = 0.04,
    k2: float = 3.0e7,
    k3: float = 1.0e4,
    y0: tuple[float, float, float] | np.ndarray = (1.0, 0.0, 0.0),
    t_span: tuple[float, float] = (0.0, 40.0),
) -> ODEProblem:
    """Benchmark E: Classic stiff Robertson chemical kinetics system (1966)."""
    y0_arr = np.asarray(y0, dtype=np.float64)
    if y0_arr.shape != (3,):
        raise ValueError("Robertson y0 must have 3 species concentrations.")

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        _ = t
        y1, y2, y3 = float(y[0]), float(y[1]), float(y[2])
        dy1 = -k1 * y1 + k3 * y2 * y3
        dy2 = k1 * y1 - k2 * (y2**2) - k3 * y2 * y3
        dy3 = k2 * (y2**2)
        return np.array([dy1, dy2, dy3], dtype=np.float64)

    def jacobian(t: float, y: np.ndarray) -> np.ndarray:
        _ = t
        y2, y3 = float(y[1]), float(y[2])
        return np.array(
            [
                [-k1, k3 * y3, k3 * y2],
                [k1, -2.0 * k2 * y2 - k3 * y3, -k3 * y2],
                [0.0, 2.0 * k2 * y2, 0.0],
            ],
            dtype=np.float64,
        )

    def total_mass(y: np.ndarray) -> np.ndarray:
        return np.sum(np.asarray(y, dtype=np.float64), axis=1)

    return ODEProblem(
        id="E",
        name="Robertson Chemical Kinetics",
        description=(
            "Nonlinear three-species autocatalytic stiff reaction network (Robertson, 1966) "
            "with rate constants spanning nine orders of magnitude."
        ),
        t_span=t_span,
        y0=y0_arr.copy(),
        rhs=rhs,
        jacobian=jacobian,
        exact_solution=None,
        invariant=total_mass,
        invariant_name="Total species mass y1 + y2 + y3",
        parameters={"k1": float(k1), "k2": float(k2), "k3": float(k3)},
        units={"t": "s", "y1": "dimensionless", "y2": "dimensionless", "y3": "dimensionless"},
        species_names=["y1", "y2", "y3"],
        is_stiff=True,
        stiffness_notes=(
            "Extremely stiff nonlinear ODE: Jacobian eigenvalues span from 0 (mass conservation) "
            "to ~ -1e3..-2e3 s^-1 while the slow reaction evolves up to t = 1e5..1e11 s. "
            "Species y2 stays at O(1e-5), demanding tight tolerances and positivity checks."
        ),
        reference_method="Radau",
        parameter_provenance="classic_literature_robertson_1966",
    )


def robertson_eigenvalues(
    y: np.ndarray,
    k1: float = 0.04,
    k2: float = 3.0e7,
    k3: float = 1.0e4,
) -> tuple[np.ndarray, float]:
    """Return sorted Jacobian eigenvalues and nonzero stiffness ratio at state ``y``."""
    prob = robertson_kinetics(k1=k1, k2=k2, k3=k3)
    assert prob.jacobian is not None
    j_mat = prob.jacobian(0.0, np.asarray(y, dtype=np.float64))
    eigvals = np.linalg.eigvals(j_mat)
    # Sort by real part ascending (most negative first).
    order = np.argsort(np.real(eigvals))
    eigvals = eigvals[order]
    mags = np.abs(eigvals)
    # Exclude the structural zero eigenvalue arising from y1 + y2 + y3 = const.
    nonzero = mags[mags > 1e-12 * np.max(mags)]
    if nonzero.size >= 2:
        ratio = float(np.max(nonzero) / np.min(nonzero))
    else:
        ratio = float("inf")
    return eigvals, ratio


def consecutive_reactions(
    k1: float = 1.0,
    k2: float = 0.4,
    c_a0: float = 1.0,
    c_b0: float = 0.0,
    c_c0: float = 0.0,
    t_span: tuple[float, float] = (0.0, 10.0),
) -> ODEProblem:
    """Benchmark F: First-order consecutive chemical reactions A -> B -> C."""
    if k1 <= 0.0 or k2 <= 0.0:
        raise ValueError("Rate constants k1 and k2 must be strictly positive.")
    t0 = t_span[0]

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        _ = t
        ca, cb, _cc = float(y[0]), float(y[1]), float(y[2])
        return np.array([-k1 * ca, k1 * ca - k2 * cb, k2 * cb], dtype=np.float64)

    def jacobian(t: float, y: np.ndarray) -> np.ndarray:
        _ = (t, y)
        return np.array(
            [
                [-k1, 0.0, 0.0],
                [k1, -k2, 0.0],
                [0.0, k2, 0.0],
            ],
            dtype=np.float64,
        )

    def exact(t: np.ndarray) -> np.ndarray:
        dt = np.asarray(t, dtype=np.float64) - t0
        e1 = np.exp(-k1 * dt)
        ca = c_a0 * e1
        if abs(k1 - k2) <= 1e-12 * max(k1, k2):
            # Degenerate limit k1 == k2 (avoids 0/0 cancellation).
            cb = (c_b0 + k1 * c_a0 * dt) * e1
        else:
            e2 = np.exp(-k2 * dt)
            cb = c_b0 * e2 + c_a0 * (k1 / (k2 - k1)) * (e1 - e2)
        c_total = c_a0 + c_b0 + c_c0
        cc = c_total - ca - cb
        return np.column_stack([ca, cb, cc])

    def total_concentration(y: np.ndarray) -> np.ndarray:
        return np.sum(np.asarray(y, dtype=np.float64), axis=1)

    return ODEProblem(
        id="F",
        name="Consecutive Reactions (A -> B -> C)",
        description=(
            "Linear first-order series chemical reaction network A -> B -> C modeled "
            "via isothermal constant-volume batch mass balances."
        ),
        t_span=t_span,
        y0=np.array([c_a0, c_b0, c_c0], dtype=np.float64),
        rhs=rhs,
        jacobian=jacobian,
        exact_solution=exact,
        invariant=total_concentration,
        invariant_name="Total molar concentration C_A + C_B + C_C",
        parameters={
            "k1": float(k1),
            "k2": float(k2),
            "c_a0": float(c_a0),
            "c_b0": float(c_b0),
            "c_c0": float(c_c0),
        },
        units={
            "t": "min",
            "C_A": "mol/L",
            "C_B": "mol/L",
            "C_C": "mol/L",
            "k1": "1/min",
            "k2": "1/min",
        },
        species_names=["C_A", "C_B", "C_C"],
        is_stiff=(max(k1, k2) / min(k1, k2)) > 100.0,
        stiffness_notes=(
            f"Eigenvalues are {-k1}, {-k2}, and 0 (conservation); "
            f"stiffness ratio = {max(k1, k2) / min(k1, k2):.3g}."
        ),
        reference_method="DOP853",
        parameter_provenance="illustrative_chemical_kinetics",
    )


def monod_batch_bioreactor(
    mu_max: float = 0.4,
    K_s: float = 0.5,
    Y_xs: float = 0.5,
    X0: float = 0.1,
    S0: float = 10.0,
    t_span: tuple[float, float] = (0.0, 20.0),
) -> ODEProblem:
    """Benchmark G: Simplified isothermal batch bioreactor with Monod kinetics.

    Assumptions:
    - Perfectly mixed constant-volume batch reactor with single limiting substrate.
    - No cell death, endogenous decay, maintenance energy, or product/substrate inhibition.
    - Constant biomass-on-substrate yield coefficient ``Y_xs``.
    - Parameters are illustrative textbook values (NOT experimentally validated).
    """
    if mu_max <= 0.0 or K_s <= 0.0 or Y_xs <= 0.0:
        raise ValueError("mu_max, K_s, and Y_xs must be strictly positive.")
    if X0 <= 0.0 or S0 < 0.0:
        raise ValueError("X0 must be positive and S0 must be non-negative.")

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        _ = t
        x_val, s_val = float(y[0]), float(y[1])
        mu = mu_max * s_val / (K_s + s_val)
        dx = mu * x_val
        ds = -(mu / Y_xs) * x_val
        return np.array([dx, ds], dtype=np.float64)

    def jacobian(t: float, y: np.ndarray) -> np.ndarray:
        _ = t
        x_val, s_val = float(y[0]), float(y[1])
        denom = K_s + s_val
        mu = mu_max * s_val / denom
        dmu_ds = mu_max * K_s / (denom**2)
        return np.array(
            [
                [mu, x_val * dmu_ds],
                [-mu / Y_xs, -(x_val / Y_xs) * dmu_ds],
            ],
            dtype=np.float64,
        )

    def stoichiometric_invariant(y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64)
        return arr[:, 0] + Y_xs * arr[:, 1]

    return ODEProblem(
        id="G",
        name="Monod Batch Bioreactor",
        description=(
            "Coupled batch microbial growth (X) and substrate consumption (S) model "
            "using Monod saturation kinetics with constant yield Y_{X/S}."
        ),
        t_span=t_span,
        y0=np.array([X0, S0], dtype=np.float64),
        rhs=rhs,
        jacobian=jacobian,
        exact_solution=None,
        invariant=stoichiometric_invariant,
        invariant_name="Stoichiometric balance X + Y_{X/S} * S",
        parameters={
            "mu_max": float(mu_max),
            "K_s": float(K_s),
            "Y_xs": float(Y_xs),
            "X0": float(X0),
            "S0": float(S0),
        },
        units={
            "t": "h",
            "X": "g/L",
            "S": "g/L",
            "mu_max": "1/h",
            "K_s": "g/L",
            "Y_xs": "g/g",
        },
        species_names=["X", "S"],
        is_stiff=False,
        stiffness_notes=(
            "Non-stiff for illustrative parameters. Note that the substrate-depletion knee "
            "creates locally higher curvature around S ~ K_s, where adaptive stepping concentrates "
            "grid points. Note also the singularity at S = -K_s if an overshoot ever occurred."
        ),
        reference_method="DOP853",
        parameter_provenance="illustrative_textbook",
    )


def monod_implicit_time(
    S: np.ndarray | float,
    mu_max: float = 0.4,
    K_s: float = 0.5,
    Y_xs: float = 0.5,
    X0: float = 0.1,
    S0: float = 10.0,
    t0: float = 0.0,
) -> np.ndarray:
    """Exact implicit time-concentration relation t(S) for the batch Monod ODE.

    Derived by substituting ``X(S) = X0 + Y_xs * (S0 - S)`` into ``dS/dt`` and
    integrating by partial fractions:
    ``t(S) - t0 = (1/mu_max) * [ (K_s*Y_xs/M + 1) * ln(X(S)/X0) - (K_s*Y_xs/M) * ln(S/S0) ]``,
    where ``M = X0 + Y_xs * S0``.
    """
    s_arr = np.asarray(S, dtype=np.float64)
    if np.any(s_arr <= 0.0) or np.any(s_arr > S0 * (1.0 + 1e-12)):
        raise ValueError("S must satisfy 0 < S <= S0 for the implicit Monod time formula.")
    m_const = X0 + Y_xs * S0
    x_arr = m_const - Y_xs * s_arr
    coeff = (K_s * Y_xs) / m_const
    return t0 + (1.0 / mu_max) * ((1.0 + coeff) * np.log(x_arr / X0) - coeff * np.log(s_arr / S0))


def get_all_benchmarks() -> dict[str, ODEProblem]:
    """Return dictionary mapping benchmark IDs ('A'..'G') to default ODEProblem instances."""
    problems = [
        exponential_decay(),
        logistic_growth(),
        harmonic_oscillator(),
        stiff_linear_ode(),
        robertson_kinetics(),
        consecutive_reactions(),
        monod_batch_bioreactor(),
    ]
    return {p.id: p for p in problems}
