# Numerical Solver Laboratory

A research-grade, first-principles Python laboratory for ordinary differential equation (ODE)
integration, stability analysis, stiffness diagnostics, and chemical/bioprocess modeling benchmarks.

> **Portfolio & Educational Scope**: Project P01 of a scientific computing and bioprocess
> engineering portfolio. Designed both for rigorous computational benchmarking and as an
> independent educational reference for undergraduate biotechnology students studying numerical
> methods, applied mathematics, and reactor modeling. **Not** a peer-reviewed research contribution.

---

## Research Motivation & Objectives

Biological and chemical reaction networks routinely combine nonlinear saturation kinetics,
conserved stoichiometric invariants, and multi-scale stiffness spanning many orders of magnitude.
Treating ODE solvers as black boxes hides stability blow-ups, stiff step-size choking, energy
drift, positivity violations, and tolerance-floor artifacts.

This repository implements core explicit, implicit, and adaptive ODE solvers **from first
principles in NumPy** (never wrapping `scipy.integrate` inside custom solvers), validates them
against SymPy-verified analytical solutions and independent SciPy reference runs, and provides a
separate, answer-free `learning/` reconstruction curriculum.

---

## Implemented Algorithms (`src/numerical_solver_lab/`)

| Module | Algorithm | Order | Stability / Role |
|---|---|---|---|
| `solvers/explicit.py` | Forward Euler | 1 | Bounded ($[-2, 0]$ on real axis) |
| `solvers/explicit.py` | Heun's Method | 2 | Bounded ($[-2, 0]$ on real axis) |
| `solvers/explicit.py` | Explicit Midpoint | 2 | Bounded ($[-2, 0]$ on real axis) |
| `solvers/explicit.py` | Classical RK4 | 4 | Bounded ($\approx [-2.785, 0]$) |
| `solvers/adaptive.py` | Dormand–Prince 5(4) (FSAL) | 5(4) | Embedded adaptive control + HNW II.4 $h_0$ |
| `solvers/implicit.py` | Backward Euler | 1 | **A-stable & L-stable** (uniform or custom `t_grid`) |
| `solvers/implicit.py` | Implicit Trapezoidal | 2 | **A-stable**; exact linear quadratic invariant conservation |
| `nonlinear.py` | Damped Newton–Raphson | $q = 2$ (local) | Armijo backtracking, analytical or FD Jacobians |
| `jacobian.py` | Finite-Difference Jacobians | $O(\delta)$ / $O(\delta^2)$ | Forward and central differences |
| `diagnostics.py` | Error, order, stability, SciPy ref | — | Independent `solve_ivp` wrapper strictly for comparison |

All solvers support scalar and vector-valued ODE systems, finite input/controller validation,
nonfinite guards, floating-point-aware endpoint contracts (explicit `step_size_too_small` failure
when a step cannot advance IEEE-754 `float64` time), evaluation/iteration counters, and structured
failure statuses.

---

## Scientific Benchmark Suite (`src/numerical_solver_lab/problems/`)

| ID | Benchmark | Domain / Key Feature | Parameter Provenance |
|---|---|---|---|
| **A** | Exponential Decay | Linear scalar accuracy, convergence, stability limit | Mathematical benchmark |
| **B** | Logistic Growth | Nonlinear biological carrying capacity | Illustrative biological model |
| **C** | Harmonic Oscillator | Coupled 2D system; energy drift & phase error | Mathematical benchmark |
| **D** | Stiff Linear (Prothero–Robinson) | $\lambda = 1000\text{ s}^{-1}$; explicit blow-up vs L/A-stability | Prothero & Robinson (1974) |
| **E** | Robertson Chemical Kinetics | 3-species stiff network over $[0, 10^5]\text{ s}$; mass conservation | Robertson (1966) |
| **F** | Consecutive Reactions ($A \to B \to C$) | Series mass balances (incl. degenerate $k_1 = k_2$) | Illustrative chemical kinetics |
| **G** | Monod Batch Bioreactor | Biomass $X$ & substrate $S$; stoichiometric conservation & $t(S)$ | **Illustrative textbook** (not experimental) |

---

## Key Quantitative Findings

All figures below are reproduced directly from `results/tables/` (see full report in
[`docs/validation_report.md`](docs/validation_report.md)).

- **Convergence orders** (Benchmarks A, B, F, $h \in [0.00625, 0.1]$):
  `forward_euler`: 1.00–1.03, `backward_euler`: 0.97–1.00, `heun_method`: 1.97–2.05,
  `midpoint_method`: 1.98–2.05, `implicit_trapezoidal`: 2.00, `rk4`: 3.97–4.05 (all $R^2 > 0.9998$).
  On oscillatory Benchmark C over $[0, 10]$, coarse pre-asymptotic amplitude growth/saturation
  produces `1.3047` (Forward Euler) and `0.7388` (Backward Euler); refining to
  $h \in [2.5 \times 10^{-4}, 2 \times 10^{-3}]$ (`asymptotic_fine`) recovers **`1.0078`** and
  **`0.9922`** ($R^2 > 0.99999$).
- **Stiff stability (Benchmark D, $\lambda = 1000$)**: Forward Euler crosses from bounded ($h = 0.0019$)
  to unstable ($h = 0.0021$, max error $5.05 \times 10^{19}$); RK4 blows up at $h = 0.0028$ (max error $2{,}720$).
  At $h = 0.02$ ($h\lambda = 20$), `backward_euler` damps rapidly (`max_abs_err = 0.0476`), whereas
  A-stable `implicit_trapezoidal` exhibits the predicted $R(-20) = -9/11 \approx -0.818$ transient ringing.
- **Robertson stiff kinetics (`[0, 10^5]` s)**: Explicit `rk4 (h=0.01)` fails with `nonfinite` at step 2;
  adaptive `dormand_prince_54` hits a 10,000-step cap on `[0, 40]` s (`nfev = 60,002`). On a 600-point
  geometric grid over `[0, 10^5]` s, `implicit_trapezoidal` achieves `3.45e-5` max error vs. SciPy
  `Radau` (`rtol=1e-12`, external reference), `1.67e-15` mass drift, and `0.0` minimum species value.
  Local Jacobian stiffness ratio grows from $3.0 \times 10^3$ ($t=10^{-4}\text{ s}$) to $5.43 \times 10^8$ ($t=10^5\text{ s}$).
- **Harmonic energy conservation (`[0, 100]` s, $h = 0.05$)**: Forward Euler injects energy
  ($E_f = 8.79 \times 10^8$), Backward Euler dissipates ($E_f = 4.55 \times 10^{-9}$), RK4 drifts by
  $-5.55 \times 10^{-5}$, and Implicit Trapezoidal conserves energy to $3.11 \times 10^{-15}$ relative
  drift (with $-0.166\text{ rad}$ phase lag).
- **Monod bioreactor (Benchmark G)**: Adaptive `dormand_prince_54 (rtol=1e-8)` achieves
  `6.72e-8 g/L` max error vs. SciPy `DOP853`, `1.78e-15 g/L` stoichiometric drift, and
  `2.56e-8 h` max error against exact implicit $t(S)$ over the resolved region ($S > 10^{-4}\text{ g/L}$).

### Selected Figures

![Convergence log-log plots](results/figures/fig03_convergence_loglog.png)

![Explicit vs implicit stiff solver comparison](results/figures/fig06_stiff_explicit_vs_implicit.png)

![Robertson chemical kinetics dynamics](results/figures/fig08_robertson_dynamics.png)

![Monod batch bioreactor trajectories and adaptive stepping](results/figures/fig09_monod_bioreactor.png)

---

## Installation & Reproduction

Requires **Python 3.11+** (CPU only; no GPU or paid APIs required).

```bash
git clone https://github.com/medunpro07-oss/Numerical-Solver-Lab.git
cd Numerical-Solver-Lab

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

For exact reproduction of the recorded Linux x86_64 / Python 3.12.16 benchmark environment,
install the pinned snapshot before editable installation:

```bash
pip install -r requirements-lock.txt
pip install --no-deps -e .
```

Run tests, linting, benchmarks, and figure generation:

```bash
ruff check src benchmarks experiments tests learning
ruff format --check src benchmarks experiments tests learning
MPLBACKEND=Agg pytest -v
MPLBACKEND=Agg python experiments/run_all.py
```

Outputs are written to `results/tables/` (11 CSV tables + `experiment_metadata.json`) and
`results/figures/` (9 figure pairs in 300 DPI PNG and SVG).

---

## Repository Layout

```text
numerical-solver-lab/
├── src/numerical_solver_lab/   # First-principles solvers, Jacobian, Newton, diagnostics, problems
├── benchmarks/                 # Convergence, stiffness/Robertson, and unified benchmark runners
├── experiments/                # CLI scripts (run_benchmarks.py, generate_figures.py, run_all.py)
├── notebooks/                  # Two validated interactive analysis notebooks
├── tests/                      # Automated unit, SymPy, convergence, conservation, and meta-tests
├── learning/                   # Independent reconstruction roadmap, TODO stubs, student tests, 30 Qs
├── docs/                       # Foundations, derivations, methodology, validation, limitations, study guide
├── results/{figures,tables}/   # Reproducible generated CSV tables, JSON metadata, PNG & SVG plots
└── .github/workflows/ci.yml    # Clean-environment lint + test CI on Python 3.11 & 3.12
```

---

## Educational Reconstruction Track

See [`learning/README.md`](learning/README.md) and [`docs/study_guide.md`](docs/study_guide.md) for:
- Ordered 5-stage reconstruction roadmap with prerequisites.
- Separate `learning/exercises/` stubs (`TODO` / `NotImplementedError`, zero solution imports).
- Self-check student test suites in `learning/tests/`.
- Pen-and-paper derivation exercises, 12 progressive challenges, 14 experiment-interpretation questions,
  30 technical oral/interview questions, and a competency checklist.

---

## Limitations & Future Directions

Key limitations documented in [`docs/limitations.md`](docs/limitations.md):
- Fixed-grid implicit solvers (no embedded adaptive implicit time stepping yet).
- Dense LU linear solves (`np.linalg.solve`) with per-iteration Jacobian recomputation (no modified Newton reuse).
- No guaranteed positivity enforcement, dense output interpolation, or event detection.
- Benchmark G uses illustrative textbook parameters, not experimentally fitted or industrially validated data.

Future research directions include adaptive SDIRK / TR-BDF2 and BDF implicit integrators,
modified Newton factorization reuse, sparse Jacobians for PDE method-of-lines systems,
positivity-preserving Patankar-type schemes, and parameter estimation with uncertainty quantification
against published experimental bioreactor datasets.

---

## References

1. Hairer, E., Nørsett, S. P., & Wanner, G. (1993). *Solving Ordinary Differential Equations I: Nonstiff Problems* (2nd ed.). Springer.
2. Hairer, E., & Wanner, G. (1996). *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems* (2nd ed.). Springer.
3. Dormand, J. R., & Prince, P. J. (1980). A family of embedded Runge–Kutta formulae. *Journal of Computational and Applied Mathematics*, 6(1), 19–26.
4. Robertson, H. H. (1966). The solution of a set of reaction rate equations. In J. Walsh (Ed.), *Numerical Analysis: An Introduction* (pp. 178–182). Academic Press.
5. Prothero, A., & Robinson, A. (1974). On the stability and accuracy of one-step methods for solving stiff systems of ordinary differential equations. *Mathematics of Computation*, 28(125), 145–162.
6. Monod, J. (1949). The growth of bacterial cultures. *Annual Review of Microbiology*, 3, 371–394.
7. LeVeque, R. J. (2007). *Finite Difference Methods for Ordinary and Partial Differential Equations*. SIAM.
8. Shampine, L. F., & Reichelt, M. W. (1997). The MATLAB ODE suite. *SIAM Journal on Scientific Computing*, 18(1), 1–22.
9. Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261–272.

*(DOI strings are intentionally omitted unless verified directly; all citations above are classic, widely indexed texts and papers.)*

---

## AI-Assisted Development Disclosure

The initial codebase, test suite, benchmark automation, documentation drafts, and figure generation
scripts were developed with AI coding assistance (Google Antigravity orchestration), executing real
CPU-only numerical experiments and automated verification tests locally. All numerical outputs,
tables, and figures were computed live from the repository source code—none were fabricated or
manually edited. The repository owner plans to independently verify, study, and reconstruct each
core algorithm using the isolated exercises in `learning/`.

## License

Licensed under the [MIT License](LICENSE).
