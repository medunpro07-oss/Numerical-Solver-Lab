# Numerical Solver Laboratory — Progress Log

This document records implementation progress, design decisions, modeling assumptions,
verification evidence, and unresolved issues so execution can resume cleanly if interrupted.

## Environment & Repository Ground Truth

- Repository path: `/home/antigravity/medunpro07-oss/Numerical-Solver-Lab`
- Remote: `origin = https://github.com/medunpro07-oss/Numerical-Solver-Lab.git` (private, initially empty on `main`)
- Python toolchain: Python 3.12.16 (system), CPU-only 4-core VM
- Virtual environment: `.venv/` (editable install of `numerical-solver-lab` with `dev` extras)

## Phase Checklist

- [x] Phase 0: Inspect workspace, Git state, GitHub remote, and Python environment
- [x] Phase 1: Scaffold repository files (`LICENSE`, `.gitignore`, `pyproject.toml`, `PROGRESS.md`) and install dependencies in `.venv`
- [x] Phase 2: Implement core ODE solvers, Jacobian utilities, Newton–Raphson solver, and diagnostics
- [x] Phase 3: Implement scientific benchmark problems (A–G)
- [x] Phase 4: Implement automated test suite and GitHub Actions CI workflow
- [x] Phase 5: Implement and execute numerical experiments (convergence, stiffness, Robertson, harmonic, Monod, work-precision)
- [x] Phase 6: Generate publication-quality figures (PNG & SVG) and inspect visually
- [x] Phase 7: Create educational reconstruction pathway (`learning/`) and executable notebooks (`notebooks/`)
- [x] Phase 8: Write comprehensive research documentation (`docs/` and `README.md`) grounded in measured results
- [x] Phase 9: Apply independent scientific review fixes, regenerate cleanly with zero warnings, and run full verification
- [x] Phase 10: Qualification corrective patch — float64 endpoint/grid invariants, nonfinite controller guards, 17-condition DP5(4) tableau test, SymPy Jacobians A–G, harmonic `asymptotic_fine` sweep, and `requirements-lock.txt`

## Key Design Decisions & Assumptions

1. **First-principles implementation**: All custom ODE solvers (`forward_euler`, `heun_method`, `midpoint_method`, `rk4`, `dormand_prince_54`, `backward_euler`, `implicit_trapezoidal`), finite-difference Jacobians, and damped Newton–Raphson are implemented directly in NumPy without wrapping `scipy.integrate` or `scipy.optimize`.
2. **External reference policy**: `scipy.integrate.solve_ivp` is wrapped only in `diagnostics.solve_scipy_reference` for independent cross-validation and comparison on non-analytical problems (e.g., Robertson, Monod). Uses `dense_output=True` when `t_eval` is given so `n_steps` reflects the solver's true internal adaptive grid. SciPy solutions are never described as exact analytical ground truth.
3. **Scalar and vector normalization**: Solvers accept either scalar initial states (`float` / 0D array) or 1D vectors `(d,)`, returning solution array `y` of shape `(N,)` for scalar problems and `(N, d)` for vector problems.
4. **Damped Newton–Raphson**: Implicit step solvers solve nonlinear residuals with backtracking Armijo line search, reusing the accepted trial residual evaluation on the next iteration and supporting both user-supplied analytical Jacobians and central/forward finite-difference Jacobians.
5. **Parameter provenance**: Benchmark G (Monod batch bioreactor) explicitly marks parameters (`mu_max=0.4 h^-1`, `K_s=0.5 g/L`, `Y_xs=0.5 g/g`) as illustrative textbook values rather than experimentally validated industrial parameters.
6. **Floating-point endpoint contract**: Successful integrations guarantee `t_grid.size >= 2`, `n_steps >= 1`, exact endpoints `t[0] == t0` and `t[-1] == t_end`, strict monotonicity (`np.diff(t) > 0`), and `step_sizes <= h_max` for adaptive stepping; unrepresentable steps return `success=False, status="step_size_too_small"`.

## Verification Evidence

- **Clean experiment regeneration**: `MPLBACKEND=Agg .venv/bin/python experiments/run_all.py` completed with exit code 0 and zero warnings (`2027-01-01T05:34:36Z`), producing 11 CSV tables + `experiment_metadata.json` and 9 PNG/SVG figure pairs (18 files).
- **Qualification fixes applied**: `StepSizeResolutionError` + strict post-construction monotonicity in `build_fixed_time_grid` and span-aware `validate_time_grid`; exact `while t < t_end` termination, ULP non-advancing step guard, strict `h_max` clipping, `OverflowError` handling, and finite controller validation in `dormand_prince_54`; all 17 DP5(4) rooted-tree conditions tested in `float64`; SymPy Jacobians verified for Benchmarks A–G; harmonic oscillator `asymptotic_fine` sweep (`1.0078` FE, `0.9922` BE, `R² > 0.99999`) added while preserving coarse pre-asymptotic results; `requirements-lock.txt` snapshot generated.
- **Visual inspection**: `fig01`–`fig09` PNGs checked via `view_file` (incl. updated `fig03_convergence_loglog.png` showing FE/BE bending into slope 1) with clean typography, units, legends, captions, and zero overlapping text.
- **Automated testing & lint**: Verified via `ruff check`, `ruff format --check`, `pytest -v`, and GitHub Actions CI on both Python 3.11 and 3.12.

## Unresolved Issues

- None blocking completion. Known scientific/algorithmic limitations (fixed-grid implicit solvers, dense LU without modified Newton factorization reuse, no positivity enforcement, no event detection/dense output in custom solvers, illustrative Monod parameters, float64 time-coordinate ULP resolution limits) are documented in `docs/limitations.md`.
