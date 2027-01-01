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

## Key Design Decisions & Assumptions

1. **First-principles implementation**: All custom ODE solvers (`forward_euler`, `heun_method`, `midpoint_method`, `rk4`, `dormand_prince_54`, `backward_euler`, `implicit_trapezoidal`), finite-difference Jacobians, and damped Newton–Raphson are implemented directly in NumPy without wrapping `scipy.integrate` or `scipy.optimize`.
2. **External reference policy**: `scipy.integrate.solve_ivp` is wrapped only in `diagnostics.solve_scipy_reference` for independent cross-validation and comparison on non-analytical problems (e.g., Robertson, Monod). Uses `dense_output=True` when `t_eval` is given so `n_steps` reflects the solver's true internal adaptive grid. SciPy solutions are never described as exact analytical ground truth.
3. **Scalar and vector normalization**: Solvers accept either scalar initial states (`float` / 0D array) or 1D vectors `(d,)`, returning solution array `y` of shape `(N,)` for scalar problems and `(N, d)` for vector problems.
4. **Damped Newton–Raphson**: Implicit step solvers solve nonlinear residuals with backtracking Armijo line search, reusing the accepted trial residual evaluation on the next iteration and supporting both user-supplied analytical Jacobians and central/forward finite-difference Jacobians.
5. **Parameter provenance**: Benchmark G (Monod batch bioreactor) explicitly marks parameters (`mu_max=0.4 h^-1`, `K_s=0.5 g/L`, `Y_xs=0.5 g/g`) as illustrative textbook values rather than experimentally validated industrial parameters.

## Verification Evidence

- **Clean experiment regeneration**: `MPLBACKEND=Agg .venv/bin/python experiments/run_all.py` completed with exit code 0 and zero warnings (`2027-01-01T04:58:51Z`), producing 11 CSV tables + `experiment_metadata.json` and 9 PNG/SVG figure pairs (18 files).
- **Review fixes applied**: Added overflow-safe `rel_l2_error` / `rel_max_error` in `diagnostics.compute_error_metrics`; switched `solve_scipy_reference` to `dense_output=True` for true internal step counts; fixed legend spacing in `fig01`, `fig02`, `fig05`, `fig09`; corrected `fig08` caption (`~5.4×10⁸`); clarified Prothero–Robinson stage-order ($q < p$) explanation in `docs/mathematical_foundations.md` and `docs/validation_report.md`; removed unused variable in `learning/tests/test_ex05_bioprocess.py`.
- **Visual inspection**: `fig01`–`fig09` PNGs checked via `view_file` with clean typography, units, legends, captions, and zero overlapping text.
- **Automated testing & lint**: Verified via `ruff check`, `ruff format --check`, and `pytest -v` in final verification step.

## Unresolved Issues

- None blocking completion. Known scientific/algorithmic limitations (fixed-grid implicit solvers, dense LU without modified Newton factorization reuse, no positivity enforcement, no event detection/dense output in custom solvers, illustrative Monod parameters) are documented in `docs/limitations.md`.
