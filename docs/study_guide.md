# Independent Study Guide

A structured 6-week roadmap for an undergraduate biotechnology student to master numerical ODE
integration using this repository and independently rebuild every algorithm without AI assistance.

## Week 1 — IVPs, Taylor Series & Explicit Methods
- **Read**: `docs/mathematical_foundations.md` §1–§4; `docs/algorithm_derivations.md` §1–§4.
- **Derive**: `learning/derivation_exercises.md` Derivations 1 & 2.
- **Inspect**: `results/figures/fig01_solutions_analytical_comparison.png`, `fig02_error_vs_time.png`, `fig03_convergence_loglog.png`.
- **Code & Test**: Complete `learning/exercises/ex01_explicit_solvers.py` and pass `pytest learning/tests/test_ex01_explicit.py -v`.

## Week 2 — Numerical Differentiation & Newton–Raphson
- **Read**: `docs/mathematical_foundations.md` §9–§10; `docs/algorithm_derivations.md` §6–§7.
- **Derive**: `learning/derivation_exercises.md` Derivation 4.
- **Code & Test**: Complete `learning/exercises/ex02_jacobian_and_newton.py` and pass `pytest learning/tests/test_ex02_nonlinear.py -v`.
- **Challenge**: Plot $\log\|r^{(k+1)}\|$ vs $\log\|r^{(k)}\|$ (Challenge 3 in `learning/challenges.md`).

## Week 3 — Stability Regions, Stiffness & Implicit Solvers
- **Read**: `docs/mathematical_foundations.md` §5–§8, §11; `docs/algorithm_derivations.md` §8–§9.
- **Derive**: `learning/derivation_exercises.md` Derivations 3, 5 & 6.
- **Inspect**: `fig04_stability_regions.png`, `fig06_stiff_explicit_vs_implicit.png`, `fig07_harmonic_oscillator_phase_energy.png`.
- **Code & Test**: Complete `learning/exercises/ex03_implicit_solvers.py` and pass `pytest learning/tests/test_ex03_implicit.py -v`.

## Week 4 — Adaptive Embedded Runge–Kutta (Dormand–Prince 5(4))
- **Read**: `docs/mathematical_foundations.md` §12; `docs/algorithm_derivations.md` §5.
- **Inspect**: `fig05_work_precision_runtime.png` and `notebooks/01_ode_solvers_and_convergence.ipynb`.
- **Code & Test**: Complete `learning/exercises/ex04_adaptive_rk.py` and pass `pytest learning/tests/test_ex04_adaptive.py -v`.

## Week 5 — Chemical Kinetics & Bioprocess Modeling
- **Read**: `docs/benchmark_methodology.md`, `docs/validation_report.md`, `docs/limitations.md`.
- **Derive**: `learning/derivation_exercises.md` Derivation 7.
- **Inspect**: `fig08_robertson_dynamics.png`, `fig09_monod_bioreactor.png`, and `notebooks/02_stiff_chemical_and_bioprocess_models.ipynb`.
- **Code & Test**: Complete `learning/exercises/ex05_bioprocess_models.py` and pass `pytest learning/tests/test_ex05_bioprocess.py -v`.

## Week 6 — Interpretation, Extensions & Oral Defense
- Answer all 14 questions in `learning/experiment_interpretation.md` citing measured CSV values.
- Attempt at least 2 challenges from Levels 3–4 of `learning/challenges.md` (e.g., fed-batch Monod or Haldane inhibition).
- Self-test aloud on all 30 questions in `learning/interview_questions.md` and verify every item in `learning/competency_checklist.md`.
