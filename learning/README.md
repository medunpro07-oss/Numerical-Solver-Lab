# Educational Reconstruction Pathway

Welcome to the independent reconstruction track of **Numerical Solver Laboratory**.
The reference implementations in `src/numerical_solver_lab/` exist for benchmarking and verification.
This `learning/` directory is deliberately **separate** so that you can derive, implement, and test
every core numerical algorithm from first principles **without peeking at the answers**.

## Rules for Independent Mastery

1. Do **not** import from `numerical_solver_lab` inside `learning/exercises/`.
2. Complete the pen-and-paper derivations in [`derivation_exercises.md`](derivation_exercises.md)
   **before** writing the matching Python code.
3. Implement each `TODO` stub using only Python and NumPy.
4. Run the matching verification test suite to check your implementation:
   ```bash
   pytest learning/tests/test_ex01_explicit.py -v
   ```
5. After passing tests, answer the interpretation questions in
   [`experiment_interpretation.md`](experiment_interpretation.md) and tick off
   [`competency_checklist.md`](competency_checklist.md).

## Ordered Reconstruction Roadmap

| Stage | Topic | Prerequisites | Exercise File | Student Verification Test |
|---|---|---|---|---|
| 1 | Forward Euler, Heun, Midpoint, RK4 | [`prerequisites.md`](prerequisites.md) §1 | [`exercises/ex01_explicit_solvers.py`](exercises/ex01_explicit_solvers.py) | `pytest learning/tests/test_ex01_explicit.py` |
| 2 | Finite-Difference Jacobian & Newton–Raphson | [`prerequisites.md`](prerequisites.md) §2 | [`exercises/ex02_jacobian_and_newton.py`](exercises/ex02_jacobian_and_newton.py) | `pytest learning/tests/test_ex02_nonlinear.py` |
| 3 | Backward Euler & Implicit Trapezoidal | [`prerequisites.md`](prerequisites.md) §3 | [`exercises/ex03_implicit_solvers.py`](exercises/ex03_implicit_solvers.py) | `pytest learning/tests/test_ex03_implicit.py` |
| 4 | Adaptive Embedded RK (Dormand–Prince 5(4)) | [`prerequisites.md`](prerequisites.md) §4 | [`exercises/ex04_adaptive_rk.py`](exercises/ex04_adaptive_rk.py) | `pytest learning/tests/test_ex04_adaptive.py` |
| 5 | Consecutive Reactions & Monod Bioreactor | [`prerequisites.md`](prerequisites.md) §5 | [`exercises/ex05_bioprocess_models.py`](exercises/ex05_bioprocess_models.py) | `pytest learning/tests/test_ex05_bioprocess.py` |

## Additional Learning Assets

- [`prerequisites.md`](prerequisites.md) — Exact math and Python prerequisites for each stage.
- [`derivation_exercises.md`](derivation_exercises.md) — Guided pen-and-paper Taylor, stability, Jacobian, and mass-balance derivations.
- [`challenges.md`](challenges.md) — Progressive coding extensions beyond the base exercises.
- [`experiment_interpretation.md`](experiment_interpretation.md) — Analysis questions anchored to the repository's generated plots and tables.
- [`interview_questions.md`](interview_questions.md) — 30 oral exam and research interview questions spanning theory, stiffness, and bioprocess modeling.
- [`competency_checklist.md`](competency_checklist.md) — Self-assessment rubric for every numerical method.
