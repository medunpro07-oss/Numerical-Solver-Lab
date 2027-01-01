# Scientific and Engineering Limitations

Transparently documenting what a numerical solver laboratory **cannot** guarantee is essential
for scientific integrity.

## 1. Algorithmic & Solver Limitations

1. **Fixed-grid implicit solvers (no adaptive implicit stepping)**:
   `backward_euler` and `implicit_trapezoidal` accept uniform `h` or user-supplied `t_grid`
   (such as a geometric grid for Robertson), but do **not** yet implement adaptive step-size
   control or embedded implicit error estimation (e.g., TR-BDF2, SDIRK, Radau IIA, or BDF).
   In production stiff kinetics without a priori knowledge of transition times, manual grid
   placement is error-prone.
2. **Full Jacobian evaluation at every Newton iteration**:
   `newton_raphson` recomputes and factorizes $J_G$ on every iteration instead of using modified
   (frozen) Newton factorization reuse. For large ODE systems ($d \gg 10$), this increases cost
   substantially compared to SciPy's `BDF`/`Radau`.
3. **Dense linear algebra only**:
   Linear solves call dense `np.linalg.solve` ($O(d^3)$). Large sparse reaction-diffusion or
   method-of-lines PDE discretizations would require sparse LU (`scipy.sparse.linalg`).
4. **No guaranteed positivity preservation**:
   None of the implemented methods enforces $y_i(t) \ge 0$ mathematically. Although Robertson
   experiments showed `min_species_value = 0.0` on our grids, coarse steps or aggressive Newton
   overshoot on stiff nonlinear kinetics can produce negative intermediate concentrations—which
   in Monod kinetics can approach the non-physical singularity at $S = -K_s$.
5. **No event detection or dense output interpolation**:
   Solvers return states only at taken/requested grid nodes; they do not include continuous
   polynomial interpolants (dense output) or zero-crossing root events (e.g., substrate depletion
   threshold time).
6. **Floating-point precision & overflow edge cases**:
   All arithmetic uses IEEE-754 `float64`. When a requested step size is smaller than the local
   time-coordinate ULP (e.g., at `t0 = 1e12`, $\text{ULP} \approx 1.22 \times 10^{-4}$), solvers
   refuse to emit duplicate timestamps and return `success=False` (`status="step_size_too_small"`).
   Ultra-stiff eigenvalues or growing modes that overflow are trapped as `status="nonfinite"`.

## 2. Numerical & Floating-Point Findings

1. **Harmonic oscillator phase lag in Implicit Trapezoidal**:
   While `implicit_trapezoidal` conserves quadratic energy near machine precision
   ($|E - E_0|/E_0 \approx 3.1 \times 10^{-15}$ over $t \in [0, 100]$ at $h=0.05$), its dispersion
   error still causes a cumulative phase lag of $-0.166\text{ rad}$.
2. **Pre-asymptotic vs. asymptotic order on oscillatory systems**:
   On Benchmark C over $[0, 10]$ with coarse $h \in [0.00625, 0.1]$, Forward Euler's empirical order
   appears inflated (`1.30`) due to exponential amplitude blow-up, while Backward Euler's appears
   reduced (`0.74`) due to amplitude saturation toward zero. Refining to
   $h \in [2.5 \times 10^{-4}, 2 \times 10^{-3}]$ (`asymptotic_fine`) recovers theoretical order 1
   (`1.0078` FE, `0.9922` BE, $R^2 > 0.99999$).
3. **Forward finite-difference Jacobian scaling error**:
   Using perturbation $\delta_j = \varepsilon_{\text{mach}}^{1/2} \max(1, |x_j|)$ causes exact
   $O(k_2 \delta) = 0.447$ error (`rtol ≈ 3.7 × 10^-4`) on Robertson's quadratic term $k_2 y_2^2$
   when $y_2 \approx 2 \times 10^{-5}$. Central differences eliminate quadratic truncation error.
4. **Substrate depletion inversion noise floor in Monod kinetics**:
   At $t = 20\text{ h}$, the true Monod substrate falls far below `atol = 1e-12` (so numerical
   `S ≈ 2.28e-13` reflects the absolute tolerance floor rather than true concentration). Plugging
   such values into $\ln(S/S_0)$ inside `monod_implicit_time` amplifies `O(atol)` errors into
   multi-hour apparent shifts ($t_{\text{exact}} = 14.16\text{ h}$ vs $20.0\text{ h}$).
5. **SciPy reference caveat**:
   Comparisons against SciPy `Radau`, `BDF`, and `DOP853` represent agreement with established
   high-precision numerical solvers—not exact analytical ground truth.

## 3. Modeling & Validation Limitations

1. **No experimental or industrial validation**:
   Benchmark G (Monod batch bioreactor) uses illustrative textbook parameters ($\mu_{\max} = 0.4\text{ h}^{-1}$,
   $K_s = 0.5\text{ g/L}$, $Y_{X/S} = 0.5\text{ g/g}$). It omits maintenance energy, cell death,
   substrate/product inhibition, mass-transfer/oxygen limitation, temperature/pH dynamics, and
   parameter uncertainty. It must **not** be represented as an industrially validated bioprocess model.
2. **Scope boundaries**:
   CPU-only Python execution without C/Cython/JIT compilation; wall-clock timings reflect
   interpreted Python overhead and vary across hardware and Python versions.
3. **Not peer-reviewed research**:
   This repository is an educational and portfolio reference implementation consolidating classic
   numerical analysis theory and benchmarks, not a novel peer-reviewed algorithm contribution.
