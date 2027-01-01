# Numerical Experiment Interpretation Questions

Answer each question using the figures in `results/figures/` and tables in `results/tables/`.
Always cite specific quantitative numbers rather than vague qualitative statements.

## Convergence & Accuracy (Figures 1–3, `convergence_orders.csv`)

1. Why does the pointwise error on **Benchmark B (Logistic Growth)** peak around the inflection point ($y = K/2$) and then decay as $t \to 8\text{ h}$?
2. On **Benchmark F (Consecutive Reactions)**, compare the observed convergence orders of Forward Euler, Heun, Midpoint, RK4, Backward Euler, and Implicit Trapezoidal against their theoretical values.
3. Why did the test suite need to stay above $E \approx 10^{-12}$ when fitting RK4's log-log convergence slope? What happens if you include ultra-tiny step sizes where truncation error drops below floating-point roundoff?
4. On **Benchmark D (Prothero–Robinson, $\lambda = 1000$)** with $h \gg 1/\lambda$, inspect `convergence_orders.csv` for the `stiff_h_gt_1_over_lambda` regime. Why do implicit methods behave differently from the classic non-stiff regime?

## Stability & Stiffness (Figures 4 & 6, `stiffness_benchmark_d.csv`)

5. Compare Forward Euler's empirical behavior at $h = 0.0019$, $0.0020$, and $0.0021$ against the theoretical limit $h_{\text{crit}} = 2 / \lambda$.
6. Why do Heun's method and the Midpoint method produce **identical** stability regions in Figure 4 even though their trajectories on nonlinear ODEs differ slightly?
7. On Benchmark D at $h = 0.02$ ($h\lambda = 20$), why does **Implicit Trapezoidal** oscillate with decaying alternating sign around $\cos(t)$ while **Backward Euler** immediately damps onto the slow manifold? Compute $R(-20)$ for both methods to prove your answer.
8. Look at adaptive `dormand_prince_54` on Benchmark D and Robertson (`robertson_fixed_0_40.csv`). Why did an *accurate* 5th-order adaptive solver take so many steps (or hit `max_steps`) even where the solution looks completely smooth?

## Long-Time Dynamics & Conservation (Figures 7–9, `harmonic_long_time.csv`, `robertson_log_0_1e5.csv`, `monod_analysis.csv`)

9. In `harmonic_long_time.csv`, explain the *sign* of the final energy drift for Forward Euler, Backward Euler, and RK4. Why is Implicit Trapezoidal's energy drift orders of magnitude smaller than RK4's, even though RK4 has smaller local truncation error?
10. If Implicit Trapezoidal conserves energy on the harmonic oscillator, why does it still accumulate noticeable **phase error**?
11. Inspect `robertson_eigenvalues.csv`. How does the nonzero stiffness ratio evolve from $t = 10^{-4}\text{ s}$ to $t = 10^5\text{ s}$? Why is there always one eigenvalue near $0$?
12. On Robertson (`robertson_log_0_1e5.csv`), compare `nfev`, `njeval`, runtime, and accuracy between analytical Jacobians and central finite-difference Jacobians.
13. On **Benchmark G (Monod)**, why did evaluating the exact implicit formula `monod_implicit_time(S)` fail near $t = 20\text{ h}$ even though the numerical ODE solver was accurate to `atol = 1e-12`?
14. Why must we **not** describe the SciPy `Radau` or `DOP853` trajectories as "exact ground truth," even when `rtol = 1e-12`?
