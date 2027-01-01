# Progressive Implementation Challenges

Once you finish the five base exercises in `learning/exercises/`, tackle these progressively
harder engineering and scientific challenges without looking at `src/numerical_solver_lab/`.

## Level 1 — Verification & Diagnostics
1. Write a convergence-order estimator using ordinary least squares on $(\log h, \log E)$ and print both slope and $R^2$.
2. Test all four explicit methods on Benchmark A with `h = [0.2, 0.1, 0.05, 0.025, 0.0125]` and explain why RK4 stops converging once errors reach $\sim 10^{-15}$.

## Level 2 — Newton Diagnostics & Globalization
3. Modify your `newton_raphson` to return the full history of residual norms $\|r^{(k)}\|_\infty$. Plot $\log_{10} \|r^{(k+1)}\|$ vs. $\log_{10} \|r^{(k)}\|$ to visually verify slope 2 (quadratic convergence).
4. Construct a scalar function where undamped Newton diverges or cycles, and show how Armijo backtracking restores convergence.
5. Modify your implicit solvers to reuse the previous LU factorization (simplified / frozen Newton) and compare Jacobian evaluations vs. Newton iterations on Robertson.

## Level 3 — Stiffness & Conservation
6. Reproduce the Prothero–Robinson stiff linear test ($\lambda = 1000$) with Forward Euler at `h = 0.0019` vs. `h = 0.0021`. Confirm the stability blow-up empirically.
7. Integrate the Robertson system from $t = 0$ to $t = 10^5$ on a logarithmic grid with your Backward Euler and Implicit Trapezoidal solvers. Check mass drift $|y_1 + y_2 + y_3 - 1|$ and minimum species concentration.
8. **Extension**: Implement the 2-stage **Implicit Midpoint** method (or **Symplectic Euler**) for the harmonic oscillator and compare long-time energy drift over $t \in [0, 200]$ against RK4 and Implicit Trapezoidal.

## Level 4 — Bioprocess Engineering Extensions
9. Extend the Monod batch bioreactor model to include **cell death / endogenous decay** ($-k_d X$) and **substrate maintenance** ($-m_s X$). Which conservation law breaks, and why?
10. Extend the batch bioreactor to a **fed-batch reactor** with feed flow rate $F(t)$ and feed substrate concentration $S_{\text{in}}$, tracking volume $V(t)$ as a third state variable.
11. Implement **Haldane substrate inhibition** $\mu(S) = \mu_{\max} S / (K_s + S + S^2 / K_i)$ and investigate whether high initial $S_0$ causes a prolonged lag phase.
12. Write an adaptive time-stepping **BDF2** or **TR-BDF2** solver from scratch and benchmark it against your fixed-grid Backward Euler on Robertson.
