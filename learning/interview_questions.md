# Technical Oral Exam & Research Interview Questions (30 Questions)

Practice answering these aloud **without notes** before academic reviews or computational
biology / chemical engineering research interviews.

## A. Foundations & Truncation Error

1. Define a well-posed initial value problem (IVP) and state the role of Lipschitz continuity in Picard–Lindelöf uniqueness.
2. What is the precise difference between **local truncation error (LTE)** and **global truncation error (GTE)**? How do their powers of $h$ relate for a consistent $p$-th order method?
3. State Dahlquist's Equivalence Theorem (consistency + stability $\iff$ convergence) in plain mathematical terms.
4. Explain the difference between **zero-stability** (as $h \to 0$ on fixed $T$) and **absolute stability** (finite $h > 0$ on Dahlquist's test equation).
5. Why does reducing $h$ indefinitely eventually *increase* global numerical error in IEEE-754 double precision?
6. How do you convert an $m$-th order scalar ODE into a first-order vector system? Illustrate with a damped driven oscillator.

## B. Explicit & Embedded Runge–Kutta Methods

7. Derive the global truncation error order of Forward Euler and explain why it is unsuitable for high-accuracy smooth ODEs.
8. Compare Heun's method and the Midpoint method: do they share the same order, stage count, and linear stability region? How can they still give different errors on nonlinear problems?
9. Why does classical RK4 require 4 function evaluations per step and achieve order 4, whereas 5th-order explicit RK methods require at least 6 stages (Butcher barrier)?
10. How does an embedded Runge–Kutta pair like Dormand–Prince 5(4) estimate local error without doubling the number of RHS evaluations?
11. Explain the **First-Same-As-Last (FSAL)** property. Why is it a bug to reuse $k_7$ after a *rejected* step?
12. What is the difference between `rtol` and `atol` in adaptive step-size control? Give a concrete chemical engineering example where setting `atol` too large corrupts a trace species (such as Robertson's $y_2$).
13. Explain the Hairer–Nørsett–Wanner initial step-size heuristic conceptually. What goes wrong if $h_0$ is chosen purely arbitrarily?

## C. Stiffness & Implicit Methods

14. Give both an intuitive physical definition (e.g., in chemical reactors) and a linear-algebraic Jacobian-eigenvalue definition of **stiffness**.
15. Can a scalar ODE be stiff? Defend your answer using the Prothero–Robinson equation.
16. Explain why explicit adaptive solvers like `RK45` become painfully slow on stiff problems even after the fast transient has died away completely.
17. Define **A-stability** and **L-stability**. Give one method that is A-stable but *not* L-stable, and explain the practical consequence of that difference.
18. What is the **second Dahlquist barrier**, and why does it matter for choosing implicit solvers like Radau vs. BDF vs. Crank–Nicolson?
19. What is **stiff order reduction** (as observed in the Prothero–Robinson benchmark), and why does classical convergence order fail to predict error when $h\lambda \gg 1$?
20. Why does Implicit Trapezoidal conserve mechanical energy identically on the undamped linear harmonic oscillator while Backward Euler dissipates it and Forward Euler injects it?

## D. Nonlinear Solvers & Jacobians

21. Derive one step of Newton–Raphson for a vector system $G(z) = 0$. Why should you solve $J \Delta z = -G$ using LU factorization instead of computing $J^{-1} G$?
22. What assumptions guarantee **local quadratic convergence** of Newton–Raphson? When does convergence drop to linear or fail completely?
23. Explain how **Armijo backtracking line search** prevents Newton overshoot without destroying local quadratic convergence near the root.
24. Explain the bias–variance (truncation vs. rounding) trade-off between forward and central finite-difference Jacobians, including their optimal step sizes $\varepsilon^{1/2}$ vs. $\varepsilon^{1/3}$.
25. In Robertson kinetics, why does a naive finite-difference perturbation $\delta = \varepsilon^{1/2}\max(1, |y_j|)$ introduce large error in the forward-difference Jacobian with respect to $y_2 \approx 10^{-5}$?
26. Why is reusing a frozen Jacobian across multiple Newton iterations ("modified Newton") a major performance win in production stiff ODE solvers like `BDF` and `Radau`?

## E. Chemical, Bioprocess & Research Integrity

27. In the Robertson chemical kinetics system, prove that the Jacobian is always singular (has a zero eigenvalue) and explain the physical meaning of that null-space direction.
28. Why do standard ODE integrators not automatically guarantee **positivity** of concentrations? What numerical or modeling issues arise if substrate $S$ becomes negative in a Monod model ($S = -K_s$ singularity)?
29. List five key simplifying assumptions built into the batch Monod bioreactor model in Benchmark G. What distinguishes illustrative textbook parameters from experimentally validated bioprocess parameters?
30. If your numerical solver agrees closely with SciPy's `solve_ivp(..., method="Radau")` on a stiff problem without a closed-form solution, what additional independent checks (conservation laws, grid/tolerance refinement, positivity, limiting cases) must you perform before trusting the result scientifically?
