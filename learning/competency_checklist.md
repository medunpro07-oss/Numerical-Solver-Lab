# Numerical Methods Competency Checklist

Track your independent mastery. Only check an item when you can perform it **from memory**,
without consulting the reference implementation or AI tools.

## 1. Forward Euler
- [ ] Derive LTE $O(h^2)$ and GTE $O(h)$ via Taylor expansion.
- [ ] Derive $R(z) = 1 + z$ and real stability limit $h \le 2/|\lambda|$.
- [ ] Implement scalar & vector solver with endpoint clipping and nonfinite guards.
- [ ] Explain why Forward Euler gains energy on the undamped harmonic oscillator.

## 2. Heun's Method & Midpoint Method
- [ ] Derive the 2nd-order explicit RK order conditions.
- [ ] Prove both share $R(z) = 1 + z + z^2/2$.
- [ ] Implement both methods from scratch and verify empirical slope $p \approx 2.0$.
- [ ] Compare phase/error behavior against Forward Euler on Benchmark B and C.

## 3. Classical RK4
- [ ] State the 4 stages and weights $(1, 2, 2, 1)/6$ and relate to Simpson's rule when $f = f(t)$.
- [ ] Verify empirical slope $p \approx 4.0$ and identify the float64 roundoff floor.
- [ ] Recall the approximate real-axis stability limit ($h\lambda \approx -2.785$).
- [ ] Explain why RK4 blows up or chokes on Robertson kinetics.

## 4. Adaptive Embedded RK (Dormand–Prince 5(4))
- [ ] Read a Butcher tableau and verify row-sum consistency and FSAL property.
- [ ] Compute the scaled RMS error norm using `rtol` and `atol`.
- [ ] Implement step acceptance/rejection, safety factor, and `prev_rejected` clamp.
- [ ] Correctly avoid reusing $k_7$ after a rejected step.
- [ ] Explain why adaptive DP5(4) concentrates steps around the Monod depletion knee.

## 5. Finite-Difference Jacobian & Newton–Raphson
- [ ] Derive optimal $\delta$ scales ($\varepsilon^{1/2}$ forward, $\varepsilon^{1/3}$ central).
- [ ] Implement coordinate-scaled Jacobian computation for arbitrary vector systems.
- [ ] Implement damped Newton–Raphson using `np.linalg.solve` and Armijo backtracking.
- [ ] Handle singular Jacobians, nonfinite residuals, and `max_iter` termination cleanly.
- [ ] Verify quadratic convergence locally and diagnose failure on ill-scaled terms.

## 6. Backward Euler & Implicit Trapezoidal
- [ ] Formulate $G(z) = 0$ and derive $J_G(z) = I - c h J_f$ for both methods.
- [ ] Prove Backward Euler is A-stable & L-stable while Trapezoidal is A-stable only.
- [ ] Implement both methods with analytical and FD Jacobians on uniform and log grids.
- [ ] Demonstrate Trapezoidal ringing vs. Backward Euler damping at $h\lambda = 20$.
- [ ] Verify exact quadratic energy conservation of Trapezoidal on Benchmark C.

## 7. Chemical & Bioprocess Modeling Integrity
- [ ] Derive mass balances and conservation invariants for Benchmarks C, E, F, and G.
- [ ] Derive the analytical solutions for Benchmarks A, B, C, D, F (incl. $k_1 = k_2$) and implicit $t(S)$ for G.
- [ ] Compute Jacobian eigenvalues and stiffness ratio across Robertson's trajectory.
- [ ] Explain why `atol` affects trace species ($y_2$) and late-time `ln(S/S0)` inversion.
- [ ] Distinguish illustrative parameters from experimentally validated parameters and avoid treating SciPy output as exact truth.
