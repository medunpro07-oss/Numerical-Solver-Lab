# Algorithm Derivations & Implementation Reference

For every algorithm implemented in `src/numerical_solver_lab/`, this reference provides:
(1) governing mathematical equations, (2) undergraduate-accessible derivation, (3) pseudocode,
(4) implementation notes mapped to source files, (5) expected convergence order, and
(6) numerical limitations and appropriate use cases.

---

## 1. Forward Euler (`solvers/explicit.py::forward_euler`)

1. **Governing Equation**:
   $$y_{n+1} = y_n + h_n f(t_n, y_n)$$
2. **Derivation**: Truncating $y(t_n + h) = y(t_n) + h y'(t_n) + \frac{h^2}{2} y''(\xi)$ after the
   linear term gives LTE $\tau_{n+1} = \frac{h^2}{2} y''(\xi) = O(h^2)$. Summing over $O(h^{-1})$
   steps yields GTE $O(h)$.
3. **Pseudocode**:
   ```text
   for n = 0 .. N-1:
       h = t[n+1] - t[n]
       y[n+1] = y[n] + h * f(t[n], y[n])
       if not all finite(y[n+1]): return failure("nonfinite")
   ```
4. **Implementation**: Calls shared `_run_explicit_fixed_step` with `_euler_step`; performs
   `1 * n_steps` RHS calls, checks `np.isfinite`, and catches Python scalar `OverflowError`.
5. **Expected Convergence Order**: Global order **$p = 1$** ($R(z) = 1 + z$, real stability interval $[-2, 0]$).
6. **Limitations & Use Cases**: Poor accuracy for smooth ODEs; blows up on stiff equations when
   $h > 2/|\lambda|$; monotonically injects energy into undamped oscillators ($|R(i\omega h)|^2 = 1 + \omega^2 h^2 > 1$).
   Best reserved for pedagogy and quick sanity checks.

---

## 2. Heun's Method (`solvers/explicit.py::heun_method`)

1. **Governing Equations**:
   $$k_1 = f(t_n, y_n), \qquad k_2 = f(t_n + h_n, y_n + h_n k_1), \qquad y_{n+1} = y_n + \frac{h_n}{2}(k_1 + k_2).$$
2. **Derivation**: Integrates $y(t_{n+1}) - y(t_n) = \int_{t_n}^{t_{n+1}} f(s, y(s))\,ds$ using the
   trapezoidal rule, predicting the unknown endpoint $y(t_{n+1}) \approx y_n + h k_1$. Expanding
   $k_2 = f + h(f_t + f_y f) + O(h^2)$ confirms exact agreement with the Taylor series through $O(h^2)$.
3. **Pseudocode**:
   ```text
   k1 = f(t, y)
   k2 = f(t + h, y + h * k1)
   y_next = y + 0.5 * h * (k1 + k2)
   ```
4. **Implementation**: `_heun_step` inside `solvers/explicit.py`; `nfev = 2 * n_steps`.
5. **Expected Convergence Order**: Global order **$p = 2$** ($R(z) = 1 + z + z^2/2$, real stability interval $[-2, 0]$).
6. **Limitations & Use Cases**: Same bounded linear stability interval on the negative real axis
   as Forward Euler, though higher accuracy for smooth non-stiff ODEs.

---

## 3. Explicit Midpoint Method (`solvers/explicit.py::midpoint_method`)

1. **Governing Equations**:
   $$k_1 = f(t_n, y_n), \qquad k_2 = f\!\left(t_n + \tfrac{h_n}{2},\; y_n + \tfrac{h_n}{2} k_1\right), \qquad y_{n+1} = y_n + h_n k_2.$$
2. **Derivation**: Approximates the integral using the midpoint rule evaluated at a half-step
   Euler predictor. Taylor expansion yields $k_2 = f + \frac{h}{2}(f_t + f_y f) + O(h^2)$, so
   $y_n + h k_2$ matches through $O(h^2)$ with LTE $O(h^3)$.
3. **Pseudocode**:
   ```text
   k1 = f(t, y)
   k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
   y_next = y + h * k2
   ```
4. **Implementation**: `_midpoint_step` inside `solvers/explicit.py`; `nfev = 2 * n_steps`.
5. **Expected Convergence Order**: Global order **$p = 2$** (identical stability function $R(z) = 1 + z + z^2/2$ as Heun).
6. **Limitations & Use Cases**: Same linear stability bounds as Heun; can show different leading
   error constants on nonlinear problems (see Benchmark B). Still unsuitable for stiff systems.

---

## 4. Classical Fourth-Order Runge–Kutta (`solvers/explicit.py::rk4`)

1. **Governing Equations**:
   $$\begin{aligned}
   k_1 &= f(t_n, y_n), & k_2 &= f\!\left(t_n + \tfrac{h_n}{2},\; y_n + \tfrac{h_n}{2}k_1\right), \\
   k_3 &= f\!\left(t_n + \tfrac{h_n}{2},\; y_n + \tfrac{h_n}{2}k_2\right), & k_4 &= f(t_n + h_n, y_n + h_n k_3), \\
   y_{n+1} &= y_n + \frac{h_n}{6}(k_1 + 2k_2 + 2k_3 + k_4).
   \end{aligned}$$
2. **Derivation**: Generalizes Simpson's rule $\int_0^h g(s)\,ds \approx \frac{h}{6}(g(0) + 4g(h/2) + g(h))$
   by splitting the midpoint evaluation into two coupled slope refinements $k_2, k_3$. Checking
   all eight rooted-tree order conditions confirms exact Taylor agreement through $O(h^4)$ (LTE $O(h^5)$).
3. **Pseudocode**:
   ```text
   k1 = f(t, y)
   k2 = f(t + 0.5*h, y + 0.5*h*k1)
   k3 = f(t + 0.5*h, y + 0.5*h*k2)
   k4 = f(t + h, y + h*k3)
   y_next = y + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)
   ```
4. **Implementation**: `_rk4_step` inside `solvers/explicit.py`; `nfev = 4 * n_steps`.
5. **Expected Convergence Order**: Global order **$p = 4$** ($R(z) = 1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24}$, real stability limit $\approx -2.7853$).
6. **Limitations & Use Cases**: Workhorse fixed-step integrator for smooth non-stiff ODEs; reaches
   high accuracy quickly. Fails/chokes on stiff problems (blows up on Robertson at $h=0.01$ and
   Prothero–Robinson at $h=0.0028$) and slowly dissipates energy on undamped oscillators over long times.

---

## 5. Adaptive Dormand–Prince 5(4) (`solvers/adaptive.py::dormand_prince_54`)

1. **Governing Equations**: Seven-stage embedded explicit RK pair (Dormand & Prince, 1980) with
   exact rational Butcher tableau `(DP54_C, DP54_A, DP54_B5, DP54_B4)`:
   $$k_i = f\!\left(t_n + c_i h, \; y_n + h \sum_{j=1}^{i-1} a_{ij} k_j\right), \quad
   y_{n+1} = y_n + h \sum_{i=1}^7 b_i^{(5)} k_i, \quad
   e_{n+1} = h \sum_{i=1}^7 (b_i^{(5)} - b_i^{(4)}) k_i.$$
2. **Derivation**: Order-5 weights $b^{(5)}$ optimize accuracy of the propagated solution ("local
   extrapolation") while embedded order-4 weights $b^{(4)}$ give an $O(h^5)$ error estimate.
   Because the final row of $A$ equals $b^{(5)}$, $k_7 = f(t_{n+1}, y_{n+1})$ is reused directly
   as $k_1$ of the **next accepted step** (FSAL: 6 effective RHS calls per accepted step instead of 7).
3. **Pseudocode**:
   ```text
   k1 = f(t0, y0)
   h = select_initial_step_hnw_II4(...)
   while t < t_end:
       h_trial = min(h, h_max, t_end - t)
       compute stages k2..k7 using DP54_A, DP54_C
       y_new = y + h_trial * (B5 @ stages)
       err_vec = h_trial * ((B5 - B4) @ stages)
       err = rms(err_vec / (atol + rtol * max(|y|, |y_new|)))
       if err <= 1:
           accept (t + h_trial, y_new); k1 = k7  # FSAL ONLY on accept
           factor = clamp(0.9 * err**(-0.2), 0.2, 5.0)
           if prev_rejected: factor = min(factor, 1.0)
       else:
           reject; keep k1 unchanged
           factor = max(0.2, 0.9 * err**(-0.2))
       h = min(h_trial * factor, h_max)
   ```
4. **Implementation**: Exact tableaus stored at module scope in `solvers/adaptive.py`. All 17
   order 1–5 Butcher rooted-tree equations for `DP54_B5` and all 8 order 1–4 equations for
   `DP54_B4` are numerically checked in `float64` in `tests/test_adaptive_solver.py` (algebraic
   tableau verification, distinct from a formal symbolic proof of nonlinear convergence). Includes
   finite-value validation of all controller parameters, automatic initial step selection,
   nonfinite stage rejection, `h_min` and `max_steps` termination, exact `while t < t_end`
   floating-point-aware endpoint clipping respecting `h_max`, and explicit `step_size_too_small`
   failures when a step cannot advance IEEE-754 `float64` time.
5. **Expected Convergence Order**: Propagated solution is **5th order** ($p=5$), error estimator
   is 4th order ($\hat{p}=4$). Error scales nearly linearly with `rtol` across 7 orders of magnitude.
6. **Limitations & Use Cases**: Recommended default for non-stiff ODEs (e.g., Benchmarks A, B, C, F, G).
   Inefficient on stiff ODEs because stability forces tiny steps (see Benchmark D & Robertson).

---

## 6. Finite-Difference Jacobians (`jacobian.py::numerical_jacobian`)

1. **Governing Equations**:
   - Forward: $(J)_{:,j} \approx \frac{g(x + \delta_j e_j) - g(x)}{\delta_j}$
   - Central: $(J)_{:,j} \approx \frac{g(x + \delta_j e_j) - g(x - \delta_j e_j)}{2\delta_j}$
2. **Derivation**: Balancing Taylor truncation ($O(\delta)$ forward, $O(\delta^2)$ central) with
   cancellation rounding error ($O(\varepsilon_{\text{mach}}/\delta)$) yields $\delta_j = \varepsilon_{\text{mach}}^{1/2} \max(1, |x_j|)$
   for forward and $\varepsilon_{\text{mach}}^{1/3} \max(1, |x_j|)$ for central. Uses actual floating-point
   difference `x_plus[j] - x_minus[j]` in the denominator.
3. **Pseudocode**:
   ```text
   for j = 0 .. d-1:
       delta = base_eps * max(1, |x[j]|)
       if central:
           J[:, j] = (g(x + delta*e_j) - g(x - delta*e_j)) / ((x+delta)[j] - (x-delta)[j])
       else:
           J[:, j] = (g(x + delta*e_j) - g(x)) / ((x+delta)[j] - x[j])
   ```
4. **Implementation**: Supports scalar and vector mappings, always returning `(m, d)` float64 arrays.
5. **Expected Convergence Order**: $O(\delta)$ (forward) and $O(\delta^2)$ (central) before roundoff floor.
6. **Limitations & Use Cases**: Costs $d+1$ (forward) or $2d$ (central) function evaluations per Jacobian.
   Fixed $\max(1, |x_j|)$ floor can lose precision on severely scaled quadratic terms (as quantified on
   Robertson's $k_2 y_2^2$ term with forward differences).

---

## 7. Damped Newton–Raphson Solver (`nonlinear.py::newton_raphson`)

1. **Governing Equation**: Solve $J(x^{(k)}) \Delta x = -r(x^{(k)})$, update $x^{(k+1)} = x^{(k)} + \alpha_k \Delta x$.
2. **Derivation**: First-order multivariate Taylor expansion of $r(x^{(k)} + \Delta x) = 0$. Armijo
   backtracking enforces $\|r_{\text{trial}}\|_\infty < (1 - 10^{-4}\alpha)\|r\|_\infty$ while accepting
   full steps ($\alpha = 1$) near the root to retain quadratic convergence.
3. **Pseudocode**:
   ```text
   r = residual(x)
   for it = 1 .. max_iter:
       J = jac(x) if provided else numerical_jacobian(residual, x)
       solve J * dx = -r  # catch singular J
       backtrack alpha = 1, 0.5, ... until finite and Armijo decrease (or tol met)
       x, r = x_next, r_next
       if ||r||_inf <= tol or (||dx_used||_inf <= xtol*(1+||x||_inf) and ||r||_inf <= 10*tol):
           return converged
   ```
4. **Implementation**: Preserves scalar/vector return types, reuses trial residual evaluation on the
   next iteration, catches `LinAlgError` and `OverflowError`, reports structured failure statuses
   (`singular_jacobian`, `nonfinite`, `line_search_failed`, `max_iter_exceeded`), and counts exact
   `nfev`, `njeval`, `nlu`.
5. **Expected Convergence Order**: Local quadratic convergence ($q=2$) near simple roots.
6. **Limitations & Use Cases**: Recomputes and factorizes $J$ every iteration (no Jacobian reuse /
   modified Newton); not globally guaranteed to find roots of non-convex systems.

---

## 8. Backward Euler (`solvers/implicit.py::backward_euler`)

1. **Governing Equation**:
   $$G(z) = z - y_n - h_n f(t_{n+1}, z) = 0, \qquad J_G(z) = I - h_n J_f(t_{n+1}, z).$$
2. **Derivation**: Right-endpoint rectangle approximation of $\int_{t_n}^{t_{n+1}} f(s, y(s))\,ds \approx h_n f(t_{n+1}, y_{n+1})$.
   Taylor expansion gives LTE $\tau_{n+1} = -\frac{h^2}{2} y''(\xi) = O(h^2)$ and GTE $O(h)$.
3. **Pseudocode**:
   ```text
   for n = 0 .. N-1:
       solve G(z) = z - y[n] - h[n] * f(t[n+1], z) = 0 with Newton(x0=y[n])
       if not converged: return failure("newton_failure")
       y[n+1] = z
   ```
4. **Implementation**: Accepts uniform step `h` or custom strictly increasing `t_grid` (e.g., logarithmic
   grids for Robertson). Supports analytical or finite-difference Jacobians.
5. **Expected Convergence Order**: Global order **$p = 1$** ($R(z) = \frac{1}{1-z}$, **A-stable and L-stable**).
6. **Limitations & Use Cases**: Low accuracy order requires fine grids for tight precision, and it
   artificially damps undamped oscillators ($E \to 0$). Ideal as a robust, oscillation-free L-stable
   integrator for strongly stiff transients (Benchmarks D and E).

---

## 9. Implicit Trapezoidal Method (`solvers/implicit.py::implicit_trapezoidal`)

1. **Governing Equation**:
   $$G(z) = z - y_n - \frac{h_n}{2}\left(f(t_n, y_n) + f(t_{n+1}, z)\right) = 0, \qquad J_G(z) = I - \frac{h_n}{2} J_f(t_{n+1}, z).$$
2. **Derivation**: Trapezoidal quadrature of $\int_{t_n}^{t_{n+1}} f(s, y(s))\,ds$, yielding symmetric
   error cancellation: LTE $\tau_{n+1} = -\frac{h^3}{12} y'''(\xi) = O(h^3)$ and GTE $O(h^2)$.
3. **Pseudocode**:
   ```text
   f_curr = f(t[0], y[0])
   for n = 0 .. N-1:
       solve G(z) = z - y[n] - 0.5*h[n]*(f_curr + f(t[n+1], z)) = 0 with Newton(x0=y[n])
       if not converged: return failure("newton_failure")
       y[n+1] = z
       f_curr = f(t[n+1], y[n+1])  # reuse derivative
   ```
4. **Implementation**: Reuses the converged endpoint derivative $f(t_{n+1}, y_{n+1})$ as $f_n$ on the
   next step; supports uniform or custom `t_grid` and analytical/FD Jacobians.
5. **Expected Convergence Order**: Global order **$p = 2$** ($R(z) = \frac{1 + z/2}{1 - z/2}$, **A-stable, not L-stable**).
6. **Limitations & Use Cases**: Excellent accuracy-to-cost among simple implicit methods and **exact**
   conservation of quadratic invariants on linear Hamiltonian oscillators ($|R(i\omega h)| = 1$).
   Because $R(-\infty) = -1$, sharp stiff transients at large $h\lambda$ exhibit slowly damped
   sign-alternating ringing (Benchmark D, $h\lambda = 20$).
