# Independent Mathematical Derivation Exercises

Complete these derivations on paper **before** inspecting `docs/algorithm_derivations.md` or
implementing the corresponding files in `learning/exercises/`.

## Derivation 1 — Forward Euler Local & Global Truncation Error

1. Expand the exact solution $y(t_n + h)$ in a Taylor series around $t_n$ through $O(h^3)$.
2. Subtract the Forward Euler update $y_{n+1} = y_n + h f(t_n, y_n)$ assuming $y_n = y(t_n)$.
3. Identify the local truncation error (LTE) and its leading coefficient.
4. Explain intuitively and formally (via Lipschitz constant $L$) why $N = (T - t_0)/h$ steps accumulate an $O(h)$ global truncation error.

## Derivation 2 — Heun's Method and Midpoint Method Order Conditions

1. For an autonomous ODE $y' = f(y)$, expand $y(t + h)$ through $O(h^3)$ using the chain rule $y'' = f' f$ and $y''' = f'' f^2 + (f')^2 f$.
2. For a general explicit 2-stage Runge–Kutta method:
   $$k_1 = f(y_n), \quad k_2 = f(y_n + a_{21} h k_1), \quad y_{n+1} = y_n + h (b_1 k_1 + b_2 k_2)$$
   expand $k_2$ in a Taylor series and find the algebraic conditions on $(b_1, b_2, a_{21})$ for order 2 accuracy.
3. Verify that both Heun ($a_{21}=1, b_1=b_2=1/2$) and Midpoint ($a_{21}=1/2, b_1=0, b_2=1$) satisfy the conditions, and explain why no 2-stage explicit RK method can achieve order 3.

## Derivation 3 — Stability Functions and Absolute Stability Limits

Apply each method to the Dahlquist test equation $y' = \lambda y$ ($\lambda \in \mathbb{C}$) to obtain $y_{n+1} = R(z) y_n$ with $z = h\lambda$:

1. Derive $R(z)$ for Forward Euler, Heun, Midpoint, Backward Euler, and Implicit Trapezoidal.
2. For real $\lambda < 0$, find the exact largest step size $h_{\max}$ such that $|R(h\lambda)| \le 1$ for Forward Euler and Heun.
3. Prove that Implicit Trapezoidal is **A-stable** ($\operatorname{Re}(z) \le 0 \implies |R(z)| \le 1$) and evaluate $\lim_{\operatorname{Re}(z)\to-\infty} R(z)$ to determine whether it is **L-stable**.
4. Prove that Backward Euler is both A-stable and L-stable.

## Derivation 4 — Optimal Finite-Difference Step Size

1. For a smooth scalar function $g(x)$, derive the truncation error bound of forward differences $\frac{g(x+\delta) - g(x)}{\delta}$ and central differences $\frac{g(x+\delta) - g(x-\delta)}{2\delta}$.
2. Add the floating-point rounding error bound $\sim \varepsilon_{\text{mach}} |g(x)| / \delta$.
3. Minimize total error with respect to $\delta$ to recover $\delta^*_{\text{fwd}} \propto \varepsilon_{\text{mach}}^{1/2}$ and $\delta^*_{\text{cen}} \propto \varepsilon_{\text{mach}}^{1/3}$.
4. Show what happens to forward-difference error on Robertson's quadratic term $k_2 y_2^2$ when $k_2 = 3 \times 10^7$ and $\delta \approx 1.49 \times 10^{-8}$.

## Derivation 5 — Implicit Step Residual and Jacobian

1. Starting from Backward Euler, define $G(z) = z - y_n - h f(t_{n+1}, z)$. Compute the Jacobian $J_G(z) = \partial G / \partial z$ in terms of the identity matrix $I$ and the ODE Jacobian $J_f$.
2. Repeat for Implicit Trapezoidal. Explain why $\frac{h}{2} J_f$ appears instead of $h J_f$.
3. For a stiff linear system $y' = -\lambda y$ with $\lambda = 1000$, verify that Newton–Raphson converges in exactly **one** iteration regardless of $h$!

## Derivation 6 — Analytical Harmonic Oscillator Energy Conservation

1. Show that for $x' = v, \; v' = -\omega^2 x$, the exact energy $E = \frac{1}{2}(v^2 + \omega^2 x^2)$ satisfies $dE/dt = 0$.
2. Show that Forward Euler multiplies $E$ by $(1 + h^2 \omega^2)$ at every step (monotone energy growth).
3. Show that Implicit Trapezoidal yields $|R(i h \omega)| = 1$ and preserves $E_{n+1} = E_n$ identically!

## Derivation 7 — Consecutive Reactions & Monod Mass Balances

1. Solve $dC_A/dt = -k_1 C_A$, $dC_B/dt = k_1 C_A - k_2 C_B$, $dC_C/dt = k_2 C_B$ for both $k_1 \neq k_2$ and the degenerate case $k_1 = k_2$.
2. Prove $d(C_A + C_B + C_C)/dt = 0$.
3. For the batch Monod system, prove $M = X + Y_{X/S} S$ is invariant, substitute $X(S)$ into $dS/dt$, and derive the exact implicit time-concentration relation $t(S)$ by partial fractions.
