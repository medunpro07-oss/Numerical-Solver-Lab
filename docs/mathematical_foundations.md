# Mathematical Foundations of Numerical ODE Integration

This document establishes the mathematical theory underpinning all algorithms and benchmarks
in **Numerical Solver Laboratory**. Explanations are written for an undergraduate biotechnology
or chemical engineering student transitioning into research-grade scientific computing.

---

## 1. Initial Value Problems (IVPs)

A general first-order ordinary differential equation (ODE) initial value problem asks for a
differentiable vector function $y : [t_0, T] \to \mathbb{R}^d$ satisfying

$$
\frac{dy}{dt} = f(t, y(t)), \qquad y(t_0) = y_0.
$$

Scalar problems correspond to $d = 1$. Higher-order ODEs are converted into first-order
systems by introducing state variables for derivatives. For example, the undamped harmonic
oscillator $x'' + \omega^2 x = 0$ becomes the 2D coupled system:

$$
y = \begin{bmatrix} x \\ v \end{bmatrix}, \qquad
\frac{dy}{dt} = \begin{bmatrix} v \\ -\omega^2 x \end{bmatrix}.
$$

By the **Picard–Lindelöf Theorem**, if $f(t, y)$ is continuous in $t$ and locally Lipschitz
continuous in $y$ (i.e., $\|f(t, u) - f(t, v)\| \le L \|u - v\|$), then a unique local
solution exists through $(t_0, y_0)$.

---

## 2. Taylor-Series Derivations

Assuming $y(t)$ is sufficiently smooth, Taylor's theorem expands the exact solution across a
time step $h = t_{n+1} - t_n$:

$$
y(t_n + h) = y(t_n) + h y'(t_n) + \frac{h^2}{2!} y''(t_n) + \frac{h^3}{3!} y'''(t_n) + \dots + \frac{h^p}{p!} y^{(p)}(t_n) + O(h^{p+1}).
$$

Using the ODE $y'(t) = f(t, y(t))$ and the multivariable chain rule yields higher derivatives:

$$
y'' = \frac{df}{dt} = f_t + f_y f,
$$

where $f_t = \partial f/\partial t$ and $f_y = \partial f/\partial y$ is the Jacobian matrix.
Single-step Runge–Kutta methods match these Taylor terms up to order $p$ using only evaluations
of $f$ at carefully chosen intermediate points rather than analytically computing $f_t, f_y, \dots$.

---

## 3. Local and Global Truncation Errors

- **Local truncation error (LTE)** $\tau_{n+1}$ is the error introduced in **one step** assuming
  the previous value is exact ($y_n = y(t_n)$):
  $$
  \tau_{n+1} = y(t_{n+1}) - \Phi_h(t_n, y(t_n)) = C h^{p+1} + O(h^{p+2}).
  $$
- **Global truncation error (GTE)** $e_n = y(t_n) - y_n$ is the accumulated error at time $t_n$
  after $n = (t_n - t_0)/h$ steps.

Because there are $N = (T - t_0)/h \propto h^{-1}$ steps and prior errors can grow at most by
a factor $e^{L(T - t_0)}$ (via discrete Grönwall inequality for Lipschitz $f$), a method with
LTE $O(h^{p+1})$ typically exhibits **GTE $O(h^p)$**. Thus the method is said to have
**order of accuracy $p$**.

In finite-precision IEEE-754 `float64` arithmetic ($\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$),
shrinking $h$ indefinitely eventually reaches a **roundoff floor** where accumulated rounding
error ($\sim \varepsilon_{\text{mach}} / \sqrt{h}$ or $\varepsilon_{\text{mach}} / h$) dominates
the truncation error $C h^p$.

---

## 4. Numerical Consistency

A one-step method $y_{n+1} = y_n + h \Psi(t_n, y_n, h)$ is **consistent** with $y' = f(t, y)$ if

$$
\lim_{h \to 0} \frac{\tau_{n+1}}{h} = 0 \quad \Longleftrightarrow \quad \Psi(t, y, 0) = f(t, y).
$$

Equivalently, its order $p \ge 1$. Consistency guarantees that the discrete update equation
faithfully approximates the differential equation locally as step size vanishes.

---

## 5. Stability and Convergence

Two distinct notions of stability are central to ODE analysis:

1. **Zero-stability** (limit $h \to 0$, fixed $T$): small perturbations to the initial state or
   single-step errors remain bounded across arbitrarily many shrinking steps. Every explicit
   and implicit one-step method satisfies zero-stability automatically under mild Lipschitz
   conditions.
2. **Dahlquist's Equivalence Theorem**: For consistent methods,
   $$\text{Convergence } (e_n \to 0 \text{ as } h \to 0) \iff \text{Zero-stability}.$$
3. **Absolute stability** (fixed finite $h > 0$): governs whether errors decay or blow up when
   integrating with a practical step size rather than taking $h \to 0$.

---

## 6. Explicit vs. Implicit Integration

- **Explicit methods** compute $y_{n+1}$ directly from known past values and stage evaluations:
  $$y_{n+1} = y_n + h \sum_{i=1}^s b_i k_i.$$
  Each step is computationally cheap (no matrix solves), but stability regions are always bounded.
- **Implicit methods** define $y_{n+1}$ via an equation containing $f(t_{n+1}, y_{n+1})$ on the
  right-hand side (e.g., $y_{n+1} = y_n + h f(t_{n+1}, y_{n+1})$). Advancing one step requires
  solving a (generally nonlinear) algebraic system $G(z) = 0$ at each step, increasing per-step
  cost—but enabling unbounded stability regions suitable for stiff systems.

---

## 7. Absolute Stability Regions

Applying a numerical method to the **Dahlquist test equation**

$$
\frac{dy}{dt} = \lambda y, \qquad \lambda \in \mathbb{C}, \; \operatorname{Re}(\lambda) < 0,
$$

yields the recurrence $y_{n+1} = R(z) y_n$, where $z = h\lambda \in \mathbb{C}$ and $R(z)$ is
the **stability function**.

The **region of absolute stability** is

$$
\mathcal{S} = \{ z \in \mathbb{C} : |R(z)| \le 1 \}.
$$

For an $s$-stage explicit Runge–Kutta method with Butcher tableau $(A, b)$, $R(z)$ is a degree-$s$
polynomial:

$$
R(z) = 1 + \sum_{k=1}^{s} (b^T A^{k-1} \mathbf{1}) z^k.
$$

Because every non-constant polynomial satisfies $|R(z)| \to \infty$ as $|z| \to \infty$, **no
explicit Runge–Kutta method can have an unbounded stability region**.

Key implicit stability properties:
- **A-stability**: $\mathcal{S}$ contains the entire closed left half-plane $\{ z : \operatorname{Re}(z) \le 0 \}$.
- **L-stability**: A-stable **and** $\lim_{\operatorname{Re}(z) \to -\infty} R(z) = 0$.

For example:
- **Backward Euler**: $R(z) = \frac{1}{1 - z}$ is both **A-stable and L-stable** (strongly damps ultra-fast transients).
- **Implicit Trapezoidal**: $R(z) = \frac{1 + z/2}{1 - z/2}$ is **A-stable but NOT L-stable**, because $\lim_{z \to -\infty} R(z) = -1$. Consequently, large stiff steps remain bounded but exhibit slowly decaying sign-alternating ringing.
- On the imaginary axis $z = i\omega h$, $|R_{\text{Trap}}(i\omega h)| = 1$ identically, preserving quadratic invariants such as mechanical energy on linear Hamiltonian oscillators.

---

## 8. Stiff Differential Equations

A system is **stiff** when it couples processes operating on vastly separated time scales,
causing an explicit method's step size $h$ to be severely constrained by **stability**
rather than **accuracy**, even when the solution itself is smooth.

A common quantitative indicator for a system $y' = f(t, y)$ with Jacobian $J = \partial f/\partial y$
and eigenvalues $\{\lambda_i\}$ (with $\operatorname{Re}(\lambda_i) < 0$) is the **stiffness ratio**:

$$
\kappa = \frac{\max_i |\lambda_i|}{\min_{\lambda_j \neq 0} |\lambda_j|}.
$$

Note:
- Even a **scalar** ODE can be stiff if it combines a fast decaying mode $-\lambda(y - g(t))$
  with a slow forced manifold $g(t)$, as in the **Prothero–Robinson** equation (Benchmark D).
- Structural conservation laws (such as $y_1 + y_2 + y_3 = 1$ in Robertson kinetics) produce a
  zero eigenvalue $\lambda = 0$, which is excluded when computing $\kappa$.
- **Stiff order reduction** occurs on stiff problems (such as Prothero–Robinson) for methods
  whose **stage order** $q$ is lower than their classical non-stiff order $p$: when $h|\lambda| \gg 1$,
  observed convergence order can drop toward $q$ or $q + 1$ (Prothero & Robinson, 1974). By contrast,
  Backward Euler ($q = p = 1$) and Implicit Trapezoidal / 2-stage Lobatto IIIA ($q = p = 2$) retain
  their full classical orders on the smooth manifold ($y_0 = 1$), whereas off-manifold transients
  ($y_0 \neq 1$) expose Implicit Trapezoidal's lack of L-stability ($|R(-\infty)| = 1$).

---

## 9. Newton–Raphson Iteration

To solve a nonlinear algebraic system $G(z) = 0$ arising from an implicit step, Newton–Raphson
linearizes $G$ around the current iterate $z^{(k)}$:

$$
G(z^{(k)} + \Delta z) \approx G(z^{(k)}) + J_G(z^{(k)}) \Delta z = 0
\implies J_G(z^{(k)}) \Delta z = -G(z^{(k)}).
$$

The step is solved using LU factorization (`np.linalg.solve`), never by forming $J_G^{-1}$.
Under regularity (invertible Jacobian near a simple root $z^*$, Lipschitz $J_G$), pure Newton
exhibits **local quadratic convergence**: $\|z^{(k+1)} - z^*\| \le C \|z^{(k)} - z^*\|^2$.

To globalize convergence from poor starting guesses, **damped Newton** multiplies $\Delta z$ by
a backtracking factor $\alpha \in \{1, 1/2, 1/4, \dots\}$ until the **Armijo sufficient-decrease
condition** holds:

$$
\|G(z^{(k)} + \alpha \Delta z)\|_\infty < (1 - c\alpha)\|G(z^{(k)})\|_\infty, \qquad c = 10^{-4}.
$$

---

## 10. Jacobian Matrices

For $f : \mathbb{R} \times \mathbb{R}^d \to \mathbb{R}^d$, the Jacobian matrix $J_f \in \mathbb{R}^{d \times d}$
has entries $(J_f)_{ij} = \partial f_i / \partial y_j$.

When analytical Jacobians are unavailable, finite differences approximate column $j$ along basis
vector $e_j$:
- **Forward difference**: $\frac{g(x + \delta_j e_j) - g(x)}{\delta_j} = \frac{\partial g}{\partial x_j} + O(\delta_j)$.
  Balancing $O(\delta)$ truncation error against $O(\varepsilon_{\text{mach}}/\delta)$ rounding error
  gives optimal scale $\delta_j \propto \varepsilon_{\text{mach}}^{1/2} \max(1, |x_j|) \approx 1.49 \times 10^{-8} \max(1, |x_j|)$.
- **Central difference**: $\frac{g(x + \delta_j e_j) - g(x - \delta_j e_j)}{2\delta_j} = \frac{\partial g}{\partial x_j} + O(\delta_j^2)$.
  Balancing $O(\delta^2)$ truncation error against rounding gives
  $\delta_j \propto \varepsilon_{\text{mach}}^{1/3} \max(1, |x_j|) \approx 6.06 \times 10^{-6} \max(1, |x_j|)$.

Note a critical scaling subtlety observed in Benchmark E (Robertson): for a trace species
$y_2 \approx 2 \times 10^{-5}$ inside the stiff quadratic term $k_2 y_2^2$ ($k_2 = 3 \times 10^7$),
a forward perturbation $\delta = 1.49 \times 10^{-8}$ incurs exact truncation error
$k_2 \delta = 0.447$ (`rtol ≈ 3.7 × 10^-4`). Central differences eliminate quadratic terms
exactly.

---

## 11. Eigenvalues and System Dynamics

Linearizing an autonomous ODE near state $y^*$ yields $\delta y' = J_f(y^*) \delta y$. The
eigenvalues $\lambda_k = \alpha_k + i\beta_k$ of $J_f$ govern local dynamics via $e^{\lambda_k t}$:

- $\alpha_k < 0$: exponentially decaying transient with time constant $\tau_k = 1 / |\alpha_k|$.
- $\alpha_k > 0$: locally growing / unstable mode.
- $\alpha_k = 0, \beta_k \neq 0$: undamped oscillation at angular frequency $|\beta_k|$ (e.g., Benchmark C has $\lambda = \pm i\omega$).
- $\lambda_k = 0$: conserved linear manifold / null-space direction (e.g., total mass conservation in Benchmarks E and F).

---

## 12. Adaptive Step-Size Control

Fixed step sizes waste evaluations on smooth intervals and lose accuracy across sharp features
(like the Monod substrate-depletion knee). **Embedded Runge–Kutta pairs** compute two updates of
orders $p$ and $\hat{p} = p - 1$ from the **same** stage derivatives $k_1, \dots, k_s$:

$$
e_{n+1} = h \sum_{i=1}^s (b_i - \hat{b}_i) k_i.
$$

Each component is normalized by user tolerances (`rtol`, `atol`):

$$
\text{sc}_i = \text{atol}_i + \text{rtol} \cdot \max(|y_{n,i}|, |y_{n+1,i}|), \qquad
\text{err} = \sqrt{\frac{1}{d} \sum_{i=1}^d \left(\frac{e_{n+1,i}}{\text{sc}_i}\right)^2}.
$$

If $\text{err} \le 1$, the step is accepted; otherwise it is rejected and retried. The proposed
next step uses the asymptotic scaling $\text{err} \propto h^{p+1}$ (with safety factor $\sigma = 0.9$):

$$
h_{\text{new}} = h \cdot \operatorname{clamp}\!\left(\sigma \cdot \text{err}^{-1/(\hat{p}+1)},\; f_{\min},\; f_{\max}\right).
$$

Immediately after a rejected step, the growth factor is capped at $1.0$ to prevent rapid
accept–reject oscillations. Initial step size $h_0$ is estimated automatically via
Hairer–Nørsett–Wanner Algorithm II.4 using scaled norms of $y_0$, $f(t_0, y_0)$, and a finite
difference estimate of the second derivative $f'(t_0, y_0)$.
