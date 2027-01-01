# Mathematical Prerequisites by Algorithm

Review these concepts before starting each reconstruction stage.

## 1. Explicit Fixed-Step Integrators (`ex01_explicit_solvers.py`)

- **Calculus**: First-order ODEs $dy/dt = f(t, y)$, initial value problems (IVPs), definite integrals and quadrature (left rectangle, trapezoidal, midpoint, Simpson's rule).
- **Series**: Univariate and bivariate Taylor series expansions with remainder term $O(h^k)$.
- **Differential Equations**: Separation of variables (exponential decay, logistic growth) and converting a second-order ODE into a first-order system.
- **Python / NumPy**: Writing functions accepting callables, 1D `np.ndarray` indexing, elementwise arithmetic, and `np.asarray(..., dtype=np.float64)`.

## 2. Finite-Difference Jacobians & Newton–Raphson (`ex02_jacobian_and_newton.py`)

- **Multivariable Calculus**: Partial derivatives $\partial g_i / \partial x_j$, Jacobian matrix $J(x)$, linear Taylor approximation $g(x + \Delta x) \approx g(x) + J(x)\Delta x$.
- **Numerical Differentiation**: Truncation error vs. floating-point cancellation error (machine epsilon $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$ in IEEE-754 `float64`).
- **Linear Algebra**: Solving linear systems $A \Delta x = b$ via `np.linalg.solve` (never forming $A^{-1}$ explicitly), matrix singularity, and vector norms ($\|\cdot\|_\infty$, $\|\cdot\|_2$).
- **Root-Finding**: Fixed-point vs. quadratic convergence, backtracking line search (Armijo condition).

## 3. Implicit Integrators (`ex03_implicit_solvers.py`)

- **Complex Analysis Basics**: Complex modulus $|R(z)|$ for $z = h\lambda \in \mathbb{C}$, left half-plane $\operatorname{Re}(z) \le 0$.
- **Linear Stability Theory**: Dahlquist test equation $y' = \lambda y$, A-stability, L-stability ($\lim_{\operatorname{Re}(z)\to-\infty} R(z) = 0$).
- **Algebraic Reformulation**: Converting an implicit time step into a nonlinear residual $G(z) = 0$ and computing $\partial G/\partial z = I - c h (\partial f/\partial y)$.
- **Stiff Systems**: Multiple time scales, Jacobian eigenvalue spread, stiffness ratio.

## 4. Adaptive Embedded Runge–Kutta (`ex04_adaptive_rk.py`)

- **Butcher Tableaus**: Reading stage nodes $c_i$, coupling matrix $A$, weights $b_i$, and embedded weights $\hat{b}_i$.
- **Error Estimation**: Difference between 5th-order and 4th-order updates gives an $O(h^5)$ local error estimate without extra RHS calls.
- **Step-Size Control**: Optimal scaling $h_{\text{new}} = h \cdot \text{safety} \cdot \text{err}^{-1/(p+1)}$, safety factors, rejection logic, and First-Same-As-Last (FSAL) reuse.
- **Floating-Point Safeguards**: Avoiding step-size underflow (`h_min`), exact endpoint clipping, and handling `NaN`/`Inf`.

## 5. Chemical & Bioprocess Models (`ex05_bioprocess_models.py`)

- **Transport / Reactor Basics**: Batch mass balances (accumulation = generation − consumption) assuming isothermal, perfectly mixed, constant-volume operation.
- **Reaction Kinetics**: First-order series reactions ($A \to B \to C$), stoichiometric conservation laws.
- **Bioprocess Engineering**: Monod saturation kinetics $\mu(S) = \mu_{\max} S / (K_s + S)$, biomass-on-substrate yield $Y_{X/S}$, and distinction between illustrative textbook parameters and experimentally fitted parameters.
