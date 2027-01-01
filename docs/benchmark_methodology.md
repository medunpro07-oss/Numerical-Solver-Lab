# Benchmark Methodology

This document defines the seven ODE benchmarks (A–G), their governing equations, units,
assumptions, parameter provenance, reference policies, and experimental measurement protocols.

---

## 1. Benchmark Suite Specifications

| ID | Benchmark | ODE System | Initial Condition & Span | Reference | Provenance |
|---|---|---|---|---|---|
| **A** | Exponential Decay | $y' = -\lambda y$, $\lambda = 2\text{ s}^{-1}$ | $y_0 = 1\text{ mol/L}$, $[0, 5]\text{ s}$ | Exact $y_0 e^{-\lambda t}$ | Mathematical benchmark |
| **B** | Logistic Growth | $y' = ry(1 - y/K)$, $r = 1.5\text{ h}^{-1}, K = 10\text{ g/L}$ | $y_0 = 0.5\text{ g/L}$, $[0, 10]\text{ h}$ | Exact sigmoid | Illustrative biological model |
| **C** | Harmonic Oscillator | $x' = v,\; v' = -\omega^2 x$, $\omega = 2\text{ rad/s}$ | $(1, 0)$, $[0, 20]\text{ s}$ (long-time $[0, 100]\text{ s}$) | Exact trig; invariant $E = \frac{1}{2}(v^2 + \omega^2 x^2)$ | Mathematical benchmark |
| **D** | Stiff Linear (Prothero–Robinson) | $y' = -\lambda(y - \cos t) - \sin t$, $\lambda = 1000\text{ s}^{-1}$ | $y_0 = 2$, $[0, 1]\text{ s}$ | Exact $\cos t + (y_0 - 1)e^{-\lambda t}$ | Prothero & Robinson (1974) |
| **E** | Robertson Chemical Kinetics | $y_1' = -k_1 y_1 + k_3 y_2 y_3$, $y_2' = k_1 y_1 - k_2 y_2^2 - k_3 y_2 y_3$, $y_3' = k_2 y_2^2$ | $(1, 0, 0)$, $[0, 40]\text{ s}$ and $[0, 10^5]\text{ s}$ | SciPy `Radau` (`rtol=1e-12`, `atol=[1e-14,1e-18,1e-14]`); invariant $\sum y_i = 1$ | Robertson (1966) |
| **F** | Consecutive Reactions ($A \to B \to C$) | $C_A' = -k_1 C_A,\; C_B' = k_1 C_A - k_2 C_B,\; C_C' = k_2 C_B$ | $(1, 0, 0)\text{ mol/L}$, $k_1=1.0, k_2=0.4\text{ min}^{-1}$, $[0, 10]\text{ min}$ | Exact (distinct & $k_1 = k_2$); invariant $\sum C_i$ | Illustrative chemical kinetics |
| **G** | Monod Batch Bioreactor | $X' = \mu(S)X,\; S' = -\frac{\mu(S)}{Y_{X/S}}X$, $\mu(S) = \frac{\mu_{\max}S}{K_s + S}$ | $X_0 = 0.1, S_0 = 10\text{ g/L}$, $[0, 20]\text{ h}$ | SciPy `DOP853` (`rtol=1e-13, atol=1e-15`) + exact implicit $t(S)$; invariant $X + Y_{X/S}S$ | **Illustrative textbook** (not experimental) |

### Benchmark G Assumptions & Parameter Provenance

- Parameters: $\mu_{\max} = 0.4\text{ h}^{-1}$, $K_s = 0.5\text{ g/L}$, $Y_{X/S} = 0.5\text{ g/g}$.
- Assumptions: isothermal, perfectly mixed, constant-volume batch reactor; single limiting
  substrate; constant biomass yield; no lag phase, maintenance requirement, cell death/endogenous
  decay, product inhibition, or substrate inhibition.
- **Provenance notice**: These parameters are illustrative textbook values chosen to produce a
  clear growth/depletion curve over 20 hours. They do **not** represent experimentally fitted or
  industrially validated kinetic constants.

---

## 2. Reference Solution Policy

- Benchmarks A, B, C, D, and F have closed-form analytical solutions verified symbolically with
  **SymPy** (`tests/test_benchmarks_and_conservation.py`).
- Benchmark G has an exact implicit analytical relation $t(S)$ (also symbolically verified with
  SymPy), cross-checked over the resolved region $S > 10^{-4}\text{ g/L}$ alongside high-precision
  SciPy `DOP853`.
- Benchmark E (Robertson) has no closed-form solution. High-precision SciPy `Radau`
  (`rtol=1e-12`, `atol=[1e-14, 1e-18, 1e-14]`) serves strictly as an **independent numerical
  reference**—never described as exact analytical ground truth. We additionally monitor mass
  conservation, species positivity, and cross-agreement with SciPy `BDF`.

---

## 3. Experimental Protocols

1. **Step-size refinement (`benchmarks/convergence.py`)**:
   - Step sizes: $h \in \{0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625\}$.
   - Empirical convergence orders are estimated by ordinary least squares on $(\log h, \log E)$
     over the asymptotic window $h \le 0.1$ with $E > 10^{-12}$ (to exclude pre-asymptotic
     curvature and float64 roundoff floors).
   - Both `max_abs_error` and `rmse` slopes and $R^2$ values are recorded.
   - Implicit solves use analytical Jacobians with tight Newton tolerances
     (`newton_tol=1e-13`, `newton_xtol=1e-14`) so algebraic error never contaminates discretization order.
2. **Stiffness experiments (`benchmarks/stiffness.py`)**:
   - Benchmark D sweeps Forward Euler across $h_{\text{crit}} = 2/\lambda = 0.002$, RK4 across
     $h_{\text{crit}} \approx 2.7853/\lambda$, adaptive `dormand_prince_54` at `rtol` $10^{-4}, 10^{-6}$,
     and implicit methods at $h\lambda \in \{2, 10, 20, 50\}$.
   - Benchmark E tests `[0, 40]` s (including explicit RK4 blow-up and DP54 step-cap choking)
     and `[0, 10^5]` s on a 600-point geometric grid `np.geomspace(1e-6, 1e5, 600)` (plus `0.0`).
     Both analytical and central finite-difference Jacobians are compared.
3. **Work-precision & runtime (`benchmarks/runner.py`)**:
   - Wall-clock timings use `time.perf_counter()` taking the **median of 7 repeated runs** (5 for
     `benchmark_summary.csv`) on CPU only to dampen OS scheduling jitter.
4. **Conservation, positivity, and sensitivity**:
   - Conservation drift reports $\max_n |I(y_n) - I(y_0)|$.
   - Positivity reports $\min_{n,i} y_{n,i}$ and count of negative entries.
   - Tolerance sweeps vary `rtol` from $10^{-3}$ to $10^{-10}$ on Monod and `newton_tol` from
     $10^{-4}$ to $10^{-14}$ on Robertson.
5. **Metadata & reproducibility**:
   - `results/tables/experiment_metadata.json` records exact UTC timestamp, OS, CPU, Python,
     NumPy, SciPy, Matplotlib, SymPy, and Pandas versions. All solvers are deterministic.
