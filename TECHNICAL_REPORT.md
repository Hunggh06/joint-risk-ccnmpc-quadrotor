# Technical Report — Real-Time Joint Risk Allocation CC-NMPC (`v1.0.2`)

**Frozen Release Architecture:** **Joint Risk Inequality AL-NMPC** (`--no-dist --no-homotopy`, `--delta-max 0.005`) + **Short-Horizon Predictive Safety Filter (`H_sf = 0.15 s`) with Stage-4 Emergency Safety Fallback** + **Online 4-State Harmonic EKF** + **6-DOF Quaternion SMC**.

---

## 1. System Architecture

```mermaid
flowchart LR
    Plant["MuJoCo 3D Crazyflie 2\n(Real Wind 0.35 m/s^2)"] --> ESEKF["12D Vehicle ES-EKF\non SO(3) (x_hat, P_veh)"]
    Plant --> ObsKF["Online 4-State Harmonic EKF\n([p, v, c, omega^2], causal)"]
    ESEKF --> HorCov["Horizon Covariance & Top-K\n(N=20, K=10, 3x3 P_obs)"]
    ObsKF --> HorCov
    HorCov --> NMPC["Joint Risk AL-NMPC (1.0 s)\nSPG + Discrete Adjoint + Exact KKT"]
    NMPC --> SMC["6-DOF Quaternion SMC\n(u_cmd = sat(u_nmpc + du_smc))"]
    SMC --> PSF["Predictive Safety Filter (H_sf = 0.15 s)\nTrue-Normal Direct Alloc + Min-Intervention Blend"]
    PSF -->|"Stages 1-3: Certified (is_safe = 1)"| Plant
    PSF -->|"Stage 4: INFEAS (is_safe = 0)"| Emg["Emergency Safety Fallback\n(Continuous Wall + Obstacle Clearance)"]
    Emg --> Plant
```

---

## 2. Mathematical Formulation

### 2.1. 13-State Quaternion Quadrotor Dynamics

State vector $`x = [p^\top, v^\top, q^\top, \omega^\top]^\top \in \mathbb{R}^{13}`$ and control $`u = [\Delta T, \tau_x, \tau_y, \tau_z]^\top \in \mathcal{U}`$ evolve according to:

```math
\dot{p} = v, \qquad \dot{v} = \frac{mg + \Delta T}{m} R(q) e_3 - g e_3 - d_{\mathrm{lin}} v
```

```math
\dot{q} = \frac{1}{2} \Omega(\omega) q, \qquad J \dot{\omega} = \tau - \omega \times (J \omega) - D_{\mathrm{ang}} \omega
```

integrated with explicit 4th-order Runge–Kutta (RK4) at $`\Delta t = 0.05\,\mathrm{s}`$ ($`20\,\mathrm{Hz}`$) over $`N = 20`$ steps ($`T_h = 1.0\,\mathrm{s}`$).

### 2.2. Online 4-State Harmonic EKF for Dynamic Obstacles

For each dynamic obstacle and axis $`a \in \{x, y, z\}`$, the causal state is $`s = [p, v, c, \theta]^\top`$ where $`c`$ is the unknown oscillation center and $`\theta = \omega^2 \in [0, 16]\,\mathrm{rad}^2/\mathrm{s}^2`$ is the unknown squared angular frequency, initialized strictly from $`z_0`$ (no prior frequency, center, or future ground truth):

```math
p_{k+1} = c + (p_k - c)\cos(\omega\Delta t) + \frac{v_k}{\omega}\sin(\omega\Delta t), \qquad v_{k+1} = -(p_k - c)\omega\sin(\omega\Delta t) + v_k\cos(\omega\Delta t)
```

```math
c_{k+1} = c_k, \qquad \theta_{k+1} = \theta_k
```

As $`\theta \to 0^+`$, the discrete transition reduces smoothly to Constant Velocity (CV). Measurement updates use Joseph-form covariance with adaptive sensor variance $`r_{\mathrm{meas}}`$ and horizon propagation via analytical Jacobian $`F_4(s_k)`$ ($`q_{\mathrm{acc}} = 0.15\,\mathrm{m/s}^2`$, $`q_c = 0.01\,\mathrm{m/s}^{1/2}`$, $`q_{\omega^2} = 0.05\,\mathrm{rad}^2/\mathrm{s}^{5/2}`$).

### 2.3. Joint Chance Constraints & Boole's Union Bound

For active obstacle slot $`s \in \{1, \dots, K\}`$ ($`K=10`$) at step $`k \in \{1, \dots, N\}`$ with yaw-aligned whitening matrix $`S_s`$, let $`y_{ks} = S_s(p_k - \hat{p}_{ks}^{\mathrm{obs}})`$, $`d_{w,ks} = \lVert y_{ks} \rVert_2`$, and unit normal $`n_{w,ks} = y_{ks} / d_{w,ks}`$:

```math
\sigma_{w,ks} = \sqrt{(S_s n_{w,ks})^\top (P_{\mathrm{veh},k} + P_{\mathrm{obs},ks}) (S_s n_{w,ks})}, \qquad p_{ks}(U) = \frac{1}{2}\mathrm{erfc}\left(\frac{d_{w,ks} - 1}{\sqrt{2}\,\sigma_{w,ks}}\right)
```

By Boole's inequality, enforcing $`p_{ks}(U) \le \delta_{ks}`$, $`\delta_{ks} \in [d_{\min}, d_{\max}]`$, and $`\sum_{k,s} \delta_{ks} \le \varepsilon`$ bounds the single-horizon union collision probability by $`\varepsilon = 0.10`$ under Gaussian validity. Both `OPTIMIZED` ($`d_{\min} = 10^{-4},\; d_{\max} = 0.005`$) and `UNIFORM` ($`\delta_{ks} = \varepsilon / N_{\mathrm{act}}`$) share the exact same budget $`\varepsilon = 0.10`$.

### 2.4. Inequality Augmented Lagrangian (Rockafellar–Wets)

Enforcing $`g_i(U, \delta_i) = p_i(U) - \delta_i \le 0`$ via the smooth Rockafellar–Wets Inequality Augmented Lagrangian yields:

```math
\mathcal{L}_\rho(U, \delta; \lambda) = J_{\mathrm{base}}(U) + \sum_{i=1}^{N_{\mathrm{act}}} \left[ 2 \delta_i^2 + \frac{1}{2\rho}\left(\max\bigl(0, \lambda_i + \rho(p_i(U) - \delta_i)\bigr)^2 - \lambda_i^2\right) \right]
```

with dual update $`\lambda_i \leftarrow \min(\lambda_{\max}, \max(0, \lambda_i + \rho(p_i - \delta_i)))`$ and penalty scaling across outer AL iterations.

---

## 3. Exact KKT Derivation & Predictive Safety Filter

### 3.1. Closed-Form Strictly-Convex KKT Solver (Inequality AL)

Fixing $`(U, \lambda)`$ yields the separable strictly-convex subproblem:

```math
\min_{\delta \in [d_{\min}, d_{\max}]^{N_{\mathrm{act}}}} \sum_{i=1}^{N_{\mathrm{act}}} \left[ 2\delta_i^2 + \frac{1}{2\rho}\max\bigl(0, \lambda_i + \rho(p_i - \delta_i)\bigr)^2 \right] \quad \text{s.t.} \quad \sum_{i=1}^{N_{\mathrm{act}}} \delta_i \le \varepsilon
```

With Lagrangian multiplier $`\nu \ge 0`$ for the budget constraint, the first-order stationarity condition is:

```math
4\delta_i - \max\bigl(0, \lambda_i + \rho(p_i - \delta_i)\bigr) + \nu = 0
```

Solving piecewise yields the unique continuous, monotonically non-increasing primal map:

```math
\delta_i^{\star}(\nu) = \begin{cases}
\mathrm{clamp}\left(\dfrac{\lambda_i + \rho p_i - \nu}{4 + \rho},\; d_{\min},\; d_{\max}\right), & \text{if } \lambda_i + \rho\bigl(p_i - \delta_i^{\star}(\nu)\bigr) > 0, \\[6pt]
d_{\min}, & \text{otherwise.}
\end{cases}
```

Complementary slackness $`\nu(\sum_i \delta_i^{\star}(\nu) - \varepsilon) = 0`$ is checked at $`\nu = 0`$ first and otherwise solved by warm-started 1D bisection on $`\nu \in [0, \nu_{\max}]`$, achieving machine-precision KKT residuals (`KKT_max <= 5.3e-12`).

### 3.2. Predictive Safety Filter (`H_sf = 0.15 s`) & Stage-4 Emergency Fallback

1. **Direct Allocation Feasibility with True Collision Normal:** Recomputes $`\sigma_{w,ks}`$ along $`n_w(X[k])`$ from stored 3×3 $`P_{\mathrm{obs},ks}`$ and certifies iff $`\mathrm{wall\_ok} \land (\min d_w \ge 1) \land (\max_i \delta_{\mathrm{req},i} \le d_{\max,\mathrm{eff}}) \land (\sum_i \delta_{\mathrm{req},i} \le \varepsilon)`$, where $`\delta_{\mathrm{req},i} = \max(d_{\min}, p_i)`$.
2. **Full-Horizon Backup Certification:** Steps $`k = 1, \dots, H_{\mathrm{sf}}`$ (`H_sf = 3` = `0.15 s`) follow `X_ref` with feedforward `U_nom[k]` + stabilizing PD; steps $`k = H_{\mathrm{sf}}+1, \dots, 20`$ must admit at least one directly-feasible closed-loop continuation (nominal continuation or one of 6 braking/escape backups).
3. **Minimum-Intervention Blending:** Stage 1 checks $`u_{\mathrm{cmd}}`$ (zero intervention); Stage 2 blends $`u(\alpha) = (1-\alpha)u_{\mathrm{cmd}} + \alpha u_{\mathrm{nmpc}}`$ ($`\alpha \in \{0.25, 0.50, 0.75, 1.0\}`$); Stage 3 blends $`u(\beta) = (1-\beta)u_{\mathrm{nmpc}} + \beta u_{\mathrm{bk}}^{(c)}`$ minimizing weighted deviation $`\lVert u - u_{\mathrm{cmd}} \rVert_W^2`$.
4. **Stage 4 Emergency Safety Fallback (`INFEAS`, identical for OPT & UNI):** Evaluates 8 physical emergency maneuvers (6 escapes + active corridor-center return + `u_nmpc`) under continuous wall and obstacle clearance penalties (3× weight on $`k = 1, \dots, 8`$), sets `gate_action = 3`, `is_safe = 0`, and logs exact `final_cv` and `sum_actual_risk` without filtering.

---

## 4. Reproducibility & Cross-Platform Determinism Audit

### 4.1. Provenance of Published Datasets (`benchmarks/published_v1.0.0/`)

All published CSVs are preserved untouched in [`benchmarks/published_v1.0.0/`](benchmarks/published_v1.0.0/) with SHA-256 digests in [`SHA256SUMS`](benchmarks/published_v1.0.0/SHA256SUMS) and machine-readable metadata in [`manifest.json`](benchmarks/published_v1.0.0/manifest.json):

- **OS & Hardware:** `Windows-11-10.0.26100-SP0`, `AMD64 (Intel64 Family 6 Model 183 Stepping 1, GenuineIntel)`.
- **Python Environment:** `Python 3.12.12 [MSC v.1944 64 bit (AMD64)]`, `MuJoCo 3.10.0`, `NumPy 2.5.1`, `SciPy 1.18.0`, `Pandas 3.0.5` (exact pins in [`requirements-lock.txt`](requirements-lock.txt)).
- **C Compiler & Flags:** `MATLAB R2025a lcc64` (`Logiciels/Informatique lcc-win32 v3.8`, flags `-c -nodeclspec -Zp8 -dll -DNDEBUG -noregistrylookup`), Windows MSVCRT `libm`.
- **Source Commit / Tag:** `89b7ef6b0303a560a233da08c4222e8cb683da8e` (merged as `2cf60a0bcb995b0f93027c41fdad681f5857d102`, tag `v1.0.0`).

### 4.2. Tick-by-Tick Cross-Platform Audit (Seed 500)

On the original environment (`Windows 11 + lcc64 + MuJoCo 3.10.0`), Seed 500 reproduces the published CSV **bit-for-bit to 16 significant digits** (`OPT: reached=0, goal_dist_end=2.600846059989527 m, path=45.08182306157589 m, INFEAS=18`; `UNI: reached=1, t_reach=43.90 s, INFEAS=14`). On Linux (`Python 3.12 + GCC -O3 + MuJoCo 3.17.0`), Seed 500 is likewise 100% deterministic between `workers=1` and `workers=8`, but yields a different realization (`OPT: reached=1, t_reach=43.95 s, INFEAS=5`; `UNI: reached=1, t_reach=52.50 s, INFEAS=15`).

Instrumenting every stage of Seed 500 across `lcc64`, `GCC -O0`, and `GCC -O3` on the exact same `Windows 11 + Python 3.12.12 + MuJoCo 3.10.0` host isolates the exact root cause:

1. **Tick `k = 0` (`t = 0.00 s`):** `x0`, `wind_acc`, `obs_noise`, `obs_true`, `x_hat`, `obs_harm_state`, `slot_pred`, `delta`, `slot_ids`, and `gate_action` are **bit-identical (`0.000e+00`)**. The first non-zero difference is exactly **`1 × DBL_EPSILON` (`2.220e-16`)** in `slot_sigma_w` from compiler floating-point ordering / `libm`, giving `d_U = 8.674e-19`, `d_ucmd = 2.711e-20`, and `dx_true = 5.551e-17` at `k = 1`. Even `GCC -O0` vs. `GCC -O3` on the same compiler exhibits the same `2.220e-16` 1-ULP seed difference at `k = 0`.
2. **Ticks `k = 78–80` (`t = 3.90–4.00 s`):** Near discrete switching boundaries in `joint_nmpc.c` (Armijo step ladder `alphas[9] = {1.0, 0.4, ...}`, SPG early-stop `sr <= 0.015`, outer AL threshold `max_cv_al <= 1e-4` / `3×` penalty jump), the `10^-13` state difference amplifies rapidly (`dx_true: 5.5e-12 -> 2.2e-9 -> 8.6e-3 m` by `k = 134`).
3. **Ticks `k = 147` (`t = 7.35 s`) & `k = 282` (`t = 14.10 s`):** The first discrete PSF stage split (`ga = 0` vs. `ga = 1`) occurs at `k = 147` (`dx_true = 0.1035 m`), followed by the first Top-10 obstacle slot split at `k = 282`, steering the drone into different dynamic-obstacle passing windows. Between `MuJoCo 3.10.0` (Windows) and `MuJoCo 3.17.0` (Linux), physics-library updates add a second independent `~10^-16` per-substep perturbation.

**Conclusion:** There is **no** uninitialized memory, ABI/struct mismatch, or RNG discrepancy; within any fixed `(OS, C compiler + flags, libm, MuJoCo)` tuple the simulation is strictly bit-deterministic, whereas cross-compiler / cross-MuJoCo-version runs can produce distinct individual-seed trajectories due to 1-ULP sensitivity in a chaotic piecewise-nonsmooth closed-loop NMPC system. Formal multi-seed cross-platform statistical equivalence has not been tested in this release and remains outside the verified claims of `v1.0.x`.

---

## 5. Final Verification Tables (`v1.0.0` Frozen Dataset)

### 5.1. Closed-Loop Performance & Statistical Tests

All experiments run under verified real MuJoCo wind (`0.35 m/s^2`), `obs_noise = 0.05 m`, unified budget $`\varepsilon = 0.10`$, and paired stochastic seeds.

| Split | Mode | Safe-Reach (`95% Wilson CI`) | Col (`95% CI`) | $d_{\min}$ [m] | $t_{\text{reach}}$ [s] (all reached) | `Rmax` (mean / P95) | `CV_fin` | `INFEAS` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Pilot Unseen (`400–449`, $N=50$, 8w)** | OPT | 46/50 (92.0%, [81.2, 96.8]%) | 4.0% | 0.218 | 46.47 (`n=48`) | **0.439** / 1.823 | 0.00099 | 0.88% |
| | UNI | 40/50 (80.0%, [67.0, 88.8]%) | 6.0% | 0.226 | 49.51 (`n=43`) | 0.246 / 1.754 | 0.00051 | 3.46% |
| **Single-Worker Subset (`400–409`, $N=10$, 1w)\*** | OPT | 10/10 (100.0%, [72.2, 100]%) | 0.0% | 0.218 | 45.69 (`n=10`) | 0.229 / 0.964 | 0.00047 | 0.95% |
| | UNI | 9/10 (90.0%, [59.6, 98.2]%) | 0.0% | 0.263 | 48.87 (`n=9`) | 0.101 / 0.412 | 0.00009 | 3.72% |
| **Pre-Registered Unseen (`500–609`, $N=110$, 8w)** | **OPT** | **103/110 (93.6%, [87.4, 96.9]%)** | **0.9%** | 0.222 | **45.85** (`n=104`) | **0.277** / 1.711 | 0.00043 | **0.68%** |
| | **UNI** | 95/110 (86.4%, [78.7, 91.6]%) | 1.8% | 0.224 | 48.07 (`n=97`) | 0.204 / 1.544 | 0.00041 | 2.85% |
| **Exploratory Pooled (`N=160`, 8w)** | OPT | 149/160 (93.1%, [88.1, 96.1]%) | 1.9% | 0.221 | 46.05 (`n=152`) | 0.328 / 1.775 | 0.00060 | 0.74% |
| | UNI | 135/160 (84.4%, [78.0, 89.2]%) | 3.1% | 0.225 | 48.51 (`n=140`) | 0.217 / 1.612 | 0.00044 | 3.04% |
| **Non-Sinusoidal (`650–669`, $N=20$, Harm. EKF)** | **OPT** | **19/20 (95.0%, [76.4, 99.1]%)** | **0.0%** | 0.223 | **46.78** (`n=19`) | 0.087 / 0.218 | 0.00006 | **0.87%** |
| | **UNI** | 15/20 (75.0%, [53.1, 88.8]%) | **0.0%** | 0.214 | 49.87 (`n=15`) | 0.052 / 0.130 | 0.00009 | 4.16% |
| **Non-Sinusoidal (`650–669`, $N=20$, CV)** | OPT | 8/20 (40.0%, [21.9, 61.3]%) | 20.0% | 0.057 | 50.32 | 4.476 / 10.353 | 0.01650 | 18.00% |
| | UNI | 11/20 (55.0%, [34.2, 74.2]%) | 20.0% | 0.072 | 51.69 | 3.305 / 4.696 | 0.01457 | 26.63% |

*\*The 10-seed single-worker benchmark (`400–409`) is a subset of `400–449` for real-time CPU latency measurement, not an independent validation set.*

- **Paired $t_{\text{reach}}$ Breakdown:**
  - `N = 110 (500–609)`: **`n = 92`** pairs with valid finite arrival times → mean `OPT - UNI = -2.35 s` (Wilcoxon $p = 1.10 \times 10^{-4}$); restricted to **`n = 90`** collision-free mutually Safe-Reach pairs → `-2.27 s` (Wilcoxon $p = 2.35 \times 10^{-4}$).
  - `N = 160` exploratory pooled: **`n = 133`** valid finite-arrival pairs → `-2.48 s` (Wilcoxon $p = 1.38 \times 10^{-6}$); **`n = 128`** collision-free pairs → `-2.48 s` (Wilcoxon $p = 2.09 \times 10^{-6}$).
  - `N = 20` non-sinusoidal Harmonic EKF: **`n = 14`** valid pairs → `-3.82 s` (Wilcoxon $p = 2.32 \times 10^{-3}$).

### 5.2. Timing Breakdown: Mean Episode P99 vs. Global Tick P99 & Solver vs. End-to-End

In `ccmpc_api.c`, `out.solve_time_ms` instruments **Solver + PSF** (`joint_nmpc_step()` + `joint_nmpc_enforce_post_smc_feasibility()`), excluding perception and SMC. **End-to-End Controller Step Time** (`runner.step_pre` wall-clock) includes ES-EKF, Online Harmonic EKF, Horizon Covariance/Top-K, AL-NMPC, Quaternion SMC, PSF, and Python/`ctypes` overhead.

| Benchmark & Timing Scope | Mode | Mean [ms] | Mean Episode P99 [ms] | Global Tick P99 [ms] | Max [ms] | Miss (`> 50 ms`) |
|---|---|---:|---:|---:|---:|---:|
| Published 1-Worker CSV (`400–409`, Solver + PSF) | OPT | **9.80** | **32.60** | — | 64.76 | 0.209% (`23/11,010`) |
| Published 1-Worker CSV (`400–409`, Solver + PSF) | UNI | **9.36** | **25.82** | — | 51.07 | 0.018% (`2/11,010`) |
| Tick-Level Profile (`400–409`, Solver + PSF) | OPT | 9.81 | 32.06 | **32.52** | 63.56 | 0.209% (`23/11,010`) |
| Tick-Level Profile (`400–409`, End-to-End Controller) | OPT | **10.41** | — | **33.19** | 64.24 | 0.218% (`24/11,010`) |
| Tick-Level Profile (`400–409`, Solver + PSF) | UNI | 9.62 | 26.58 | **27.76** | 54.80 | 0.064% (`7/11,010`) |
| Tick-Level Profile (`400–409`, End-to-End Controller) | UNI | **10.24** | — | **28.49** | 55.49 | 0.073% (`8/11,010`) |

---

## 6. Safety Boundaries & Honest Scientific Scope

1. **Budget Excursions (`Rmax > 0.10`):** `Rmax` exceeds `0.10` on rare cycles (`0.439` mean on `400–449`, `0.277` mean / `1.711` P95 on `500–609`). All `INFEAS` cycles are included in `Rmax` and `CV_fin`.
2. **No Full-Flight Probabilistic Safety Guarantee:** Because `INFEAS` is non-zero (`0.68%` OPT / `2.85%` UNI on `500–609`) and rare collisions occur (`0.9%` / `1.8%`), continuous recursive feasibility and full-flight collision probability bounds are **not** guaranteed.
3. **Statistical Significance Distinction:** On pre-registered `N = 110` (`500–609`), `OPT` significantly improves `INFEAS` ($p = 9.29 \times 10^{-19}$) and `t_reach` ($p = 1.10 \times 10^{-4}$ over `n = 92` valid pairs), while Safe-Reach (`93.6%` vs. `86.4%`, exact McNemar $p = 0.0963$) does not cross $\alpha = 0.05$; exploratory pooled `N = 160` gives $p = 0.0125$.
4. **Reproducibility:** All build commands, SHA-256 verification, cross-platform E2E tests, and figure regeneration scripts are documented in [README.md](README.md#installation--build).
