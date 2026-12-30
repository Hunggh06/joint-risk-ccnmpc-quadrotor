# Technical Report — Real-Time Joint Risk Allocation CC-NMPC (`v1.0.0`)

**Frozen Release Architecture:** `A7 (--no-dist --no-homotopy)` + **Joint Risk Inequality AL-NMPC** + **Predictive Safety Filter (`H_sf = 0.15 s`) with Stage-4 Emergency Safety Fallback** + **Online 4-State Harmonic EKF** + **6-DOF Quaternion SMC**.

---

## 1. System Architecture

```mermaid
flowchart LR
    Plant["MuJoCo 3D Crazyflie 2\n(Real Wind 0.35 m/s^2)"] --> ESEKF["12D Vehicle ES-EKF\non SO(3) (x_hat, P_veh)"]
    Plant --> ObsKF["Online 4-State Harmonic EKF\n([p, v, c, omega^2], causal)"]
    ESEKF --> HorCov["Horizon Covariance & Top-K\n(N=20, K=10, 3x3 P_obs)"]
    ObsKF --> HorCov
    HorCov --> NMPC["A7 Joint Risk AL-NMPC (1.0 s)\nSPG + Discrete Adjoint + Exact KKT"]
    NMPC --> SMC["20 Hz Quaternion SMC\n(u_cmd = sat(u_nmpc + du_smc))"]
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

### 2.4. Inequality Augmented Lagrangian (Rockafellar–Wets) in Architecture A7

Architecture **A7** eliminates redundant distance penalty and multi-branch homotopy while enforcing $`g_i(U, \delta_i) = p_i(U) - \delta_i \le 0`$ via:

```math
\mathcal{L}_\rho(U, \delta; \lambda) = J_{\mathrm{base}}(U) + \sum_{i=1}^{N_{\mathrm{act}}} \left[ 2 \delta_i^2 + \frac{1}{2\rho}\left(\max\bigl(0, \lambda_i + \rho(p_i(U) - \delta_i)\bigr)^2 - \lambda_i^2\right) \right]
```

with dual update $`\lambda_i \leftarrow \min(\lambda_{\max}, \max(0, \lambda_i + \rho(p_i - \delta_i)))`$ and penalty scaling $`\rho \leftarrow \min(\rho_{\max}, 2\rho)`$ across outer AL iterations.

---

## 3. Exact KKT Derivation for Risk Allocation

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

*(For the legacy full soft objective including the inverse-CDF distance penalty, a z-space Safeguarded Newton + Bisection solver was also implemented and verified at `72.4x` speedup over nested bisection with max $`|\Delta\delta| = 6.6 \times 10^{-10}`$.)*

### 3.2. Predictive Safety Filter (`H_sf = 0.15 s`) & Stage-4 Emergency Fallback

1. **Direct Allocation Feasibility with True Collision Normal:** Recomputes $`\sigma_{w,ks}`$ along $`n_w(X[k])`$ from stored 3×3 $`P_{\mathrm{obs},ks}`$ and certifies iff $`\mathrm{wall\_ok} \land (\min d_w \ge 1) \land (\max_i \delta_{\mathrm{req},i} \le d_{\max,\mathrm{eff}}) \land (\sum_i \delta_{\mathrm{req},i} \le \varepsilon)`$, where $`\delta_{\mathrm{req},i} = \max(d_{\min}, p_i)`$.
2. **Full-Horizon Backup Certification:** Steps $`k = 1, \dots, H_{\mathrm{sf}}`$ (`H_sf = 3` = `0.15 s`) follow `X_ref` with feedforward `U_nom[k]` + stabilizing PD; steps $`k = H_{\mathrm{sf}}+1, \dots, 20`$ must admit at least one directly-feasible closed-loop continuation (nominal continuation or one of 6 braking/escape backups).
3. **Minimum-Intervention Blending:** Stage 1 checks $`u_{\mathrm{cmd}}`$ (zero intervention); Stage 2 blends $`u(\alpha) = (1-\alpha)u_{\mathrm{cmd}} + \alpha u_{\mathrm{nmpc}}`$ ($`\alpha \in \{0.25, 0.50, 0.75, 1.0\}`$); Stage 3 blends $`u(\beta) = (1-\beta)u_{\mathrm{nmpc}} + \beta u_{\mathrm{bk}}^{(c)}`$ minimizing weighted deviation $`\lVert u - u_{\mathrm{cmd}} \rVert_W^2`$.
4. **Stage 4 Emergency Safety Fallback (`INFEAS`, identical for OPT & UNI):** Evaluates 8 physical emergency maneuvers (6 escapes + active corridor-center return + `u_nmpc`) under continuous wall and obstacle clearance penalties (3× weight on $`k = 1, \dots, 8`$), sets `gate_action = 3`, `is_safe = 0`, and logs exact `final_cv` and `sum_actual_risk` without filtering.

---

## 4. Complete Ablation Study & Diagnostic Progression

All experiments run under verified real MuJoCo wind (`0.35 m/s^2`, after fixing `plant.py` disturbance overwrite), `obs_noise = 0.05 m`, unified budget $\varepsilon = 0.10$, and paired stochastic seeds.

### 4.1. Architectural Ablation (`A0–A7`) & Hard-Feasibility Proof
- **`narrow_gate` Unit Regression (`dw = 1.44, 1.48`, $\sigma_w = 0.16$, $d_{\max} = 0.005$):** `OPTIMIZED` achieves `hard_feas = 1` (`sum_d <= 0.058`, `max_cv <= 8e-10`, `KKT <= 4e-9`) while `UNIFORM` is strictly infeasible (`hard_feas = 0`, `max_cv = 2.5e-3`).
- **`delta_max` Pareto Sweep (`0.001..0.050`):** Selected `d_max = 0.005` as Pareto-optimal balance between Safe-Reach, clearance, and solve time.
- **Architectural Simplification (`A7: --no-dist --no-homotopy` vs. `A0` on 100 seeds `200–299`):** `A7` matched/exceeded `A0` while eliminating redundant distance penalty & homotopy and reducing KKT residuals from `9.37e-4` to `5.79e-9`.

### 4.2. Gate Isolation, Oracle Diagnosis & Predictor Calibration
- **Gate Isolation (`100–119`, CV):** `AL-only` (`OPT 65%` Safe-Reach, `0%` FB) vs. `Gate-only` (`25%` Safe-Reach, `16.8%` `fb_infeas`) vs. `AL+OldGate` (`50%` Safe-Reach, `17.6%` `fb_infeas`) proved that open-loop 20-step rollouts of SMC torque + discrete fallback caused `100%` of gate triggers at `k = 10..20` (`0%` at `k = 1..8`) and severe momentum loss (`18.0%` OPT / `37.9%` UNI stuck time).
- **Oracle Diagnosis (`100–119`, exact future obstacle mean):** Replacing OldGate with **PSF (`H_sf = 0.15 s`) + Stage-4 Emergency Fallback** improved `OPT` Safe-Reach from `15%` to **`65%`** (`0%` col) and eliminated all `UNI` wall collisions (`100% -> 0%` col, `10%` Safe-Reach; paired McNemar $p = 9.77 \times 10^{-4}$).
- **Offline Predictor Independent Validation (`t = 35..65 s`, `obs_noise = 0.05 m`):**

| Predictor | Val NIS | RMSE 0.25 s [m] | RMSE 0.50 s [m] | RMSE 0.75 s [m] | RMSE 1.00 s [m] | $\sigma_{\text{mov}}(1.0\text{ s})$ [m] | 2σ / 3σ Cov (1.0 s) | Closed-Loop Result (`narrow`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CV Baseline | 2.595 | 0.268 | 0.494 | 0.756 | 1.029 | 0.087 (under-cal.) | 16% / 25% | High risk violations & collisions |
| CA (9D KF) | 1.026 | 0.173 | 0.408 | 0.779 | 1.297 | — | — | Overshoots worse than CV at 0.75–1.0 s |
| Axis-Adaptive Singer 9D KF | 0.975 | 0.108 | 0.257 | 0.482 | 0.771 | 0.711 | 98.3% / 100% | `0%` col, `0%` reach on 50 seeds (`300–349`): $2.58\sigma = 1.83\text{ m}$ exceeds `2.4 m` corridor |
| **Online 4-State Harmonic EKF** | **0.950** | **0.0158** | **0.0169** | **0.0166** | **0.0154** | **0.0368** | **100% / 100%** | **93.6% Safe-Reach, 0.9% col on 110 unseen seeds (`500–609`)** |

---

## 5. Final Verification Tables (`v1.0.0` Frozen Stack)

| Split | Mode | Safe-Reach (`95% Wilson CI`) | Col (`95% CI`) | $d_{\min}$ [m] | $t_{\text{reach}}$ [s] | `Rmax` (mean / P95) | `CV_fin` | `INFEAS` | Solve mean / P99 / max [ms] (miss) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Pilot Unseen (`400–449`, $N=50$, 8w)** | OPT | 46/50 (92.0%, [81.2, 96.8]%) | 4.0% | 0.218 | 46.47 | **0.439** / 1.823 | 0.00099 | 0.88% | 16.17 / 54.31 / 119.31 (1.26%) |
| | UNI | 40/50 (80.0%, [67.0, 88.8]%) | 6.0% | 0.226 | 49.51 | 0.246 / 1.754 | 0.00051 | 3.46% | 15.12 / 42.42 / 94.83 (0.58%) |
| **Single-Worker Subset (`400–409`, $N=10$, 1w)\*** | OPT | 10/10 (100.0%, [72.2, 100]%) | 0.0% | 0.218 | 45.69 | 0.229 / 0.964 | 0.00047 | 0.95% | **9.80 / 32.60 / 64.76 (0.21%)** |
| | UNI | 9/10 (90.0%, [59.6, 98.2]%) | 0.0% | 0.263 | 48.87 | 0.101 / 0.412 | 0.00009 | 3.72% | **9.36 / 25.82 / 51.07 (0.02%)** |
| **Pre-Registered Unseen (`500–609`, $N=110$, 8w)** | **OPT** | **103/110 (93.6%, [87.4, 96.9]%)** | **0.9%** | 0.222 | **45.85** | **0.277** / 1.711 | 0.00043 | **0.68%** | 16.46 / 52.31 / 117.04 (1.19%) |
| | **UNI** | 95/110 (86.4%, [78.7, 91.6]%) | 1.8% | 0.224 | 48.07 | 0.204 / 1.544 | 0.00041 | 2.85% | 15.42 / 42.51 / 102.44 (0.60%) |
| **Exploratory Pooled (`N=160`, 8w)** | OPT | 149/160 (93.1%, [88.1, 96.1]%) | 1.9% | 0.221 | 46.05 | 0.328 / 1.775 | 0.00060 | 0.74% | 16.37 / 52.93 / 119.31 (1.21%) |
| | UNI | 135/160 (84.4%, [78.0, 89.2]%) | 3.1% | 0.225 | 48.51 | 0.217 / 1.612 | 0.00044 | 3.04% | 15.32 / 42.48 / 102.44 (0.59%) |
| **Non-Sinusoidal (`650–669`, $N=20$, Harm. EKF)** | **OPT** | **19/20 (95.0%, [76.4, 99.1]%)** | **0.0%** | 0.223 | **46.78** | 0.087 / 0.218 | 0.00006 | **0.87%** | 16.90 / 53.78 / 107.96 (1.49%) |
| | **UNI** | 15/20 (75.0%, [53.1, 88.8]%) | **0.0%** | 0.214 | 49.87 | 0.052 / 0.130 | 0.00009 | 4.16% | 16.51 / 45.34 / 104.88 (0.80%) |
| **Non-Sinusoidal (`650–669`, $N=20$, CV)** | OPT | 8/20 (40.0%, [21.9, 61.3]%) | 20.0% | 0.057 | 50.32 | 4.476 / 10.353 | 0.01650 | 18.00% | 32.94 / 115.17 / 188.81 (21.75%) |
| | UNI | 11/20 (55.0%, [34.2, 74.2]%) | 20.0% | 0.072 | 51.69 | 3.305 / 4.696 | 0.01457 | 26.63% | 27.06 / 91.40 / 117.08 (15.62%) |

*\*The 10-seed single-worker benchmark (`400–409`) is a subset of `400–449` for real-time CPU latency measurement, not an independent validation set.*

---

## 6. Safety Boundaries & Honest Scientific Scope

1. **Budget Excursions (`Rmax > 0.10`):** `Rmax` exceeds `0.10` on rare cycles (`0.439` mean on `400–449`, `0.277` mean / `1.711` P95 on `500–609`). All `INFEAS` cycles are included in `Rmax` and `CV_fin`.
2. **No Full-Flight Probabilistic Safety Guarantee:** Because `INFEAS` is non-zero (`0.68%` OPT / `2.85%` UNI on `500–609`) and rare collisions occur (`0.9%` / `1.8%`), continuous recursive feasibility and full-flight collision probability bounds are **not** guaranteed.
3. **Statistical Significance Distinction:** On pre-registered `N = 110` (`500–609`), `OPT` significantly improves `INFEAS` ($p = 9.29 \times 10^{-19}$) and `t_reach` ($p = 1.10 \times 10^{-4}$), while Safe-Reach (`93.6%` vs. `86.4%`, exact McNemar $p = 0.0963$) does not cross $\alpha = 0.05$; exploratory pooled `N = 160` gives $p = 0.0125$.
4. **Reproducibility:** All commands to build from a clean clone, run `test_v100_regression.py`, reproduce every CSV in `ccmpc_c/outputs/`, and regenerate all 300-DPI figures are documented in [README.md](README.md#installation--build).
