<div align="center">

# Real-Time Joint Risk CC-NMPC for Quadrotors (`v1.0.0`)

**Pure-C99 (C89-compatible) Joint Risk Allocation Chance-Constrained NMPC with Inequality Augmented Lagrangian,
Short-Horizon Predictive Safety Filter (`H_sf = 0.15 s`), Online 4-State Harmonic EKF,
and 6-DOF Quaternion Sliding Mode Control on MuJoCo Crazyflie 2.**

[![Release](https://img.shields.io/badge/release-v1.0.0-blue.svg)](https://github.com/Hunggh06/joint-risk-ccnmpc-quadrotor/releases/tag/v1.0.0)
[![C99](https://img.shields.io/badge/C-C99%20Zero--Dependency-00599C.svg)](#installation--build)
[![MuJoCo](https://img.shields.io/badge/physics-MuJoCo%20Crazyflie%202-6f42c1.svg)](#quick-start)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<img src="assets/readme/v100_narrow_demo.gif" width="760" alt="Real-time MuJoCo 3D closed-loop flight comparing Joint Risk OPTIMIZED (blue) vs UNIFORM (orange) in the Narrow Dense corridor under stochastic wind and sensor noise.">

<sub>Closed-loop MuJoCo Crazyflie 2 flight (Seed 402, Narrow Dense corridor, stochastic wind &sigma;<sub>wind</sub> = 0.35 m/s<sup>2</sup>, obstacle noise &sigma;<sub>obs</sub> = 0.05 m). <b>OPTIMIZED</b> (blue) reaches the goal safely in 44.50 s (<i>d</i><sub>min</sub> = +0.216 m, 0 collisions), while <b>UNIFORM</b> (orange) maintains safety (<i>d</i><sub>min</sub> = +0.266 m, 0 collisions) but times out short of the goal. Full MP4 video: <a href="assets/readme/v100_narrow_demo.mp4"><code>assets/readme/v100_narrow_demo.mp4</code></a>.</sub>

<br><br>

[Overview](#overview) · [Architecture](#system-architecture) · [Formulation](#mathematical-formulation) · [Results](#experimental-results) · [Real-Time Timing](#real-time-benchmark) · [Limitations](#research-limitations) · [Quick Start](#installation--build) · [Citation](#citation)

</div>

---

## Overview

Navigating micro-aerial quadrotors through narrow, cluttered corridors with moving obstacles requires balancing physical safety against progress under tight real-time compute budgets (`20 Hz` / `50 ms`). Fixed uniform risk allocation (`UNIFORM`, $`\delta_i = \varepsilon / N_{\mathrm{act}}`$) often forces overly conservative margins on constrained maneuvers, causing infeasibility or stalling.

This repository provides a **self-contained, zero-dependency Pure-C99 (C89-compatible) implementation** (`ccmpc_c/`) bridged to an independent **MuJoCo Crazyflie 2** 6-DOF physics simulator (`simulation/`). The frozen `v1.0.0` research stack combines:

- **Joint Risk Allocation AL-NMPC**: Simultaneously optimizes control inputs $U$ via Spectral Projected Gradient (SPG) with $O(N)$ discrete adjoint RK4 backpropagation and risk allocations $\Delta$ via an exact closed-form strictly-convex KKT solver (`KKT residual <= 5.3e-12`).
- **Online 4-State Harmonic EKF**: Purely causal per-axis dynamic obstacle filter $[p, v, c, \omega^2]^\top$ requiring no prior oscillation frequency, center, or future ground truth, degrading smoothly to Constant Velocity (CV) on non-oscillatory axes.
- **Predictive Safety Filter (`H_sf = 0.15 s`) + Stage-4 Emergency Fallback**: Certifies post-SMC commands over the full 1.0 s horizon using true collision-normal covariance, direct risk-allocation feasibility, minimum-intervention control blending, and an identical physical-clearance emergency fallback for `OPTIMIZED` and `UNIFORM`.
- **6-DOF Quaternion SMC**: Unwinding-free $SO(3)$ inner tracking loop (`20 Hz`) attenuating stochastic wind disturbances.

For full KKT proofs, ablation tables, and diagnostic analyses, see [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md).

---

## System Architecture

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

### Key Contributions

1. **Zero-Dependency C99 (C89-Compatible) Joint-Risk AL-NMPC Solver**: Compiles cleanly across `gcc`, `clang`, `MSVC`, and MATLAB `lcc64` with sub-`10 ms` single-worker mean solve time (`9.80 ms` mean, `32.60 ms` P99).
2. **Exact Closed-Form Strictly-Convex KKT Allocation**: Solves the Rockafellar–Wets Inequality Augmented Lagrangian $`\delta`$-subproblem to machine precision (`KKT_max = 5.28e-12`) under a strictly shared Boole budget $`\varepsilon = 0.10`$ (`d_max = 0.005` for `OPTIMIZED` vs. $`\delta_i = \varepsilon / N_{\mathrm{act}}`$ for `UNIFORM`).
3. **Full-Horizon Backup-Certified Predictive Safety Filter (`H_sf = 0.15 s`)**: Replaces disruptive open-loop gating with feedforward+PD short-horizon rollouts verified by full-horizon backup continuations, true collision-normal covariance, and continuous minimum-intervention blending.
4. **Causal Online 4-State Harmonic EKF**: Identifies unknown obstacle oscillation frequency and center online from noisy 3D measurements (`0.05 m` std), generalizing robustly even to asymmetric non-sinusoidal stop-and-go obstacle motion.
5. **Rigorous Reproducible Validation Suite**: Paired stochastic MuJoCo benchmarks with verified real wind injection (`plant.py`), pre-registered `N = 110` unseen seeds, out-of-model non-sinusoidal evaluation, and honest reporting of all infeasibility (`INFEAS`) and peak risk (`Rmax`) events.

---

## Mathematical Formulation

### 1. Quadrotor Dynamics & Horizon

The 13-state quadrotor model $`x = [p^\top, v^\top, q^\top, \omega^\top]^\top \in \mathbb{R}^{13}`$ with control $`u = [\Delta T, \tau_x, \tau_y, \tau_z]^\top \in \mathcal{U}`$ evolves via:

```math
\begin{aligned}
\dot{p} &= v, & \dot{v} &= \frac{mg + \Delta T}{m} R(q) e_3 - g e_3 - d_{\mathrm{lin}} v, \\
\dot{q} &= \frac{1}{2}\Omega(\omega)q, & J\dot{\omega} &= \tau - \omega \times (J\omega) - D_{\mathrm{ang}}\omega
\end{aligned}
```

discretized with RK4 at $`\Delta t = 0.05\,\mathrm{s}`$ over horizon $`N = 20`$ ($`1.0\,\mathrm{s}`$).

### 2. Joint Chance Constraints & Inequality Augmented Lagrangian

For active obstacle slot $`s \in \{1, \dots, K\}`$ ($`K=10`$) at step $`k \in \{1, \dots, N\}`$ with yaw-aligned whitening matrix $`S_s`$, whitened separation $`y_{ks} = S_s(p_k - \hat{p}_{ks}^{\mathrm{obs}})`$, $`d_{w,ks} = \lVert y_{ks} \rVert_2`$, and unit normal $`n_{w,ks} = y_{ks} / d_{w,ks}`$, the linearized 1D collision probability is:

```math
p_{ks}(U) = \frac{1}{2}\mathrm{erfc}\left(\frac{d_{w,ks} - 1}{\sqrt{2}\,\sigma_{w,ks}}\right), \qquad \sigma_{w,ks} = \sqrt{(S_s n_{w,ks})^\top (P_{\mathrm{veh},k} + P_{\mathrm{obs},ks}) (S_s n_{w,ks})}
```

Enforcing $`g_i(U, \delta_i) = p_i(U) - \delta_i \le 0`$ and $`\sum_{i=1}^{N_{\mathrm{act}}} \delta_i \le \varepsilon`$ ($`\varepsilon = 0.10`$) via Rockafellar–Wets Inequality Augmented Lagrangian yields:

```math
\mathcal{L}_\rho(U, \delta; \lambda) = J_{\mathrm{base}}(U) + \sum_{i=1}^{N_{\mathrm{act}}} \left[ 2\delta_i^2 + \frac{1}{2\rho}\left(\max\bigl(0, \lambda_i + \rho(p_i(U) - \delta_i)\bigr)^2 - \lambda_i^2\right) \right]
```

For fixed $`(U, \lambda)`$, the $`\delta`$-subproblem is strictly convex with exact closed-form KKT solution parameterized by budget multiplier $`\nu \ge 0`$:

```math
\delta_i^{\star}(\nu) = \begin{cases}
\mathrm{clamp}\left(\dfrac{\lambda_i + \rho p_i - \nu}{4 + \rho},\; d_{\min},\; d_{\max}\right), & \text{if } \lambda_i + \rho\bigl(p_i - \delta_i^{\star}(\nu)\bigr) > 0, \\[6pt]
d_{\min}, & \text{otherwise.}
\end{cases}
```

### 3. Predictive Safety Filter (`H_sf = 0.15 s`) & Online Harmonic EKF

- **Online Harmonic EKF**: Per-axis state $`[p, v, c, \theta]^\top`$ ($`\theta = \omega^2 \in [0, 16]`$) updates with Joseph-form covariance and propagates exact harmonic transitions over $`k = 1, \dots, 20`$, reducing seamlessly to CV as $`\theta \to 0`$.
- **PSF Certification**: A candidate $`u_0`$ is certified feasible iff there exists a 20-step continuation (tracking `X_ref` with feedforward+PD over $`k=1, \dots, 3`$ and either nominal continuation or one of 6 braking/escape backups over $`k=4, \dots, 20`$) that satisfies wall clearance, $`\min d_w \ge 1`$, and direct risk-allocation feasibility $`\delta_{\mathrm{req},i} = \max(d_{\min}, p_i) \le d_{\max,\mathrm{eff}}`$, $`\sum_i \delta_{\mathrm{req},i} \le \varepsilon`$ under true collision-normal covariance. When no control is certifiable (`INFEAS`), Stage 4 executes an identical physical-clearance emergency fallback for both modes and explicitly flags `is_safe = 0`.

---

## Experimental Results

All benchmarks evaluate the **frozen `v1.0.0` configuration** on the **Narrow Dense Corridor** (20 obstacles / 12 dynamic, $`\varepsilon = 0.10`$, `OPT d_max = 0.005`, real MuJoCo wind $`\sigma_{\mathrm{wind}} = 0.35\,\mathrm{m/s}^2`$, obstacle noise $`\sigma_{\mathrm{obs}} = 0.05\,\mathrm{m}`$, initial pose noise $`0.08\,\mathrm{m} / 5^\circ`$, identical paired noise per seed). `Rmax` and `CV_fin` are computed over **100% of ticks, including `INFEAS`**.

<p align="center">
<img src="assets/readme/v100_traj_3d_comparison.png" width="840" alt="3D closed-loop trajectory comparison between OPTIMIZED and UNIFORM on Seed 402 in the Narrow Dense corridor.">
</p>

### 1. Pre-Registered Independent Verification (`N = 110` Unseen Seeds: `500–609`)

Sample size was pre-registered *a priori* via Connor's (1987) paired McNemar power analysis ($`\alpha = 0.05`$ two-sided, power `80%`, pilot discordant rates $`p_{10}=0.16,\; p_{01}=0.04 \Rightarrow N_{\mathrm{req}} = 106 \rightarrow N = 110`$). Source: [`prereg_110seeds_500_609_harmonic_al_psf015.csv`](ccmpc_c/outputs/prereg_110seeds_500_609_harmonic_al_psf015.csv).

| Strategy | Safe-Reach (`95% Wilson CI`) | Collision (`95% CI`) | $d_{\min}$ [m] | $t_{\text{reach}}$ [s] | `Rmax` (mean / P95) | `CV_fin` | PSF `Pass` / **`INFEAS`** | `KKT_max` |
|---|---|---|---:|---:|---:|---:|---|---:|
| **`OPTIMIZED`** | **103/110 (93.6%, [87.4, 96.9]%)** | **1/110 (0.9%, [0.2, 5.0]%)** | `0.222 ± 0.066` | **`45.85 ± 3.98`** | `0.277 / 1.711` | `0.00043` | **98.64%** / **`0.68%`** (`822/121,110`) | `5.28e-12` |
| **`UNIFORM`** | 95/110 (86.4%, [78.7, 91.6]%) | 2/110 (1.8%, [0.5, 6.4]%) | `0.224 ± 0.067` | `48.07 ± 3.28` | `0.204 / 1.544` | `0.00041` | 93.80% / **`2.85%`** (`3,448/121,110`) | — |

- **Paired Tests (`N = 110`):**
  - **PSF Infeasibility (`INFEAS`):** `OPTIMIZED` reduces infeasible ticks by **4.2×** (`0.68%` vs. `2.85%`, `-23.9 ticks/ep`, **Wilcoxon $p = 9.29 \times 10^{-19}$**).
  - **Completion Time (`t_reach`):** `OPTIMIZED` reaches the goal **`2.35 s` faster** (**Wilcoxon $p = 1.10 \times 10^{-4}$**).
  - **Safe-Reach:** `OPT-only = 13`, `UNI-only = 5` → **Exact McNemar $p = 0.0963$** (`+7.2%` positive effect, does **not** reach statistical significance at $\alpha = 0.05$ on this split alone).

### 2. Exploratory Pooled Analysis (`N = 160` Unseen Seeds: `400–449` + `500–609`)

Pooling the initial unseen set [`final_50seeds_400_449_harmonic_al_psf015.csv`](ccmpc_c/outputs/final_50seeds_400_449_harmonic_al_psf015.csv) (`OPT 46/50 [92.0%]` vs. `UNI 40/50 [80.0%]`, `Rmax = 0.439` OPT / `0.246` UNI) with the pre-registered `500–609` set yields an **exploratory pooled** evaluation over `160` unseen seeds (`176,160` ticks/mode):

| Strategy | Safe-Reach (`95% Wilson CI`) | Collision (`95% CI`) | $d_{\min}$ [m] | $t_{\text{reach}}$ [s] | `Rmax` (mean / P95) | `INFEAS` |
|---|---|---|---:|---:|---:|---:|
| **`OPTIMIZED`** | **149/160 (93.1%, [88.1, 96.1]%)** | **3/160 (1.9%, [0.6, 5.4]%)** | `0.221 ± 0.069` | **`46.05 ± 4.08`** | `0.328 / 1.775` | **`0.74%`** (`1,305/176,160`) |
| **`UNIFORM`** | 135/160 (84.4%, [78.0, 89.2]%) | 5/160 (3.1%, [1.3, 7.1]%) | `0.225 ± 0.069` | `48.51 ± 3.36` | `0.217 / 1.612` | **`3.04%`** (`5,354/176,160`) |

- **Exploratory Pooled Paired Tests (`N = 160`):** Safe-Reach `OPT-only = 21`, `UNI-only = 7` (**Exact McNemar $p = 0.0125$**); `t_reach` `-2.48 s` (**Wilcoxon $p = 1.38 \times 10^{-6}$**); `INFEAS` **4.1× lower** (**Wilcoxon $p = 1.48 \times 10^{-26}$**). Because `400–449` was used to size `500–609`, this pooled test is reported explicitly as *exploratory*.

<p align="center">
<img src="assets/readme/v100_statistical_benchmarks.png" width="840" alt="Summary of Safe-Reach CIs, PSF INFEAS distributions, non-sinusoidal generalization, and single-worker real-time timing.">
</p>

### 3. Out-of-Model Generalization: Non-Sinusoidal Obstacles (`N = 20`, Seeds `650–669`)

To test robustness beyond pure sinusoids, dynamic obstacles follow an **asymmetric trapezoidal stop-and-go piecewise-linear wave** (stop plateaus + sharp velocity corners, synchronized in C and MuJoCo). Sources: [`gen_nonsin_20seeds_650_669_harmonic.csv`](ccmpc_c/outputs/gen_nonsin_20seeds_650_669_harmonic.csv), [`gen_nonsin_20seeds_650_669_cv.csv`](ccmpc_c/outputs/gen_nonsin_20seeds_650_669_cv.csv).

| Predictor | Strategy | Safe-Reach (`95% CI`) | Collision | $d_{\min}$ [m] | $t_{\text{reach}}$ [s] | `Rmax` | `CV_fin` | `INFEAS` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Online Harmonic EKF** | **`OPTIMIZED`** | **19/20 (95.0%, [76.4, 99.1]%)** | **0/20 (0.0%)** | `0.223` | **`46.78`** | `0.087` | `0.00006` | **`0.87%`** |
| **Online Harmonic EKF** | **`UNIFORM`** | 15/20 (75.0%, [53.1, 88.8]%) | **0/20 (0.0%)** | `0.214` | `49.87` | `0.052` | `0.00009` | `4.16%` |
| CV Baseline | `OPTIMIZED` | 8/20 (40.0%, [21.9, 61.3]%) | 4/20 (20.0%) | `0.057` | `50.32` | `4.476` | `0.01650` | `18.00%` |
| CV Baseline | `UNIFORM` | 11/20 (55.0%, [34.2, 74.2]%) | 4/20 (20.0%) | `0.072` | `51.69` | `3.305` | `0.01457` | `26.63%` |

Online Harmonic EKF retains `0.0%` collision and high Safe-Reach (`95%` OPT / `75%` UNI), outperforming CV (`40–55%` Safe-Reach, `20%` collision), with `OPT` cutting `INFEAS` by **4.8×** (Wilcoxon $p = 8.81 \times 10^{-5}$) and reaching `3.82 s` faster ($p = 2.32 \times 10^{-3}$).

---

## Real-Time Benchmark

Measured on a **single worker (`--workers 1`)** to eliminate multi-process CPU/cache contention (`11,010` ticks/mode). Source: [`final_10seeds_400_409_1worker_harmonic_al_psf015.csv`](ccmpc_c/outputs/final_10seeds_400_409_1worker_harmonic_al_psf015.csv).

> [!NOTE]
> Seeds `400–409` are a **subset of the `400–449` evaluation set** used strictly for unbiased real-time timing measurement, not an additional independent validation split.

| Strategy | Mean Solve [ms] | P99 Solve [ms] | Max Solve [ms] | Deadline Miss (`> 50 ms`) | Safe-Reach (`400–409`) | Collision | `INFEAS` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`OPTIMIZED`** | **`9.80`** | **`32.60`** | `64.76` | `0.209%` (`23/11,010`) | `10/10 (100%)` | `0/10 (0%)` | `0.95%` |
| **`UNIFORM`** | **`9.36`** | **`25.82`** | `51.07` | `0.018%` (`2/11,010`) | `9/10 (90%)` | `0/10 (0%)` | `3.72%` |

<p align="center">
<img src="assets/readme/v100_safety_profile.png" width="840" alt="Physical clearance distribution, peak risk Rmax distribution with 0.10 nominal budget line, and 4-stage PSF action breakdown on N=110 unseen seeds.">
</p>

---

## Research Limitations

- **No Full-Flight Probabilistic Safety Guarantee:** Although mean per-tick residual is very small (`CV_fin = 0.00043` on `500–609`), episode peak model risk `Rmax` **still exceeds the nominal `0.10` budget on rare cycles** (`Rmax = 0.439` mean on `400–449`, `0.277` mean / `1.711` P95 on `500–609`). Continuous recursive feasibility is not guaranteed (`INFEAS = 0.68%` OPT / `2.85%` UNI on `500–609`; rare collisions `0.9%` / `1.8%`).
- **Statistical Significance Scope:** On the pre-registered `N = 110` split alone (`500–609`), `OPTIMIZED` achieves highly significant gains in `INFEAS` ($p = 9.29 \times 10^{-19}$) and `t_reach` ($p = 1.10 \times 10^{-4}$), whereas Safe-Reach (`93.6%` vs. `86.4%`, exact McNemar $p = 0.0963$) does not reach $\alpha = 0.05$ without exploratory pooling (`N = 160`, $p = 0.0125$).
- **Perception Scope:** Obstacle initial positions and dimensions are supplied at $t = 0$ with noisy 3D measurements (`0.05 m` std) updated every tick; vision-occluded perception outside the camera frustum is left to future work.
- **Software-Only Evaluation:** All benchmarks run in Pure-C and MuJoCo 3D on desktop Windows; onboard embedded RTOS and physical flight experiments remain future work.

---

## Installation & Build

### 1. Build Pure-C99 (C89-Compatible) Binaries & Shared Library

- **Windows (`gcc`, `clang`, `MSVC`, or MATLAB `lcc64` via `%MATLAB_ROOT%` / `PATH`):**
  ```bat
  cd ccmpc_c
  build.bat
  ```
- **Linux / macOS (`CMake` or `Makefile`):**
  ```bash
  cd ccmpc_c
  mkdir -p build && cd build
  cmake -DCMAKE_BUILD_TYPE=Release ..
  cmake --build . -j
  ```

### 2. Python + MuJoCo Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Quick Start & Reproducibility

```bash
# 1. Run v1.0.0 frozen regression tests (narrow_gate, KKT, v1.0.0 invariants, MuJoCo wind)
python -m unittest ccmpc_c/tests/e2e/test_v100_regression.py -v

# 2. Reproduce Pre-Registered N=110 Unseen Seeds (500-609)
python ccmpc_c/scripts/run_monte_carlo_c_mujoco.py \
  --scenario narrow --seeds 110 --start-seed 500 --workers 8 \
  --wind-acc-std 0.35 --delta-max 0.005 --no-dist --no-homotopy \
  --pred-model harmonic --enable-al --enable-feas-gate --psf-horizon 3 \
  --obs-motion sin --csv ccmpc_c/outputs/prereg_110seeds_500_609_harmonic_al_psf015.csv

# 3. Reproduce Non-Sinusoidal Generalization (650-669)
python ccmpc_c/scripts/run_monte_carlo_c_mujoco.py \
  --scenario narrow --seeds 20 --start-seed 650 --workers 8 \
  --wind-acc-std 0.35 --delta-max 0.005 --no-dist --no-homotopy \
  --pred-model harmonic --enable-al --enable-feas-gate --psf-horizon 3 \
  --obs-motion nonsin --csv ccmpc_c/outputs/gen_nonsin_20seeds_650_669_harmonic.csv

# 4. Reproduce Single-Worker Real-Time Timing (subset 400-409)
python ccmpc_c/scripts/run_monte_carlo_c_mujoco.py \
  --scenario narrow --seeds 10 --start-seed 400 --workers 1 \
  --wind-acc-std 0.35 --delta-max 0.005 --no-dist --no-homotopy \
  --pred-model harmonic --enable-al --enable-feas-gate --psf-horizon 3 \
  --obs-motion sin --csv ccmpc_c/outputs/final_10seeds_400_409_1worker_harmonic_al_psf015.csv

# 5. Regenerate all 300-DPI figures from curated CSVs
python ccmpc_c/scripts/generate_v100_figures.py
```

---

## Repository Structure

```text
.
├── README.md                      # Main project documentation (v1.0.0)
├── TECHNICAL_REPORT.md            # Complete mathematical proofs, KKT derivations & ablation studies
├── CHANGELOG.md                   # Release history (v0.1.0 -> v1.0.0)
├── CITATION.cff                   # Citation metadata
├── LICENSE                        # MIT License
├── assets/readme/                 # Verified v1.0.0 300-DPI figures, GIF & MP4 demo
├── ccmpc_c/
│   ├── include/ & src/            # Zero-dependency C99 (C89-compatible) solver, Harmonic EKF, PSF, SMC, DLL API
│   ├── scripts/                   # MuJoCo 3D viewer, paired Monte Carlo runner, figure generator
│   ├── tests/e2e/                 # Frozen v1.0.0 regression & E2E test suites
│   ├── outputs/                   # Curated v1.0.0 benchmark & trajectory CSVs
│   └── build.bat / CMakeLists.txt / Makefile
├── config/                        # Scenario & MuJoCo Crazyflie 2 YAML configs
├── models/bitcraze_crazyflie_2/   # MuJoCo Crazyflie 2 XML & 3D mesh assets
├── perception_fov/                # Corridor & obstacle configuration utilities
├── simulation/                    # MuJoCo 6-DOF plant (with preserved wind disturbance) & loader
└── archive/                       # Archived pre-v1.0.0 legacy CSVs and figures
```

---

## Citation

If you use this codebase or benchmark suite in your work, please cite [CITATION.cff](CITATION.cff):

```bibtex
@software{do2026jointriskccnmpc,
  author       = {Do, Viet Hung},
  title        = {Real-Time Joint Risk Allocation Chance-Constrained NMPC for Quadrotors},
  version      = {1.0.0},
  year         = {2026},
  url          = {https://github.com/Hunggh06/joint-risk-ccnmpc-quadrotor},
  license      = {MIT}
}
```
