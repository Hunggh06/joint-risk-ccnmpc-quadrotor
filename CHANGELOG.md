# Changelog

All notable changes to **Joint-Risk CC-NMPC for Quadrotors** are documented in this file.

## [v1.0.2] - 2026-12-30

### Cross-Platform Checksum & Scientific Precision Patch (`v1.0.2`, algorithm & numerical data unchanged)
- Enforced LF line endings on `benchmarks/published_v1.0.0/*.csv` via `.gitattributes` and recomputed `SHA256SUMS` and `manifest.json` (`sha256`, `size_bytes`) from the LF-normalized CSV files with zero changes to experimental values, fixing `sha256sum -c` on Linux CI while preserving Windows parity.
- Replaced the untested "statistically equivalent" cross-platform phrasing in `TECHNICAL_REPORT.md` with an accurate statement that individual trajectories can diverge across compiler/MuJoCo versions and formal multi-seed cross-platform equivalence has not been tested.

## [v1.0.1] - 2026-12-30

### Reproducibility & Portability Patch (`v1.0.1`, algorithm & data frozen)

#### Cross-Platform Linux / macOS / Windows Portability
- Removed all hardcoded `.dll`, `.exe`, `cmd.exe`, `build.bat`, and Windows-only `_ctypes.FreeLibrary` assumptions from `ccmpc_c/scripts/view_c_mujoco_3d.py`, `run_monte_carlo_c_mujoco.py`, `run_smc_ablation_test.py`, and the entire `ccmpc_c/tests/e2e/` suite (`helpers/paths.py`, `c_bridge.py`, `cli_runner.py`, `test_t1..t4`, `test_v100_regression.py`).
- Added POSIX shell launchers (`ccmpc_c/run_c_sim.sh`, `run_c_mujoco_3d.sh`, `run_c_mujoco_3d_optimized.sh`, `run_c_mujoco_3d_uniform.sh`) with LF enforcement via `.gitattributes`.
- Unified `Makefile` and `CMakeLists.txt` (`CMAKE_C_EXTENSIONS OFF`, flat `build/` output across multi-config generators, `make clean` restricted to `rm -rf build` so research data is never deleted).
- Removed unused variable `p_ira` in `ccmpc_c/src/joint_nmpc.c` (zero GCC `-Wall -Wextra` warnings on C99).

#### Reproducibility & Statistical Transparency
- Separated immutable published `v1.0.0` datasets into `benchmarks/published_v1.0.0/` with `SHA256SUMS`, `manifest.json`, and automated SHA-256 verification in `test_v100_regression.py`; kept `ccmpc_c/outputs/` strictly for new runtime runs.
- Added `requirements-lock.txt` pinned from the exact original Windows benchmark environment (`Python 3.12.12`, `MuJoCo 3.10.0`, `NumPy 2.5.1`, `SciPy 1.18.0`, `MATLAB R2025a lcc64`).
- Added GitHub Actions CI (`.github/workflows/ci.yml`) testing Ubuntu (`Makefile -Werror`, `CMake`, `sha256sum -c`, `pytest`) and Windows (`CMake`, `build.bat`, `pytest`).
- Updated `README.md`, `TECHNICAL_REPORT.md`, and 300-DPI figures to: (i) specify paired `t_reach` `-2.35 s` over the `n = 92` mutually finite-arrival pairs (`n = 90` collision-free pairs: `-2.27 s`), (ii) distinguish **Mean Episode P99** vs. **Global Tick P99** and **Solver + PSF Time** vs. **End-to-End Controller Time**, (iii) document the Seed 500 tick-by-tick cross-platform IEEE-754 determinism audit, and (iv) remove internal ablation narratives from public documentation.

## [v1.0.0] - 2026-12-30

### Research Release — Real-Time Joint Risk CC-NMPC (`v1.0.0`)

#### Frozen Architecture
- **A7 Joint Risk AL-NMPC**: Simplified core architecture removing redundant distance penalty and multi-branch homotopy while enforcing chance constraints via Rockafellar–Wets Inequality Augmented Lagrangian (`ccmpc_c/src/joint_nmpc.c`).
- **Exact Strictly-Convex KKT Risk Solver**: Closed-form piecewise-linear primal map $`\delta_i^{\star}(\nu)`$ with warm-started dual bisection (`KKT_max <= 5.3e-12`), plus z-space Safeguarded Newton solver with bisection fallback for legacy full-objective mode.
- **Predictive Safety Filter (`H_sf = 0.15 s`) & Stage-4 Emergency Safety Fallback**: Full 20-step backup-trajectory certification using true collision-normal projected covariance and direct allocation feasibility ($`\delta_{\mathrm{req},i} = \max(d_{\min}, p_i) \le d_{\max}, \sum \delta_{\mathrm{req},i} \le \varepsilon`$), minimum-intervention continuous control blending, and an identical physical-clearance Stage-4 Emergency Fallback for `OPTIMIZED` and `UNIFORM`.
- **Online 4-State Harmonic EKF**: Purely causal per-axis $[p, v, c, \omega^2]$ dynamic obstacle filter (`ccmpc_c/src/fov_depth_kf.c`, `ccmpc_c/src/horizon_cov.c`) reducing 1.0 s prediction RMSE from `1.029 m` (CV) to `0.0154 m` under `0.05 m` sensor noise without using future ground truth, while degrading smoothly to CV as $\omega^2 \to 0$.
- **6-DOF Quaternion SMC**: Retained 20 Hz unwinding-free $SO(3)$ inner tracking layer (`ccmpc_c/src/smc_tracker.c`).

#### Bug Fixes & Benchmark Integrity
- **Fixed MuJoCo wind disturbance overwrite** in `simulation/infrastructure/mujoco/plant.py`: external wind forces in `xfrc_applied` are now preserved and superimposed with body thrust/torque at every integration substep.
- **Unified risk budget**: Both `OPTIMIZED` and `UNIFORM` strictly share $\varepsilon = 0.10$ with identical stochastic realizations per seed.
- **Clean-clone portability**: Removed hardcoded local MATLAB path from `ccmpc_c/build.bat` (auto-detecting via `%MATLAB_ROOT%` / `where matlab`), added missing `perception_fov/` package and `!models/**/*.obj` rule in `.gitignore` so MuJoCo 3D meshes are included out-of-the-box.

#### Verification & Documentation
- Pre-registered independent verification on **110 unseen seeds (`500–609`)**, exploratory pooled analysis on **160 unseen seeds (`400–449` + `500–609`)**, out-of-model **non-sinusoidal stop-and-go** generalization (`650–669`), and **single-worker real-time timing** (`400–409` subset, `9.80 ms` mean, `32.60 ms` P99).
- Added `TECHNICAL_REPORT.md`, `CITATION.cff`, `CHANGELOG.md`, `ccmpc_c/tests/e2e/test_v100_regression.py`, and reproducible 300-DPI figure script `ccmpc_c/scripts/generate_v100_figures.py`.
- Archived pre-v1.0.0 legacy CSVs and figures under `archive/`.

## [v0.1.0] - 2026-04-01
- Initial prototype release: Pure-C89 Joint-Risk KKT CC-NMPC, 6D IAKF, 5-Plane FOV, and 6-DOF SMC on MuJoCo (`7b7bfa3`, `6f05e47`).
