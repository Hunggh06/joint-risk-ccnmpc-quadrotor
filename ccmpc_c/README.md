# `ccmpc_c` — Pure-C99 (C89-Compatible) Joint Risk CC-NMPC Solver (`v1.0.0`)

Self-contained, zero-dependency Pure-C99 (C89-compatible declarations) implementation of the frozen **v1.0.0** controller stack:
- **13-State Quadrotor Dynamics (`quad_dynamics.c`)**: RK4 integration and analytical 13×13 Jacobians.
- **Corridor & 20-Obstacle Environment (`env_corridor.c`)**: Standard & Narrow Dense corridors, OBB signed distance, and sinusoidal / non-sinusoidal (`--obs-motion nonsin`) dynamic obstacle profiles.
- **12D $SO(3)$ ES-EKF + Online 4-State Harmonic EKF (`fov_depth_kf.c`, `horizon_cov.c`)**: Causal per-axis $[p, v, c, \omega^2]^\top$ obstacle estimation and 20-step horizon covariance propagation with 3×3 $P_{\text{obs}}$ storage.
- **A7 Joint Risk AL-NMPC + Predictive Safety Filter (`joint_nmpc.c`)**: Discrete-adjoint SPG, exact closed-form strictly-convex KKT risk allocation (`KKT_max <= 5.3e-12`), short-horizon backup-certified PSF (`H_sf = 0.15 s`), and Stage-4 Emergency Safety Fallback.
- **6-DOF Quaternion SMC (`smc_tracker.c`)** and C DLL bridge (`ccmpc_api.c`).

## Build

```bat
:: Windows (gcc / clang / MSVC / MATLAB lcc64 auto-detected via PATH or %MATLAB_ROOT%)
build.bat
```

```bash
# Linux / macOS
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j
```

## Regression Tests & Benchmarks

See the root [README.md](../README.md) and [TECHNICAL_REPORT.md](../TECHNICAL_REPORT.md) for full benchmark commands and verification results.

```bash
python -m unittest ccmpc_c/tests/e2e/test_v100_regression.py -v
```
