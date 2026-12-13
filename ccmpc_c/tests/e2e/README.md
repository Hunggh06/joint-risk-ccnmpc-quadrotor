# Pure-C CC-MPC & MuJoCo 3D Opaque-Box E2E Test Suite

This directory contains the opaque-box, requirement-driven End-to-End (E2E) test suite for `ccmpc_c/` (`optimized` / `uniform` dual-mode risk allocation, known-at-`t=0` obstacles without depth raycasting, and 5-face body-fixed FLU FOV trajectory constraint).

## Test Tiers (`unittest`)

- **T0 (`test_t0_oracle_self_test.py`)**: Pure-Python self-tests verifying `helpers/oracles.py` and `helpers/telemetry.py` without C binaries.
- **T1 (`test_t1_features.py`)**: 40 isolated feature happy-path tests (`5` per feature `F1..F8`).
- **T2 (`test_t2_boundaries.py`)**: 40 boundary, corner, and negative error-handling tests (`5` per feature `F1..F8`).
- **T3 (`test_t3_combinations.py`)**: 12 pairwise cross-feature integration tests (`T3-01..T3-12`).
- **T4 (`test_t4_scenarios.py`)**: 6 full closed-loop 55 s Pure-C / MuJoCo 3D and 25 s perturbed-start scenarios (`T4-01..T4-06`).

## Running the Suite

Run from `d:\RIC Lab\Quadrotor_ccmpc\ccmpc_project`:

### Full Suite
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s ccmpc_c/tests/e2e -p "test_*.py" -v
```

### Per-Tier Runs
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s ccmpc_c/tests/e2e -p "test_t0_*.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s ccmpc_c/tests/e2e -p "test_t1_*.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s ccmpc_c/tests/e2e -p "test_t2_*.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s ccmpc_c/tests/e2e -p "test_t3_*.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s ccmpc_c/tests/e2e -p "test_t4_*.py" -v
```

### Environment Filters

- `CCMPC_E2E_TIERS`: Comma-separated list of tiers to enable (default: `all`).
  Examples:
  ```powershell
  $env:CCMPC_E2E_TIERS = "t0,t1,t2"
  .\.venv\Scripts\python.exe -m unittest discover -s ccmpc_c/tests/e2e -p "test_*.py" -v
  ```
- `CCMPC_E2E_SKIP_BUILD=1`: Skips running `build.bat` inside `T1-F7-01` only (useful when running against pre-built artifacts or avoiding parallel build contention).
  ```powershell
  $env:CCMPC_E2E_SKIP_BUILD = "1"
  .\.venv\Scripts\python.exe -m unittest discover -s ccmpc_c/tests/e2e -p "test_t1_*.py" -v
  ```

## Isolation Guarantees

- **DLL Isolation**: `helpers/c_bridge.py` copies `build/ccmpc_controller.dll` into a `tempfile.TemporaryDirectory` before calling `ctypes.CDLL(...)` and frees it via `_ctypes.FreeLibrary` on close so `build/ccmpc_controller.dll` is never file-locked.
- **CSV Isolation**: All CLI and MuJoCo headless runs write telemetry CSVs into `tempfile.TemporaryDirectory`, never modifying `ccmpc_c/outputs/*.csv`.
