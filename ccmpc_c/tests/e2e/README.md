# Pure-C CC-NMPC & MuJoCo 3D Opaque-Box E2E Test Suite

This directory contains the cross-platform (Linux, macOS, Windows) End-to-End (E2E) and regression test suite for `ccmpc_c/`.

## Test Tiers (`pytest` or `unittest`)

- **Regression (`test_v100_regression.py`)**: Frozen architecture invariants, `narrow_gate` feasibility regression, non-sinusoidal motion profile switch, MuJoCo wind preservation, and SHA-256 integrity verification of `benchmarks/published_v1.0.0/`.
- **T0 (`test_t0_oracle_self_test.py`)**: Pure-Python self-tests verifying `helpers/oracles.py` and `helpers/telemetry.py`.
- **T1 (`test_t1_features.py`)**: 40 isolated feature happy-path tests (`5` per feature `F1..F8`).
- **T2 (`test_t2_boundaries.py`)**: 40 boundary, corner, and negative error-handling tests (`5` per feature `F1..F8`).
- **T3 (`test_t3_combinations.py`)**: 12 pairwise cross-feature integration tests (`T3-01..T3-12`).
- **T4 (`test_t4_scenarios.py`)**: 6 full closed-loop 55 s Pure-C / MuJoCo 3D and 25 s perturbed-start scenarios (`T4-01..T4-06`).

## Running the Suite

First build the Pure-C targets (`make` or `cmake -B build && cmake --build build --config Release` on Linux/macOS, `build.bat` on Windows), then run from the repository root:

### Linux / macOS
```bash
pytest ccmpc_c/tests/e2e -v
# or with stdlib unittest:
python3 -m unittest discover -s ccmpc_c/tests/e2e -p "test_*.py" -v
```

### Windows (PowerShell)
```powershell
pytest ccmpc_c/tests/e2e -v
# or with stdlib unittest:
python -m unittest discover -s ccmpc_c/tests/e2e -p "test_*.py" -v
```

### Environment Filters

- `CCMPC_E2E_TIERS`: Comma-separated list of tiers to enable (default: `all`, e.g., `t0,t1,t2,t3`).
- `CCMPC_E2E_SKIP_BUILD=1`: Skips re-running the build command inside `T1-F7-01` when testing pre-built binaries.

## Isolation Guarantees

- **Shared-Library Isolation**: `helpers/c_bridge.py` copies the compiled shared library (`.dll` / `.so` / `.dylib`) into a `tempfile.TemporaryDirectory` before calling `ctypes.CDLL(...)` and unloads cleanly on close.
- **Data Isolation**: Published research datasets live strictly in `benchmarks/published_v1.0.0/` (protected by `SHA256SUMS` and `manifest.json`), while all test runs write into `tempfile.TemporaryDirectory` without modifying `ccmpc_c/outputs/` or `benchmarks/published_v1.0.0/`.
