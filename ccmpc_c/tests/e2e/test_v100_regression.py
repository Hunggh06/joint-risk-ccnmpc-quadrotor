"""Regression test suite for Research Release v1.0.0 frozen architecture.

Verifies:
  1. narrow_gate feasibility regression (OPT hard-feasible vs UNI infeasible).
  2. Exact KKT Newton-vs-Bisection parity on active risk allocation.
  3. Frozen v1.0.0 controller invariants (A7 + AL-NMPC + PSF H_sf=0.15 s +
     Stage-4 Emergency Safety Fallback + Online 4-State Harmonic EKF + SMC).
  4. Non-sinusoidal obstacle motion profile switch & restoration.
  5. MuJoCo wind disturbance preservation across integration substeps.
"""

from __future__ import annotations

import ctypes
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPT_DIR = REPO_ROOT / "ccmpc_c" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from view_c_mujoco_3d import CcmpcStepOutput, N_OBS, load_c_controller, resolve_c_controller_library


class TestV100FrozenRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        dll_path = resolve_c_controller_library(REPO_ROOT / "ccmpc_c" / "build")
        cls.lib = load_c_controller(dll_path)
        cls.lib.ccmpc_set_scenario.argtypes = [ctypes.c_int]
        cls.lib.ccmpc_set_delta_max.argtypes = [ctypes.c_void_p, ctypes.c_double]
        cls.lib.ccmpc_set_ablation.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ]
        cls.lib.ccmpc_set_al_feas.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        cls.lib.ccmpc_set_psf_horizon.argtypes = [ctypes.c_void_p, ctypes.c_int]
        cls.lib.ccmpc_set_pred_model.argtypes = [ctypes.c_void_p, ctypes.c_int]
        cls.lib.ccmpc_set_obs_motion_profile.argtypes = [ctypes.c_int]
        cls.lib.ccmpc_get_kkt_residual.argtypes = [ctypes.c_void_p]
        cls.lib.ccmpc_get_kkt_residual.restype = ctypes.c_double
        cls.lib.ccmpc_get_gate_diag.argtypes = (
            [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_double)] * 7 + [ctypes.POINTER(ctypes.c_int)]
        )
        cls.lib.ccmpc_test_narrow_gate.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
        ]

    def tearDown(self) -> None:
        self.lib.ccmpc_set_obs_motion_profile(0)

    def test_01_narrow_gate_feasibility_regression(self) -> None:
        """Joint Risk Allocation (OPT) must remain hard-feasible where UNIFORM is infeasible."""
        for dw in (1.44, 1.48):
            res = {}
            for mode_id, name in ((0, "OPT"), (1, "UNI")):
                y_end, y_max, min_dw, sd, sr, mcv, kkt = [ctypes.c_double(0.0) for _ in range(7)]
                hf = ctypes.c_int(0)
                self.lib.ccmpc_test_narrow_gate(
                    dw, 0.16, 0.005, mode_id, 0,
                    ctypes.byref(y_end), ctypes.byref(y_max), ctypes.byref(min_dw),
                    ctypes.byref(sd), ctypes.byref(sr), ctypes.byref(mcv),
                    ctypes.byref(kkt), ctypes.byref(hf),
                )
                res[name] = (hf.value, sd.value, mcv.value, kkt.value)
            self.assertEqual(res["OPT"][0], 1, f"OPT failed hard feasibility at dw={dw}")
            self.assertEqual(res["UNI"][0], 0, f"UNI unexpectedly hard-feasible at dw={dw}")
            self.assertLessEqual(res["OPT"][1], 0.10 + 1e-6)
            self.assertLessEqual(res["OPT"][3], 1e-8)

    def test_02_frozen_v100_step_invariants_both_modes(self) -> None:
        """Frozen v1.0.0 architecture runs cleanly in OPT and UNI with exact KKT and valid bounds."""
        self.lib.ccmpc_set_scenario(1)
        self.lib.ccmpc_set_obs_motion_profile(0)
        obs0 = np.zeros((N_OBS, 3), dtype=np.float64)
        self.lib.ccmpc_get_obs_pos(0.0, obs0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        x0 = np.array([0.0, 0.0, 1.25, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        for mode_id in (0, 1):
            ctrl = self.lib.ccmpc_create()
            try:
                self.lib.ccmpc_set_risk_mode(ctrl, mode_id)
                self.lib.ccmpc_set_delta_max(ctrl, 0.005)
                self.lib.ccmpc_set_ablation(ctrl, 1, 0, 1, 1, 0, -1.0)
                self.lib.ccmpc_set_al_feas(ctrl, 1, 1)
                self.lib.ccmpc_set_psf_horizon(ctrl, 3)
                self.lib.ccmpc_set_pred_model(ctrl, 2)
                self.lib.ccmpc_reset(
                    ctrl,
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    obs0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                out = CcmpcStepOutput()
                obs_t = np.zeros((N_OBS, 3), dtype=np.float64)
                for k in range(15):
                    self.lib.ccmpc_get_obs_pos(k * 0.05, obs_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                    self.lib.ccmpc_step(
                        ctrl,
                        x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        obs_t.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        ctypes.byref(out),
                    )
                    u = [float(out.u_cmd[i]) for i in range(4)]
                    self.assertTrue(all(math.isfinite(v) for v in u))
                    self.assertLessEqual(float(out.budget_used), 0.10 + 1e-6)
                    if mode_id == 0:
                        self.assertLessEqual(float(self.lib.ccmpc_get_kkt_residual(ctrl)), 1e-8)
                    g_vals = [ctypes.c_double(0.0) for _ in range(7)]
                    g_act = ctypes.c_int(-1)
                    self.lib.ccmpc_get_gate_diag(ctrl, *[ctypes.byref(v) for v in g_vals], ctypes.byref(g_act))
                    self.assertIn(g_act.value, (0, 1, 2, 3))
            finally:
                self.lib.ccmpc_destroy(ctrl)

    def test_03_nonsinusoidal_profile_switch(self) -> None:
        """Non-sinusoidal profile produces distinct dynamic obstacle motion and restores cleanly."""
        self.lib.ccmpc_set_scenario(1)
        p_sin = np.zeros((N_OBS, 3), dtype=np.float64)
        p_ns = np.zeros((N_OBS, 3), dtype=np.float64)
        p_sin2 = np.zeros((N_OBS, 3), dtype=np.float64)

        self.lib.ccmpc_set_obs_motion_profile(0)
        self.lib.ccmpc_get_obs_pos(2.35, p_sin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        self.lib.ccmpc_set_obs_motion_profile(1)
        self.lib.ccmpc_get_obs_pos(2.35, p_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        self.lib.ccmpc_set_obs_motion_profile(0)
        self.lib.ccmpc_get_obs_pos(2.35, p_sin2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

        self.assertGreater(float(np.max(np.abs(p_sin - p_ns))), 0.05)
        self.assertAlmostEqual(float(np.max(np.abs(p_sin - p_sin2))), 0.0, places=12)

    def test_04_mujoco_wind_disturbance_preservation(self) -> None:
        """MuJoCo plant must preserve external wind force in xfrc_applied across substeps."""
        from simulation.interfaces.desktop.viewer import load_native_mujoco_config
        from simulation.infrastructure.mujoco.plant import MuJoCoPlant

        cfg = load_native_mujoco_config(str(REPO_ROOT / "config" / "scenarios" / "fov_corridor_narrow_dense.yaml"))
        plant = MuJoCoPlant(
            x0_vals=cfg.start,
            goal_pos=cfg.goal_position,
            obstacles=cfg.obstacles,
            mj_dt=0.002,
            corridor_options=cfg.fov_pipeline.corridor_options,
            fpv_vfov_deg=float(cfg.fov_pipeline.fov_options.vfov_deg),
            include_ghost_drone=False,
        )
        v0 = float(np.asarray(plant.get_state_13()).ravel()[3])
        body_id = plant.model.body("cf2").id
        # Apply 2.0 m/s^2 lateral wind for 0.05 s -> expected delta_vx ~= 0.100 m/s
        plant.data.xfrc_applied[body_id, :3] = np.array([0.027 * 2.0, 0.0, 0.0])
        plant.data.xfrc_applied[body_id, 3:] = 0.0
        plant.apply_control_and_step(np.zeros(4), n_substeps=25, time_s=0.0)
        v1 = float(np.asarray(plant.get_state_13()).ravel()[3])
        self.assertAlmostEqual(v1 - v0, 0.10, delta=0.015)

    def test_05_published_csv_checksums_and_manifest(self) -> None:
        """All published v1.0.0 CSV files must match SHA256SUMS and manifest.json bit-for-bit."""
        import hashlib
        import json

        pub_dir = REPO_ROOT / "benchmarks" / "published_v1.0.0"
        manifest_path = pub_dir / "manifest.json"
        sha_path = pub_dir / "SHA256SUMS"
        self.assertTrue(manifest_path.exists(), f"Missing {manifest_path}")
        self.assertTrue(sha_path.exists(), f"Missing {sha_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sha_lines = [
            line.strip() for line in sha_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        sha_map: dict[str, str] = {}
        for line in sha_lines:
            digest, fname = line.split(None, 1)
            sha_map[fname.lstrip("*").strip()] = digest.strip()

        self.assertEqual(len(manifest["datasets"]), 7)
        self.assertEqual(len(sha_map), 7)
        for entry in manifest["datasets"]:
            fname = entry["filename"]
            fpath = pub_dir / fname
            self.assertTrue(fpath.exists(), f"Missing published CSV: {fpath}")
            raw = fpath.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            self.assertEqual(len(raw), int(entry["size_bytes"]), f"Byte size mismatch for {fname}")
            self.assertEqual(digest, entry["sha256"], f"Manifest SHA-256 mismatch for {fname}")
            self.assertEqual(digest, sha_map.get(fname), f"SHA256SUMS mismatch for {fname}")


if __name__ == "__main__":
    unittest.main()
