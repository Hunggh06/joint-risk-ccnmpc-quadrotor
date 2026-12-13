"""Tier 2: 40 boundary, corner, and negative error-handling tests (5 per feature F1..F8)."""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from .helpers import c_bridge, cli_runner, oracles, paths, telemetry
else:
    import sys
    _E2E_DIR = str(Path(__file__).resolve().parent)
    if _E2E_DIR not in sys.path:
        sys.path.insert(0, _E2E_DIR)
    from helpers import c_bridge, cli_runner, oracles, paths, telemetry


def _run_c_rk4_roll(
    dll: c_bridge.CcmpcDll,
    ctrl: int,
    x0: np.ndarray,
    n_steps: int,
    t0: float = 0.0,
) -> tuple[list[np.ndarray], list[c_bridge.CcmpcStepOutput]]:
    x = x0.copy()
    xs: list[np.ndarray] = []
    outs: list[c_bridge.CcmpcStepOutput] = []
    substeps = int(round(oracles.MPC_DT / oracles.PLANT_DT))
    for k in range(n_steps):
        t = t0 + k * oracles.MPC_DT
        obs = oracles.obs_positions_at(t)
        out = dll.step(ctrl, x, obs, dt_plant=oracles.MPC_DT)
        xs.append(x.copy())
        outs.append(out)
        u = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
        for _ in range(substeps):
            x = oracles.quad_rk4_step(x, u, oracles.PLANT_DT)
    return xs, outs


@unittest.skipUnless(paths.tier_enabled("t2"), "T2 disabled by CCMPC_E2E_TIERS")
class TestT2Boundaries(unittest.TestCase):
    # ------------------------------------------------------------------
    # F1: Known-at-t=0 Obstacles & Depth Removal
    # ------------------------------------------------------------------
    def test_t2_f1_01_teleported_o5_tracks_immediately_zero_voxel_lag(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 6.4, 1.25], yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                obs[4] = [1.10, 7.25, 1.25]
                dll.reset(ctrl, x, obs)
                _ = dll.step(ctrl, x, obs)

                # Teleport O5 immediately to x = -0.60 (1.70 m jump)
                obs_tele = obs.copy()
                obs_tele[4] = [-0.60, 7.25, 1.25]
                out1 = dll.step(ctrl, x, obs_tele)
                self.assertEqual(c_bridge.get_n_voxels(out1), 0)

                hats1 = [
                    np.array([out1.slot_obs_hat[s][j] for j in range(3)], dtype=np.float64)
                    for s in range(oracles.K_SLOTS)
                    if int(out1.slot_active[s]) != 0
                ]
                best_idx1 = int(np.argmin([float(np.linalg.norm(h - obs_tele[4])) for h in hats1]))
                hat1 = hats1[best_idx1]
                moved1 = float(np.linalg.norm(hat1 - obs[4]))
                err1 = float(np.linalg.norm(hat1 - obs_tele[4]))
                self.assertGreater(moved1, 1.2, f"O5 hat did not jump immediately on tick 1: moved={moved1}")
                self.assertLess(err1, 0.25, f"O5 hat too far after tick 1 jump: err={err1}")

                min_d_conv = err1
                for _ in range(9):
                    outk = dll.step(ctrl, x, obs_tele)
                    hatsk = [
                        np.array([outk.slot_obs_hat[s][j] for j in range(3)], dtype=np.float64)
                        for s in range(oracles.K_SLOTS)
                        if int(outk.slot_active[s]) != 0
                    ]
                    min_d_conv = min(float(np.linalg.norm(h - obs_tele[4])) for h in hatsk)
                self.assertLess(min_d_conv, 1e-2, f"Teleported O5 did not converge within 10 steps: min_d={min_d_conv}")
            finally:
                dll.destroy(ctrl)

    def test_t2_f1_02_reset_null_pointers_fallback_safe(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                dll.reset(ctrl, None, None)
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                out = dll.step(ctrl, x0, obs0)
                self.assertEqual(int(out.n_tracks_total), oracles.N_OBS)
                for i in range(oracles.N_OBS):
                    self.assertAlmostEqual(float(out.scene_seen_mask[i]), 1.0, delta=1e-12)
            finally:
                dll.destroy(ctrl)

    def test_t2_f1_03_step_null_pointers_graceful_noop(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.reset(ctrl, x0, obs0)
                out = c_bridge.CcmpcStepOutput()
                dll.step_raw(None, x0, obs0, ctypes.byref(out))
                dll.step_raw(ctrl, None, obs0, ctypes.byref(out))
                dll.step_raw(ctrl, x0, obs0, None)
            finally:
                dll.destroy(ctrl)

    def test_t2_f1_04_get_obs_pos_negative_and_extreme_time(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            for t, tol in ((0.0, 1e-12), (-1.0, 1e-12), (1e4, 1e-9)):
                c_pos = dll.get_obs_pos(t)
                py_pos = oracles.obs_positions_at(t)
                self.assertTrue(np.all(np.isfinite(c_pos)))
                np.testing.assert_allclose(c_pos, py_pos, atol=tol, rtol=0.0)

    def test_t2_f1_05_drone_facing_away_minus_y_still_knows_all_20(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x_back = oracles.make_state_13([0.0, -0.8, 1.25], yaw_deg=-90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.reset(ctrl, x_back, obs0)
                out = dll.step(ctrl, x_back, obs0)
                self.assertEqual(int(out.n_tracks_total), oracles.N_OBS)
                for i in range(oracles.N_OBS):
                    self.assertAlmostEqual(float(out.scene_seen_mask[i]), 1.0, delta=1e-12)
            finally:
                dll.destroy(ctrl)

    # ------------------------------------------------------------------
    # F2: Dual-Mode Enum & C API Sync
    # ------------------------------------------------------------------
    def test_t2_f2_01_invalid_risk_mode_defaults_to_optimized(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                dll.set_risk_mode(ctrl, 99)
                self.assertEqual(dll.get_risk_mode(ctrl), 0)
                dll.set_risk_mode(ctrl, -1)
                self.assertEqual(dll.get_risk_mode(ctrl), 0)
            finally:
                dll.destroy(ctrl)

    def test_t2_f2_02_null_ctrl_risk_mode_safe(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            dll.set_risk_mode(None, 1)
            self.assertEqual(dll.get_risk_mode(None), 0)

    def test_t2_f2_03_toggle_mode_midflight_optimized_uniform_optimized(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 4.45, 1.30], vel=(0.0, 1.2, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x, obs)

                # Phase 1: OPTIMIZED
                out_opt1 = dll.step(ctrl, x, obs)
                d_opt1 = c_bridge.get_slot_deltas(out_opt1)
                act1 = [d_opt1[s] for s in range(oracles.K_SLOTS) if int(out_opt1.slot_active[s]) != 0]
                self.assertGreater(max(act1) - min(act1), 1e-4)

                # Phase 2: UNIFORM
                dll.set_risk_mode(ctrl, 1)
                self.assertEqual(dll.get_risk_mode(ctrl), 1)
                out_uni = dll.step(ctrl, x, obs)
                d_uni = c_bridge.get_slot_deltas(out_uni)
                act_u = [d_uni[s] for s in range(oracles.K_SLOTS) if int(out_uni.slot_active[s]) != 0]
                self.assertLessEqual(max(act_u) - min(act_u), 1e-10)

                # Phase 3: back to OPTIMIZED
                dll.set_risk_mode(ctrl, 0)
                self.assertEqual(dll.get_risk_mode(ctrl), 0)
                out_opt2 = dll.step(ctrl, x, obs)
                d_opt2 = c_bridge.get_slot_deltas(out_opt2)
                act2 = [d_opt2[s] for s in range(oracles.K_SLOTS) if int(out_opt2.slot_active[s]) != 0]
                self.assertGreater(max(act2) - min(act2), 1e-4)
            finally:
                dll.destroy(ctrl)

    def test_t2_f2_04_null_pointer_getters_safe_and_partial_specs(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            dll.get_obs_pos_raw(0.0, None)
            dll.get_obs_specs_raw(None, None)
            sz_only = np.zeros((oracles.N_OBS, 3), dtype=np.float64)
            dll.get_obs_specs_raw(sz_only, None)
            np.testing.assert_allclose(sz_only, oracles.obs_sizes_array(), atol=1e-12)

            c_buf = np.zeros(oracles.N_CLR, dtype=np.float64)
            m_val = ctypes.c_double(0.0)
            dll.get_clearance_raw(None, 0.0, c_buf, m_val)
            dll.get_clearance_raw(np.array([0.0, 0.0, 1.25]), 0.0, None, None)

    def test_t2_f2_05_destroy_null_safe(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            dll.destroy(None)

    # ------------------------------------------------------------------
    # F3: Yaw-Aware Horizon Obstacle Projection
    # ------------------------------------------------------------------
    def test_t2_f3_01_drone_inside_o12_center_negative_clearance_and_finite(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            p_in = np.array([0.0, 15.85, 1.30], dtype=np.float64)
            c_vec, min_clr = dll.get_clearance(p_in, 0.0)
            self.assertAlmostEqual(float(c_vec[11]), -0.33, delta=1e-12)
            self.assertAlmostEqual(min_clr, -0.33, delta=1e-12)

            ctrl = dll.create()
            try:
                x = oracles.make_state_13(p_in, yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                self.assertTrue(np.all(np.isfinite(u_cmd)))
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) != 0:
                        self.assertGreater(float(out.slot_sigma_w_crit[s]), 0.0)
            finally:
                dll.destroy(ctrl)

    def test_t2_f3_02_o12_45deg_corner_vs_face_clearance(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            corner = np.array([0.54 / math.sqrt(2.0), 15.85, 1.30], dtype=np.float64)
            face = np.array([0.27, 15.85, 1.30], dtype=np.float64)
            c_corner, _ = dll.get_clearance(corner, 0.0)
            c_face, _ = dll.get_clearance(face, 0.0)
            self.assertAlmostEqual(float(c_corner[11]), -0.06, delta=1e-9)
            self.assertAlmostEqual(float(c_face[11]), float(oracles.obb_corridor_clearance(face, 0.0)[0][11]), delta=1e-9)
            self.assertLess(float(c_face[11]), float(c_corner[11]))

            ctrl = dll.create()
            try:
                obs0 = oracles.obs_positions_at(0.0)
                for obs_idx, pos, expect_aniso in (
                    (11, [0.38, 15.05, 1.30], False),  # Near rotated O12 (yaw=45 deg) corner
                    (5, [-1.22, 7.20, 1.35], True),   # Near elongated O6 (sx=0.64 != sy=0.42)
                ):
                    x = oracles.make_state_13(pos, vel=(0.0, 0.8, 0.0), yaw_deg=90.0)
                    dll.reset(ctrl, x, obs0)
                    out = dll.step(ctrl, x, obs0)
                    self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                    u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                    self.assertTrue(oracles.check_u_bounds(u_cmd))
                    self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
                    deltas = c_bridge.get_slot_deltas(out)
                    exp_sa = 0.5 * math.sqrt(3.0) * np.array(oracles.OBS_SPECS[obs_idx].size, dtype=np.float64)

                    matched = []
                    for s in range(oracles.K_SLOTS):
                        if int(out.slot_active[s]) == 0:
                            continue
                        sa = np.array([out.slot_semi_axes[s][j] for j in range(3)], dtype=np.float64)
                        self.assertTrue(np.all(np.isfinite(sa)) and np.all(sa > 0.0))
                        sig = float(out.slot_sigma_w_crit[s])
                        rs = float(out.slot_r_safe_crit[s])
                        self.assertTrue(math.isfinite(sig) and sig > 0.0)
                        self.assertTrue(math.isfinite(rs) and rs > 1.0)
                        rs_expected = oracles.r_safe_from_delta(float(deltas[s]), sig)
                        self.assertLessEqual(abs(rs - rs_expected), 1e-4)
                        hat = np.array([out.slot_obs_hat[s][j] for j in range(3)], dtype=np.float64)
                        tid = int(out.slot_track_id[s])
                        if tid in (obs_idx, obs_idx + 1) and float(np.linalg.norm(hat - obs0[obs_idx])) < 1e-2:
                            matched.append(sa)
                    self.assertGreaterEqual(len(matched), 1, f"Obstacle idx {obs_idx} missing from active slots")
                    for sa_match in matched:
                        np.testing.assert_allclose(sa_match, exp_sa, atol=1e-2, rtol=0.0)
                    if expect_aniso:
                        self.assertGreater(abs(float(matched[0][0]) - float(matched[0][1])), 0.05)
            finally:
                dll.destroy(ctrl)

    def test_t2_f3_03_corridor_floor_and_ceiling_zero_clearance_recovery(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            p_floor = np.array([0.0, -0.8, 0.06], dtype=np.float64)
            p_ceil = np.array([0.0, -0.8, 2.74], dtype=np.float64)
            cf, mf = dll.get_clearance(p_floor, 0.0)
            cc, mc = dll.get_clearance(p_ceil, 0.0)
            self.assertAlmostEqual(float(cf[24]), 0.0, delta=1e-12)
            self.assertAlmostEqual(float(cc[25]), 0.0, delta=1e-12)
            self.assertAlmostEqual(mf, 0.0, delta=1e-12)
            self.assertAlmostEqual(mc, 0.0, delta=1e-12)

            ctrl = dll.create()
            try:
                obs = oracles.obs_positions_at(0.0)
                for p in (p_floor, p_ceil):
                    x = oracles.make_state_13(p, yaw_deg=90.0)
                    dll.reset(ctrl, x, obs)
                    out = dll.step(ctrl, x, obs)
                    u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                    self.assertTrue(np.all(np.isfinite(u_cmd)))
            finally:
                dll.destroy(ctrl)

    def test_t2_f3_04_high_lateral_and_forward_velocity_covers_o8(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([-0.8, 9.2, 1.30], vel=(3.0, 3.0, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                self.assertTrue(np.all(np.isfinite(u_cmd)))
                hats = [
                    np.array([out.slot_obs_hat[s][j] for j in range(3)], dtype=np.float64)
                    for s in range(oracles.K_SLOTS)
                    if int(out.slot_active[s]) != 0
                ]
                self.assertLess(min(float(np.linalg.norm(h - obs[7])) for h in hats), 1e-2)
            finally:
                dll.destroy(ctrl)

    def test_t2_f3_05_near_zero_distance_singularity_no_nan(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([1e-9, 15.85, 1.30], yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                self.assertTrue(np.all(np.isfinite(u_cmd)))
                for s in range(oracles.K_SLOTS):
                    self.assertTrue(math.isfinite(float(out.slot_sigma_w_crit[s])))
                    self.assertTrue(math.isfinite(float(out.slot_r_safe_crit[s])))
            finally:
                dll.destroy(ctrl)

    # ------------------------------------------------------------------
    # F4: Simultaneous Joint-Risk optimized Solver
    # ------------------------------------------------------------------
    def test_t2_f4_01_optimized_simultaneous_threat_o9_o10_gate(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 11.9, 1.30], vel=(0.0, 1.5, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                self.assertLessEqual(float(out.budget_used), oracles.TOTAL_EPS + 1e-6)
                self.assertLessEqual(float(out.sum_actual_risk), oracles.TOTAL_EPS + 1e-4)
                hats = [
                    np.array([out.slot_obs_hat[s][j] for j in range(3)], dtype=np.float64)
                    for s in range(oracles.K_SLOTS)
                    if int(out.slot_active[s]) != 0
                ]
                self.assertLess(min(float(np.linalg.norm(h - obs[8])) for h in hats), 1e-2)
                self.assertLess(min(float(np.linalg.norm(h - obs[9])) for h in hats), 1e-2)
            finally:
                dll.destroy(ctrl)

    def test_t2_f4_02_optimized_past_obstacles_near_goal_low_budget_and_risk(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 27.9, 1.35], yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertEqual(int(out.is_safe), 1)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                self.assertGreaterEqual(float(out.budget_used), 200 * oracles.DELTA_MIN - 1e-9)
                self.assertLess(float(out.budget_used), 0.09)
                self.assertLess(float(out.sum_actual_risk), 1e-4)
                deltas = c_bridge.get_slot_deltas(out)
                active_d = [float(deltas[s]) for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0]
                self.assertGreater(len(active_d), 0)
                for d in active_d:
                    self.assertGreaterEqual(d, oracles.DELTA_MIN - 1e-12)
                    self.assertLessEqual(d, 0.20 + 1e-9)
            finally:
                dll.destroy(ctrl)

    def test_t2_f4_03_optimized_extreme_roll_pitch_perturbation(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 1.6, 1.30], roll_deg=25.0, pitch_deg=-20.0, yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
                self.assertLessEqual(float(out.budget_used), oracles.TOTAL_EPS + 1e-6)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                deltas = c_bridge.get_slot_deltas(out)
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) != 0:
                        self.assertGreaterEqual(float(deltas[s]), oracles.DELTA_MIN - 1e-12)
                        self.assertLessEqual(float(deltas[s]), 0.20 + 1e-9)
            finally:
                dll.destroy(ctrl)

    def test_t2_f4_04_optimized_dynamic_o5_ahead_concentrates_risk(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.25, 6.2, 1.25], vel=(0.0, 1.6, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                self.assertLessEqual(float(out.budget_used), oracles.TOTAL_EPS + 1e-6)
                self.assertLessEqual(float(out.sum_actual_risk), oracles.TOTAL_EPS + 1e-4)
                deltas = c_bridge.get_slot_deltas(out)
                active_d = [float(deltas[s]) for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0]
                self.assertGreater(len(active_d), 0)
                for d in active_d:
                    self.assertGreaterEqual(d, oracles.DELTA_MIN - 1e-12)
                    self.assertLessEqual(d, 0.20 + 1e-9)
                self.assertGreater(max(active_d), oracles.UNIFORM_DELTA_20X10)
                self.assertEqual(int(out.is_safe), 1)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                self.assertTrue(oracles.check_u_bounds(u_cmd))
            finally:
                dll.destroy(ctrl)

    def test_t2_f4_05_optimized_initial_penetration_o4_bounded_no_diverge(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([-0.02, 5.15, 1.30], yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
                self.assertLessEqual(float(out.budget_used), oracles.TOTAL_EPS + 1e-6)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                deltas = c_bridge.get_slot_deltas(out)
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) != 0:
                        self.assertGreaterEqual(float(deltas[s]), oracles.DELTA_MIN - 1e-12)
                        self.assertLessEqual(float(deltas[s]), 0.20 + 1e-9)
            finally:
                dll.destroy(ctrl)

    # ------------------------------------------------------------------
    # F5: Collision-Free uniform Mode
    # ------------------------------------------------------------------
    def test_t2_f5_01_uniform_tight_o9_o10_gate_stays_uniform(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 11.8, 1.30], vel=(0.0, 1.4, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                self.assertAlmostEqual(float(out.budget_used), oracles.TOTAL_EPS, delta=1e-6)
                deltas = c_bridge.get_slot_deltas(out)
                active_slots = [s for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0]
                self.assertGreater(len(active_slots), 0)
                for s in active_slots:
                    self.assertAlmostEqual(float(deltas[s]), oracles.UNIFORM_DELTA_20X10, delta=1e-10)
                self.assertTrue(oracles.check_u_bounds([out.u_cmd[i] for i in range(4)]))
            finally:
                dll.destroy(ctrl)

    def test_t2_f5_02_uniform_near_yawed_o12_budget_and_avoidance(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 14.9, 1.30], vel=(0.0, 1.5, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                x_ref = np.array([out.x_ref_next[i] for i in range(13)], dtype=np.float64)
                self.assertEqual(int(out.is_safe), 1)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                self.assertAlmostEqual(float(out.budget_used), oracles.TOTAL_EPS, delta=1e-6)
                self.assertLessEqual(float(out.sum_actual_risk), oracles.TOTAL_EPS + 1e-4)
                deltas = c_bridge.get_slot_deltas(out)
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) != 0:
                        self.assertAlmostEqual(float(deltas[s]), oracles.UNIFORM_DELTA_20X10, delta=1e-10)
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
                self.assertTrue(np.all(np.isfinite(x_ref)))
                self.assertGreater(float(np.linalg.norm(x_ref[:3] - x[:3])), 1e-4)
            finally:
                dll.destroy(ctrl)

    def test_t2_f5_03_uniform_near_ceiling_above_o6_respects_ceiling(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([-1.22, 7.6, 2.55], vel=(0.0, 0.8, 0.0), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x0, obs0)
                xs, outs = _run_c_rk4_roll(dll, ctrl, x0, n_steps=15)
                for k, (xk, outk) in enumerate(zip(xs, outs)):
                    self.assertLessEqual(float(xk[2]), oracles.CORRIDOR_Z_MAX - oracles.DRONE_R, f"Ceiling breach at {k}")
                    _, clr = oracles.obb_corridor_clearance(xk[:3], k * oracles.MPC_DT)
                    self.assertGreater(clr, 0.0, f"Collision at tick {k}: clr={clr}")
                    u_cmd = np.array([outk.u_cmd[i] for i in range(4)], dtype=np.float64)
                    self.assertTrue(oracles.check_u_bounds(u_cmd), f"u_cmd OOB at tick {k}")
                    if k < 5:
                        self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6, f"Zero u_cmd at tick {k}")
                    self.assertEqual(int(outk.n_slots_used), oracles.K_SLOTS, f"Unexpected n_slots_used at tick {k}")
                    self.assertAlmostEqual(float(outk.budget_used), oracles.TOTAL_EPS, delta=1e-6)
                    deltas = c_bridge.get_slot_deltas(outk)
                    for s in range(oracles.K_SLOTS):
                        if int(outk.slot_active[s]) != 0:
                            self.assertAlmostEqual(float(deltas[s]), oracles.UNIFORM_DELTA_20X10, delta=1e-10)
            finally:
                dll.destroy(ctrl)

    def test_t2_f5_04_uniform_goal_hover_40_steps_stable(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13(oracles.GOAL_POS, yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x0, obs0)
                xs, outs = _run_c_rk4_roll(dll, ctrl, x0, n_steps=40)
                for k, (xk, outk) in enumerate(zip(xs, outs)):
                    drift = float(np.linalg.norm(xk[:3] - oracles.GOAL_POS))
                    self.assertLess(drift, 0.10, f"Goal hover drift {drift} at step {k}")
                    self.assertEqual(int(outk.is_safe), 1)
                    u_cmd = np.array([outk.u_cmd[i] for i in range(4)], dtype=np.float64)
                    self.assertTrue(oracles.check_u_bounds(u_cmd), f"u_cmd OOB at step {k}")
                    self.assertEqual(int(outk.n_slots_used), oracles.K_SLOTS, f"Unexpected n_slots_used at step {k}")
                    self.assertAlmostEqual(float(outk.budget_used), oracles.TOTAL_EPS, delta=1e-6)
                    deltas = c_bridge.get_slot_deltas(outk)
                    active_d = [float(deltas[s]) for s in range(oracles.K_SLOTS) if int(outk.slot_active[s]) != 0]
                    self.assertGreater(len(active_d), 0, f"No active slots at step {k}")
                    for d in active_d:
                        self.assertAlmostEqual(d, oracles.UNIFORM_DELTA_20X10, delta=1e-10)
            finally:
                dll.destroy(ctrl)

    def test_t2_f5_05_uniform_overspeed_toward_o4_brakes_without_flip(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, 4.1, 1.30], vel=(0.0, 2.2, 0.0), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x0, obs0)
                xs, outs = _run_c_rk4_roll(dll, ctrl, x0, n_steps=20)
                for k, (xk, outk) in enumerate(zip(xs, outs)):
                    u_cmd = np.array([outk.u_cmd[i] for i in range(4)], dtype=np.float64)
                    self.assertTrue(oracles.check_u_bounds(u_cmd), f"u_cmd OOB at step {k}")
                    if k < 5:
                        self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6, f"Zero u_cmd at step {k}")
                    r_wb = oracles.quat_to_rot(xk[6:10])
                    self.assertGreaterEqual(float(r_wb[2, 2]), 0.68, f"Flipped at step {k}")
                    _, clr = oracles.obb_corridor_clearance(xk[:3], k * oracles.MPC_DT)
                    self.assertGreater(clr, 0.0, f"Collision at step {k}: clr={clr}")
                    self.assertEqual(int(outk.is_safe), 1, f"Unsafe at step {k}")
                    self.assertEqual(int(outk.n_slots_used), oracles.K_SLOTS, f"Unexpected n_slots_used at step {k}")
                    self.assertAlmostEqual(float(outk.budget_used), oracles.TOTAL_EPS, delta=1e-6)
                    deltas = c_bridge.get_slot_deltas(outk)
                    for s in range(oracles.K_SLOTS):
                        if int(outk.slot_active[s]) != 0:
                            self.assertAlmostEqual(float(deltas[s]), oracles.UNIFORM_DELTA_20X10, delta=1e-10)
            finally:
                dll.destroy(ctrl)

    # ------------------------------------------------------------------
    # F6: 5-Face Body-Fixed FOV Trajectory Constraint
    # ------------------------------------------------------------------
    def test_t2_f6_01_fast_forward_start_respects_3m_far_plane(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, -0.8, 1.25], vel=(0.0, 2.5, 0.0), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                x_ref = np.array([out.x_ref_next[i] for i in range(13)], dtype=np.float64)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                viol_py = oracles.fov_max_violation(x_ref[:3], x0[:3], x0[6:10])
                self.assertLessEqual(viol_py, 0.05)
                self.assertLessEqual(float(out.fov_max_viol_m), 0.05)
                self.assertLess(float(np.linalg.norm(x_ref[:3] - x0[:3])), 3.0)
                self.assertGreaterEqual(
                    float(np.linalg.norm(x_ref[:3] - x0[:3])),
                    0.5 * float(np.linalg.norm(x0[3:6])) * oracles.MPC_DT,
                )
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
            finally:
                dll.destroy(ctrl)

    def test_t2_f6_02_lateral_dodge_around_o4_inside_87deg_fov(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, 4.3, 1.30], vel=(1.5, 0.5, 0.0), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                x_ref = np.array([out.x_ref_next[i] for i in range(13)], dtype=np.float64)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                self.assertTrue(np.all(np.isfinite(x_ref)))
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
                self.assertGreaterEqual(
                    float(np.linalg.norm(x_ref[:3] - x0[:3])),
                    0.5 * float(np.linalg.norm(x0[3:6])) * oracles.MPC_DT,
                )
                viol_py = oracles.fov_max_violation(x_ref[:3], x0[:3], x0[6:10])
                self.assertLessEqual(viol_py, 0.06)
                self.assertLessEqual(float(out.fov_max_viol_m), 0.06)
            finally:
                dll.destroy(ctrl)

    def test_t2_f6_03_vertical_climb_over_o11_inside_58deg_fov(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, 13.0, 0.50], vel=(0.0, 0.8, 1.2), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                x_ref = np.array([out.x_ref_next[i] for i in range(13)], dtype=np.float64)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                self.assertTrue(np.all(np.isfinite(x_ref)))
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
                self.assertGreaterEqual(
                    float(np.linalg.norm(x_ref[:3] - x0[:3])),
                    0.5 * float(np.linalg.norm(x0[3:6])) * oracles.MPC_DT,
                )
                viol_py = oracles.fov_max_violation(x_ref[:3], x0[:3], x0[6:10])
                self.assertLessEqual(viol_py, 0.06)
                self.assertLessEqual(float(out.fov_max_viol_m), 0.06)
            finally:
                dll.destroy(ctrl)

    def test_t2_f6_04_reverse_velocity_arrested_within_10_ticks(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, 1.0, 1.25], vel=(0.0, -1.2, 0.0), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x0, obs0)
                xs, outs = _run_c_rk4_roll(dll, ctrl, x0, n_steps=11)
                for k, outk in enumerate(outs):
                    u_cmd = np.array([outk.u_cmd[i] for i in range(4)], dtype=np.float64)
                    self.assertTrue(oracles.check_u_bounds(u_cmd), f"u_cmd OOB at {k}")
                    if k < 5:
                        self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6, f"Zero u_cmd at tick {k}")
                self.assertGreaterEqual(float(xs[-1][4]), -0.05, f"Reverse velocity not arrested: vy={xs[-1][4]}")
                self.assertGreater(float(xs[-1][4]), float(xs[0][4]) + 0.5)
                for k in range(8, 11):
                    x_ref_k = np.array([outs[k].x_ref_next[i] for i in range(13)], dtype=np.float64)
                    self.assertGreater(float(np.linalg.norm(x_ref_k[:3] - xs[k][:3])), 1e-4)
                    viol_k = oracles.fov_max_violation(x_ref_k[:3], xs[k][:3], xs[k][6:10])
                    self.assertLessEqual(viol_k, 0.02, f"Post-arrest Python FOV viol at tick {k}: {viol_k}")
                xs_tail = np.asarray(xs[8:], dtype=np.float64)
                v_tail = oracles.trajectory_fov_violations(xs_tail[:, :3], xs_tail[:, 6:10])
                self.assertLessEqual(float(np.max(v_tail)), 0.02)
                self.assertLessEqual(float(outs[-1].fov_max_viol_m), 0.02)
            finally:
                dll.destroy(ctrl)

    def test_t2_f6_05_30deg_bank_disturbance_no_flip_within_fov(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, -0.8, 1.25], roll_deg=30.0, yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x0, obs0)
                xs, outs = _run_c_rk4_roll(dll, ctrl, x0, n_steps=20)
                xs_arr = np.asarray(xs, dtype=np.float64)
                v_traj = oracles.trajectory_fov_violations(xs_arr[:, :3], xs_arr[:, 6:10])
                self.assertLessEqual(float(np.max(v_traj)), 0.06, f"Closed-loop trajectory FOV viol={np.max(v_traj)}")
                for k, (xk, outk) in enumerate(zip(xs, outs)):
                    r_wb = oracles.quat_to_rot(xk[6:10])
                    self.assertGreaterEqual(float(r_wb[2, 2]), 0.68, f"Flipped at step {k}")
                    x_ref = np.array([outk.x_ref_next[i] for i in range(13)], dtype=np.float64)
                    viol_py = oracles.fov_max_violation(x_ref[:3], xk[:3], xk[6:10])
                    self.assertLessEqual(viol_py, 0.06, f"Python FOV viol at step {k}: {viol_py}")
                    self.assertLessEqual(float(outk.fov_max_viol_m), 0.06, f"FOV viol at step {k}")
            finally:
                dll.destroy(ctrl)

    # ------------------------------------------------------------------
    # F7: Build System & Pure-C Simulator
    # ------------------------------------------------------------------
    def test_t2_f7_01_cli_invalid_mode_returns_exit_2_usage(self) -> None:
        exe = paths.BUILD_DIR / "ccmpc_sim_optimized.exe"
        self.assertTrue(exe.exists(), f"Missing {exe}")
        res = cli_runner.run_pure_c_sim("ccmpc_sim_optimized.exe", mode="invalid_mode")
        self.assertEqual(res.returncode, 2)
        self.assertIn("Usage", res.stderr)

    def test_t2_f7_02_cli_missing_flag_values_return_exit_2(self) -> None:
        exe = paths.BUILD_DIR / "ccmpc_sim_optimized.exe"
        self.assertTrue(exe.exists(), f"Missing {exe}")
        for arg in ("--out", "--mode"):
            res = cli_runner.run_pure_c_sim("ccmpc_sim_optimized.exe", extra_args=[arg])
            self.assertEqual(res.returncode, 2, f"Expected exit 2 for dangling {arg}")

    def test_t2_f7_03_uniform_exe_accepts_mode_optimized_override(self) -> None:
        exe = paths.BUILD_DIR / "ccmpc_sim_uniform.exe"
        self.assertTrue(exe.exists(), f"Missing {exe}")
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "override_opt.csv"
            res = cli_runner.run_pure_c_sim("ccmpc_sim_uniform.exe", mode="optimized", out_csv=out_csv)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = telemetry.load_csv_telemetry(out_csv)
            self.assertEqual(telemetry.validate_optimized_risk_csv(data), [])
            self.assertEqual(
                telemetry.validate_closed_loop_flight_csv(data, mode="optimized", expected_rows=oracles.N_SIM_STEPS),
                [],
            )

    def test_t2_f7_04_cli_nonexistent_parent_dir_does_not_crash(self) -> None:
        exe = paths.BUILD_DIR / "ccmpc_sim_optimized.exe"
        self.assertTrue(exe.exists(), f"Missing {exe}")
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "no_such_subdir" / "deep" / "out.csv"
            res = cli_runner.run_pure_c_sim(
                "ccmpc_sim_optimized.exe",
                mode="optimized",
                out_csv=bad_csv,
                create_parent=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertGreater(len(res.stdout.strip()), 0)
            self.assertFalse(bad_csv.exists())

    def test_t2_f7_05_run_c_sim_bat_uniform_only(self) -> None:
        self.assertTrue((paths.BUILD_DIR / "ccmpc_sim_uniform.exe").exists(), "Missing ccmpc_sim_uniform.exe")
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "bat_uni_only.csv"
            res = cli_runner.run_c_sim_bat(["--no-pause", "--mode", "uniform", "--out", str(out_csv)])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertNotIn("[1/2]", res.stdout)
            data = telemetry.load_csv_telemetry(out_csv)
            self.assertEqual(telemetry.validate_uniform_risk_csv(data), [])
            self.assertEqual(
                telemetry.validate_closed_loop_flight_csv(data, mode="uniform", expected_rows=oracles.N_SIM_STEPS),
                [],
            )
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    # ------------------------------------------------------------------
    # F8: MuJoCo 3D Bridge & .bat Runners
    # ------------------------------------------------------------------
    def test_t2_f8_01_mujoco_cli_invalid_mode_exit_2(self) -> None:
        res = cli_runner.run_mujoco_bridge(mode="invalid", duration_s=0.1, headless=True)
        self.assertEqual(res.returncode, 2)

    def test_t2_f8_02_mujoco_cli_missing_config_nonzero_no_hang(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_cfg = Path(tmp) / "does_not_exist.yaml"
            res = cli_runner.run_mujoco_bridge(
                mode="optimized",
                duration_s=0.1,
                headless=True,
                config_path=missing_cfg,
                timeout_s=30.0,
            )
            self.assertNotEqual(res.returncode, 0)

    def test_t2_f8_03_mujoco_short_duration_both_modes_2_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c_opt = Path(tmp) / "short_opt.csv"
            c_uni = Path(tmp) / "short_uni.csv"
            res = cli_runner.run_mujoco_bridge(
                mode="both",
                duration_s=0.05,
                headless=True,
                csv_optimized=c_opt,
                csv_uniform=c_uni,
            )
            self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")
            self.assertEqual(telemetry.load_csv_telemetry(c_opt).n_rows, 2)
            self.assertEqual(telemetry.load_csv_telemetry(c_uni).n_rows, 2)

    def test_t2_f8_04_mujoco_zero_duration_single_step_t0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c_opt = Path(tmp) / "t0_opt.csv"
            res = cli_runner.run_mujoco_bridge(
                mode="optimized",
                duration_s=0.0,
                headless=True,
                csv_path=c_opt,
            )
            self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")
            data = telemetry.load_csv_telemetry(c_opt)
            self.assertEqual(data.n_rows, 1)
            self.assertEqual(telemetry.validate_known_obstacles_csv(data), [])

    def test_t2_f8_05_run_c_mujoco_3d_bat_invalid_mode_nonzero_no_pause_hang(self) -> None:
        res = cli_runner.run_mujoco_bat(
            "run_c_mujoco_3d.bat",
            ["--headless", "--mode", "invalid"],
            timeout_s=30.0,
        )
        self.assertNotEqual(res.returncode, 0)


if __name__ == "__main__":
    unittest.main()
