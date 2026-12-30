"""Tier 1: 40 isolated happy-path feature tests (5 per feature F1..F8)."""
from __future__ import annotations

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


@unittest.skipUnless(paths.tier_enabled("t1"), "T1 disabled by CCMPC_E2E_TIERS")
class TestT1Features(unittest.TestCase):
    # ------------------------------------------------------------------
    # F1: Known-at-t=0 Obstacles & Depth Removal
    # ------------------------------------------------------------------
    def test_t1_f1_01_t0_known_tracks_and_zero_voxels_no_depth(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            self.assertIsNotNone(ctrl)
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                self.assertEqual(int(out.n_tracks_total), oracles.N_OBS)
                self.assertEqual(c_bridge.get_n_voxels(out), 0)
                if hasattr(out, "depth_min_m"):
                    self.assertEqual(float(out.depth_min_m), 0.0)
                if hasattr(out, "depth_max_m"):
                    self.assertEqual(float(out.depth_max_m), 0.0)
            finally:
                dll.destroy(ctrl)

    def test_t1_f1_02_scene_seen_mask_all_20_at_t0(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                mask = [float(out.scene_seen_mask[i]) for i in range(oracles.N_OBS)]
                for i, val in enumerate(mask):
                    self.assertAlmostEqual(val, 1.0, delta=1e-12, msg=f"Obstacle {i} not seen at t=0")
            finally:
                dll.destroy(ctrl)

    def test_t1_f1_03_obs_specs_parity_vs_ground_truth_table(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            sz, yaw = dll.get_obs_specs()
            np.testing.assert_allclose(sz, oracles.obs_sizes_array(), atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(yaw, oracles.obs_yaws_array(), atol=1e-12, rtol=0.0)

    def test_t1_f1_04_obs_pos_parity_at_endpoints_and_dynamic_peaks(self) -> None:
        times = [0.0, 55.0] + [info[1] for info in oracles.DYNAMIC_PEAK_TIMES.values()]
        with c_bridge.CcmpcDll() as dll:
            for t in times:
                c_pos = dll.get_obs_pos(t)
                py_pos = oracles.obs_positions_at(t)
                np.testing.assert_allclose(c_pos, py_pos, atol=1e-12, rtol=0.0, err_msg=f"t={t}")

    def test_t1_f1_05_shifted_dynamic_o5_tracked_immediately(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                t_peak = oracles.DYNAMIC_PEAK_TIMES["O5"][1]
                obs_t = oracles.obs_positions_at(t_peak)
                x_hover = oracles.make_state_13([0.0, 7.25, 1.25], yaw_deg=90.0)
                dll.reset(ctrl, x_hover, obs_t)
                out = dll.step(ctrl, x_hover, obs_t)
                # Find active slot for O5 (track_id == 4 or closest hat to O5 pos)
                o5_hat = None
                best_dist = float("inf")
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) == 0:
                        continue
                    hat = np.array([out.slot_obs_hat[s][j] for j in range(3)], dtype=np.float64)
                    d = float(np.linalg.norm(hat - obs_t[4]))
                    if d < best_dist:
                        best_dist = d
                        o5_hat = hat
                self.assertIsNotNone(o5_hat, "No active slot found near O5")
                np.testing.assert_allclose(o5_hat, [1.10, 7.25, 1.25], atol=1e-4)
            finally:
                dll.destroy(ctrl)

    # ------------------------------------------------------------------
    # F2: Dual-Mode Enum & C API Sync
    # ------------------------------------------------------------------
    def test_t1_f2_01_set_and_get_mode_optimized(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                dll.set_risk_mode(ctrl, 0)
                self.assertEqual(dll.get_risk_mode(ctrl), 0)
            finally:
                dll.destroy(ctrl)

    def test_t1_f2_02_set_and_get_mode_uniform(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                dll.set_risk_mode(ctrl, 1)
                self.assertEqual(dll.get_risk_mode(ctrl), 1)
            finally:
                dll.destroy(ctrl)

    def test_t1_f2_03_reset_preserves_uniform_mode_and_restarts_cleanly(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x0, obs0)
                self.assertEqual(dll.get_risk_mode(ctrl), 1)
                out0 = dll.step(ctrl, x0, obs0)
                self.assertEqual(c_bridge.get_risk_mode(out0, fallback=dll.get_risk_mode(ctrl)), 1)
                self.assertTrue(oracles.check_u_bounds([out0.u_cmd[i] for i in range(4)]))
            finally:
                dll.destroy(ctrl)

    def test_t1_f2_04_step_output_layout_finite_and_actuator_bounds(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            self.assertGreater(c_bridge.ctypes.sizeof(c_bridge.CcmpcStepOutput), 0)
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                u_nmpc = np.array([out.u_nmpc[i] for i in range(4)], dtype=np.float64)
                x_ref = np.array([out.x_ref_next[i] for i in range(13)], dtype=np.float64)
                self.assertTrue(np.all(np.isfinite(u_cmd)))
                self.assertTrue(np.all(np.isfinite(u_nmpc)))
                self.assertTrue(np.all(np.isfinite(x_ref)))
                self.assertTrue(np.isfinite(float(out.budget_used)))
                self.assertTrue(np.isfinite(float(out.sum_actual_risk)))
                self.assertTrue(np.isfinite(float(out.fov_max_viol_m)))
                self.assertTrue(oracles.check_u_bounds(u_cmd), f"u_cmd out of bounds: {u_cmd}")
            finally:
                dll.destroy(ctrl)

    def test_t1_f2_05_get_clearance_matches_obb_corridor_oracle(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            x0_pos = np.array([0.0, -0.8, 1.25], dtype=np.float64)
            c_c, m_c = dll.get_clearance(x0_pos, 0.0)
            c_py, m_py = oracles.obb_corridor_clearance(x0_pos, 0.0)
            np.testing.assert_allclose(c_c, c_py, atol=1e-12, rtol=0.0)
            self.assertAlmostEqual(m_c, m_py, delta=1e-12)
            self.assertAlmostEqual(m_c, 0.64, delta=1e-12)

            wall_pos = np.array([1.94, 0.0, 1.25], dtype=np.float64)
            c_w, _ = dll.get_clearance(wall_pos, 0.0)
            self.assertAlmostEqual(float(c_w[21]), 0.0, delta=1e-12)

    # ------------------------------------------------------------------
    # F3: Yaw-Aware Horizon Obstacle Projection
    # ------------------------------------------------------------------
    def test_t1_f3_01_o12_45deg_clearance_and_slot_selection(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            probe = np.array([0.0, 14.5, 1.30], dtype=np.float64)
            c_c, _ = dll.get_clearance(probe, 0.0)
            c_py, _ = oracles.obb_corridor_clearance(probe, 0.0)
            self.assertAlmostEqual(float(c_c[11]), float(c_py[11]), delta=1e-12)

            ctrl = dll.create()
            try:
                x = oracles.make_state_13(probe, vel=(0.0, 0.8, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                hats = [
                    np.array([out.slot_obs_hat[s][j] for j in range(3)], dtype=np.float64)
                    for s in range(oracles.K_SLOTS)
                    if int(out.slot_active[s]) != 0
                ]
                dists_to_o12 = [float(np.linalg.norm(h - obs[11])) for h in hats]
                self.assertLess(min(dists_to_o12), 1e-3, "O12 should occupy an active slot")
            finally:
                dll.destroy(ctrl)

    def test_t1_f3_02_slot_cardinality_and_track_ids(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                active_sum = sum(1 for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0)
                self.assertEqual(active_sum, oracles.K_SLOTS)
                for s in range(oracles.K_SLOTS):
                    tid = int(out.slot_track_id[s])
                    self.assertGreaterEqual(tid, 0)
                    self.assertLessEqual(tid, oracles.N_OBS)
            finally:
                dll.destroy(ctrl)

    def test_t1_f3_03_yaw_anisotropy_o12_diagonal_vs_axis(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            o12_c = np.array([0.0, 15.85, 1.30], dtype=np.float64)
            p_diag = o12_c + np.array([0.4, 0.4, 0.0])
            p_axis = o12_c + np.array([0.4, 0.0, 0.0])
            c_diag, _ = dll.get_clearance(p_diag, 0.0)
            c_axis, _ = dll.get_clearance(p_axis, 0.0)
            self.assertGreaterEqual(abs(float(c_diag[11]) - float(c_axis[11])), 0.05)

            ctrl = dll.create()
            try:
                obs0 = oracles.obs_positions_at(0.0)
                for obs_idx, pos, expect_aniso in (
                    (11, [0.0, 14.8, 1.30], False),   # Rotated O12 (yaw=45 deg)
                    (10, [-0.03, 12.9, 1.35], True),  # Elongated O11 (sx=0.66 != sy=0.42)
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

                    matched_slots = []
                    for s in range(oracles.K_SLOTS):
                        if int(out.slot_active[s]) == 0:
                            continue
                        sa = np.array([out.slot_semi_axes[s][j] for j in range(3)], dtype=np.float64)
                        self.assertTrue(np.all(np.isfinite(sa)))
                        self.assertTrue(np.all(sa > 0.0))
                        sig = float(out.slot_sigma_w_crit[s])
                        rs = float(out.slot_r_safe_crit[s])
                        self.assertTrue(math.isfinite(sig) and sig > 0.0)
                        self.assertTrue(math.isfinite(rs) and rs > 1.0)
                        rs_expected = oracles.r_safe_from_delta(float(deltas[s]), sig)
                        self.assertLessEqual(abs(rs - rs_expected), 1e-4)
                        hat = np.array([out.slot_obs_hat[s][j] for j in range(3)], dtype=np.float64)
                        tid = int(out.slot_track_id[s])
                        if tid in (obs_idx, obs_idx + 1) and float(np.linalg.norm(hat - obs0[obs_idx])) < 1e-2:
                            matched_slots.append((s, sa))
                    self.assertGreaterEqual(len(matched_slots), 1, f"Obstacle idx {obs_idx} missing from active slots")
                    for _, sa_match in matched_slots:
                        np.testing.assert_allclose(sa_match, exp_sa, atol=1e-2, rtol=0.0)
                    if expect_aniso:
                        _, sa_target = matched_slots[0]
                        self.assertGreater(abs(float(sa_target[0]) - float(sa_target[1])), 0.05)
            finally:
                dll.destroy(ctrl)

    def test_t1_f3_04_dynamic_velocity_propagation_o5(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.25, 6.2, 1.25], vel=(0.0, 0.0, 0.0), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.reset(ctrl, x, obs0)
                out = None
                for k in range(4):
                    obs_t = oracles.obs_positions_at(k * oracles.MPC_DT)
                    out = dll.step(ctrl, x, obs_t)
                assert out is not None
                best_vx = None
                best_d = float("inf")
                obs_last = oracles.obs_positions_at(3 * oracles.MPC_DT)
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) == 0:
                        continue
                    hat = np.array([out.slot_obs_hat[s][j] for j in range(6)], dtype=np.float64)
                    d = float(np.linalg.norm(hat[:3] - obs_last[4]))
                    if d < best_d:
                        best_d = d
                        best_vx = float(hat[3])
                self.assertIsNotNone(best_vx)
                self.assertGreater(best_vx, 0.1, f"Expected positive O5 vx, got {best_vx}")
            finally:
                dll.destroy(ctrl)

    def test_t1_f3_05_sigma_w_positive_finite_all_active_slots(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) == 0:
                        continue
                    sig = float(out.slot_sigma_w_crit[s])
                    self.assertTrue(math.isfinite(sig))
                    self.assertGreater(sig, 0.0)
                    self.assertLess(sig, 2.0)
            finally:
                dll.destroy(ctrl)

    # ------------------------------------------------------------------
    # F4: Simultaneous Joint-Risk optimized Solver
    # ------------------------------------------------------------------
    def test_t1_f4_01_optimized_free_hover_budget_and_risk(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                self.assertLessEqual(float(out.budget_used), oracles.TOTAL_EPS + 1e-6)
                self.assertLessEqual(float(out.sum_actual_risk), oracles.TOTAL_EPS + 1e-4)
                self.assertEqual(int(out.is_safe), 1)
                deltas = c_bridge.get_slot_deltas(out)
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) != 0:
                        self.assertGreaterEqual(float(deltas[s]), oracles.DELTA_MIN - 1e-12)
                        self.assertLessEqual(float(deltas[s]), 0.20 + 1e-9)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
            finally:
                dll.destroy(ctrl)

    def test_t1_f4_02_optimized_close_threat_o4_allocates_nonuniform_risk(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 4.45, 1.30], vel=(0.0, 1.2, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                deltas = c_bridge.get_slot_deltas(out)
                active_d = [deltas[s] for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0]
                self.assertGreater(len(active_d), 1)
                self.assertGreater(max(active_d) - min(active_d), 1e-4)
                self.assertLessEqual(float(out.budget_used), oracles.TOTAL_EPS + 1e-6)
            finally:
                dll.destroy(ctrl)

    def test_t1_f4_03_optimized_inverse_cdf_parity(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 4.45, 1.30], vel=(0.0, 1.2, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                self.assertLessEqual(float(out.budget_used), oracles.TOTAL_EPS + 1e-6)
                self.assertGreaterEqual(float(out.budget_used), 200 * oracles.DELTA_MIN - 1e-9)
                deltas = c_bridge.get_slot_deltas(out)
                active_slots = [s for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0]
                self.assertGreater(len(active_slots), 0)
                for s in active_slots:
                    d = float(deltas[s])
                    self.assertGreaterEqual(d, oracles.DELTA_MIN - 1e-12)
                    self.assertLessEqual(d, 0.20 + 1e-9)
                    expected_r = oracles.r_safe_from_delta(d, float(out.slot_sigma_w_crit[s]))
                    self.assertAlmostEqual(float(out.slot_r_safe_crit[s]), expected_r, delta=1e-4)
            finally:
                dll.destroy(ctrl)

    def test_t1_f4_04_optimized_slot_delta_bounds(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 4.45, 1.30], vel=(0.0, 1.2, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                deltas = c_bridge.get_slot_deltas(out)
                active_d = []
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) == 0:
                        continue
                    self.assertGreaterEqual(float(deltas[s]), oracles.DELTA_MIN - 1e-12)
                    self.assertLessEqual(float(deltas[s]), 0.20 + 1e-9)
                    active_d.append(float(deltas[s]))
                self.assertGreater(max(active_d) - min(active_d), 1e-4)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
            finally:
                dll.destroy(ctrl)

    def test_t1_f4_05_optimized_dynamic_reallocation_spread_under_threat(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.25, 6.35, 1.25], vel=(0.0, 1.3, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                deltas = c_bridge.get_slot_deltas(out)
                active_d = np.array([deltas[s] for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0])
                self.assertGreater(float(np.std(active_d)), 1e-5)
            finally:
                dll.destroy(ctrl)

    # ------------------------------------------------------------------
    # F5: Collision-Free uniform Mode
    # ------------------------------------------------------------------
    def test_t1_f5_01_uniform_single_step_budget_and_zero_spread(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                self.assertAlmostEqual(float(out.budget_used), oracles.TOTAL_EPS, delta=1e-6)
                deltas = c_bridge.get_slot_deltas(out)
                active_d = np.array([deltas[s] for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0])
                self.assertLessEqual(float(np.std(active_d)), 1e-10)
            finally:
                dll.destroy(ctrl)

    def test_t1_f5_02_uniform_exact_delta_value_5e4(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                self.assertAlmostEqual(float(out.budget_used), oracles.TOTAL_EPS, delta=1e-6)
                deltas = c_bridge.get_slot_deltas(out)
                active_slots = [s for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0]
                self.assertGreater(len(active_slots), 0)
                for s in active_slots:
                    self.assertAlmostEqual(float(deltas[s]), oracles.UNIFORM_DELTA_20X10, delta=1e-10)
            finally:
                dll.destroy(ctrl)

    def test_t1_f5_03_uniform_inverse_cdf_quantile_parity(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                self.assertAlmostEqual(float(out.budget_used), oracles.TOTAL_EPS, delta=1e-6)
                active_slots = [s for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0]
                self.assertGreater(len(active_slots), 0)
                for s in active_slots:
                    expected = 1.0 + 3.2905267314919255 * float(out.slot_sigma_w_crit[s])
                    self.assertAlmostEqual(float(out.slot_r_safe_crit[s]), expected, delta=1e-4)
            finally:
                dll.destroy(ctrl)

    def test_t1_f5_04_uniform_avoidance_response_near_o4(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 4.0, 1.30], vel=(0.0, 0.9, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x, obs)
                out = dll.step(ctrl, x, obs)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                x_ref = np.array([out.x_ref_next[i] for i in range(13)], dtype=np.float64)
                self.assertEqual(int(out.is_safe), 1)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
                self.assertTrue(np.all(np.isfinite(x_ref)))
                self.assertGreater(float(np.linalg.norm(x_ref[:3] - x[:3])), 1e-4)
                self.assertLessEqual(float(out.sum_actual_risk), oracles.TOTAL_EPS + 1e-4)
                self.assertAlmostEqual(float(out.budget_used), oracles.TOTAL_EPS, delta=1e-6)
                deltas = c_bridge.get_slot_deltas(out)
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) != 0:
                        self.assertAlmostEqual(float(deltas[s]), oracles.UNIFORM_DELTA_20X10, delta=1e-10)
            finally:
                dll.destroy(ctrl)

    def test_t1_f5_05_uniform_multistep_roll_o1_o2_gate(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, 1.8, 1.30], vel=(0.0, 0.8, 0.0), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x0, obs0)
                xs, outs = _run_c_rk4_roll(dll, ctrl, x0, n_steps=20, t0=0.0)
                for k, (xk, outk) in enumerate(zip(xs, outs)):
                    self.assertEqual(int(outk.is_safe), 1, f"Unsafe at tick {k}")
                    self.assertLessEqual(float(outk.sum_actual_risk), oracles.TOTAL_EPS + 1e-4)
                    _, clr = oracles.obb_corridor_clearance(xk[:3], k * oracles.MPC_DT)
                    self.assertGreater(clr, 0.0, f"Collision at tick {k}")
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

    # ------------------------------------------------------------------
    # F6: 5-Face Body-Fixed FOV Trajectory Constraint
    # ------------------------------------------------------------------
    def test_t1_f6_01_optimized_x_ref_next_inside_5face_fov(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                x_ref = np.array([out.x_ref_next[i] for i in range(13)], dtype=np.float64)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                viol_py = oracles.fov_max_violation(x_ref[:3], x0[:3], x0[6:10])
                self.assertLessEqual(viol_py, 0.05)
                self.assertLessEqual(float(out.fov_max_viol_m), 0.05)
                self.assertGreater(float(x_ref[1]), float(x0[1]))
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                deltas = c_bridge.get_slot_deltas(out)
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) != 0:
                        self.assertGreaterEqual(float(deltas[s]), oracles.DELTA_MIN - 1e-12)
                        self.assertLessEqual(float(deltas[s]), 0.20 + 1e-9)
            finally:
                dll.destroy(ctrl)

    def test_t1_f6_02_uniform_x_ref_next_inside_5face_fov(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x0, obs0)
                out = dll.step(ctrl, x0, obs0)
                x_ref = np.array([out.x_ref_next[i] for i in range(13)], dtype=np.float64)
                u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                viol_py = oracles.fov_max_violation(x_ref[:3], x0[:3], x0[6:10])
                self.assertLessEqual(viol_py, 0.05)
                self.assertLessEqual(float(out.fov_max_viol_m), 0.05)
                self.assertGreater(float(x_ref[1]), float(x0[1]))
                self.assertTrue(oracles.check_u_bounds(u_cmd))
                self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
                self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS)
                deltas = c_bridge.get_slot_deltas(out)
                for s in range(oracles.K_SLOTS):
                    if int(out.slot_active[s]) != 0:
                        self.assertAlmostEqual(float(deltas[s]), oracles.UNIFORM_DELTA_20X10, delta=1e-10)
            finally:
                dll.destroy(ctrl)

    def test_t1_f6_03_lateral_vertical_velocity_all_5_face_residuals(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, -0.8, 1.25], vel=(1.0, 0.0, 0.8), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                for mode in (0, 1):
                    dll.set_risk_mode(ctrl, mode)
                    dll.reset(ctrl, x0, obs0)
                    out = dll.step(ctrl, x0, obs0)
                    x_ref = np.array([out.x_ref_next[i] for i in range(13)], dtype=np.float64)
                    u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                    res5 = oracles.fov_face_residuals(x_ref[:3], x0[:3], x0[6:10])
                    self.assertEqual(res5.shape, (5,))
                    for f in range(5):
                        self.assertLessEqual(float(res5[f]), 0.05, f"mode {mode} face {f} residual={res5[f]}")
                    self.assertLessEqual(float(out.fov_max_viol_m), 0.05)
                    self.assertTrue(oracles.check_u_bounds(u_cmd))
                    self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
                    self.assertGreater(float(x_ref[1]), float(x0[1]) - 1e-4)
                    self.assertGreaterEqual(
                        float(np.linalg.norm(x_ref[:3] - x0[:3])),
                        0.5 * float(np.linalg.norm(x0[3:6])) * oracles.MPC_DT,
                    )
            finally:
                dll.destroy(ctrl)

    def test_t1_f6_04_rotated_yaw_body_fixed_flu_5face_fov(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                obs0 = oracles.obs_positions_at(0.0)
                for mode in (0, 1):
                    for yaw_deg in (45.0, 135.0):
                        x0 = oracles.make_state_13([0.0, -0.8, 1.25], vel=(0.0, 0.5, 0.0), yaw_deg=yaw_deg)
                        dll.set_risk_mode(ctrl, mode)
                        dll.reset(ctrl, x0, obs0)
                        out = dll.step(ctrl, x0, obs0)
                        x_ref = np.array([out.x_ref_next[i] for i in range(13)], dtype=np.float64)
                        u_cmd = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                        res5 = oracles.fov_face_residuals(x_ref[:3], x0[:3], x0[6:10])
                        self.assertEqual(res5.shape, (5,))
                        for f in range(5):
                            self.assertLessEqual(
                                float(res5[f]), 0.05, f"mode {mode} yaw={yaw_deg} face {f} residual={res5[f]}"
                            )
                        self.assertLessEqual(float(out.fov_max_viol_m), 0.05)
                        self.assertTrue(oracles.check_u_bounds(u_cmd))
                        self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6)
                        self.assertGreaterEqual(
                            float(np.linalg.norm(x_ref[:3] - x0[:3])),
                            0.5 * float(np.linalg.norm(x0[3:6])) * oracles.MPC_DT,
                        )
            finally:
                dll.destroy(ctrl)

    def test_t1_f6_05_yaw_misaligned_start_keeps_fov_without_flip(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, -0.8, 1.25], yaw_deg=0.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x0, obs0)
                xs, outs = _run_c_rk4_roll(dll, ctrl, x0, n_steps=40, t0=0.0)
                xs_arr = np.asarray(xs, dtype=np.float64)
                v_traj = oracles.trajectory_fov_violations(xs_arr[:, :3], xs_arr[:, 6:10])
                self.assertLessEqual(float(np.max(v_traj)), 0.06, f"Closed-loop trajectory FOV viol={np.max(v_traj)}")
                for k, (xk, outk) in enumerate(zip(xs, outs)):
                    u_cmd = np.array([outk.u_cmd[i] for i in range(4)], dtype=np.float64)
                    self.assertTrue(oracles.check_u_bounds(u_cmd), f"u_cmd OOB at step {k}")
                    if k < 5:
                        self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6, f"Zero u_cmd at step {k}")
                    r_wb = oracles.quat_to_rot(xk[6:10])
                    self.assertGreaterEqual(float(r_wb[2, 2]), 0.68, f"Flipped at step {k}")
                    x_ref = np.array([outk.x_ref_next[i] for i in range(13)], dtype=np.float64)
                    viol_py = oracles.fov_max_violation(x_ref[:3], xk[:3], xk[6:10])
                    self.assertLessEqual(viol_py, 0.06, f"Python FOV oracle viol at step {k}: {viol_py}")
                    self.assertLessEqual(float(outk.fov_max_viol_m), 0.06, f"FOV viol at step {k}")
                r_wb_0 = oracles.quat_to_rot(x0[6:10])
                r_wb_end = oracles.quat_to_rot(xs[-1][6:10])
                self.assertGreater(float(np.linalg.norm(xs[-1][:3] - x0[:3])), 0.05)
                self.assertGreater(float(r_wb_end[1, 0]), float(r_wb_0[1, 0]) + 0.1)
            finally:
                dll.destroy(ctrl)

    # ------------------------------------------------------------------
    # F7: Build System & Pure-C Simulator
    # ------------------------------------------------------------------
    @unittest.skipIf(paths.skip_build_enabled(), "Skipped build step via CCMPC_E2E_SKIP_BUILD=1")
    def test_t1_f7_01_build_bat_produces_all_targets(self) -> None:
        res = cli_runner.run_build_bat(timeout_s=120.0)
        self.assertEqual(res.returncode, 0, f"Build failed:\n{res.stdout}\n{res.stderr}")
        for stem in ("ccmpc_sim_optimized", "ccmpc_sim_uniform", "ccmpc_sim"):
            self.assertTrue(paths.resolve_sim_exe(stem).exists(), f"Missing target {stem}")
        self.assertTrue(paths.resolve_shared_lib().exists(), f"Missing shared library {paths.resolve_shared_lib()}")

    def test_t1_f7_02_pure_c_optimized_exe_full_flight_csv(self) -> None:
        exe = paths.resolve_sim_exe("ccmpc_sim_optimized")
        self.assertTrue(exe.exists(), f"Missing {exe}")
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "opt.csv"
            res = cli_runner.run_pure_c_sim("ccmpc_sim_optimized", "optimized", out_csv)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = telemetry.load_csv_telemetry(out_csv)
            self.assertEqual(telemetry.validate_optimized_risk_csv(data), [])
            self.assertEqual(
                telemetry.validate_closed_loop_flight_csv(
                    data, mode="optimized", expected_rows=oracles.N_SIM_STEPS
                ),
                [],
            )
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def test_t1_f7_03_pure_c_uniform_exe_full_flight_csv(self) -> None:
        exe = paths.resolve_sim_exe("ccmpc_sim_uniform")
        self.assertTrue(exe.exists(), f"Missing {exe}")
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "uni.csv"
            res = cli_runner.run_pure_c_sim("ccmpc_sim_uniform", "uniform", out_csv)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = telemetry.load_csv_telemetry(out_csv)
            self.assertEqual(telemetry.validate_uniform_risk_csv(data), [])
            self.assertEqual(
                telemetry.validate_closed_loop_flight_csv(
                    data, mode="uniform", expected_rows=oracles.N_SIM_STEPS
                ),
                [],
            )
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def test_t1_f7_04_run_c_sim_bat_runs_both_modes_isolated(self) -> None:
        self.assertTrue(paths.resolve_sim_exe("ccmpc_sim_optimized").exists(), "Missing ccmpc_sim_optimized")
        self.assertTrue(paths.resolve_sim_exe("ccmpc_sim_uniform").exists(), "Missing ccmpc_sim_uniform")
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_opt = Path(tmp) / "bat_opt.csv"
            tmp_uni = Path(tmp) / "bat_uni.csv"
            res_opt = cli_runner.run_c_sim_bat(["--no-pause", "--mode", "optimized", "--out", str(tmp_opt)])
            res_uni = cli_runner.run_c_sim_bat(["--no-pause", "--mode", "uniform", "--out", str(tmp_uni)])
            self.assertEqual(res_opt.returncode, 0, res_opt.stderr)
            self.assertEqual(res_uni.returncode, 0, res_uni.stderr)
            d_opt = telemetry.load_csv_telemetry(tmp_opt)
            d_uni = telemetry.load_csv_telemetry(tmp_uni)
            self.assertEqual(telemetry.validate_optimized_risk_csv(d_opt), [])
            self.assertEqual(
                telemetry.validate_closed_loop_flight_csv(d_opt, mode="optimized", expected_rows=oracles.N_SIM_STEPS),
                [],
            )
            self.assertEqual(telemetry.validate_uniform_risk_csv(d_uni), [])
            self.assertEqual(
                telemetry.validate_closed_loop_flight_csv(d_uni, mode="uniform", expected_rows=oracles.N_SIM_STEPS),
                [],
            )
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def test_t1_f7_05_dll_exports_all_public_symbols(self) -> None:
        expected_syms = (
            "ccmpc_now_ms",
            "ccmpc_create",
            "ccmpc_destroy",
            "ccmpc_set_risk_mode",
            "ccmpc_get_risk_mode",
            "ccmpc_reset",
            "ccmpc_step",
            "ccmpc_get_obs_pos",
            "ccmpc_get_obs_specs",
            "ccmpc_get_clearance",
        )
        with c_bridge.CcmpcDll() as dll:
            self.assertIsNotNone(dll.lib)
            for sym in expected_syms:
                self.assertTrue(hasattr(dll.lib, sym), f"Missing exported symbol {sym}")

    # ------------------------------------------------------------------
    # F8: MuJoCo 3D Bridge & .bat Runners
    # ------------------------------------------------------------------
    def test_t1_f8_01_mujoco_headless_optimized_2s(self) -> None:
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "mj_opt.csv"
            res = cli_runner.run_mujoco_bridge(mode="optimized", duration_s=2.0, headless=True, csv_path=csv_p)
            self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")
            data = telemetry.load_csv_telemetry(csv_p)
            self.assertEqual(telemetry.validate_csv_schema(data, expected_rows=41), [])
            self.assertEqual(telemetry.validate_known_obstacles_csv(data), [])
            self.assertEqual(telemetry.validate_boole_budget_csv(data), [])
            self.assertGreater(telemetry.compute_true_min_clearance(data), 0.0)
            self.assertLessEqual(data.max_fov_viol, 0.05)
            self.assertTrue(bool(np.all(data.arrays["delta_min_step1"] >= oracles.DELTA_MIN - 1e-12)))
            self.assertTrue(bool(np.all(data.arrays["delta_max_step1"] <= 0.20 + 1e-9)))
            self.assertGreaterEqual(data.mean_budget_used, 200 * oracles.DELTA_MIN - 1e-9)
            self.assertGreater(float(np.linalg.norm(data.positions[-1] - data.positions[0])), 0.1)
            self.assertTrue(
                float(np.max(data.delta_spread)) > 1e-4 or data.mean_budget_used < 0.099,
                f"Optimized mode indistinguishable from uniform: max_spread={np.max(data.delta_spread)}, mean_bgt={data.mean_budget_used}",
            )
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def test_t1_f8_02_mujoco_headless_uniform_2s(self) -> None:
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "mj_uni.csv"
            res = cli_runner.run_mujoco_bridge(mode="uniform", duration_s=2.0, headless=True, csv_path=csv_p)
            self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")
            data = telemetry.load_csv_telemetry(csv_p)
            self.assertEqual(telemetry.validate_csv_schema(data, expected_rows=41), [])
            self.assertEqual(telemetry.validate_known_obstacles_csv(data), [])
            self.assertEqual(telemetry.validate_uniform_risk_csv(data), [])
            self.assertEqual(telemetry.validate_boole_budget_csv(data), [])
            self.assertGreater(telemetry.compute_true_min_clearance(data), 0.0)
            self.assertLessEqual(data.max_fov_viol, 0.05)
            self.assertGreater(float(np.linalg.norm(data.positions[-1] - data.positions[0])), 0.1)
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def test_t1_f8_03_mujoco_headless_both_2s(self) -> None:
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            csv_opt = Path(tmp) / "mj_both_opt.csv"
            csv_uni = Path(tmp) / "mj_both_uni.csv"
            res = cli_runner.run_mujoco_bridge(
                mode="both",
                duration_s=2.0,
                headless=True,
                csv_optimized=csv_opt,
                csv_uniform=csv_uni,
            )
            self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")
            d_opt = telemetry.load_csv_telemetry(csv_opt)
            d_uni = telemetry.load_csv_telemetry(csv_uni)
            self.assertEqual(telemetry.validate_csv_schema(d_opt, expected_rows=41), [])
            self.assertEqual(telemetry.validate_csv_schema(d_uni, expected_rows=41), [])
            self.assertEqual(telemetry.validate_known_obstacles_csv(d_opt), [])
            self.assertEqual(telemetry.validate_known_obstacles_csv(d_uni), [])
            self.assertEqual(telemetry.validate_boole_budget_csv(d_opt), [])
            self.assertEqual(telemetry.validate_boole_budget_csv(d_uni), [])
            self.assertGreater(telemetry.compute_true_min_clearance(d_opt), 0.0)
            self.assertGreater(telemetry.compute_true_min_clearance(d_uni), 0.0)
            for d in (d_opt, d_uni):
                self.assertLessEqual(d.max_fov_viol, 0.05)
                self.assertTrue(bool(np.all(d.arrays["delta_min_step1"] >= oracles.DELTA_MIN - 1e-12)))
                self.assertTrue(bool(np.all(d.arrays["delta_max_step1"] <= 0.20 + 1e-9)))
                self.assertGreaterEqual(d.mean_budget_used, 200 * oracles.DELTA_MIN - 1e-9)
                self.assertGreater(float(np.linalg.norm(d.positions[-1] - d.positions[0])), 0.1)
            self.assertEqual(telemetry.validate_uniform_risk_csv(d_uni), [])
            self.assertTrue(
                float(np.max(d_opt.delta_spread)) > 1e-4 or d_opt.mean_budget_used < 0.099,
                f"Optimized branch indistinguishable from uniform: max_spread={np.max(d_opt.delta_spread)}, mean_bgt={d_opt.mean_budget_used}",
            )
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def test_t1_f8_04_mujoco_bat_wrappers_optimized_and_uniform(self) -> None:
        opt_bat = paths.resolve_launcher_script("run_c_mujoco_3d_optimized")
        uni_bat = paths.resolve_launcher_script("run_c_mujoco_3d_uniform")
        self.assertTrue(opt_bat.exists(), f"Missing {opt_bat}")
        self.assertTrue(uni_bat.exists(), f"Missing {uni_bat}")
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            c_opt = Path(tmp) / "bat_mj_opt.csv"
            c_uni = Path(tmp) / "bat_mj_uni.csv"
            r_opt = cli_runner.run_mujoco_bat(
                "run_c_mujoco_3d_optimized.bat",
                ["--headless", "--duration", "1.0", "--csv", str(c_opt)],
            )
            r_uni = cli_runner.run_mujoco_bat(
                "run_c_mujoco_3d_uniform.bat",
                ["--headless", "--duration", "1.0", "--csv", str(c_uni)],
            )
            self.assertEqual(r_opt.returncode, 0, f"{r_opt.stdout}\n{r_opt.stderr}")
            self.assertEqual(r_uni.returncode, 0, f"{r_uni.stdout}\n{r_uni.stderr}")
            d_opt = telemetry.load_csv_telemetry(c_opt)
            d_uni = telemetry.load_csv_telemetry(c_uni)
            for d in (d_opt, d_uni):
                self.assertEqual(telemetry.validate_csv_schema(d, expected_rows=21), [])
                self.assertEqual(telemetry.validate_known_obstacles_csv(d), [])
                self.assertEqual(telemetry.validate_boole_budget_csv(d), [])
                self.assertGreater(telemetry.compute_true_min_clearance(d), 0.0)
                self.assertLessEqual(d.max_fov_viol, 0.05)
                self.assertGreater(float(np.linalg.norm(d.positions[-1] - d.positions[0])), 0.05)
            self.assertEqual(telemetry.validate_uniform_risk_csv(d_uni), [])
            self.assertTrue(bool(np.all(d_opt.arrays["delta_min_step1"] >= oracles.DELTA_MIN - 1e-12)))
            self.assertTrue(bool(np.all(d_opt.arrays["delta_max_step1"] <= 0.20 + 1e-9)))
            self.assertGreaterEqual(d_opt.mean_budget_used, 200 * oracles.DELTA_MIN - 1e-9)
            self.assertTrue(
                float(np.max(d_opt.delta_spread)) > 1e-4 or d_opt.mean_budget_used < 0.099,
                f"Optimized bat indistinguishable from uniform: max_spread={np.max(d_opt.delta_spread)}, mean_bgt={d_opt.mean_budget_used}",
            )
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def test_t1_f8_05_mujoco_plant_obstacle_parity_vs_c_dll(self) -> None:
        paths.ensure_project_root_on_sys_path()
        from simulation.interfaces.desktop.viewer import load_native_mujoco_config
        from simulation.infrastructure.mujoco.plant import MuJoCoPlant

        cfg = load_native_mujoco_config(paths.DEFAULT_CONFIG_PATH)
        fov_opts = cfg.fov_pipeline.fov_options
        plant = MuJoCoPlant(
            x0_vals=cfg.start,
            goal_pos=cfg.goal_position,
            obstacles=cfg.obstacles,
            mj_dt=0.002,
            corridor_options=cfg.fov_pipeline.corridor_options,
            fpv_vfov_deg=float(fov_opts.vfov_deg),
            include_ghost_drone=False,
        )
        t_peak_o5 = oracles.DYNAMIC_PEAK_TIMES["O5"][1]
        with c_bridge.CcmpcDll() as dll:
            for t in (0.0, t_peak_o5):
                plant.sync_kinematics_at(t)
                c_pos = dll.get_obs_pos(t)
                for idx, mocap_id in plant.dynamic_mocap_ids.items():
                    np.testing.assert_allclose(plant.data.mocap_pos[mocap_id], c_pos[idx], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
