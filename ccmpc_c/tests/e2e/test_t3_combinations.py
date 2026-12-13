"""Tier 3: 12 pairwise cross-feature integration tests (T3-01..T3-12)."""
from __future__ import annotations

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
) -> tuple[np.ndarray, list[c_bridge.CcmpcStepOutput]]:
    x = x0.copy()
    xs = np.empty((n_steps, oracles.NX), dtype=np.float64)
    outs: list[c_bridge.CcmpcStepOutput] = []
    substeps = int(round(oracles.MPC_DT / oracles.PLANT_DT))
    for k in range(n_steps):
        t = t0 + k * oracles.MPC_DT
        obs = oracles.obs_positions_at(t)
        out = dll.step(ctrl, x, obs, dt_plant=oracles.MPC_DT)
        xs[k] = x
        outs.append(out)
        u = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
        for _ in range(substeps):
            x = oracles.quad_rk4_step(x, u, oracles.PLANT_DT)
    return xs, outs


@unittest.skipUnless(paths.tier_enabled("t3"), "T3 disabled by CCMPC_E2E_TIERS")
class TestT3Combinations(unittest.TestCase):
    def test_t3_01_f1_f2_known_obs_no_voxels_in_both_modes(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.x0_13_default()
                obs0 = oracles.obs_positions_at(0.0)
                for mode in (0, 1):
                    dll.set_risk_mode(ctrl, mode)
                    dll.reset(ctrl, x0, obs0)
                    out = dll.step(ctrl, x0, obs0)
                    self.assertEqual(int(out.n_tracks_total), oracles.N_OBS)
                    self.assertEqual(c_bridge.get_n_voxels(out), 0)
                    for i in range(oracles.N_OBS):
                        self.assertAlmostEqual(float(out.scene_seen_mask[i]), 1.0, delta=1e-12)
            finally:
                dll.destroy(ctrl)

    def test_t3_02_f1_f3_dynamic_and_yawed_obstacles_in_top10_slots(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                t_check = 0.75
                obs_t = oracles.obs_positions_at(t_check)
                # Position near O12 (yaw=45 deg) and O15 (dynamic)
                x = oracles.make_state_13([0.0, 16.5, 1.30], vel=(0.0, 0.8, 0.0), yaw_deg=90.0)
                dll.reset(ctrl, x, obs_t)
                out = dll.step(ctrl, x, obs_t)
                hats = [
                    np.array([out.slot_obs_hat[s][j] for j in range(3)], dtype=np.float64)
                    for s in range(oracles.K_SLOTS)
                    if int(out.slot_active[s]) != 0
                ]
                self.assertLess(min(float(np.linalg.norm(h - obs_t[11])) for h in hats), 1e-4)
                self.assertLess(min(float(np.linalg.norm(h - obs_t[14])) for h in hats), 1e-4)
            finally:
                dll.destroy(ctrl)

    def test_t3_03_f2_f4_switch_uniform_to_optimized_mid_corridor(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x = oracles.make_state_13([0.0, 4.45, 1.30], vel=(0.0, 1.2, 0.0), yaw_deg=90.0)
                obs = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x, obs)
                out_uni = dll.step(ctrl, x, obs)
                d_uni = c_bridge.get_slot_deltas(out_uni)
                act_u = [d_uni[s] for s in range(oracles.K_SLOTS) if int(out_uni.slot_active[s]) != 0]
                self.assertLessEqual(max(act_u) - min(act_u), 1e-10)

                dll.set_risk_mode(ctrl, 0)
                out_opt = dll.step(ctrl, x, obs)
                self.assertEqual(c_bridge.get_risk_mode(out_opt, fallback=dll.get_risk_mode(ctrl)), 0)
                self.assertLessEqual(float(out_opt.budget_used), oracles.TOTAL_EPS + 1e-6)
                d_opt = c_bridge.get_slot_deltas(out_opt)
                act_o = [d_opt[s] for s in range(oracles.K_SLOTS) if int(out_opt.slot_active[s]) != 0]
                self.assertGreater(max(act_o) - min(act_o), 1e-4)
            finally:
                dll.destroy(ctrl)

    def test_t3_04_f3_f4_optimized_navigates_yawed_o12(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, 14.3, 1.30], vel=(0.0, 0.9, 0.0), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x0, obs0)
                xs, outs = _run_c_rk4_roll(dll, ctrl, x0, n_steps=45)
                min_clr = float("inf")
                all_d: list[float] = []
                for k, (xk, outk) in enumerate(zip(xs, outs)):
                    _, clr = oracles.obb_corridor_clearance(xk[:3], k * oracles.MPC_DT)
                    min_clr = min(min_clr, clr)
                    self.assertEqual(int(outk.is_safe), 1, f"Unsafe at tick {k}")
                    self.assertEqual(int(outk.n_slots_used), oracles.K_SLOTS, f"Unexpected n_slots_used at tick {k}")
                    self.assertLessEqual(float(outk.sum_actual_risk), oracles.TOTAL_EPS + 1e-4)
                    self.assertLessEqual(float(outk.budget_used), oracles.TOTAL_EPS + 1e-6)
                    self.assertGreaterEqual(float(outk.budget_used), 200 * oracles.DELTA_MIN - 1e-9)
                    u_cmd = np.array([outk.u_cmd[i] for i in range(4)], dtype=np.float64)
                    self.assertTrue(oracles.check_u_bounds(u_cmd), f"u_cmd OOB at tick {k}")
                    if k < 5:
                        self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6, f"Zero u_cmd at tick {k}")
                    deltas = c_bridge.get_slot_deltas(outk)
                    act_d = [float(deltas[s]) for s in range(oracles.K_SLOTS) if int(outk.slot_active[s]) != 0]
                    self.assertGreater(len(act_d), 0, f"No active slots at tick {k}")
                    for d in act_d:
                        self.assertGreaterEqual(d, oracles.DELTA_MIN - 1e-12)
                        self.assertLessEqual(d, 0.20 + 1e-9)
                    all_d.extend(act_d)
                self.assertGreater(min_clr, 0.0)
                self.assertGreater(float(xs[-1, 1]), 16.0)
                mean_budget = float(np.mean([float(o.budget_used) for o in outs]))
                self.assertTrue(
                    (max(all_d) - min(all_d)) > 1e-4 or mean_budget < 0.099,
                    f"Optimized O12 rollout indistinguishable from uniform: spread={max(all_d) - min(all_d)}, mean_budget={mean_budget}",
                )
            finally:
                dll.destroy(ctrl)

    def test_t3_05_f3_f5_uniform_navigates_yawed_o12(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, 14.3, 1.30], vel=(0.0, 0.9, 0.0), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x0, obs0)
                xs, outs = _run_c_rk4_roll(dll, ctrl, x0, n_steps=45)
                min_clr = float("inf")
                for k, (xk, outk) in enumerate(zip(xs, outs)):
                    _, clr = oracles.obb_corridor_clearance(xk[:3], k * oracles.MPC_DT)
                    min_clr = min(min_clr, clr)
                    self.assertEqual(int(outk.is_safe), 1, f"Unsafe at tick {k}")
                    self.assertEqual(int(outk.n_slots_used), oracles.K_SLOTS, f"Unexpected n_slots_used at tick {k}")
                    self.assertAlmostEqual(float(outk.budget_used), oracles.TOTAL_EPS, delta=1e-6)
                    u_cmd = np.array([outk.u_cmd[i] for i in range(4)], dtype=np.float64)
                    self.assertTrue(oracles.check_u_bounds(u_cmd), f"u_cmd OOB at tick {k}")
                    if k < 5:
                        self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6, f"Zero u_cmd at tick {k}")
                    deltas = c_bridge.get_slot_deltas(outk)
                    act_d = [float(deltas[s]) for s in range(oracles.K_SLOTS) if int(outk.slot_active[s]) != 0]
                    self.assertGreater(len(act_d), 0, f"No active slots at tick {k}")
                    for d in act_d:
                        self.assertAlmostEqual(d, oracles.UNIFORM_DELTA_20X10, delta=1e-10)
                self.assertGreater(min_clr, 0.0)
                self.assertGreater(float(xs[-1, 1]), 16.0)
            finally:
                dll.destroy(ctrl)

    def test_t3_06_f4_f6_optimized_dodges_o4_o5_within_5face_fov(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, 4.0, 1.25], vel=(0.0, 0.9, 0.0), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 0)
                dll.reset(ctrl, x0, obs0)
                xs, outs = _run_c_rk4_roll(dll, ctrl, x0, n_steps=70)
                v_traj = oracles.trajectory_fov_violations(xs[:, :3], xs[:, 6:10])
                self.assertLessEqual(float(np.max(v_traj)), 0.05)
                self.assertLessEqual(max(float(o.fov_max_viol_m) for o in outs), 0.05)
                self.assertLessEqual(max(float(o.budget_used) for o in outs), oracles.TOTAL_EPS + 1e-6)
                for k, (xk, outk) in enumerate(zip(xs, outs)):
                    _, clr = oracles.obb_corridor_clearance(xk[:3], k * oracles.MPC_DT)
                    self.assertGreater(clr, 0.0, f"Collision at tick {k}: clr={clr}")
                    self.assertEqual(int(outk.is_safe), 1, f"Unsafe at tick {k}")
                    u_cmd = np.array([outk.u_cmd[i] for i in range(4)], dtype=np.float64)
                    self.assertTrue(oracles.check_u_bounds(u_cmd), f"u_cmd OOB at tick {k}")
                    if k < 5:
                        self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6, f"Zero u_cmd at tick {k}")
                self.assertGreater(float(xs[-1, 1]), 5.5)
                all_active_d = [
                    float(c_bridge.get_slot_deltas(o)[s])
                    for o in outs
                    for s in range(oracles.K_SLOTS)
                    if int(o.slot_active[s]) != 0
                ]
                self.assertGreater(len(all_active_d), 0)
                self.assertGreaterEqual(min(all_active_d), oracles.DELTA_MIN - 1e-12)
                self.assertLessEqual(max(all_active_d), 0.20 + 1e-9)
                self.assertGreater(max(all_active_d), oracles.UNIFORM_DELTA_20X10)
            finally:
                dll.destroy(ctrl)

    def test_t3_07_f5_f6_uniform_dodges_o4_o5_within_5face_fov(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            ctrl = dll.create()
            try:
                x0 = oracles.make_state_13([0.0, 4.0, 1.25], vel=(0.0, 0.9, 0.0), yaw_deg=90.0)
                obs0 = oracles.obs_positions_at(0.0)
                dll.set_risk_mode(ctrl, 1)
                dll.reset(ctrl, x0, obs0)
                xs, outs = _run_c_rk4_roll(dll, ctrl, x0, n_steps=70)
                v_traj = oracles.trajectory_fov_violations(xs[:, :3], xs[:, 6:10])
                self.assertLessEqual(float(np.max(v_traj)), 0.05)
                self.assertLessEqual(max(float(o.fov_max_viol_m) for o in outs), 0.05)
                for k, (xk, outk) in enumerate(zip(xs, outs)):
                    _, clr = oracles.obb_corridor_clearance(xk[:3], k * oracles.MPC_DT)
                    self.assertGreater(clr, 0.0, f"Collision at tick {k}: clr={clr}")
                    self.assertEqual(int(outk.is_safe), 1, f"Unsafe at tick {k}")
                    self.assertEqual(int(outk.n_slots_used), oracles.K_SLOTS, f"Unexpected n_slots_used at tick {k}")
                    self.assertAlmostEqual(
                        float(outk.budget_used), oracles.TOTAL_EPS, delta=1e-6, msg=f"Uniform budget mismatch at tick {k}"
                    )
                    u_cmd = np.array([outk.u_cmd[i] for i in range(4)], dtype=np.float64)
                    self.assertTrue(oracles.check_u_bounds(u_cmd), f"u_cmd OOB at tick {k}")
                    if k < 5:
                        self.assertGreater(float(np.linalg.norm(u_cmd)), 1e-6, f"Zero u_cmd at tick {k}")
                    deltas = c_bridge.get_slot_deltas(outk)
                    act_d = np.array(
                        [float(deltas[s]) for s in range(oracles.K_SLOTS) if int(outk.slot_active[s]) != 0],
                        dtype=np.float64,
                    )
                    self.assertGreater(act_d.size, 0, f"No active slots at tick {k}")
                    for d in act_d:
                        self.assertAlmostEqual(float(d), oracles.UNIFORM_DELTA_20X10, delta=1e-10)
                    self.assertLessEqual(float(np.std(act_d)), 1e-10)
                self.assertGreater(float(xs[-1, 1]), 5.5)
            finally:
                dll.destroy(ctrl)

    def test_t3_08_f4_f5_head_to_head_optimized_vs_uniform_20s(self) -> None:
        with c_bridge.CcmpcDll() as dll:
            x0 = oracles.x0_13_default()
            obs0 = oracles.obs_positions_at(0.0)
            n_steps = 401  # 20.0 s

            c_opt = dll.create()
            c_uni = dll.create()
            try:
                dll.set_risk_mode(c_opt, 0)
                dll.reset(c_opt, x0, obs0)
                xs_opt, outs_opt = _run_c_rk4_roll(dll, c_opt, x0, n_steps=n_steps)

                dll.set_risk_mode(c_uni, 1)
                dll.reset(c_uni, x0, obs0)
                xs_uni, outs_uni = _run_c_rk4_roll(dll, c_uni, x0, n_steps=n_steps)

                for mode_name, xs_m, outs_m in (("optimized", xs_opt, outs_opt), ("uniform", xs_uni, outs_uni)):
                    self.assertGreater(float(xs_m[-1, 1]), 2.0, f"{mode_name} made insufficient progress")
                    for k, (xk, outk) in enumerate(zip(xs_m, outs_m)):
                        _, clr = oracles.obb_corridor_clearance(xk[:3], k * oracles.MPC_DT)
                        self.assertGreater(clr, 0.0, f"{mode_name} collision at tick {k}: clr={clr}")
                        self.assertLessEqual(float(outk.fov_max_viol_m), 0.05, f"{mode_name} FOV viol at tick {k}")
                        self.assertLessEqual(
                            float(outk.budget_used), oracles.TOTAL_EPS + 1e-6, f"{mode_name} budget at tick {k}"
                        )
                        u_cmd = np.array([outk.u_cmd[i] for i in range(4)], dtype=np.float64)
                        self.assertTrue(oracles.check_u_bounds(u_cmd), f"{mode_name} u_cmd OOB at tick {k}")
                        if k < 5:
                            self.assertGreater(
                                float(np.linalg.norm(u_cmd)), 1e-6, f"{mode_name} zero u_cmd at tick {k}"
                            )

                opt_d = [
                    float(c_bridge.get_slot_deltas(o)[s])
                    for o in outs_opt
                    for s in range(oracles.K_SLOTS)
                    if int(o.slot_active[s]) != 0
                ]
                uni_d = [
                    float(c_bridge.get_slot_deltas(o)[s])
                    for o in outs_uni
                    for s in range(oracles.K_SLOTS)
                    if int(o.slot_active[s]) != 0
                ]
                self.assertGreater(len(opt_d), 0)
                self.assertGreater(len(uni_d), 0)
                self.assertGreaterEqual(min(opt_d), oracles.DELTA_MIN - 1e-12)
                self.assertLessEqual(max(opt_d), 0.20 + 1e-9)
                for d in uni_d:
                    self.assertAlmostEqual(d, oracles.UNIFORM_DELTA_20X10, delta=1e-10)

                opt_mean_bgt = float(np.mean([float(o.budget_used) for o in outs_opt]))
                uni_mean_bgt = float(np.mean([float(o.budget_used) for o in outs_uni]))

                self.assertGreater(max(opt_d) - min(opt_d), 1e-4)
                self.assertLess(opt_mean_bgt, 0.099)
                self.assertLessEqual(max(uni_d) - min(uni_d), 1e-10)
                self.assertAlmostEqual(uni_mean_bgt, oracles.TOTAL_EPS, delta=1e-6)
            finally:
                dll.destroy(c_opt)
                dll.destroy(c_uni)

    def test_t3_09_f2_f7_exe_vs_dll_trajectory_parity_5s(self) -> None:
        exe_opt = paths.BUILD_DIR / "ccmpc_sim_optimized.exe"
        exe_uni = paths.BUILD_DIR / "ccmpc_sim_uniform.exe"
        self.assertTrue(exe_opt.exists(), f"Missing {exe_opt}")
        self.assertTrue(exe_uni.exists(), f"Missing {exe_uni}")

        with tempfile.TemporaryDirectory() as tmp:
            p_opt = Path(tmp) / "exe_opt.csv"
            p_uni = Path(tmp) / "exe_uni.csv"
            r1 = cli_runner.run_pure_c_sim("ccmpc_sim_optimized.exe", "optimized", p_opt)
            r2 = cli_runner.run_pure_c_sim("ccmpc_sim_uniform.exe", "uniform", p_uni)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            d_opt = telemetry.load_csv_telemetry(p_opt)
            d_uni = telemetry.load_csv_telemetry(p_uni)

        n_check = 101  # t = 0..5.0 s
        with c_bridge.CcmpcDll() as dll:
            x0 = oracles.x0_13_default()
            obs0 = oracles.obs_positions_at(0.0)
            for mode, exe_data in ((0, d_opt), (1, d_uni)):
                ctrl = dll.create()
                try:
                    dll.set_risk_mode(ctrl, mode)
                    dll.reset(ctrl, x0, obs0)
                    xs, _ = _run_c_rk4_roll(dll, ctrl, x0, n_steps=n_check)
                    max_dp = float(np.max(np.abs(xs[:, :3] - exe_data.positions[:n_check])))
                    self.assertLessEqual(max_dp, 1e-4, f"Mode {mode} DLL vs EXE pos diff={max_dp}")
                    self.assertGreater(
                        float(np.linalg.norm(xs[-1, :3] - x0[:3])),
                        0.5,
                        f"Mode {mode} trivial zero-motion parity",
                    )
                finally:
                    dll.destroy(ctrl)

    def test_t3_10_f1_f8_mujoco_5s_known_obstacles_and_zero_voxels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "mj_5s.csv"
            res = cli_runner.run_mujoco_bridge(mode="optimized", duration_s=5.0, headless=True, csv_path=csv_p)
            self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")
            data = telemetry.load_csv_telemetry(csv_p)
            self.assertEqual(telemetry.validate_csv_schema(data, expected_rows=101), [])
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
                f"Optimized 5s run indistinguishable from uniform: max_spread={np.max(data.delta_spread)}, mean_bgt={data.mean_budget_used}",
            )

    def test_t3_11_f6_f8_mujoco_15s_consecutive_pose_5face_fov_both_modes(self) -> None:
        paths.ensure_project_root_on_sys_path()
        from simulation.interfaces.desktop.viewer import load_native_mujoco_config
        from simulation.infrastructure.mujoco.plant import MuJoCoPlant

        cfg = load_native_mujoco_config(paths.DEFAULT_CONFIG_PATH)
        fov_opts = cfg.fov_pipeline.fov_options
        n_steps = 301  # 15.0 s
        substeps = 25

        with c_bridge.CcmpcDll() as dll:
            for mode_id in (0, 1):
                plant = MuJoCoPlant(
                    x0_vals=cfg.start,
                    goal_pos=cfg.goal_position,
                    obstacles=cfg.obstacles,
                    mj_dt=0.002,
                    corridor_options=cfg.fov_pipeline.corridor_options,
                    fpv_vfov_deg=float(fov_opts.vfov_deg),
                    include_ghost_drone=False,
                )
                ctrl = dll.create()
                try:
                    x0 = plant.get_state_13().reshape(-1).astype(np.float64)
                    obs0 = oracles.obs_positions_at(0.0)
                    dll.set_risk_mode(ctrl, mode_id)
                    dll.reset(ctrl, x0, obs0)
                    pos_hist = np.empty((n_steps, 3), dtype=np.float64)
                    quat_hist = np.empty((n_steps, 4), dtype=np.float64)
                    max_out_fov = 0.0
                    for k in range(n_steps):
                        t = k * oracles.MPC_DT
                        xk = np.ascontiguousarray(plant.get_state_13().reshape(-1), dtype=np.float64)
                        pos_hist[k] = xk[:3]
                        quat_hist[k] = xk[6:10]
                        _, clr = oracles.obb_corridor_clearance(pos_hist[k], t)
                        self.assertGreater(clr, 0.0, f"mode {mode_id} OBB collision at tick {k}: clr={clr}")
                        obs_t = dll.get_obs_pos(t)
                        out = dll.step(ctrl, xk, obs_t, dt_plant=oracles.MPC_DT)
                        max_out_fov = max(max_out_fov, float(out.fov_max_viol_m))
                        self.assertLessEqual(
                            float(out.budget_used), oracles.TOTAL_EPS + 1e-6, f"mode {mode_id} budget at tick {k}"
                        )
                        self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS, f"mode {mode_id} slots at tick {k}")
                        deltas = c_bridge.get_slot_deltas(out)
                        act_d = [float(deltas[s]) for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0]
                        self.assertGreater(len(act_d), 0, f"mode {mode_id} no active slots at tick {k}")
                        if mode_id == 1:
                            self.assertAlmostEqual(float(out.budget_used), oracles.TOTAL_EPS, delta=1e-6)
                            for d in act_d:
                                self.assertAlmostEqual(d, oracles.UNIFORM_DELTA_20X10, delta=1e-10)
                        else:
                            for d in act_d:
                                self.assertGreaterEqual(d, oracles.DELTA_MIN - 1e-12)
                                self.assertLessEqual(d, 0.20 + 1e-9)
                        u = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                        self.assertTrue(oracles.check_u_bounds(u), f"mode {mode_id} u_cmd OOB at tick {k}")
                        if k < 5:
                            self.assertGreater(float(np.linalg.norm(u)), 1e-6, f"mode {mode_id} zero u_cmd at tick {k}")
                        if k < n_steps - 1:
                            plant.apply_control_and_step(u, n_substeps=substeps, time_s=t)
                            self.assertFalse(plant.check_collision(), f"mode {mode_id} MuJoCo collision at tick {k}")
                    v_traj = oracles.trajectory_fov_violations(pos_hist, quat_hist)
                    self.assertLessEqual(float(np.max(v_traj)), 0.05, f"mode {mode_id} traj FOV viol")
                    self.assertLessEqual(max_out_fov, 0.05, f"mode {mode_id} out FOV viol")
                    self.assertGreater(
                        float(pos_hist[-1, 1]),
                        float(pos_hist[0, 1]) + 1.0,
                        f"mode {mode_id} insufficient forward progress",
                    )
                finally:
                    dll.destroy(ctrl)

    def test_t3_12_f7_f8_bat_runners_csv_schema_and_mode_parity(self) -> None:
        self.assertTrue((paths.BUILD_DIR / "ccmpc_sim_optimized.exe").exists(), "Missing ccmpc_sim_optimized.exe")
        self.assertTrue((paths.BUILD_DIR / "ccmpc_sim_uniform.exe").exists(), "Missing ccmpc_sim_uniform.exe")
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            c_opt = Path(tmp) / "c_opt.csv"
            c_uni = Path(tmp) / "c_uni.csv"
            m_opt = Path(tmp) / "m_opt.csv"
            m_uni = Path(tmp) / "m_uni.csv"

            rc_o = cli_runner.run_c_sim_bat(["--no-pause", "--mode", "optimized", "--out", str(c_opt)])
            rc_u = cli_runner.run_c_sim_bat(["--no-pause", "--mode", "uniform", "--out", str(c_uni)])
            rm_b = cli_runner.run_mujoco_bat(
                "run_c_mujoco_3d.bat",
                [
                    "--headless",
                    "--duration",
                    "10.0",
                    "--mode",
                    "both",
                    "--csv-optimized",
                    str(m_opt),
                    "--csv-uniform",
                    str(m_uni),
                ],
            )
            self.assertEqual(rc_o.returncode, 0, rc_o.stderr)
            self.assertEqual(rc_u.returncode, 0, rc_u.stderr)
            self.assertEqual(rm_b.returncode, 0, f"{rm_b.stdout}\n{rm_b.stderr}")

            for p, exp_rows, mode_name in (
                (c_opt, oracles.N_SIM_STEPS, "optimized"),
                (c_uni, oracles.N_SIM_STEPS, "uniform"),
                (m_opt, 201, "optimized"),
                (m_uni, 201, "uniform"),
            ):
                data = telemetry.load_csv_telemetry(p)
                self.assertEqual(telemetry.validate_csv_schema(data, expected_rows=exp_rows), [])
                self.assertEqual(telemetry.validate_known_obstacles_csv(data), [])
                self.assertGreater(telemetry.compute_true_min_clearance(data), 0.0)
                self.assertLessEqual(data.max_fov_viol, 0.05)
                self.assertGreater(float(np.linalg.norm(data.positions[-1] - data.positions[0])), 0.5)
                if mode_name == "optimized":
                    self.assertEqual(telemetry.validate_optimized_risk_csv(data), [])
                else:
                    self.assertEqual(telemetry.validate_uniform_risk_csv(data), [])
                if exp_rows == oracles.N_SIM_STEPS:
                    self.assertEqual(
                        telemetry.validate_closed_loop_flight_csv(data, mode=mode_name, expected_rows=exp_rows),
                        [],
                    )
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)


if __name__ == "__main__":
    unittest.main()
