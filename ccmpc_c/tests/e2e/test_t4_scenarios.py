"""Tier 4: 6 full closed-loop Pure-C & MuJoCo 3D scenarios (T4-01..T4-06)."""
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


@unittest.skipUnless(paths.tier_enabled("t4"), "T4 disabled by CCMPC_E2E_TIERS")
class TestT4Scenarios(unittest.TestCase):
    def test_t4_01_pure_c_optimized_full_55s_corridor(self) -> None:
        exe = paths.BUILD_DIR / "ccmpc_sim_optimized.exe"
        self.assertTrue(exe.exists(), f"Missing {exe}")
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "t4_01_c_opt.csv"
            res = cli_runner.run_pure_c_sim("ccmpc_sim_optimized.exe", "optimized", out_csv)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = telemetry.load_csv_telemetry(out_csv)
            errs = telemetry.validate_closed_loop_flight_csv(
                data, mode="optimized", expected_rows=oracles.N_SIM_STEPS, goal_tol=0.35, fov_tol=0.05
            )
            self.assertEqual(errs, [], f"T4-01 failures: {errs}")
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def test_t4_02_pure_c_uniform_full_55s_corridor(self) -> None:
        exe = paths.BUILD_DIR / "ccmpc_sim_uniform.exe"
        self.assertTrue(exe.exists(), f"Missing {exe}")
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "t4_02_c_uni.csv"
            res = cli_runner.run_pure_c_sim("ccmpc_sim_uniform.exe", "uniform", out_csv)
            self.assertEqual(res.returncode, 0, res.stderr)
            data = telemetry.load_csv_telemetry(out_csv)
            errs = telemetry.validate_closed_loop_flight_csv(
                data, mode="uniform", expected_rows=oracles.N_SIM_STEPS, goal_tol=0.35, fov_tol=0.05
            )
            self.assertEqual(errs, [], f"T4-02 failures: {errs}")
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def test_t4_03_mujoco_optimized_full_55s_corridor(self) -> None:
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "t4_03_mj_opt.csv"
            res = cli_runner.run_mujoco_bridge(
                mode="optimized",
                duration_s=55.0,
                headless=True,
                csv_path=out_csv,
                timeout_s=240.0,
            )
            self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")
            collided = telemetry.parse_mujoco_collided(res.stdout)
            self.assertFalse(collided.get("optimized", True), f"MuJoCo collided or missing tag: {res.stdout}")
            data = telemetry.load_csv_telemetry(out_csv)
            errs = telemetry.validate_closed_loop_flight_csv(
                data, mode="optimized", expected_rows=oracles.N_SIM_STEPS, goal_tol=0.35, fov_tol=0.05
            )
            self.assertEqual(errs, [], f"T4-03 failures: {errs}")
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def test_t4_04_mujoco_uniform_full_55s_corridor(self) -> None:
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "t4_04_mj_uni.csv"
            res = cli_runner.run_mujoco_bridge(
                mode="uniform",
                duration_s=55.0,
                headless=True,
                csv_path=out_csv,
                timeout_s=240.0,
            )
            self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")
            collided = telemetry.parse_mujoco_collided(res.stdout)
            self.assertFalse(collided.get("uniform", True), f"MuJoCo collided or missing tag: {res.stdout}")
            data = telemetry.load_csv_telemetry(out_csv)
            errs = telemetry.validate_closed_loop_flight_csv(
                data, mode="uniform", expected_rows=oracles.N_SIM_STEPS, goal_tol=0.35, fov_tol=0.05
            )
            self.assertEqual(errs, [], f"T4-04 failures: {errs}")
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def test_t4_05_mujoco_dual_mode_both_full_55s_comparison(self) -> None:
        before = cli_runner.snapshot_outputs_state()
        with tempfile.TemporaryDirectory() as tmp:
            csv_opt = Path(tmp) / "t4_05_both_opt.csv"
            csv_uni = Path(tmp) / "t4_05_both_uni.csv"
            res = cli_runner.run_mujoco_bridge(
                mode="both",
                duration_s=55.0,
                headless=True,
                csv_optimized=csv_opt,
                csv_uniform=csv_uni,
                timeout_s=300.0,
            )
            self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")
            collided = telemetry.parse_mujoco_collided(res.stdout)
            self.assertFalse(collided.get("optimized", True), res.stdout)
            self.assertFalse(collided.get("uniform", True), res.stdout)

            d_opt = telemetry.load_csv_telemetry(csv_opt)
            d_uni = telemetry.load_csv_telemetry(csv_uni)
            self.assertEqual(
                telemetry.validate_closed_loop_flight_csv(d_opt, mode="optimized", expected_rows=oracles.N_SIM_STEPS),
                [],
            )
            self.assertEqual(
                telemetry.validate_closed_loop_flight_csv(d_uni, mode="uniform", expected_rows=oracles.N_SIM_STEPS),
                [],
            )
            # Quantitative distinction between optimized and uniform branches
            self.assertGreater(d_opt.ep_dmax - d_opt.ep_dmin, 1e-4)
            self.assertLessEqual(float(np.max(np.abs(d_uni.delta_spread))), 1e-10)
            pos_diff = float(np.max(np.linalg.norm(d_opt.positions - d_uni.positions, axis=1)))
            self.assertGreater(pos_diff, 1e-3, "Expected optimized and uniform trajectories to differ")
        self.assertEqual(cli_runner.snapshot_outputs_state(), before)

    def _check_t4_06_step_risk_and_bounds(
        self,
        out: c_bridge.CcmpcStepOutput,
        u: np.ndarray,
        mode_id: int,
        label: str,
        tick: int,
    ) -> float:
        self.assertEqual(int(out.is_safe), 1, f"{label} unsafe at tick {tick}")
        self.assertEqual(int(out.n_slots_used), oracles.K_SLOTS, f"{label} n_slots_used at tick {tick}")
        self.assertLessEqual(
            float(out.sum_actual_risk),
            oracles.TOTAL_EPS + 1e-4,
            f"{label} sum_actual_risk exceeded at tick {tick}",
        )
        self.assertTrue(oracles.check_u_bounds(u), f"{label} u_cmd OOB at tick {tick}")
        deltas = c_bridge.get_slot_deltas(out)
        act_d = [float(deltas[s]) for s in range(oracles.K_SLOTS) if int(out.slot_active[s]) != 0]
        self.assertGreater(len(act_d), 0, f"{label} empty active slot_delta at tick {tick}")
        if mode_id == 0:
            self.assertGreaterEqual(
                float(out.budget_used),
                200 * oracles.DELTA_MIN - 1e-9,
                f"{label} optimized budget below minimum at tick {tick}",
            )
            for d in act_d:
                self.assertGreaterEqual(d, oracles.DELTA_MIN - 1e-12)
                self.assertLessEqual(d, 0.20 + 1e-9)
        else:
            self.assertAlmostEqual(
                float(out.budget_used),
                oracles.TOTAL_EPS,
                delta=1e-6,
                msg=f"{label} uniform budget mismatch at tick {tick}",
            )
            for d in act_d:
                self.assertAlmostEqual(
                    d,
                    oracles.UNIFORM_DELTA_20X10,
                    delta=1e-10,
                    msg=f"{label} uniform slot_delta mismatch at tick {tick}",
                )
        return max(act_d) - min(act_d)

    def test_t4_06_off_center_yaw_perturbed_start_25s_c_and_mujoco(self) -> None:
        paths.ensure_project_root_on_sys_path()
        from simulation.interfaces.desktop.viewer import load_native_mujoco_config
        from simulation.infrastructure.mujoco.plant import MuJoCoPlant

        cfg = load_native_mujoco_config(paths.DEFAULT_CONFIG_PATH)
        fov_opts = cfg.fov_pipeline.fov_options
        perturbed_start = {
            **cfg.start,
            "x": -0.75,
            "y": -0.80,
            "z": 1.55,
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": math.radians(60.0),
        }
        x0_perturbed = oracles.make_state_13([-0.75, -0.80, 1.55], yaw_deg=60.0)
        n_steps = 501  # 25.0 s
        substeps_mj = 25
        substeps_c = int(round(oracles.MPC_DT / oracles.PLANT_DT))

        with c_bridge.CcmpcDll() as dll:
            for mode_id, mode_name in ((0, "optimized"), (1, "uniform")):
                # 1. Pure-C RK4 closed loop (25 s)
                ctrl_c = dll.create()
                try:
                    dll.set_risk_mode(ctrl_c, mode_id)
                    obs0 = oracles.obs_positions_at(0.0)
                    dll.reset(ctrl_c, x0_perturbed, obs0)
                    xc = x0_perturbed.copy()
                    pos_c = np.empty((n_steps, 3), dtype=np.float64)
                    quat_c = np.empty((n_steps, 4), dtype=np.float64)
                    min_clr_c = float("inf")
                    max_bgt_c = 0.0
                    max_fov_c = 0.0
                    max_spread_c = 0.0
                    for k in range(n_steps):
                        t = k * oracles.MPC_DT
                        pos_c[k] = xc[:3]
                        quat_c[k] = xc[6:10]
                        _, clr = oracles.obb_corridor_clearance(xc[:3], t)
                        min_clr_c = min(min_clr_c, clr)
                        out = dll.step(ctrl_c, xc, oracles.obs_positions_at(t), dt_plant=oracles.MPC_DT)
                        max_bgt_c = max(max_bgt_c, float(out.budget_used))
                        max_fov_c = max(max_fov_c, float(out.fov_max_viol_m))
                        u = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                        spread_c = self._check_t4_06_step_risk_and_bounds(
                            out, u, mode_id, f"Pure-C {mode_name}", k
                        )
                        max_spread_c = max(max_spread_c, spread_c)
                        if k < n_steps - 1:
                            for _ in range(substeps_c):
                                xc = oracles.quad_rk4_step(xc, u, oracles.PLANT_DT)
                    v_traj_c = oracles.trajectory_fov_violations(pos_c, quat_c)
                    self.assertGreater(min_clr_c, 0.0, f"Pure-C {mode_name} collided: min_clr={min_clr_c}")
                    self.assertLessEqual(max_bgt_c, oracles.TOTAL_EPS + 1e-6)
                    self.assertLessEqual(max_fov_c, 0.06)
                    self.assertLessEqual(float(np.max(v_traj_c)), 0.06)
                    self.assertGreaterEqual(float(pos_c[-1, 1]), 15.0)
                    if mode_id == 0:
                        self.assertGreater(
                            max_spread_c,
                            1e-4,
                            f"Pure-C optimized lacked dynamic spread: max_spread={max_spread_c}",
                        )
                finally:
                    dll.destroy(ctrl_c)

                # 2. MuJoCoPlant + C DLL closed loop (25 s)
                plant = MuJoCoPlant(
                    x0_vals=perturbed_start,
                    goal_pos=cfg.goal_position,
                    obstacles=cfg.obstacles,
                    mj_dt=0.002,
                    corridor_options=cfg.fov_pipeline.corridor_options,
                    fpv_vfov_deg=float(fov_opts.vfov_deg),
                    include_ghost_drone=False,
                )
                ctrl_mj = dll.create()
                try:
                    x0_mj = np.ascontiguousarray(plant.get_state_13().reshape(-1), dtype=np.float64)
                    obs0 = dll.get_obs_pos(0.0)
                    dll.set_risk_mode(ctrl_mj, mode_id)
                    dll.reset(ctrl_mj, x0_mj, obs0)
                    pos_mj = np.empty((n_steps, 3), dtype=np.float64)
                    quat_mj = np.empty((n_steps, 4), dtype=np.float64)
                    min_clr_mj = float("inf")
                    max_bgt_mj = 0.0
                    max_fov_mj = 0.0
                    max_spread_mj = 0.0
                    collided_mj = False
                    for k in range(n_steps):
                        t = k * oracles.MPC_DT
                        xk = np.ascontiguousarray(plant.get_state_13().reshape(-1), dtype=np.float64)
                        pos_mj[k] = xk[:3]
                        quat_mj[k] = xk[6:10]
                        _, clr = dll.get_clearance(xk[:3], t)
                        min_clr_mj = min(min_clr_mj, clr)
                        out = dll.step(ctrl_mj, xk, dll.get_obs_pos(t), dt_plant=oracles.MPC_DT)
                        max_bgt_mj = max(max_bgt_mj, float(out.budget_used))
                        max_fov_mj = max(max_fov_mj, float(out.fov_max_viol_m))
                        u = np.array([out.u_cmd[i] for i in range(4)], dtype=np.float64)
                        spread_mj = self._check_t4_06_step_risk_and_bounds(
                            out, u, mode_id, f"MuJoCo {mode_name}", k
                        )
                        max_spread_mj = max(max_spread_mj, spread_mj)
                        if k < n_steps - 1:
                            plant.apply_control_and_step(u, n_substeps=substeps_mj, time_s=t)
                            if plant.check_collision():
                                collided_mj = True
                    v_traj_mj = oracles.trajectory_fov_violations(pos_mj, quat_mj)
                    self.assertFalse(collided_mj, f"MuJoCo {mode_name} collided")
                    self.assertGreater(min_clr_mj, 0.0, f"MuJoCo {mode_name} min_clr={min_clr_mj}")
                    self.assertLessEqual(max_bgt_mj, oracles.TOTAL_EPS + 1e-6)
                    self.assertLessEqual(max_fov_mj, 0.06)
                    self.assertLessEqual(float(np.max(v_traj_mj)), 0.06)
                    self.assertGreaterEqual(float(pos_mj[-1, 1]), 15.0)
                    if mode_id == 0:
                        self.assertGreater(
                            max_spread_mj,
                            1e-4,
                            f"MuJoCo optimized lacked dynamic spread: max_spread={max_spread_mj}",
                        )
                finally:
                    dll.destroy(ctrl_mj)


if __name__ == "__main__":
    unittest.main()
