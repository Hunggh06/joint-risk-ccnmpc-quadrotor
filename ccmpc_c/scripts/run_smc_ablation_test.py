"""Paired 2x2 high-noise SMC ablation test on MuJoCo 3D:
  {OPTIMIZED, UNIFORM} x {with SMC, without SMC}
under identical high translational wind, rotational torque disturbance,
initial pose error, and obstacle measurement noise.
"""
from __future__ import annotations

import argparse
import copy
import csv
import ctypes
import math
import pathlib
import sys
import time

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from simulation.interfaces.desktop.viewer import load_native_mujoco_config
from view_c_mujoco_3d import N_OBS, load_c_controller, _BranchRunner

DRONE_MASS_KG = 0.027


def run_case(
    lib: ctypes.CDLL,
    base_cfg,
    fov_opts,
    mode: str,
    smc_enabled: bool,
    seed: int = 100,
    duration_s: float = 55.0,
    init_pos_std: float = 0.08,
    init_yaw_deg: float = 5.0,
    wind_acc_std: float = 0.70,
    tau_dist_std: float = 1.5e-4,
    obs_noise_std: float = 0.05,
    trace_path: str = "",
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n_steps = int(round(duration_s / 0.05)) + 1

    dpos = rng.normal(0.0, init_pos_std, size=3)
    dyaw = float(rng.normal(0.0, init_yaw_deg))
    wind_acc = rng.normal(0.0, wind_acc_std, size=(n_steps, 3))
    tau_dist = rng.normal(0.0, tau_dist_std, size=(n_steps, 3))
    obs_noise = rng.normal(0.0, obs_noise_std, size=(n_steps, N_OBS, 3))

    cfg = copy.deepcopy(base_cfg)
    cfg.start["x"] = float(cfg.start["x"]) + float(dpos[0])
    cfg.start["y"] = float(cfg.start["y"]) + float(dpos[1])
    cfg.start["z"] = max(0.35, float(cfg.start["z"]) + float(dpos[2]))
    if "yaw_deg" in cfg.start:
        cfg.start["yaw_deg"] = float(cfg.start["yaw_deg"]) + dyaw
    else:
        cfg.start["yaw"] = float(cfg.start.get("yaw", 0.0)) + math.radians(dyaw)

    gp = cfg.goal_position
    goal_xyz = (
        np.array([float(gp["x"]), float(gp["y"]), float(gp["z"])], dtype=np.float64)
        if isinstance(gp, dict)
        else np.asarray(gp, dtype=np.float64)
    )
    obs_true = np.zeros((N_OBS, 3), dtype=np.float64)
    lib.ccmpc_get_obs_pos(0.0, obs_true.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    obs_0_meas = np.ascontiguousarray(obs_true + obs_noise[0], dtype=np.float64)

    runner = _BranchRunner(lib, cfg, fov_opts, obs_0_meas, mode=mode, csv_path_str=trace_path)
    lib.ccmpc_set_smc_enabled(runner.ctrl, 1 if smc_enabled else 0)
    assert lib.ccmpc_get_smc_enabled(runner.ctrl) == (1 if smc_enabled else 0)
    body_id = runner.plant.model.body("cf2").id if hasattr(runner.plant, "model") else 1

    try:
        for k in range(n_steps):
            t = k * 0.05
            lib.ccmpc_get_obs_pos(t, obs_true.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            obs_meas = np.ascontiguousarray(obs_true + obs_noise[k], dtype=np.float64)
            runner.step_pre(k, t, obs_meas, goal_xyz)

            runner.plant.data.xfrc_applied[body_id, :3] = DRONE_MASS_KG * wind_acc[k]
            runner.plant.data.xfrc_applied[body_id, 3:] = tau_dist[k]
            runner.step_post(t, substeps=25)

        s_arr = np.asarray(runner.solve_ms, dtype=float)
        t_reach = runner.t_reach
        goal_end = float(runner.goal_dists[-1]) if runner.goal_dists else float("inf")
        reached = 1 if (t_reach is not None and goal_end < 0.35) else 0
        collided = 1 if (runner.collided or runner.min_clr < 0.0) else 0
        safe_reach = 1 if (reached == 1 and collided == 0) else 0
        return {
            "label": f"{mode.upper()}+{'SMC' if smc_enabled else 'NO_SMC'}",
            "mode": mode,
            "smc": int(smc_enabled),
            "collided": collided,
            "reached": reached,
            "safe_reach": safe_reach,
            "min_clearance_m": round(float(runner.min_clr), 4),
            "goal_dist_end_m": round(goal_end, 4),
            "t_reach_s": round(float(t_reach), 2) if t_reach is not None else float("nan"),
            "path_len_m": round(float(runner.path_len), 3),
            "u_cmd_l2": round(float(runner.u_cmd_l2), 4),
            "fov_max_viol_m": round(float(runner.max_fov_viol), 4),
            "max_budget": round(float(runner.max_bgt), 4),
            "max_risk": round(float(runner.max_risk), 4),
            "solve_mean_ms": round(float(np.mean(s_arr)), 2),
        }
    finally:
        runner.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired 2x2 high-noise SMC ablation test")
    parser.add_argument("--trace-dir", type=str, default="", help="Optional folder to save per-tick telemetry CSVs")
    args = parser.parse_args()

    from view_c_mujoco_3d import resolve_c_controller_library
    dll_path = resolve_c_controller_library(PROJECT_ROOT / "ccmpc_c" / "build")
    cfg_path = PROJECT_ROOT / "config" / "scenarios" / "fov_corridor_20obs_ira_smc.yaml"
    csv_path = PROJECT_ROOT / "ccmpc_c" / "outputs" / "smc_ablation_high_noise.csv"
    trace_dir = pathlib.Path(args.trace_dir) if args.trace_dir else None
    if trace_dir:
        trace_dir.mkdir(parents=True, exist_ok=True)

    lib = load_c_controller(dll_path)
    if hasattr(lib, "ccmpc_set_scenario"):
        lib.ccmpc_set_scenario(0)
    base_cfg = load_native_mujoco_config(str(cfg_path))
    fov_opts = base_cfg.fov_pipeline.fov_options

    t0 = time.perf_counter()
    results = []
    for mode in ("optimized", "uniform"):
        for use_smc in (True, False):
            tp = str(trace_dir / f"{mode}_{'smc' if use_smc else 'nosmc'}.csv") if trace_dir else ""
            res = run_case(lib, base_cfg, fov_opts, mode, use_smc, trace_path=tp)
            results.append(res)
            print(
                f"{res['label']:18s} | safe_reach={res['safe_reach']} col={res['collided']} reach={res['reached']} "
                f"clr={res['min_clearance_m']:+.4f}m goal_end={res['goal_dist_end_m']:.4f}m "
                f"t_reach={res['t_reach_s']}s path={res['path_len_m']:.2f}m "
                f"u_L2={res['u_cmd_l2']:.4f} fov={res['fov_max_viol_m']:.4f}m ms={res['solve_mean_ms']:.2f}",
                flush=True,
            )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Elapsed: {time.perf_counter() - t0:.1f}s | Saved: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
