"""Paired Monte Carlo benchmark for Pure-C CC-NMPC (OPTIMIZED vs UNIFORM) on MuJoCo 3D.

For each seed, both OPTIMIZED and UNIFORM experience the EXACT same stochastic realization:
  - Initial position perturbation: N(0, init_pos_std)
  - Initial yaw perturbation:      N(0, init_yaw_deg)
  - Wind / process acceleration:   N(0, wind_acc_std) applied to MuJoCo body force every MPC tick
  - Obstacle position meas noise:  N(0, obs_noise_std) fed to ccmpc_step (true clearance checked on obs_true)

Outputs per-seed CSV + paper-ready paired summary table (mean +/- std, collision rate, win counts).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import math
import pathlib
import sys
import time
import ctypes

import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from simulation.interfaces.desktop.viewer import load_native_mujoco_config
from view_c_mujoco_3d import (
    N_OBS,
    load_c_controller,
    _BranchRunner,
)

DRONE_MASS_KG = 0.027

_WORKER_CTX: dict[str, object] = {}


def _init_worker(dll_path_str: str, scenario: str, config_path: str) -> None:
    lib = load_c_controller(pathlib.Path(dll_path_str))
    if hasattr(lib, "ccmpc_set_scenario"):
        lib.ccmpc_set_scenario(1 if scenario == "narrow" else 0)
    base_cfg = load_native_mujoco_config(config_path)
    _WORKER_CTX["lib"] = lib
    _WORKER_CTX["base_cfg"] = base_cfg
    _WORKER_CTX["fov_opts"] = base_cfg.fov_pipeline.fov_options


def _run_seed_pair_worker(
    seed: int,
    duration_s: float,
    init_pos_std: float,
    init_yaw_deg: float,
    wind_acc_std: float,
    obs_noise_std: float,
) -> tuple[int, dict[str, float | int | str], dict[str, float | int | str]]:
    lib = _WORKER_CTX["lib"]
    base_cfg = _WORKER_CTX["base_cfg"]
    fov_opts = _WORKER_CTX["fov_opts"]
    r_opt = _run_one(
        lib, base_cfg, fov_opts, "optimized", seed, duration_s,
        init_pos_std, init_yaw_deg, wind_acc_std, obs_noise_std,
    )
    r_uni = _run_one(
        lib, base_cfg, fov_opts, "uniform", seed, duration_s,
        init_pos_std, init_yaw_deg, wind_acc_std, obs_noise_std,
    )
    return seed, r_opt, r_uni


def _run_one(
    lib: ctypes.CDLL,
    base_cfg,
    fov_opts,
    mode: str,
    seed: int,
    duration_s: float,
    init_pos_std: float,
    init_yaw_deg: float,
    wind_acc_std: float,
    obs_noise_std: float,
) -> dict[str, float | int | str]:
    rng = np.random.default_rng(seed)
    n_steps = int(round(duration_s / 0.05)) + 1

    # Generate identical disturbance sequences for both modes under this seed
    dpos = rng.normal(0.0, init_pos_std, size=3)
    dyaw = float(rng.normal(0.0, init_yaw_deg))
    wind_acc = rng.normal(0.0, wind_acc_std, size=(n_steps, 3))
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
    goal_xyz = np.array([float(gp["x"]), float(gp["y"]), float(gp["z"])], dtype=np.float64) if isinstance(gp, dict) else np.asarray(gp, dtype=np.float64)
    obs_true = np.zeros((N_OBS, 3), dtype=np.float64)
    lib.ccmpc_get_obs_pos(0.0, obs_true.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    obs_0_meas = np.ascontiguousarray(obs_true + obs_noise[0], dtype=np.float64)

    runner = _BranchRunner(lib, cfg, fov_opts, obs_0_meas, mode=mode, csv_path_str="")
    body_id = runner.plant.model.body("cf2").id if hasattr(runner.plant, "model") else 1

    try:
        for k in range(n_steps):
            t = k * 0.05
            lib.ccmpc_get_obs_pos(t, obs_true.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            obs_meas = np.ascontiguousarray(obs_true + obs_noise[k], dtype=np.float64)
            runner.step_pre(k, t, obs_meas, goal_xyz)

            # Apply stochastic wind force to MuJoCo drone body for this 50 ms step
            runner.plant.data.xfrc_applied[body_id, :3] = DRONE_MASS_KG * wind_acc[k]
            runner.plant.data.xfrc_applied[body_id, 3:] = 0.0
            runner.step_post(t, substeps=25)

        s_arr = np.asarray(runner.solve_ms, dtype=float)
        t_reach = runner.t_reach
        goal_end = float(runner.goal_dists[-1]) if runner.goal_dists else float("inf")
        reached = 1 if (t_reach is not None and goal_end < 0.35) else 0
        collided = 1 if (runner.collided or runner.min_clr < 0.0) else 0
        return {
            "seed": seed,
            "mode": mode,
            "collided": collided,
            "reached": reached,
            "min_clearance_m": float(runner.min_clr),
            "goal_dist_end_m": goal_end,
            "t_reach_s": float(t_reach) if t_reach is not None else float("nan"),
            "path_len_m": float(runner.path_len),
            "u_cmd_l2": float(runner.u_cmd_l2),
            "safe_ticks": int(runner.safe_ticks),
            "total_ticks": n_steps,
            "max_budget": float(runner.max_bgt),
            "max_risk": float(runner.max_risk),
            "fov_max_viol_m": float(runner.max_fov_viol),
            "solve_mean_ms": float(np.mean(s_arr)),
            "solve_max_ms": float(np.max(s_arr)),
            "ticks_over_50ms": int(np.sum(s_arr > 50.0)),
        }
    finally:
        runner.close()


def _fmt_ms(vals: list[float]) -> str:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return "N/A"
    return f"{np.mean(arr):.4f} +/- {np.std(arr):.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired Monte Carlo C-DLL + MuJoCo 3D benchmark")
    parser.add_argument("--seeds", type=int, default=10, help="Number of paired seeds")
    parser.add_argument("--start-seed", type=int, default=100, help="Starting RNG seed")
    parser.add_argument("--duration", type=float, default=55.0, help="Episode duration (s)")
    parser.add_argument("--init-pos-std", type=float, default=0.08, help="Initial position std (m)")
    parser.add_argument("--init-yaw-deg", type=float, default=5.0, help="Initial yaw std (deg)")
    parser.add_argument("--wind-acc-std", type=float, default=0.35, help="Wind accel disturbance std (m/s^2)")
    parser.add_argument("--obs-noise-std", type=float, default=0.05, help="Obstacle meas noise std (m)")
    parser.add_argument(
        "--scenario",
        choices=("standard", "narrow"),
        default="standard",
        help="Corridor map scenario: standard (4.0m) or narrow (3.24m, 12 dynamic obs)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Optional override path to scenario YAML configuration",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="",
        help="Optional override path to output CSV",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of OS worker processes (1 = single-process sequential)",
    )
    args = parser.parse_args()

    if not args.config:
        args.config = str(
            PROJECT_ROOT
            / "config"
            / "scenarios"
            / (
                "fov_corridor_narrow_dense.yaml"
                if args.scenario == "narrow"
                else "fov_corridor_20obs_ira_smc.yaml"
            )
        )
    if not args.csv:
        args.csv = str(
            PROJECT_ROOT
            / "ccmpc_c"
            / "outputs"
            / (
                "monte_carlo_c_mujoco_narrow.csv"
                if args.scenario == "narrow"
                else "monte_carlo_c_mujoco.csv"
            )
        )

    dll_path = PROJECT_ROOT / "ccmpc_c" / "build" / "ccmpc_controller.dll"
    rows: list[dict[str, float | int | str]] = []
    t0 = time.perf_counter()
    print(
        f"Running Paired Monte Carlo: N={args.seeds} seeds (workers={args.workers}), duration={args.duration:.1f}s, "
        f"init_pos={args.init_pos_std}m, yaw={args.init_yaw_deg}deg, "
        f"wind={args.wind_acc_std}m/s^2, obs_noise={args.obs_noise_std}m",
        flush=True,
    )

    def _print_pair(done_idx: int, seed: int, r_opt: dict, r_uni: dict) -> None:
        print(
            f"[Seed {seed:3d} ({done_idx:3d}/{args.seeds})] "
            f"OPT: col={r_opt['collided']} reach={r_opt['reached']} clr={r_opt['min_clearance_m']:.3f}m "
            f"path={r_opt['path_len_m']:.2f}m t={r_opt['t_reach_s']:.2f}s uL2={r_opt['u_cmd_l2']:.4f} "
            f"risk={r_opt['max_risk']:.4f} fov={r_opt['fov_max_viol_m']:.4f}m ms={r_opt['solve_mean_ms']:.2f} | "
            f"UNI: col={r_uni['collided']} reach={r_uni['reached']} clr={r_uni['min_clearance_m']:.3f}m "
            f"path={r_uni['path_len_m']:.2f}m t={r_uni['t_reach_s']:.2f}s uL2={r_uni['u_cmd_l2']:.4f} "
            f"risk={r_uni['max_risk']:.4f} fov={r_uni['fov_max_viol_m']:.4f}m ms={r_uni['solve_mean_ms']:.2f}",
            flush=True,
        )

    if args.workers <= 1:
        lib = load_c_controller(dll_path)
        if hasattr(lib, "ccmpc_set_scenario"):
            lib.ccmpc_set_scenario(1 if args.scenario == "narrow" else 0)
        base_cfg = load_native_mujoco_config(args.config)
        fov_opts = base_cfg.fov_pipeline.fov_options
        for idx in range(args.seeds):
            seed = args.start_seed + idx
            r_opt = _run_one(
                lib, base_cfg, fov_opts, "optimized", seed, args.duration,
                args.init_pos_std, args.init_yaw_deg, args.wind_acc_std, args.obs_noise_std,
            )
            r_uni = _run_one(
                lib, base_cfg, fov_opts, "uniform", seed, args.duration,
                args.init_pos_std, args.init_yaw_deg, args.wind_acc_std, args.obs_noise_std,
            )
            rows.extend([r_opt, r_uni])
            _print_pair(idx + 1, seed, r_opt, r_uni)
    else:
        pairs_by_seed: dict[int, tuple[dict[str, float | int | str], dict[str, float | int | str]]] = {}
        seeds_list = [args.start_seed + idx for idx in range(args.seeds)]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(str(dll_path), args.scenario, args.config),
        ) as pool:
            futs = [
                pool.submit(
                    _run_seed_pair_worker,
                    s,
                    args.duration,
                    args.init_pos_std,
                    args.init_yaw_deg,
                    args.wind_acc_std,
                    args.obs_noise_std,
                )
                for s in seeds_list
            ]
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                seed, r_opt, r_uni = fut.result()
                pairs_by_seed[seed] = (r_opt, r_uni)
                done_cnt += 1
                _print_pair(done_cnt, seed, r_opt, r_uni)
        for s in seeds_list:
            r_opt, r_uni = pairs_by_seed[s]
            rows.extend([r_opt, r_uni])

    csv_path = pathlib.Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    opt_rows = [r for r in rows if r["mode"] == "optimized"]
    uni_rows = [r for r in rows if r["mode"] == "uniform"]

    print("\n" + "=" * 88)
    print(f"PAIRED MONTE CARLO SUMMARY (N={args.seeds} seeds, elapsed={time.perf_counter()-t0:.1f}s)")
    print("=" * 88)
    for tag, grp in [("OPTIMIZED", opt_rows), ("UNIFORM  ", uni_rows)]:
        col_rate = 100.0 * sum(int(r["collided"]) for r in grp) / len(grp)
        reach_rate = 100.0 * sum(int(r["reached"]) for r in grp) / len(grp)
        safe_reach_cnt = sum(1 for r in grp if int(r["reached"]) == 1 and int(r["collided"]) == 0)
        safe_reach_rate = 100.0 * safe_reach_cnt / len(grp)
        print(
            f"{tag} | col_rate={col_rate:5.1f}% reach={reach_rate:5.1f}% safe_reach={safe_reach_cnt}/{len(grp)} ({safe_reach_rate:5.1f}%) | "
            f"clr={_fmt_ms([float(r['min_clearance_m']) for r in grp])} m | "
            f"path={_fmt_ms([float(r['path_len_m']) for r in grp])} m | "
            f"t_reach={_fmt_ms([float(r['t_reach_s']) for r in grp])} s | "
            f"u_L2={_fmt_ms([float(r['u_cmd_l2']) for r in grp])} | "
            f"risk_max={_fmt_ms([float(r['max_risk']) for r in grp])} | "
            f"fov_max={_fmt_ms([float(r['fov_max_viol_m']) for r in grp])} m | "
            f"solve={_fmt_ms([float(r['solve_mean_ms']) for r in grp])} ms "
            f"(>50ms={sum(int(r['ticks_over_50ms']) for r in grp)})"
        )

    # Paired deltas (OPT - UNI)
    d_path = [float(o["path_len_m"]) - float(u["path_len_m"]) for o, u in zip(opt_rows, uni_rows)]
    d_u = [float(o["u_cmd_l2"]) - float(u["u_cmd_l2"]) for o, u in zip(opt_rows, uni_rows)]
    d_clr = [float(o["min_clearance_m"]) - float(u["min_clearance_m"]) for o, u in zip(opt_rows, uni_rows)]
    d_ms = [float(o["solve_mean_ms"]) - float(u["solve_mean_ms"]) for o, u in zip(opt_rows, uni_rows)]
    print("-" * 88)
    print(f"Paired (OPT - UNI): d_path={_fmt_ms(d_path)} m (OPT shorter: {sum(d < 0 for d in d_path)}/{args.seeds})")
    print(f"Paired (OPT - UNI): d_uL2 ={_fmt_ms(d_u)} (OPT lower:   {sum(d < 0 for d in d_u)}/{args.seeds})")
    print(f"Paired (OPT - UNI): d_clr ={_fmt_ms(d_clr)} m (OPT safer:   {sum(d > 0 for d in d_clr)}/{args.seeds})")
    print(f"Paired (OPT - UNI): d_ms  ={_fmt_ms(d_ms)} ms")
    print(f"CSV saved: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
