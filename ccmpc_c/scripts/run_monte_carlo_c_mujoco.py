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
    delta_max: float = 0.0,
    only_mode: str = "both",
    abl_cfg: dict | None = None,
) -> tuple[int, dict[str, float | int | str] | None, dict[str, float | int | str] | None]:
    lib = _WORKER_CTX["lib"]
    base_cfg = _WORKER_CTX["base_cfg"]
    fov_opts = _WORKER_CTX["fov_opts"]
    r_opt = None
    r_uni = None
    if only_mode in ("both", "optimized"):
        r_opt = _run_one(
            lib, base_cfg, fov_opts, "optimized", seed, duration_s,
            init_pos_std, init_yaw_deg, wind_acc_std, obs_noise_std,
            delta_max=delta_max, abl_cfg=abl_cfg,
        )
    if only_mode in ("both", "uniform"):
        r_uni = _run_one(
            lib, base_cfg, fov_opts, "uniform", seed, duration_s,
            init_pos_std, init_yaw_deg, wind_acc_std, obs_noise_std,
            delta_max=delta_max, abl_cfg=abl_cfg,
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
    delta_max: float = 0.0,
    abl_cfg: dict | None = None,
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
    if abl_cfg is not None and hasattr(lib, "ccmpc_set_obs_motion_profile"):
        lib.ccmpc_set_obs_motion_profile.argtypes = [ctypes.c_int]
        lib.ccmpc_set_obs_motion_profile.restype = None
        lib.ccmpc_set_obs_motion_profile(int(abl_cfg.get("obs_motion_profile", 0)))
    obs_true = np.zeros((N_OBS, 3), dtype=np.float64)
    lib.ccmpc_get_obs_pos(0.0, obs_true.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    obs_0_meas = np.ascontiguousarray(obs_true + obs_noise[0], dtype=np.float64)

    runner = _BranchRunner(lib, cfg, fov_opts, obs_0_meas, mode=mode, csv_path_str="")
    if delta_max > 0.0 and hasattr(lib, "ccmpc_set_delta_max"):
        lib.ccmpc_set_delta_max.argtypes = [ctypes.c_void_p, ctypes.c_double]
        lib.ccmpc_set_delta_max.restype = None
        lib.ccmpc_set_delta_max(runner.ctrl, float(delta_max))
    if abl_cfg is not None:
        if int(abl_cfg.get("obs_motion_profile", 0)) != 0:
            _obs_sync_buf = np.zeros((N_OBS, 3), dtype=np.float64)
            def _sync_obs_from_c(time_s: float) -> None:
                lib.ccmpc_get_obs_pos(float(time_s), _obs_sync_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                for idx, mid in runner.plant.dynamic_mocap_ids.items():
                    runner.plant.data.mocap_pos[mid] = _obs_sync_buf[idx]
            runner.plant._update_dynamic_obstacles = _sync_obs_from_c
            runner.plant.sync_kinematics_at(0.0)
        if hasattr(lib, "ccmpc_set_smc_enabled"):
            lib.ccmpc_set_smc_enabled.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.ccmpc_set_smc_enabled.restype = None
            lib.ccmpc_set_smc_enabled(runner.ctrl, int(abl_cfg.get("enable_smc", 1)))
        if hasattr(lib, "ccmpc_set_ablation"):
            lib.ccmpc_set_ablation.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_double,
            ]
            lib.ccmpc_set_ablation.restype = None
            lib.ccmpc_set_ablation(
                runner.ctrl,
                int(abl_cfg.get("enable_apf", 1)),
                int(abl_cfg.get("enable_homotopy", 1)),
                int(abl_cfg.get("enable_fov", 1)),
                int(abl_cfg.get("enable_prob", 1)),
                int(abl_cfg.get("enable_dist", 1)),
                float(abl_cfg.get("core_weight", -1.0)),
            )
        if hasattr(lib, "ccmpc_set_al_feas"):
            lib.ccmpc_set_al_feas.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.ccmpc_set_al_feas.restype = None
            lib.ccmpc_set_al_feas(
                runner.ctrl,
                int(abl_cfg.get("enable_al", 0)),
                int(abl_cfg.get("enable_feas_gate", 0)),
            )
        if hasattr(lib, "ccmpc_set_psf_horizon"):
            lib.ccmpc_set_psf_horizon.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.ccmpc_set_psf_horizon.restype = None
            lib.ccmpc_set_psf_horizon(runner.ctrl, int(abl_cfg.get("psf_horizon", 0)))
        if hasattr(lib, "ccmpc_set_oracle_pred"):
            lib.ccmpc_set_oracle_pred.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.ccmpc_set_oracle_pred.restype = None
            lib.ccmpc_set_oracle_pred(runner.ctrl, int(abl_cfg.get("oracle_pred", 0)))
        if hasattr(lib, "ccmpc_set_pred_model"):
            lib.ccmpc_set_pred_model.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.ccmpc_set_pred_model.restype = None
            lib.ccmpc_set_pred_model(runner.ctrl, int(abl_cfg.get("pred_model", 0)))
    has_gate_diag = hasattr(lib, "ccmpc_get_gate_diag")
    if has_gate_diag:
        lib.ccmpc_get_gate_diag.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
        ]
        lib.ccmpc_get_gate_diag.restype = None
    has_feas_diag = hasattr(lib, "ccmpc_get_feas_diag")
    if has_feas_diag:
        lib.ccmpc_get_feas_diag.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.ccmpc_get_feas_diag.restype = None
    has_kkt_res = hasattr(lib, "ccmpc_get_kkt_residual")
    if has_kkt_res:
        lib.ccmpc_get_kkt_residual.argtypes = [ctypes.c_void_p]
        lib.ccmpc_get_kkt_residual.restype = ctypes.c_double
    body_id = runner.plant.model.body("cf2").id if hasattr(runner.plant, "model") else 1
    kkt_res_list: list[float] = []
    indiv_cc_list: list[float] = []
    agg_viol_list: list[float] = []
    bgt_viol_list: list[float] = []
    fallback_ticks = 0
    risk_viol_ticks = 0
    pre_cv_l, smc_cv_l, fb_cv_l, fin_cv_l = [], [], [], []
    ga_cnt = [0, 0, 0, 0]

    try:
        for k in range(n_steps):
            t = k * 0.05
            lib.ccmpc_get_obs_pos(t, obs_true.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            obs_meas = np.ascontiguousarray(obs_true + obs_noise[k], dtype=np.float64)
            runner.step_pre(k, t, obs_meas, goal_xyz)
            if has_gate_diag:
                g0 = ctypes.c_double(); g1 = ctypes.c_double(); g2 = ctypes.c_double(); g3 = ctypes.c_double()
                s0 = ctypes.c_double(); s1 = ctypes.c_double(); s3 = ctypes.c_double(); ga = ctypes.c_int()
                lib.ccmpc_get_gate_diag(
                    runner.ctrl, ctypes.byref(g0), ctypes.byref(g1), ctypes.byref(g2), ctypes.byref(g3),
                    ctypes.byref(s0), ctypes.byref(s1), ctypes.byref(s3), ctypes.byref(ga),
                )
                pre_cv_l.append(float(g0.value))
                smc_cv_l.append(float(g1.value))
                if int(ga.value) >= 2:
                    fb_cv_l.append(float(g2.value))
                fin_cv_l.append(float(g3.value))
                if 0 <= int(ga.value) <= 3:
                    ga_cnt[int(ga.value)] += 1
            if has_feas_diag:
                c_ic = ctypes.c_double(); c_av = ctypes.c_double()
                c_bv = ctypes.c_double(); c_kr = ctypes.c_double()
                c_fb = ctypes.c_int()
                lib.ccmpc_get_feas_diag(
                    runner.ctrl, ctypes.byref(c_ic), ctypes.byref(c_av),
                    ctypes.byref(c_bv), ctypes.byref(c_kr), ctypes.byref(c_fb),
                )
                indiv_cc_list.append(float(c_ic.value))
                agg_viol_list.append(float(c_av.value))
                bgt_viol_list.append(float(c_bv.value))
                if mode == "optimized":
                    kkt_res_list.append(float(c_kr.value))
                if int(c_fb.value) != 0:
                    fallback_ticks += 1
            elif has_kkt_res and mode == "optimized":
                kkt_res_list.append(float(lib.ccmpc_get_kkt_residual(runner.ctrl)))
            if hasattr(runner, "out") and float(runner.out.sum_actual_risk) > 0.10:
                risk_viol_ticks += 1

            # Apply stochastic wind force to MuJoCo drone body for this 50 ms step
            runner.plant.data.xfrc_applied[body_id, :3] = DRONE_MASS_KG * wind_acc[k]
            runner.plant.data.xfrc_applied[body_id, 3:] = 0.0
            runner.step_post(t, substeps=25)

        s_arr = np.asarray(runner.solve_ms, dtype=float)
        t_reach = runner.t_reach
        goal_end = float(runner.goal_dists[-1]) if runner.goal_dists else float("inf")
        reached = 1 if (t_reach is not None and goal_end < 0.35) else 0
        collided = 1 if (runner.collided or runner.min_clr < 0.0) else 0
        ticks_over_50 = int(np.sum(s_arr > 50.0))
        return {
            "seed": seed,
            "mode": mode,
            "delta_max": float(delta_max) if delta_max > 0.0 else 0.05,
            "collided": collided,
            "reached": reached,
            "min_clearance_m": float(runner.min_clr),
            "goal_dist_end_m": goal_end,
            "t_reach_s": float(t_reach) if t_reach is not None else float("nan"),
            "path_len_m": float(runner.path_len),
            "u_cmd_l2": float(runner.u_cmd_l2),
            "safe_ticks": int(runner.safe_ticks),
            "total_ticks": n_steps,
            "risk_viol_ticks": int(risk_viol_ticks),
            "max_indiv_cc_res": float(np.max(indiv_cc_list)) if indiv_cc_list else 0.0,
            "mean_indiv_cc_res": float(np.mean(indiv_cc_list)) if indiv_cc_list else 0.0,
            "max_agg_risk_viol": float(np.max(agg_viol_list)) if agg_viol_list else 0.0,
            "max_budget_viol": float(np.max(bgt_viol_list)) if bgt_viol_list else 0.0,
            "fallback_ticks": int(fallback_ticks),
            "fallback_rate_pct": 100.0 * fallback_ticks / max(n_steps, 1),
            "pre_gate_cv_mean": float(np.mean(pre_cv_l)) if pre_cv_l else 0.0,
            "post_smc_cv_mean": float(np.mean(smc_cv_l)) if smc_cv_l else 0.0,
            "post_fb_cv_mean": float(np.mean(fb_cv_l)) if fb_cv_l else 0.0,
            "final_cv_mean": float(np.mean(fin_cv_l)) if fin_cv_l else 0.0,
            "gate_pass_smc_ticks": int(ga_cnt[0]),
            "gate_reject_smc_ticks": int(ga_cnt[1]),
            "gate_fb_feas_ticks": int(ga_cnt[2]),
            "gate_fb_infeas_ticks": int(ga_cnt[3]),
            "max_budget": float(runner.max_bgt),
            "max_risk": float(runner.max_risk),
            "fov_max_viol_m": float(runner.max_fov_viol),
            "solve_mean_ms": float(np.mean(s_arr)),
            "solve_p99_ms": float(np.percentile(s_arr, 99.0)),
            "solve_max_ms": float(np.max(s_arr)),
            "ticks_over_50ms": ticks_over_50,
            "deadline_miss_pct": 100.0 * ticks_over_50 / max(len(s_arr), 1),
            "kkt_res_mean": float(np.mean(kkt_res_list)) if kkt_res_list else 0.0,
            "kkt_res_max": float(np.max(kkt_res_list)) if kkt_res_list else 0.0,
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
    parser.add_argument(
        "--delta-max",
        type=float,
        default=0.0,
        help="Override CCMPC_DELTA_MAX for OPTIMIZED mode (0 = default)",
    )
    parser.add_argument(
        "--only-mode",
        choices=("both", "optimized", "uniform"),
        default="both",
        help="Run both modes or only one mode",
    )
    parser.add_argument("--no-smc", action="store_true", help="Ablation A1: disable SMC")
    parser.add_argument("--no-apf", action="store_true", help="Ablation A2: disable APF")
    parser.add_argument("--no-homotopy", action="store_true", help="Ablation A3: disable Homotopy")
    parser.add_argument("--no-fov", action="store_true", help="Ablation A4: disable FOV penalty")
    parser.add_argument("--no-dist", action="store_true", help="Ablation A5: probability penalty only")
    parser.add_argument("--no-prob", action="store_true", help="Ablation A6: distance penalty only")
    parser.add_argument("--core-weight", type=float, default=-1.0, help="Override core penalty weight (<0 = default 9000)")
    parser.add_argument("--enable-al", action="store_true", help="Enable Inequality Augmented Lagrangian")
    parser.add_argument("--enable-feas-gate", action="store_true", help="Enable Unified Post-SMC Feasibility Gate + Verified Fallback")
    parser.add_argument("--psf-horizon", type=int, default=0, help="Predictive Safety Filter short horizon steps (0=legacy gate, 3=0.15s, 5=0.25s, 10=0.50s)")
    parser.add_argument("--oracle-pred", action="store_true", help="Diagnostic Oracle: exact future obstacle mean")
    parser.add_argument("--pred-model", choices=["cv", "singer", "harmonic"], default="cv", help="Obstacle prediction model (cv, singer, or harmonic)")
    parser.add_argument("--obs-motion", choices=["sin", "nonsin"], default="sin", help="Obstacle motion profile (sin=default, nonsin=asymmetric trapezoidal stop-and-go)")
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

    build_dir = PROJECT_ROOT / "ccmpc_c" / "build"
    dll_path = next(
        (
            p
            for p in (
                build_dir / "ccmpc_controller.dll",
                build_dir / "libccmpc_controller.so",
                build_dir / "ccmpc_controller.so",
                build_dir / "libccmpc_controller.dylib",
            )
            if p.exists()
        ),
        build_dir / "ccmpc_controller.dll",
    )
    rows: list[dict[str, float | int | str]] = []
    t0 = time.perf_counter()
    print(
        f"Running Paired Monte Carlo: N={args.seeds} seeds (workers={args.workers}), duration={args.duration:.1f}s, "
        f"init_pos={args.init_pos_std}m, yaw={args.init_yaw_deg}deg, "
        f"wind={args.wind_acc_std}m/s^2, obs_noise={args.obs_noise_std}m",
        flush=True,
    )

    def _print_pair(done_idx: int, seed: int, r_opt: dict | None, r_uni: dict | None) -> None:
        parts = [f"[Seed {seed:3d} ({done_idx:3d}/{args.seeds})]"]
        if r_opt is not None:
            parts.append(
                f"OPT: col={r_opt['collided']} reach={r_opt['reached']} clr={r_opt['min_clearance_m']:.3f}m "
                f"path={r_opt['path_len_m']:.2f}m t={r_opt['t_reach_s']:.2f}s "
                f"ms={r_opt['solve_mean_ms']:.2f}(p99={r_opt['solve_p99_ms']:.1f}) kkt={r_opt['kkt_res_max']:.1e}"
            )
        if r_uni is not None:
            parts.append(
                f"UNI: col={r_uni['collided']} reach={r_uni['reached']} clr={r_uni['min_clearance_m']:.3f}m "
                f"path={r_uni['path_len_m']:.2f}m t={r_uni['t_reach_s']:.2f}s "
                f"ms={r_uni['solve_mean_ms']:.2f}(p99={r_uni['solve_p99_ms']:.1f})"
            )
        print(" | ".join(parts), flush=True)

    abl_cfg = {
        "enable_smc": 0 if args.no_smc else 1,
        "enable_apf": 0 if args.no_apf else 1,
        "enable_homotopy": 0 if args.no_homotopy else 1,
        "enable_fov": 0 if args.no_fov else 1,
        "enable_prob": 0 if args.no_prob else 1,
        "enable_dist": 0 if args.no_dist else 1,
        "core_weight": float(args.core_weight),
        "enable_al": 1 if args.enable_al else 0,
        "enable_feas_gate": 1 if args.enable_feas_gate else 0,
        "psf_horizon": int(args.psf_horizon),
        "oracle_pred": 1 if args.oracle_pred else 0,
        "pred_model": 2 if args.pred_model == "harmonic" else (1 if args.pred_model == "singer" else 0),
        "obs_motion_profile": 1 if args.obs_motion == "nonsin" else 0,
    }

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
                delta_max=args.delta_max, abl_cfg=abl_cfg,
            ) if args.only_mode in ("both", "optimized") else None
            r_uni = _run_one(
                lib, base_cfg, fov_opts, "uniform", seed, args.duration,
                args.init_pos_std, args.init_yaw_deg, args.wind_acc_std, args.obs_noise_std,
                delta_max=args.delta_max, abl_cfg=abl_cfg,
            ) if args.only_mode in ("both", "uniform") else None
            if r_opt is not None: rows.append(r_opt)
            if r_uni is not None: rows.append(r_uni)
            _print_pair(idx + 1, seed, r_opt, r_uni)
    else:
        pairs_by_seed: dict[int, tuple[dict[str, float | int | str] | None, dict[str, float | int | str] | None]] = {}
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
                    args.delta_max,
                    args.only_mode,
                    abl_cfg,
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
            if r_opt is not None: rows.append(r_opt)
            if r_uni is not None: rows.append(r_uni)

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
        if not grp:
            continue
        col_rate = 100.0 * sum(int(r["collided"]) for r in grp) / len(grp)
        reach_rate = 100.0 * sum(int(r["reached"]) for r in grp) / len(grp)
        safe_reach_cnt = sum(1 for r in grp if int(r["reached"]) == 1 and int(r["collided"]) == 0)
        safe_reach_rate = 100.0 * safe_reach_cnt / len(grp)
        tot_ticks = sum(int(r["total_ticks"]) for r in grp)
        miss_ticks = sum(int(r["ticks_over_50ms"]) for r in grp)
        print(
            f"{tag} | col_rate={col_rate:5.1f}% reach={reach_rate:5.1f}% safe_reach={safe_reach_cnt}/{len(grp)} ({safe_reach_rate:5.1f}%) | "
            f"clr={_fmt_ms([float(r['min_clearance_m']) for r in grp])} m | "
            f"path={_fmt_ms([float(r['path_len_m']) for r in grp])} m | "
            f"t_reach={_fmt_ms([float(r['t_reach_s']) for r in grp])} s | "
            f"u_L2={_fmt_ms([float(r['u_cmd_l2']) for r in grp])} | "
            f"risk_max={_fmt_ms([float(r['max_risk']) for r in grp])} | "
            f"fov_max={_fmt_ms([float(r['fov_max_viol_m']) for r in grp])} m | "
            f"solve={_fmt_ms([float(r['solve_mean_ms']) for r in grp])} ms "
            f"p99={_fmt_ms([float(r['solve_p99_ms']) for r in grp])} ms "
            f"(>50ms={miss_ticks}/{tot_ticks} = {100.0*miss_ticks/max(tot_ticks,1):.3f}%)"
        )

    if opt_rows and uni_rows:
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
