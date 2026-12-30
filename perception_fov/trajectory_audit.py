"""Automatic trajectory disturbance & anomaly auditor for UAV closed-loop simulations.

Detects abnormal motion along a point-to-point flight that typically signals
NMPC fallback, solver instability, or obstacle/wall collision:
- Unintended stalls / sudden stops while en route to the goal.
- Backtracking / reversals opposite to the start-to-goal progression axis.
- Position jumps, extreme acceleration spikes, or abnormal altitude drops.
- Overlap between kinematic disturbances and fallback/collision events.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _contiguous_episodes(
    mask: np.ndarray,
    times: np.ndarray,
    values: np.ndarray | None = None,
    *,
    min_steps: int = 1,
    min_sum: float = 0.0,
) -> list[dict[str, float | int]]:
    """Extract contiguous True episodes from a boolean mask."""
    episodes: list[dict[str, float | int]] = []
    n = len(mask)
    start = -1
    acc = 0.0
    for i in range(n):
        if bool(mask[i]):
            if start < 0:
                start = i
                acc = 0.0
            if values is not None:
                acc += float(values[i])
        else:
            if start >= 0:
                length = i - start
                if length >= min_steps and (values is None or acc >= min_sum):
                    episodes.append(
                        {
                            "start_idx": start,
                            "end_idx": i - 1,
                            "steps": length,
                            "t_start": float(times[start]),
                            "t_end": float(times[i - 1]),
                            "value_sum": float(acc),
                        }
                    )
                start = -1
                acc = 0.0
    if start >= 0:
        length = n - start
        if length >= min_steps and (values is None or acc >= min_sum):
            episodes.append(
                {
                    "start_idx": start,
                    "end_idx": n - 1,
                    "steps": length,
                    "t_start": float(times[start]),
                    "t_end": float(times[n - 1]),
                    "value_sum": float(acc),
                }
            )
    return episodes


def audit_trajectory_records(
    records: Sequence[dict[str, Any]],
    *,
    start_pos: Sequence[float] | np.ndarray | None = None,
    goal_pos: Sequence[float] | np.ndarray | None = None,
    dt_s: float = 0.05,
    goal_tolerance_m: float = 0.35,
    takeoff_grace_s: float = 0.50,
    en_route_goal_dist_m: float = 0.80,
    stall_speed_mps: float = 0.15,
    stall_min_steps: int = 3,
    backtrack_vel_mps: float = -0.15,
    backtrack_min_m: float = 0.15,
    pos_jump_m: float = 0.35,
    accel_spike_mps2: float = 18.0,
    min_safe_alt_m: float = 0.20,
) -> dict[str, Any]:
    """Audit a closed-loop trajectory for stalls, reversals, spikes, fallbacks, and collisions.

    Returns a flat dictionary of metrics suitable for merging into ``summary`` and CSV/Markdown logs.
    """
    n = len(records)
    if n == 0:
        return {
            "stall_steps": 0,
            "stall_events": 0,
            "max_stall_s": 0.0,
            "backtrack_steps": 0,
            "backtrack_events": 0,
            "max_backtrack_m": 0.0,
            "total_backtrack_m": 0.0,
            "pos_jump_steps": 0,
            "max_step_disp_m": 0.0,
            "accel_spike_steps": 0,
            "max_accel_mps2": 0.0,
            "low_alt_steps": 0,
            "max_consec_fallback": 0,
            "disturbance_overlap_fb_steps": 0,
            "traj_status": "ANOMALY",
            "traj_anomaly_flags": "EMPTY_TRAJECTORY",
        }

    times = np.array([float(r.get("time_s", i * dt_s)) for i, r in enumerate(records)], dtype=float)
    pos = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in records], dtype=float)
    vel = np.array(
        [[float(r.get("vx", 0.0)), float(r.get("vy", 0.0)), float(r.get("vz", 0.0))] for r in records],
        dtype=float,
    )
    spd = np.array(
        [float(r.get("speed_mps", float(np.linalg.norm(vel[i])))) for i, r in enumerate(records)],
        dtype=float,
    )
    gdist = np.array([float(r.get("goal_distance_m", 0.0)) for r in records], dtype=float)
    fb = np.array([int(float(r.get("fallback_active", 0))) > 0 for r in records], dtype=bool)
    coll = np.array([int(float(r.get("collided", 0))) > 0 for r in records], dtype=bool)
    wall_hit = np.array([int(float(r.get("wall_hit", 0))) > 0 for r in records], dtype=bool)

    p0 = np.asarray(start_pos, dtype=float).reshape(3) if start_pos is not None else pos[0]
    pg = np.asarray(goal_pos, dtype=float).reshape(3) if goal_pos is not None else pos[-1]
    axis = pg - p0
    axis_norm = float(np.linalg.norm(axis))
    u_sg = (axis / axis_norm) if axis_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=float)

    proj = (pos - p0[None, :]) @ u_sg
    d_proj = np.diff(proj, prepend=proj[0])
    v_proj = vel @ u_sg

    step_dt = np.diff(times, prepend=times[0] - dt_s)
    step_dt = np.where(step_dt > 1e-6, step_dt, dt_s)
    step_disp = np.linalg.norm(np.diff(pos, axis=0, prepend=pos[:1]), axis=1)
    accel = np.linalg.norm(np.diff(vel, axis=0, prepend=vel[:1]), axis=1) / step_dt
    if n > 0:
        accel[0] = 0.0

    en_route_thresh = max(float(en_route_goal_dist_m), 2.5 * float(goal_tolerance_m))
    en_route = (times >= float(takeoff_grace_s)) & (gdist > en_route_thresh)

    # 1. Stall detection (sudden stop / hover-lock while still far from goal)
    stall_mask = en_route & (spd < float(stall_speed_mps))
    stall_eps = _contiguous_episodes(stall_mask, times, min_steps=int(stall_min_steps))
    stall_steps = int(np.sum(stall_mask))
    max_stall_s = max((float(ep["steps"]) * float(dt_s) for ep in stall_eps), default=0.0)

    # 2. Backtracking / reversal detection along start->goal axis
    back_mask = en_route & (v_proj < float(backtrack_vel_mps))
    back_disp = np.maximum(0.0, -d_proj)
    back_eps = _contiguous_episodes(back_mask, times, values=back_disp, min_steps=2, min_sum=float(backtrack_min_m))
    backtrack_steps = int(np.sum(back_mask))
    max_backtrack_m = max((float(ep["value_sum"]) for ep in back_eps), default=0.0)
    total_backtrack_m = float(np.sum(back_disp[back_mask])) if backtrack_steps > 0 else 0.0

    # 3. Position jump, acceleration spike, and abnormal altitude drop
    pos_jump_mask = step_disp > float(pos_jump_m)
    accel_spike_mask = accel > float(accel_spike_mps2)
    low_alt_mask = (times >= float(takeoff_grace_s)) & (pos[:, 2] < float(min_safe_alt_m))
    pos_jump_steps = int(np.sum(pos_jump_mask))
    accel_spike_steps = int(np.sum(accel_spike_mask))
    low_alt_steps = int(np.sum(low_alt_mask))
    max_step_disp_m = float(np.max(step_disp)) if n > 1 else 0.0
    max_accel_mps2 = float(np.max(accel)) if n > 1 else 0.0

    # 4. Fallback & collision episodes + overlap
    fb_eps = _contiguous_episodes(fb, times, min_steps=1)
    max_consec_fb = max((int(ep["steps"]) for ep in fb_eps), default=0)
    fb_steps = int(np.sum(fb))
    coll_steps = int(np.sum(coll))
    wall_steps = int(np.sum(wall_hit))
    disturbance_mask = stall_mask | back_mask | pos_jump_mask | accel_spike_mask
    overlap_fb_steps = int(np.sum(disturbance_mask & fb))

    flags: list[str] = []
    if coll_steps > 0:
        flags.append(f"COLL({coll_steps})")
    if wall_steps > 0:
        flags.append(f"WALL({wall_steps})")
    if fb_steps > 0:
        t0_fb = float(times[np.where(fb)[0][0]])
        t1_fb = float(times[np.where(fb)[0][-1]])
        flags.append(f"FB({fb_steps},max_seq={max_consec_fb}@t={t0_fb:.2f}-{t1_fb:.2f}s)")
    if stall_eps:
        worst_st = max(stall_eps, key=lambda e: int(e["steps"]))
        flags.append(
            f"STALL({int(worst_st['steps']) * dt_s:.2f}s@t={worst_st['t_start']:.2f}-{worst_st['t_end']:.2f}s)"
        )
    if back_eps:
        worst_bt = max(back_eps, key=lambda e: float(e["value_sum"]))
        flags.append(
            f"BACKTRACK({float(worst_bt['value_sum']):.2f}m@t={worst_bt['t_start']:.2f}-{worst_bt['t_end']:.2f}s)"
        )
    if pos_jump_steps > 0:
        flags.append(f"POS_JUMP({pos_jump_steps},max={max_step_disp_m:.2f}m)")
    if accel_spike_steps > 0:
        flags.append(f"ACC_SPIKE({accel_spike_steps},max={max_accel_mps2:.1f}m/s2)")
    if low_alt_steps > 0:
        flags.append(f"LOW_ALT({low_alt_steps},min_z={float(np.min(pos[:, 2])):.2f}m)")

    is_anomaly = (
        coll_steps > 0
        or wall_steps > 0
        or fb_steps >= 3
        or max_consec_fb >= 3
        or max_stall_s >= 0.30
        or max_backtrack_m >= 0.40
        or pos_jump_steps > 0
        or low_alt_steps > 0
    )
    if is_anomaly:
        traj_status = "ANOMALY"
    elif flags:
        traj_status = "WARN"
    else:
        traj_status = "CLEAN"

    return {
        "stall_steps": stall_steps,
        "stall_events": len(stall_eps),
        "max_stall_s": round(max_stall_s, 3),
        "backtrack_steps": backtrack_steps,
        "backtrack_events": len(back_eps),
        "max_backtrack_m": round(max_backtrack_m, 3),
        "total_backtrack_m": round(total_backtrack_m, 3),
        "pos_jump_steps": pos_jump_steps,
        "max_step_disp_m": round(max_step_disp_m, 4),
        "accel_spike_steps": accel_spike_steps,
        "max_accel_mps2": round(max_accel_mps2, 2),
        "low_alt_steps": low_alt_steps,
        "max_consec_fallback": max_consec_fb,
        "disturbance_overlap_fb_steps": overlap_fb_steps,
        "traj_status": traj_status,
        "traj_anomaly_flags": ";".join(flags) if flags else "CLEAN",
    }
