"""Fair, unrigged Pure-Python 13-State CC-MPC controller backed by CasADi + FATROP/IPOPT.

Modes supported with 100% identical physics, solver tolerances, weights,
covariance propagation, and risk budgets:
  - ``no_fov``: Omnidirectional sensing, FOV constraints disabled, fixed goal yaw.
  - ``fov_full``: DepthCamera3D + Voxel/OCBE tracker, full-horizon 5-plane FOV + Joint-Risk NLP.
  - ``fov_ira``: Identical DepthCamera3D + Voxel/OCBE tracker + full-horizon 5-plane FOV +
    solver weights as ``fov_full``, replacing in-NLP risk variables with Ono & Williams
    (2008/2011) outer-loop Iterative Risk Allocation (IRA).
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import ndtr, ndtri

from perception_fov.fatrop_nlp_solver import (
    FatropNlpConfig,
    FatropNlpSolveResult,
    FatropNlpSolver,
)
from perception_fov.fov_sensor import FovCameraOptions, world_fov_halfspaces
from perception_fov.geometry import (
    EllipsoidalObstacle,
    pack_symmetric_3x3,
)
from perception_fov.ira_allocation import (
    IraOptions,
    compute_safe_bounds_from_deltas,
    init_ira_risk_matrix,
    update_ira_risk_allocation,
)
from simulation.control.ccmpc_13state.chance_constraints import (
    ChanceConstraintOptions,
    _fallback_direction,
)
from simulation.control.ccmpc_13state.core import (
    DRONE_RADIUS,
    FIRST_CONSTRAINED_NODE,
    G,
    M,
    quat_from_euler,
    quat_to_euler,
)
from simulation.control.ccmpc_13state.covariance import (
    CovariancePropagationOptions,
    HorizonCovariancePropagator,
)
from simulation.control.ccmpc_13state.residuals import (
    ResidualStatus,
    SolverResidual,
    extract_residual,
)
from simulation.control.ccmpc_13state.risk_budget import allocate_risk_budget
from simulation.core.contracts import (
    ControlGoal,
    ControlSolution,
    ObstacleBelief,
    VehicleBelief,
)
from simulation.core.timing import TimingRecorder
from simulation.core.vehicle import DEFAULT_QUADROTOR

VALID_MODES = ("no_fov", "fov_full", "fov_ira")


@dataclass(frozen=True, slots=True)
class ControllerWeights:
    """Shared NMPC cost weights enforced identically across all 3 models."""

    w_pos: tuple[float, float, float] = (2.0, 2.0, 14.0)
    w_vel: tuple[float, float, float] = (1.0, 1.0, 1.5)
    w_att: float = 80.0
    w_rate: tuple[float, float, float] = (2.0, 2.0, 0.5)
    r_ctrl: tuple[float, float, float, float] = (280.0, 26000.0, 26000.0, 55000.0)


@dataclass(frozen=True, slots=True)
class EllipsoidalChanceProfile:
    """Whitened chance-constraint tightening profile across horizon & slots."""

    slot_positions: np.ndarray        # (n_slots, steps, 3)
    slot_s_packed: np.ndarray         # (n_slots, 6)
    whitened_sigmas: np.ndarray       # (steps, n_slots)
    gaussian_quantiles: np.ndarray    # (steps, n_slots)
    risk_allocations: np.ndarray      # (steps, n_slots)
    whitened_safe_bounds: np.ndarray  # (steps, n_slots) = 1.0 + beta * sigma_w
    active_scene_indices: tuple[int, ...]
    active_scene_names: tuple[str, ...]
    allocated_epsilon: float


def _shape_omega_half(shape: Any, inflation_m: float) -> np.ndarray:
    if isinstance(shape, EllipsoidalObstacle):
        return shape.omega_half(inflation_m)
    r_total = float(shape.bounding_radius_m) + float(inflation_m)
    return np.eye(3, dtype=float) / max(r_total, 1e-6)


def compute_whitened_profile(
    *,
    seed_positions: np.ndarray,
    vehicle_covariances: np.ndarray,
    obstacle_beliefs: Sequence[ObstacleBelief],
    obstacle_covariances: np.ndarray,
    tracked_mask: np.ndarray,
    n_slots: int,
    inflation_m: float,
    chance_options: ChanceConstraintOptions,
    timestep_s: float,
    select_top_k: bool,
    prev_active_indices: tuple[int, ...] = (),
    prev_active_names: tuple[str, ...] = (),
    travel_dir_xy: np.ndarray | None = None,
    stage_times: np.ndarray | None = None,
) -> EllipsoidalChanceProfile:
    """Compute outside-NLP whitened ellipsoidal chance profile & 3-tier Top-K active-set ranking."""
    del travel_dir_xy
    steps = seed_positions.shape[0]
    n_scene = len(obstacle_beliefs)

    if stage_times is not None and len(stage_times) == steps:
        t_col = np.asarray(stage_times, dtype=float).reshape(steps, 1)
        all_means = (
            np.stack(
                [
                    obs.mean_state_6[:3].reshape(1, 3) + t_col * obs.mean_state_6[3:6].reshape(1, 3)
                    for obs in obstacle_beliefs
                ],
                axis=0,
            )
            if n_scene > 0
            else np.empty((0, steps, 3), dtype=float)
        )
    else:
        all_means = (
            np.stack([obs.mean_positions(steps, timestep_s) for obs in obstacle_beliefs], axis=0)
            if n_scene > 0
            else np.empty((0, steps, 3), dtype=float)
        )
    all_s_mats = [_shape_omega_half(obs.shape, inflation_m) for obs in obstacle_beliefs]

    prev_set = {int(idx) for idx in prev_active_indices}
    prev_name_set = {str(n) for n in prev_active_names if n}
    use_name_hyst = bool(prev_name_set)
    if select_top_k and n_scene > n_slots:
        n_constrained = max(0, steps - FIRST_CONSTRAINED_NODE)
        dw_mat = np.full((n_scene, n_constrained), np.inf, dtype=float)
        min_dw_arr = np.full(n_scene, 1e9, dtype=float)
        for idx in range(n_scene):
            if idx < len(tracked_mask) and not bool(tracked_mask[idx]):
                min_dw_arr[idx] = 1e9 + idx
                continue
            s_mat = all_s_mats[idx]
            diff = seed_positions[FIRST_CONSTRAINED_NODE:] - all_means[idx, FIRST_CONSTRAINED_NODE:]
            dw_k = np.linalg.norm(diff @ s_mat.T, axis=1)
            obs_name = str(obstacle_beliefs[idx].name)
            in_prev = (obs_name in prev_name_set) if use_name_hyst else (idx in prev_set)
            hyst = -0.06 if in_prev else 0.0
            dw_mat[idx] = dw_k + hyst
            min_dw_arr[idx] = float(np.min(dw_k)) + hyst

        chosen_list: list[int] = []
        chosen_set: set[int] = set()
        near_lim = min(8, n_constrained)

        # Tier 1: Full-horizon trajectory spine sweep (1st-closest obstacle at each step k = 1..N)
        for k_rel in range(n_constrained):
            if len(chosen_list) >= n_slots:
                break
            cand_idx = int(np.argmin(dw_mat[:, k_rel]))
            if cand_idx not in chosen_set and min_dw_arr[cand_idx] < 1e8:
                chosen_list.append(cand_idx)
                chosen_set.add(cand_idx)

        # Tier 2: Protect secondary voxel clusters within immediate threat range (near_dw <= 1.75)
        if near_lim > 0 and len(chosen_list) < n_slots:
            near_dw_arr = np.full(n_scene, 1e9, dtype=float)
            for idx in range(n_scene):
                if min_dw_arr[idx] < 1e8:
                    near_dw_arr[idx] = float(np.min(dw_mat[idx, :near_lim]))
            near_order = sorted(range(n_scene), key=lambda idx: (float(near_dw_arr[idx]), idx))
            for idx in near_order:
                if len(chosen_list) >= n_slots:
                    break
                if near_dw_arr[idx] > 1.75:
                    break
                if idx not in chosen_set and min_dw_arr[idx] < 1e8:
                    chosen_list.append(idx)
                    chosen_set.add(idx)

        # Tier 3: Global min_dw_arr fill for any remaining open slots
        order = sorted(range(n_scene), key=lambda idx: (float(min_dw_arr[idx]), idx))
        for idx in order:
            if len(chosen_list) >= n_slots:
                break
            if idx not in chosen_set:
                chosen_list.append(idx)
                chosen_set.add(idx)
        chosen_indices = tuple(chosen_list[:n_slots])
    else:
        chosen_indices = tuple(range(min(n_slots, n_scene)))

    slot_assignment: list[int | None] = [None] * n_slots
    assigned_scene: set[int] = set()
    if select_top_k and chosen_indices:
        if use_name_hyst:
            name_to_idx: dict[str, int] = {}
            for idx in chosen_indices:
                nm = str(obstacle_beliefs[idx].name)
                if nm and nm not in name_to_idx:
                    name_to_idx[nm] = idx
            for prev_slot, prev_nm in enumerate(prev_active_names[:n_slots]):
                if prev_nm and prev_nm in name_to_idx:
                    s_idx = name_to_idx[prev_nm]
                    if s_idx not in assigned_scene:
                        slot_assignment[prev_slot] = s_idx
                        assigned_scene.add(s_idx)
        elif prev_active_indices:
            chosen_lookup = set(chosen_indices)
            for prev_slot, prev_idx in enumerate(prev_active_indices[:n_slots]):
                if prev_idx in chosen_lookup and prev_idx not in assigned_scene:
                    slot_assignment[prev_slot] = prev_idx
                    assigned_scene.add(prev_idx)
        remaining = [idx for idx in chosen_indices if idx not in assigned_scene]
        rem_iter = iter(remaining)
        for s in range(n_slots):
            if slot_assignment[s] is None:
                nxt = next(rem_iter, None)
                if nxt is not None:
                    slot_assignment[s] = nxt
                    assigned_scene.add(nxt)
    else:
        for s, idx in enumerate(chosen_indices):
            slot_assignment[s] = idx

    slot_positions = np.empty((n_slots, steps, 3), dtype=float)
    slot_s_packed = np.zeros((n_slots, 6), dtype=float)
    whitened_sigmas = np.zeros((steps, n_slots), dtype=float)

    for slot, scene_idx in enumerate(slot_assignment):
        if scene_idx is None:
            slot_positions[slot] = np.repeat(
                np.array([[1e3, 1e3 + 10.0 * slot, 1e3]], dtype=float), steps, axis=0
            )
            slot_s_packed[slot] = pack_symmetric_3x3(np.eye(3, dtype=float))
            continue
        is_tr = bool(tracked_mask[scene_idx]) if scene_idx < len(tracked_mask) else True
        if is_tr:
            obs_pos = all_means[scene_idx]
            s_mat = all_s_mats[scene_idx]
        else:
            obs_pos = np.repeat(
                np.array([[1e3, 1e3 + 10.0 * slot, 1e3]], dtype=float), steps, axis=0
            )
            s_mat = np.eye(3, dtype=float)
        slot_positions[slot] = obs_pos
        slot_s_packed[slot] = pack_symmetric_3x3(s_mat)

        if not is_tr:
            continue
        p_rel_all = vehicle_covariances[:, :3, :3] + obstacle_covariances[:, scene_idx, :3, :3]
        y_all = (seed_positions - obs_pos) @ s_mat.T
        y_norms = np.linalg.norm(y_all, axis=1)
        cov_w_all = np.einsum("ij,kjl,ml->kim", s_mat, p_rel_all, s_mat)
        valid_dir = y_norms > chance_options.minimum_direction_norm_m
        normals = np.zeros((steps, 3), dtype=float)
        if np.any(valid_dir):
            normals[valid_dir] = y_all[valid_dir] / y_norms[valid_dir, None]
        if not np.all(valid_dir):
            for k in np.flatnonzero(~valid_dir):
                normals[int(k)] = _fallback_direction(cov_w_all[int(k)])
        vars_w = np.einsum("ki,kij,kj->k", normals, cov_w_all, normals)
        whitened_sigmas[:, slot] = np.sqrt(np.maximum(vars_w, 0.0))

    risk = allocate_risk_budget(
        steps=steps,
        obstacle_count=n_slots,
        enabled=chance_options.enabled,
        individual_epsilon=chance_options.individual_epsilon,
        options=chance_options.risk_budget,
        first_constrained_step=FIRST_CONSTRAINED_NODE,
    )
    safe_bounds = 1.0 + risk.gaussian_quantiles * whitened_sigmas
    slot_names = tuple(
        str(obstacle_beliefs[idx].name) if idx is not None else ""
        for idx in slot_assignment
    )
    active_indices_pinned = tuple(idx for idx in slot_assignment if idx is not None)
    return EllipsoidalChanceProfile(
        slot_positions=slot_positions,
        slot_s_packed=slot_s_packed,
        whitened_sigmas=whitened_sigmas,
        gaussian_quantiles=risk.gaussian_quantiles,
        risk_allocations=risk.epsilons,
        whitened_safe_bounds=safe_bounds,
        active_scene_indices=active_indices_pinned,
        active_scene_names=slot_names,
        allocated_epsilon=float(np.sum(risk.epsilons[FIRST_CONSTRAINED_NODE:, :])),
    )


def _desired_yaw_quaternion(
    belief: VehicleBelief,
    goal: ControlGoal,
    seed_states: np.ndarray,
    min_speed_mps: float,
    prev_target_yaw: float | None = None,
    max_step_rad: float = math.radians(12.0),
) -> np.ndarray:
    """Smoothly point camera +X toward goal-aligned travel with continuous blending & slew-rate limit."""
    pos = belief.mean_state_13[:3]
    roll_g, pitch_g, yaw_g = quat_to_euler(goal.quaternion_wxyz)
    to_goal = goal.position[:2] - pos[:2]
    dist_xy = float(np.linalg.norm(to_goal))
    if dist_xy < 0.30:
        raw_target_yaw = yaw_g
    else:
        goal_unit = to_goal / dist_xy
        vel_xy = seed_states[min(3, seed_states.shape[0] - 1), 3:5]
        vel_norm = float(np.linalg.norm(vel_xy))
        v_prog = max(0.0, float(np.dot(vel_xy, goal_unit)))
        ramp_scale = max(0.60, float(min_speed_mps))
        w_vel = 0.40 * float(np.clip(v_prog / ramp_scale, 0.0, 1.0))
        if vel_norm > 1e-6 and w_vel > 0.0:
            blended_dir = (1.0 - w_vel) * goal_unit + w_vel * (vel_xy / vel_norm)
            motion_dir = blended_dir if float(np.linalg.norm(blended_dir)) > 1e-6 else goal_unit
        else:
            motion_dir = goal_unit
        yaw_motion = math.atan2(float(motion_dir[1]), float(motion_dir[0]))

        blend = float(np.clip((dist_xy - 0.30) / 0.55, 0.0, 1.0))
        diff = math.atan2(math.sin(yaw_motion - yaw_g), math.cos(yaw_motion - yaw_g))
        raw_target_yaw = yaw_g + blend * diff

    if prev_target_yaw is not None and max_step_rad > 0.0:
        step_diff = math.atan2(
            math.sin(raw_target_yaw - prev_target_yaw),
            math.cos(raw_target_yaw - prev_target_yaw),
        )
        target_yaw = prev_target_yaw + float(np.clip(step_diff, -max_step_rad, max_step_rad))
    else:
        target_yaw = raw_target_yaw
    return quat_from_euler(roll_g, pitch_g, target_yaw)


class FairFovHybridNMPCController:
    """Pure-Python CasADi + FATROP (primary) / IPOPT (backup) 13-state controller."""

    def __init__(
        self,
        *,
        mode: str,
        n_scene_obstacles: int,
        bounds: Mapping[str, float],
        weights: ControllerWeights,
        margin: float,
        horizon_steps: int,
        timestep_s: float,
        max_iter: int,
        covariance_options: CovariancePropagationOptions,
        chance_options: ChanceConstraintOptions,
        fov_options: FovCameraOptions,
        ira_options: IraOptions = IraOptions(),
        fov_slack_penalty: float = 50000.0,
        fov_soft_constraint: bool = True,
        fov_apex_tol_m: float = 0.015,
        yaw_steering_enabled: bool = True,
        yaw_lookahead_min_speed_mps: float = 0.15,
        n_slots_override: int | None = None,
        corridor_options: Any = None,
        stage_dts: Sequence[float] | None = None,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
        self.mode = mode
        self.corridor_options = corridor_options
        self.n_scene_obstacles = int(n_scene_obstacles)
        self.weights = weights
        self.margin = float(margin)
        self.horizon_steps = int(horizon_steps)
        self.timestep_s = float(timestep_s)
        if stage_dts is not None and len(stage_dts) == self.horizon_steps:
            self.stage_dts = tuple(float(d) for d in stage_dts)
        else:
            self.stage_dts = tuple(self.timestep_s for _ in range(self.horizon_steps))
        self.stage_times = np.concatenate(([0.0], np.cumsum(self.stage_dts)))
        self.max_iter = int(max_iter)
        self.covariance_options = covariance_options
        self.chance_options = chance_options
        self.fov_options = fov_options
        self.ira_options = ira_options
        self.fov_slack_penalty = float(fov_slack_penalty)
        self.fov_soft_constraint = bool(fov_soft_constraint)
        self.fov_apex_tol_m = float(fov_apex_tol_m)
        self.yaw_steering_enabled = bool(yaw_steering_enabled)
        self.yaw_lookahead_min_speed_mps = float(yaw_lookahead_min_speed_mps)

        if n_slots_override is not None:
            if int(n_slots_override) < 1:
                raise ValueError("n_slots_override must be >= 1")
            self.n_slots = int(n_slots_override)
        else:
            self.n_slots = self.n_scene_obstacles

        wants_joint_risk = bool(
            chance_options.enabled
            and chance_options.risk_budget.semantics == "joint"
            and self.n_slots > 0
        )
        self._ira_enabled = (self.mode == "fov_ira") and wants_joint_risk
        self._joint_risk_enabled = wants_joint_risk and (not self._ira_enabled)

        self._cov_propagator = HorizonCovariancePropagator(covariance_options, timestep_s)
        self.bounds = dict(bounds)
        self._last_states: np.ndarray | None = None
        self._last_controls: np.ndarray | None = None
        self._u_prev = np.zeros(4, dtype=float)
        self._last_fallback_level: int = 0
        self._consecutive_l2_ticks: int = 0
        self._tracked_mask = np.ones(self.n_scene_obstacles, dtype=bool)
        self._prev_tracked_mask = np.ones(self.n_scene_obstacles, dtype=bool)
        self._prev_active_indices: tuple[int, ...] = ()
        self._prev_active_names: tuple[str, ...] = ()
        self._last_ira_deltas: np.ndarray | None = None
        self._last_ira_slot_names: tuple[str, ...] = ()
        self.last_aux_telemetry: dict[str, Any] = {}
        self._prev_target_yaw: float | None = None

        corr_en = bool(corridor_options is not None and getattr(corridor_options, "enabled", False))
        corr_ceil = bool(getattr(corridor_options, "has_ceiling", True)) if corr_en else False
        w_pad = DRONE_RADIUS + self.margin + 0.09

        nlp_cfg = FatropNlpConfig(
            mode_id=0 if mode == "no_fov" else (1 if mode == "fov_full" else 2),
            horizon_steps=self.horizon_steps,
            n_slots=self.n_slots,
            max_iter=self.max_iter,
            joint_risk_enabled=self._joint_risk_enabled,
            obs_soft_constraint=bool(chance_options.soft_constraint),
            slack_penalty_mode=str(chance_options.slack_penalty_mode),
            fov_soft_constraint=self.fov_soft_constraint,
            corridor_enabled=corr_en,
            corridor_has_ceiling=corr_ceil,
            timestep_s=self.timestep_s,
            w_pos=tuple(float(v) for v in weights.w_pos),
            w_vel=tuple(float(v) for v in weights.w_vel),
            w_att=float(weights.w_att),
            w_rate=tuple(float(v) for v in weights.w_rate),
            r_ctrl=tuple(float(v) for v in weights.r_ctrl),
            thrust_down_lim=min(float(bounds["thrust"]), M * G),
            thrust_up_lim=min(float(bounds["thrust"]), DEFAULT_QUADROTOR.max_upward_thrust_deviation_n),
            rp_lim=min(float(bounds["torque_rp"]), DEFAULT_QUADROTOR.max_roll_pitch_torque_nm),
            yaw_lim=min(float(bounds["torque_yaw"]), DEFAULT_QUADROTOR.max_yaw_torque_nm),
            total_epsilon=float(chance_options.risk_budget.total_epsilon),
            obs_slack_penalty=float(chance_options.slack_penalty),
            obs_slack_quadratic_penalty=float(chance_options.slack_quadratic_penalty),
            obs_slack_hinge_deadband_m=float(chance_options.slack_hinge_deadband_m),
            fov_slack_penalty=self.fov_slack_penalty,
            corridor_x_min_pad=(float(corridor_options.x_min) + w_pad) if corr_en else 0.0,
            corridor_x_max_pad=(float(corridor_options.x_max) - w_pad) if corr_en else 0.0,
            corridor_y_min_pad=(float(corridor_options.y_min) + w_pad) if corr_en else 0.0,
            corridor_y_max_pad=(float(corridor_options.y_max) - w_pad) if corr_en else 0.0,
            corridor_z_max_pad=(float(corridor_options.z_max) - w_pad) if corr_en else 0.0,
            stage_dts=self.stage_dts,
        )
        self._nlp = FatropNlpSolver(nlp_cfg)

    def set_tracked_mask(self, tracked_mask: np.ndarray) -> None:
        self._tracked_mask = np.asarray(tracked_mask, dtype=bool).copy()

    def notify_fallback_state(self, fallback_level: int) -> None:
        self._last_fallback_level = int(fallback_level)
        if self._last_fallback_level >= 2:
            self._consecutive_l2_ticks += 1
            # Avoid wiping NMPC warm-start on the first L2 tick (divergence check runs in solve())
            if self._consecutive_l2_ticks >= 2:
                self._last_states = None
                self._last_controls = None
                self._last_ira_deltas = None
                self._last_ira_slot_names = ()
                self._nlp.reset_warm_start()
        else:
            self._consecutive_l2_ticks = 0

    def _apply_warm_start_guess(self, seed_states: np.ndarray, seed_controls: np.ndarray) -> None:
        total_eps = float(self.chance_options.risk_budget.total_epsilon)
        init_r = min(0.2, total_eps / max(1, self.horizon_steps * self.n_slots))
        self._nlp.apply_seed_guess(seed_states, seed_controls, self._u_prev, init_r)

    def _build_horizon_fov_halfspaces(
        self,
        seed_states: np.ndarray,
        apex_tol_m: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        fov_n_seq = np.zeros((self.horizon_steps, 5, 3), dtype=float)
        fov_m_seq = np.zeros((self.horizon_steps, 5), dtype=float)
        if self.mode == "no_fov":
            return fov_n_seq, fov_m_seq
        for k in range(self.horizon_steps):
            fov_n_k, fov_m_k = world_fov_halfspaces(
                seed_states[k, :3],
                seed_states[k, 6:10],
                self.fov_options.hfov_deg,
                self.fov_options.vfov_deg,
                self.fov_options.max_range_m,
                apex_tol_m,
            )
            fov_n_seq[k] = fov_n_k
            fov_m_seq[k] = fov_m_k
        return fov_n_seq, fov_m_seq

    def reset(
        self,
        belief: VehicleBelief,
        obstacles: Sequence[ObstacleBelief] | None = None,
        goal: ControlGoal | None = None,
    ) -> None:
        del obstacles, goal
        self._last_states = None
        self._last_controls = None
        self._u_prev = np.zeros(4, dtype=float)
        self._last_fallback_level = 0
        self._consecutive_l2_ticks = 0
        self._prev_active_indices = ()
        self._prev_active_names = ()
        self._last_ira_deltas = None
        self._last_ira_slot_names = ()
        self._prev_target_yaw = quat_to_euler(belief.mean_state_13[6:10])[2]
        self._prev_tracked_mask = self._tracked_mask.copy()
        self._nlp.reset_warm_start()

    def _score_seed_positions(
        self,
        pos_seq: np.ndarray,
        obstacles: Sequence[ObstacleBelief],
        goal_pos: np.ndarray,
    ) -> tuple[float, float]:
        """Fast (<0.5 ms) geometric collision + wall + goal score for homotopy branch selection."""
        steps = pos_seq.shape[0]
        inflation = DRONE_RADIUS + self.margin
        obs_pen = 0.0
        max_viol = 0.0
        t_col = self.stage_times.reshape(steps, 1)
        for idx, obs in enumerate(obstacles):
            if idx < len(self._tracked_mask) and not bool(self._tracked_mask[idx]):
                continue
            o_pos = obs.mean_state_6[:3].reshape(1, 3) + t_col * obs.mean_state_6[3:6].reshape(1, 3)
            s_mat = _shape_omega_half(obs.shape, inflation)
            diff = pos_seq[1:] - o_pos[1:]
            dw = np.linalg.norm(diff @ s_mat.T, axis=1)
            viol = np.maximum(0.0, 1.05 - dw)
            v_max = float(np.max(viol))
            if v_max > 0.0:
                max_viol = max(max_viol, v_max)
                obs_pen += float(np.sum(viol * viol))

        wall_pen = 0.0
        corr = self.corridor_options
        if corr is not None and getattr(corr, "enabled", False):
            w_pad = DRONE_RADIUS + self.margin + 0.09
            wall_pen += float(np.sum(np.maximum(0.0, (float(corr.x_min) + w_pad) - pos_seq[1:, 0]) ** 2))
            wall_pen += float(np.sum(np.maximum(0.0, pos_seq[1:, 0] - (float(corr.x_max) - w_pad)) ** 2))
            wall_pen += float(np.sum(np.maximum(0.0, (float(corr.y_min) + w_pad) - pos_seq[1:, 1]) ** 2))
            wall_pen += float(np.sum(np.maximum(0.0, pos_seq[1:, 1] - (float(corr.y_max) - w_pad)) ** 2))
            wall_pen += float(np.sum(np.maximum(0.0, 0.28 - pos_seq[1:, 2]) ** 2))
            if getattr(corr, "has_ceiling", True):
                wall_pen += float(np.sum(np.maximum(0.0, pos_seq[1:, 2] - (float(corr.z_max) - w_pad)) ** 2))

        end_dist = float(np.linalg.norm(pos_seq[-1] - goal_pos))
        total_cost = 120.0 * obs_pen + 180.0 * wall_pen + end_dist
        return total_cost, max_viol

    def _select_homotopy_seed(
        self,
        base_states: np.ndarray,
        base_controls: np.ndarray,
        obstacles: Sequence[ObstacleBelief] | None,
        goal: ControlGoal,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Evaluate Left / Right / Over-Top geometric seeds only when nominal path is blocked."""
        if not obstacles:
            return base_states, base_controls, False
        base_cost, base_viol = self._score_seed_positions(base_states[:, :3], obstacles, goal.position)
        if base_viol <= 0.05:
            return base_states, base_controls, False

        steps = base_states.shape[0]
        x0 = base_states[0, :3]
        fwd = goal.position[:2] - x0[:2]
        fwd_norm = float(np.linalg.norm(fwd))
        u_fwd = (fwd / fwd_norm) if fwd_norm > 1e-4 else np.array([0.0, 1.0], dtype=float)
        u_left = np.array([-u_fwd[1], u_fwd[0]], dtype=float)
        ramp = np.sin(0.5 * math.pi * np.linspace(0.0, 1.0, steps))[:, None]

        # 3 branches: Left (+0.85m), Right (-0.85m), Over-Top (+0.75m Z)
        offsets = (
            np.array([0.85 * u_left[0], 0.85 * u_left[1], 0.0], dtype=float),
            np.array([-0.85 * u_left[0], -0.85 * u_left[1], 0.0], dtype=float),
            np.array([0.0, 0.0, 0.75], dtype=float),
        )
        best_states = base_states
        best_cost = base_cost
        best_viol = base_viol
        switched = False
        for off in offsets:
            cand = base_states.copy()
            cand[:, :3] = base_states[:, :3] + ramp * off[None, :]
            cand[0] = base_states[0]
            c_cost, c_viol = self._score_seed_positions(cand[:, :3], obstacles, goal.position)
            if c_viol < best_viol - 0.05 and c_cost < best_cost:
                best_cost = c_cost
                best_viol = c_viol
                best_states = cand
                switched = True
        if switched:
            return best_states, np.zeros_like(base_controls), True
        return base_states, base_controls, False

    def _build_fresh_homotopy_seed(
        self,
        belief: VehicleBelief,
        goal: ControlGoal,
        obstacles: Sequence[ObstacleBelief] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build a fresh 3-branch (Left / Right / Over-Top) homotopy seed from current state."""
        steps = self.horizon_steps + 1
        x0 = belief.mean_state_13
        states = np.repeat(x0.reshape(1, 13), steps, axis=0)
        delta_pos = goal.position - x0[:3]
        dist = float(np.linalg.norm(delta_pos))
        horizon_s = float(self.stage_times[-1])
        reach_frac = min(1.0, (1.1 * horizon_s) / max(dist, 1e-6))
        interp = (np.linspace(0.0, 1.0, steps) * reach_frac)[:, None]
        states[:, :3] = x0[:3] + interp * delta_pos
        if self.mode != "no_fov" and dist > 0.15 and self.yaw_steering_enabled:
            r0, p0, y0 = quat_to_euler(x0[6:10])
            yaw_tgt = math.atan2(float(delta_pos[1]), float(delta_pos[0]))
            dyaw = math.atan2(math.sin(yaw_tgt - y0), math.cos(yaw_tgt - y0))
            for k in range(1, steps):
                frac = k / max(1, self.horizon_steps)
                states[k, 6:10] = quat_from_euler(
                    r0 * (1.0 - frac), p0 * (1.0 - frac), y0 + frac * dyaw
                )
        states, controls, _ = self._select_homotopy_seed(
            states, np.zeros((self.horizon_steps, 4), dtype=float), obstacles, goal
        )
        return states, controls

    def _seed_nominal(
        self,
        belief: VehicleBelief,
        goal: ControlGoal,
        obstacles: Sequence[ObstacleBelief] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        steps = self.horizon_steps + 1
        if (
            self._last_states is not None
            and self._last_states.shape == (steps, 13)
            and self._last_controls is not None
            and self._last_controls.shape == (self.horizon_steps, 4)
        ):
            states = np.vstack([self._last_states[1:], self._last_states[-1:]])
            controls = np.vstack([self._last_controls[1:], self._last_controls[-1:]])
            states[0] = belief.mean_state_13
            return states, controls
        return self._build_fresh_homotopy_seed(belief, goal, obstacles)

    def solve(
        self,
        belief: VehicleBelief,
        obstacles: Sequence[ObstacleBelief],
        goal: ControlGoal,
        time_s: float = 0.0,
    ) -> ControlSolution:
        """Solve one NMPC step via FATROP (with IPOPT backup) and return a 9-gate ControlSolution."""
        del time_s
        timing = TimingRecorder()
        t0_ns = time.perf_counter_ns()
        steps = self.horizon_steps + 1
        self._prev_tracked_mask = self._tracked_mask.copy()
        if self._last_fallback_level >= 2 and self._last_states is not None:
            pred_pos = self._last_states[min(1, self._last_states.shape[0] - 1), :3]
            if float(np.linalg.norm(belief.mean_state_13[:3] - pred_pos)) > 0.50:
                self._last_states = None
                self._last_controls = None
                self._last_ira_deltas = None
                self._last_ira_slot_names = ()
                self._nlp.reset_warm_start()
        was_unseeded = self._last_states is None

        with timing.measure("seed_trajectory_time_ms"):
            seed_states, seed_controls = self._seed_nominal(belief, goal, obstacles)

        with timing.measure("covariance_propagation_time_ms"):
            if self.covariance_options.enabled:
                veh_covs, obs_covs = self._cov_propagator.propagate(
                    belief, obstacles, seed_states, seed_controls, stage_dts=self.stage_dts
                )
            else:
                veh_covs = np.zeros((steps, 12, 12), dtype=float)
                obs_covs = np.zeros((steps, len(obstacles), 6, 6), dtype=float)

        with timing.measure("chance_profile_time_ms"):
            travel_dir_xy = goal.position[:2] - belief.mean_state_13[:2]
            profile = compute_whitened_profile(
                seed_positions=seed_states[:, :3],
                vehicle_covariances=veh_covs,
                obstacle_beliefs=obstacles,
                obstacle_covariances=obs_covs,
                tracked_mask=self._tracked_mask,
                n_slots=self.n_slots,
                inflation_m=DRONE_RADIUS + self.margin,
                chance_options=self.chance_options,
                timestep_s=self.timestep_s,
                select_top_k=(len(obstacles) > self.n_slots),
                prev_active_indices=self._prev_active_indices,
                prev_active_names=self._prev_active_names,
                travel_dir_xy=travel_dir_xy,
                stage_times=self.stage_times,
            )
            self._prev_active_indices = profile.active_scene_indices
            self._prev_active_names = profile.active_scene_names

        fov_n_seq, fov_m_seq = self._build_horizon_fov_halfspaces(seed_states, self.fov_apex_tol_m)
        if self.mode != "no_fov" and self.yaw_steering_enabled:
            target_quat = _desired_yaw_quaternion(
                belief,
                goal,
                seed_states,
                self.yaw_lookahead_min_speed_mps,
                prev_target_yaw=self._prev_target_yaw,
            )
            self._prev_target_yaw = quat_to_euler(target_quat)[2]
        else:
            target_quat = goal.quaternion_wxyz

        slot_s_mats: list[np.ndarray] = []
        slot_active_mask: list[bool] = []
        for slot in range(self.n_slots):
            s00, s11, s22, s01, s02, s12 = profile.slot_s_packed[slot]
            slot_s_mats.append(
                np.array([[s00, s01, s02], [s01, s11, s12], [s02, s12, s22]], dtype=float)
            )
            is_act = bool(
                profile.whitened_sigmas.shape[1] > slot
                and float(np.max(profile.whitened_sigmas[:, slot])) > 1e-12
            )
            slot_active_mask.append(is_act)

        def _eval_dist_w(states_arr: np.ndarray) -> np.ndarray:
            dw = np.full((steps, self.n_slots), 1e6, dtype=float)
            pos_h = states_arr[:, :3]
            for slot in range(self.n_slots):
                if not slot_active_mask[slot]:
                    continue
                diff = pos_h - profile.slot_positions[slot]
                dw[:, slot] = np.linalg.norm(diff @ slot_s_mats[slot].T, axis=1)
            return dw

        ira_deltas = profile.risk_allocations.copy()
        ira_safe_bounds = profile.whitened_safe_bounds.copy()
        next_ira_deltas = profile.risk_allocations.copy()
        ira_allocated_epsilon = float(profile.allocated_epsilon)
        slots_changed = False
        total_budget = float(self.chance_options.risk_budget.total_epsilon)
        risk_init_val = min(0.2, total_budget / max(1, self.horizon_steps * self.n_slots))

        if self._ira_enabled:
            had_prev_ira = (
                bool(self.ira_options.warm_start_shift)
                and self._last_ira_deltas is not None
                and self._last_ira_deltas.shape == (steps, self.n_slots)
            )
            ira_deltas = init_ira_risk_matrix(
                steps=steps,
                n_slots=self.n_slots,
                total_epsilon=total_budget,
                slot_active_mask=slot_active_mask,
                current_slot_names=profile.active_scene_names,
                prev_deltas=self._last_ira_deltas,
                prev_slot_names=self._last_ira_slot_names,
                ira_options=self.ira_options,
                first_constrained_step=FIRST_CONSTRAINED_NODE,
            )
            slots_changed = profile.active_scene_names != self._last_ira_slot_names
            if self.ira_options.seed_pre_pass and (not had_prev_ira or slots_changed):
                seed_dw = _eval_dist_w(seed_states)
                pre = update_ira_risk_allocation(
                    current_deltas=ira_deltas,
                    dist_w_matrix=seed_dw,
                    whitened_sigmas=profile.whitened_sigmas,
                    slot_active_mask=slot_active_mask,
                    total_epsilon=total_budget,
                    ira_options=self.ira_options,
                    first_constrained_step=FIRST_CONSTRAINED_NODE,
                )
                ira_deltas = pre.deltas
                ira_safe_bounds = pre.safe_bounds
                ira_allocated_epsilon = pre.allocated_epsilon
            else:
                ira_safe_bounds = compute_safe_bounds_from_deltas(
                    ira_deltas, profile.whitened_sigmas, FIRST_CONSTRAINED_NODE
                )
                ira_allocated_epsilon = float(np.sum(ira_deltas[FIRST_CONSTRAINED_NODE:, :]))
            next_ira_deltas = ira_deltas.copy()

        if not was_unseeded:
            self._nlp.shift_warm_start()

        def _solve_with_homotopy_retry(
            *,
            apply_ws: bool,
            safe_bounds_mat: np.ndarray,
            compute_dual_res: bool = True,
        ) -> tuple[FatropNlpSolveResult, int]:
            """Run primary FATROP (+ IPOPT backup from warm-start). Only if both fail
            (stuck infeasible homotopy), retry once with a fresh 3-branch homotopy seed."""
            out = self._nlp.solve(
                x0_13=belief.mean_state_13,
                u_prev_4=self._u_prev,
                apply_warm_start=apply_ws,
                seed_states=seed_states,
                seed_controls=seed_controls,
                risk_init_val=risk_init_val,
                goal_pos_3=goal.position,
                goal_quat_4=target_quat,
                slot_positions=profile.slot_positions,
                slot_s_packed=profile.slot_s_packed,
                whitened_sigmas=profile.whitened_sigmas,
                whitened_safe_bounds=safe_bounds_mat,
                fov_n_seq=fov_n_seq,
                fov_m_seq=fov_m_seq,
                allow_ipopt_backup=True,
                compute_dual_res=compute_dual_res,
            )
            iters = out.iter_count
            if not out.success and not apply_ws:
                alt_states, alt_controls = self._build_fresh_homotopy_seed(
                    belief, goal, obstacles
                )
                out = self._nlp.solve(
                    x0_13=belief.mean_state_13,
                    u_prev_4=self._u_prev,
                    apply_warm_start=True,
                    seed_states=alt_states,
                    seed_controls=alt_controls,
                    risk_init_val=risk_init_val,
                    goal_pos_3=goal.position,
                    goal_quat_4=target_quat,
                    slot_positions=profile.slot_positions,
                    slot_s_packed=profile.slot_s_packed,
                    whitened_sigmas=profile.whitened_sigmas,
                    whitened_safe_bounds=safe_bounds_mat,
                    fov_n_seq=fov_n_seq,
                    fov_m_seq=fov_m_seq,
                    allow_ipopt_backup=True,
                    compute_dual_res=compute_dual_res,
                )
                iters += out.iter_count
            return out, iters

        total_solver_iters = 0
        nlp_out: FatropNlpSolveResult | None = None
        with timing.measure("nlp_solve_time_ms"):
            if self._ira_enabled:
                max_outer = max(1, min(5, int(self.ira_options.max_outer_iters)))
                for ira_it in range(max_outer):
                    nlp_out, step_iters = _solve_with_homotopy_retry(
                        apply_ws=(ira_it == 0 and was_unseeded),
                        safe_bounds_mat=ira_safe_bounds,
                        compute_dual_res=(ira_it == max_outer - 1),
                    )
                    total_solver_iters += step_iters
                    if not nlp_out.success:
                        break
                    sol_dw = _eval_dist_w(nlp_out.nom_states)
                    max_safe_viol = 0.0
                    actual_risk_sum = 0.0
                    for slot in range(self.n_slots):
                        if not slot_active_mask[slot]:
                            continue
                        dw_col = sol_dw[FIRST_CONSTRAINED_NODE:, slot]
                        sb_col = ira_safe_bounds[FIRST_CONSTRAINED_NODE:, slot]
                        sig_col = profile.whitened_sigmas[FIRST_CONSTRAINED_NODE:, slot]
                        max_safe_viol = max(max_safe_viol, float(np.max(sb_col - dw_col)))
                        pos_s = sig_col > 1e-12
                        if np.any(pos_s):
                            actual_risk_sum += float(np.sum(ndtr(-(dw_col[pos_s] - 1.0) / sig_col[pos_s])))
                        if np.any(~pos_s):
                            actual_risk_sum += float(np.sum(dw_col[~pos_s] < 1.0))
                    upd = update_ira_risk_allocation(
                        current_deltas=ira_deltas,
                        dist_w_matrix=sol_dw,
                        whitened_sigmas=profile.whitened_sigmas,
                        slot_active_mask=slot_active_mask,
                        total_epsilon=total_budget,
                        ira_options=self.ira_options,
                        first_constrained_step=FIRST_CONSTRAINED_NODE,
                    )
                    next_ira_deltas = upd.deltas
                    if ira_it + 1 < max_outer:
                        risk_ok = actual_risk_sum <= total_budget + 1e-4
                        should_stop = risk_ok and (
                            upd.converged
                            or (upd.active_constraint_count == 0 and max_safe_viol <= 1e-6)
                            or (
                                max_safe_viol <= 1e-4
                                and upd.delta_shift_l1 <= 0.025
                                and (not slots_changed)
                            )
                        )
                        if should_stop:
                            if not nlp_out.used_ipopt_backup and nlp_out.has_dual_res == 0:
                                du_ok, du_val = self._nlp.compute_last_dual_residual()
                                nlp_out.has_dual_res = 1 if du_ok else -1
                                nlp_out.last_inf_du = du_val
                            break
                        ira_deltas = upd.deltas
                        ira_safe_bounds = upd.safe_bounds
                        ira_allocated_epsilon = upd.allocated_epsilon
            else:
                nlp_out, total_solver_iters = _solve_with_homotopy_retry(
                    apply_ws=was_unseeded,
                    safe_bounds_mat=profile.whitened_safe_bounds,
                    compute_dual_res=True,
                )

        assert nlp_out is not None
        solve_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

        with timing.measure("post_solve_diagnostic_time_ms"):
            success = bool(nlp_out.success)
            u0 = nlp_out.u0.copy()
            if success and np.all(np.isfinite(u0)):
                self._u_prev = u0.copy()

            nom_states = nlp_out.nom_states
            nom_controls = nlp_out.nom_controls

            dual_scale = max(
                1.0,
                float(self.chance_options.slack_penalty) / 100.0,
                float(self.fov_slack_penalty) / 100.0,
                40.0,
            )

            def _make_res(flag: int, val: float, name: str) -> SolverResidual:
                if flag == 1:
                    return extract_residual([val], source=name)
                if flag < 0:
                    return SolverResidual(
                        status=ResidualStatus.INVALID,
                        value=None,
                        source=name,
                        detail="non_finite_or_negative",
                    )
                return SolverResidual(
                    status=ResidualStatus.UNAVAILABLE,
                    value=None,
                    source=name,
                    detail="field_not_exposed_by_backend",
                )

            primal_res = _make_res(nlp_out.has_primal_res, nlp_out.last_inf_pr, "inf_pr")
            dual_res = _make_res(nlp_out.has_dual_res, nlp_out.last_inf_du / dual_scale, "inf_du")
            res_statuses = {primal_res.status.value, dual_res.status.value}
            if res_statuses == {"UNAVAILABLE"}:
                residual_status = "UNAVAILABLE"
            elif "INVALID" in res_statuses:
                residual_status = "INVALID"
            else:
                residual_status = "AVAILABLE"

            used_risk_allocs = (
                ira_deltas.copy() if self._ira_enabled else profile.risk_allocations.copy()
            )
            enforced_safe_bounds = (
                ira_safe_bounds.copy() if self._ira_enabled else profile.whitened_safe_bounds.copy()
            )
            if self._joint_risk_enabled and nlp_out.deltas is not None:
                clipped_d = np.clip(nlp_out.deltas, 1e-12, 0.5 - 1e-12)
                used_risk_allocs[FIRST_CONSTRAINED_NODE:, :] = clipped_d
                enforced_safe_bounds[FIRST_CONSTRAINED_NODE:, :] = (
                    1.0 + ndtri(1.0 - clipped_d) * profile.whitened_sigmas[FIRST_CONSTRAINED_NODE:, :]
                )

            chance_margins = np.full((steps, self.n_slots), 100.0, dtype=float)
            achieved_risks_mat = np.zeros((steps, self.n_slots), dtype=float)
            slot_obs_covs = np.zeros((steps, self.n_slots, 6, 6), dtype=float)
            for slot_i, scene_idx in enumerate(profile.active_scene_indices):
                if int(scene_idx) < obs_covs.shape[1]:
                    slot_obs_covs[:, slot_i] = 0.5 * (
                        obs_covs[:, int(scene_idx)]
                        + np.swapaxes(obs_covs[:, int(scene_idx)], -1, -2)
                    )
                if int(scene_idx) < len(self._tracked_mask) and not bool(self._tracked_mask[int(scene_idx)]):
                    continue
                s_mat = slot_s_mats[slot_i]
                diff = nom_states[:, :3] - profile.slot_positions[slot_i]
                dist_w = np.linalg.norm(diff @ s_mat.T, axis=1)
                obs_shape = obstacles[int(scene_idx)].shape
                min_axis = (
                    obs_shape.min_enlarged_axis(DRONE_RADIUS + self.margin)
                    if isinstance(obs_shape, EllipsoidalObstacle)
                    else (float(obs_shape.bounding_radius_m) + DRONE_RADIUS + self.margin)
                )
                margin_m = (dist_w - enforced_safe_bounds[:, slot_i]) * min_axis
                margin_m[0] = max(0.0, float(margin_m[0]))
                chance_margins[:, slot_i] = margin_m

                sig_w = profile.whitened_sigmas[FIRST_CONSTRAINED_NODE:, slot_i]
                clr_w = dist_w[FIRST_CONSTRAINED_NODE:] - 1.0
                pos_sig = sig_w > 1e-12
                slot_risk = np.zeros_like(clr_w)
                slot_risk[pos_sig] = ndtr(-clr_w[pos_sig] / sig_w[pos_sig])
                slot_risk[~pos_sig] = (clr_w[~pos_sig] < 0.0).astype(float)
                achieved_risks_mat[FIRST_CONSTRAINED_NODE:, slot_i] = slot_risk

            slacks = np.maximum(0.0, -chance_margins)
            max_obs_slack_m = 0.0 if not slacks.size else float(np.max(slacks))

            if self.mode == "no_fov":
                fov_max_viol = 0.0
            else:
                fov_max_viol = 0.0
                for stage_k in range(self.horizon_steps):
                    pt = nom_states[stage_k + 1, :3]
                    viols = fov_n_seq[stage_k] @ pt - fov_m_seq[stage_k]
                    fov_max_viol = max(fov_max_viol, float(np.max(viols)))

            primal_ok = primal_res.value is None or float(primal_res.value) <= 1e-3
            seed_viable = bool(
                success
                and primal_ok
                and np.all(np.isfinite(nom_states))
                and np.all(np.isfinite(nom_controls))
                and max_obs_slack_m <= 0.25
            )
            if seed_viable:
                self._last_states = nom_states.copy()
                self._last_controls = nom_controls.copy()
                if self._ira_enabled:
                    self._last_ira_deltas = next_ira_deltas.copy()
                    self._last_ira_slot_names = profile.active_scene_names
            else:
                self._last_states = None
                self._last_controls = None
                self._last_ira_deltas = None
                self._last_ira_slot_names = ()

            achieved_risk = float(np.sum(achieved_risks_mat[FIRST_CONSTRAINED_NODE:]))
            achieved_risk_max = (
                0.0
                if not achieved_risks_mat.size
                else float(np.max(achieved_risks_mat[FIRST_CONSTRAINED_NODE:]))
            )

            budget_tol = float(self.chance_options.risk_budget.tolerance)
            if not self.chance_options.enabled:
                risk_cert_status = "NOT_APPLICABLE"
                solver_status = "SOLVED_DETERMINISTIC"
            else:
                if self.chance_options.risk_budget.semantics == "joint":
                    is_certified = achieved_risk <= total_budget + max(budget_tol, 1e-4)
                else:
                    is_certified = (
                        achieved_risk_max
                        <= float(self.chance_options.individual_epsilon) + max(budget_tol, 1e-4)
                    )
                risk_cert_status = "CERTIFIED" if is_certified else "EXCEEDED"
                solver_status = (
                    "SOLVED_SAFE"
                    if max_obs_slack_m <= self.chance_options.slack_tolerance_m
                    else "SOLVED_WITH_SLACK"
                )

            veh_covs_sym = 0.5 * (veh_covs + np.swapaxes(veh_covs, -1, -2))
            self.last_aux_telemetry = {
                "active_scene_indices": profile.active_scene_indices,
                "active_scene_names": profile.active_scene_names,
                "fov_max_violation_m": fov_max_viol,
                "target_yaw_rad": float(quat_to_euler(target_quat)[2]),
                "max_obstacle_slack_m": max_obs_slack_m,
                "predicted_positions": nom_states[:, :3].copy(),
            }

        allocated_eps_final = (
            float(ira_allocated_epsilon) if self._ira_enabled else float(profile.allocated_epsilon)
        )
        return ControlSolution(
            command=u0,
            nominal_states=nom_states,
            predicted_covariances=veh_covs_sym,
            chance_margins=chance_margins,
            risk_allocations=used_risk_allocs,
            slacks=slacks,
            solver_status=solver_status,
            predicted_obstacle_covariances=slot_obs_covs,
            projected_uncertainties=profile.whitened_sigmas,
            tightened_safety_radii=enforced_safe_bounds,
            risk_semantics=self.chance_options.risk_budget.semantics,
            risk_allocation_method=(
                "ira_ono_williams"
                if self._ira_enabled
                else self.chance_options.risk_budget.allocation
            ),
            risk_budget_total=total_budget,
            risk_budget_allocated=allocated_eps_final,
            risk_budget_remaining=max(0.0, total_budget - allocated_eps_final),
            risk_constraint_count=int(self.horizon_steps * self.n_slots),
            risk_budget_status="BUDGET_OK",
            primary_solver_status=nlp_out.return_status,
            primary_solver_success=success,
            primary_solver_iterations=total_solver_iters,
            primary_solver_primal_residual=primal_res.value,
            primary_solver_dual_residual=dual_res.value,
            residual_status=residual_status,
            primary_solver_primal_residual_status=primal_res.status.value,
            primary_solver_dual_residual_status=dual_res.status.value,
            primary_solver_residual_source="fatrop_kkt" if not nlp_out.used_ipopt_backup else "ipopt_iteration_history",
            primary_solver_residual_required_for_acceptance=False,
            primary_solver_residual_required_for_assurance=True,
            solve_time_ms=solve_ms,
            controller_timing=timing.snapshot(),
            achieved_risk_total=achieved_risk,
            achieved_risk_max=achieved_risk_max,
            risk_certificate_status=risk_cert_status,
        )
