"""FOV + Depth Raycast + Voxel/OCBE + IRA pipeline options and carrot tracker."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from perception_fov.corridor import CorridorOptions
from perception_fov.fov_controller import ControllerWeights, VALID_MODES
from perception_fov.fov_sensor import FovCameraOptions
from perception_fov.ira_allocation import IraOptions
from perception_fov.voxel_depth import VoxelDepthOptions


@dataclass(frozen=True, slots=True)
class FovPipelineOptions:
    """Configuration for the 3D FOV Depth + Voxel/OCBE + FATROP/IRA pipeline."""

    enabled: bool = False
    mode: str = "fov_ira"
    fov_options: FovCameraOptions = field(default_factory=FovCameraOptions)
    perception_options: VoxelDepthOptions = field(default_factory=VoxelDepthOptions)
    ira_options: IraOptions = field(default_factory=IraOptions)
    corridor_options: CorridorOptions = field(default_factory=CorridorOptions)
    weights: ControllerWeights = field(default_factory=ControllerWeights)
    fov_slack_penalty: float = 55.0
    fov_soft_constraint: bool = True
    fov_apex_tol_m: float = 0.06
    yaw_steering_enabled: bool = True
    yaw_lookahead_min_speed_mps: float = 0.15
    waypoints: tuple[tuple[float, float, float], ...] = ()
    waypoint_switch_radius_m: float = 0.70

    def __post_init__(self) -> None:
        mode_norm = str(self.mode).strip().lower()
        if mode_norm not in VALID_MODES:
            raise ValueError(f"fov mode must be one of {VALID_MODES}, got {self.mode!r}")
        object.__setattr__(self, "mode", mode_norm)
        object.__setattr__(self, "enabled", bool(self.enabled))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> FovPipelineOptions | None:
        fov_raw = raw.get("fov")
        perc_raw = raw.get("perception")
        ira_raw = raw.get("ira")
        corr_raw = raw.get("corridor")
        sim_raw = raw.get("simulation", {}) or {}
        ctrl_raw = raw.get("controller", {}) or {}

        has_section = any(x is not None for x in (fov_raw, perc_raw, ira_raw, corr_raw))
        if not has_section:
            return None

        fov_map = dict(fov_raw or {})
        perc_map = dict(perc_raw or {})
        ira_map = dict(ira_raw or {})
        corr_map = dict(corr_raw or {})

        enabled = bool(fov_map.get("enabled", True))
        raw_mode = fov_map.get("mode")
        if raw_mode is None:
            modes_list = sim_raw.get("modes")
            if isinstance(modes_list, Sequence) and not isinstance(modes_list, (str, bytes)) and modes_list:
                raw_mode = str(modes_list[-1])
            else:
                raw_mode = "fov_ira"

        yaw_raw = fov_map.get("yaw_steering", {}) or {}
        fov_options = FovCameraOptions(
            hfov_deg=float(fov_map.get("hfov_deg", 87.0)),
            vfov_deg=float(fov_map.get("vfov_deg", 58.0)),
            max_range_m=float(fov_map.get("max_range_m", 5.0)),
            depth_sigma_range_m=float(fov_map.get("depth_sigma_range_m", 0.02)),
            depth_sigma_angular_rad=float(fov_map.get("depth_sigma_angular_rad", 0.01)),
            prob_detection=float(fov_map.get("prob_detection", 0.98)),
            velocity_cov_cap_mps2=float(fov_map.get("velocity_cov_cap_mps2", 0.35)),
            position_cov_cap_m=float(fov_map.get("position_cov_cap_m", 0.22)),
            unseen_vel_decay_tau_s=float(fov_map.get("unseen_vel_decay_tau_s", 0.60)),
            association_chi2_gate=float(fov_map.get("association_chi2_gate", 25.0)),
            known_at_start=tuple(str(v) for v in (fov_map.get("known_at_start") or ())),
        )
        perc_options = VoxelDepthOptions(
            mode=str(perc_map.get("mode", "voxel_depth")),
            ray_width=int(perc_map.get("ray_width", 48)),
            ray_height=int(perc_map.get("ray_height", 36)),
            omni_ray_yaw=int(perc_map.get("omni_ray_yaw", 96)),
            omni_ray_pitch=int(perc_map.get("omni_ray_pitch", 18)),
            voxel_size_m=float(perc_map.get("voxel_size_m", 0.28)),
            ray_depth_sigma_m=float(perc_map.get("ray_depth_sigma_m", 0.004)),
            min_range_m=float(perc_map.get("min_range_m", 0.05)),
            floor_filter_z_m=float(perc_map.get("floor_filter_z_m", 0.08)),
            ceiling_filter_z_m=float(perc_map.get("ceiling_filter_z_m", 4.5)),
            unseen_ttl_s=float(perc_map.get("unseen_ttl_s", 1.8)),
            static_keep_distance_m=float(perc_map.get("static_keep_distance_m", 6.5)),
            dynamic_speed_threshold_mps=float(perc_map.get("dynamic_speed_threshold_mps", 0.15)),
            position_cov_cap_m=float(perc_map.get("position_cov_cap_m", 0.16)),
            top_k_voxels=int(perc_map.get("top_k_voxels", 10)),
            max_map_voxels=int(perc_map.get("max_map_voxels", 300)),
        )
        ira_options = IraOptions(
            max_outer_iters=int(ira_map.get("max_outer_iters", 2)),
            step_alpha=float(ira_map.get("step_alpha", 0.50)),
            active_margin_sigma=float(ira_map.get("active_margin_sigma", 0.35)),
            delta_min=float(ira_map.get("delta_min", 1.0e-6)),
            delta_max=float(ira_map.get("delta_max", 0.08)),
            early_stop_tol=float(ira_map.get("early_stop_tol", 1.0e-4)),
            warm_start_shift=bool(ira_map.get("warm_start_shift", True)),
            seed_pre_pass=bool(ira_map.get("seed_pre_pass", True)),
        )
        corridor_options = CorridorOptions.from_mapping(corr_map)

        w_raw = ctrl_raw.get("weights", {}) or {}
        w_pos = tuple(float(v) for v in w_raw.get("w_pos", (2.0, 2.0, 2.0)))
        w_vel = tuple(float(v) for v in w_raw.get("w_vel", (1.2, 1.2, 1.5)))
        w_rate = tuple(float(v) for v in w_raw.get("w_rate", (2.0, 2.0, 0.5)))
        r_ctrl = tuple(float(v) for v in w_raw.get("r_ctrl", (280.0, 26000.0, 26000.0, 55000.0)))
        weights = ControllerWeights(
            w_pos=(w_pos[0], w_pos[1], w_pos[2]),
            w_vel=(w_vel[0], w_vel[1], w_vel[2]),
            w_att=float(w_raw.get("w_att", 80.0)),
            w_rate=(w_rate[0], w_rate[1], w_rate[2]),
            r_ctrl=(r_ctrl[0], r_ctrl[1], r_ctrl[2], r_ctrl[3]),
        )

        raw_wps = raw.get("waypoints") or ()
        waypoints = tuple((float(w[0]), float(w[1]), float(w[2])) for w in raw_wps)

        return cls(
            enabled=enabled,
            mode=str(raw_mode),
            fov_options=fov_options,
            perception_options=perc_options,
            ira_options=ira_options,
            corridor_options=corridor_options,
            weights=weights,
            fov_slack_penalty=float(fov_map.get("constraint_slack_penalty", 55.0)),
            fov_soft_constraint=bool(fov_map.get("soft_constraint", True)),
            fov_apex_tol_m=float(fov_map.get("apex_tol_m", 0.06)),
            yaw_steering_enabled=bool(yaw_raw.get("enabled", True)),
            yaw_lookahead_min_speed_mps=float(yaw_raw.get("lookahead_min_speed_mps", 0.15)),
            waypoints=waypoints,
            waypoint_switch_radius_m=float(raw.get("waypoint_switch_radius_m", 0.70)),
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "fov": {
                "enabled": self.enabled,
                "mode": self.mode,
                **asdict(self.fov_options),
                "constraint_slack_penalty": self.fov_slack_penalty,
                "soft_constraint": self.fov_soft_constraint,
                "apex_tol_m": self.fov_apex_tol_m,
                "yaw_steering": {
                    "enabled": self.yaw_steering_enabled,
                    "lookahead_min_speed_mps": self.yaw_lookahead_min_speed_mps,
                },
            },
            "perception": asdict(self.perception_options),
            "ira": asdict(self.ira_options),
            "corridor": self.corridor_options.to_mapping(),
            "weights": asdict(self.weights),
            "waypoints": [list(wp) for wp in self.waypoints],
            "waypoint_switch_radius_m": self.waypoint_switch_radius_m,
        }


class PolylineCarrotTracker:
    """Monotonic Pure-Pursuit / Adaptive Lookahead Carrot tracker along Start -> Waypoints -> Goal."""

    def __init__(
        self,
        start_pos: np.ndarray,
        waypoint_list: Sequence[np.ndarray],
        *,
        lookahead_m: float = 2.2,
        max_advance_m: float = 3.2,
    ) -> None:
        pts: list[np.ndarray] = [np.asarray(start_pos, dtype=float).reshape(3)]
        for wp in waypoint_list:
            w = np.asarray(wp, dtype=float).reshape(3)
            if float(np.linalg.norm(w - pts[-1])) > 1e-4:
                pts.append(w)
        if len(pts) == 1:
            pts.append(pts[0].copy())

        self.pts = pts
        seg_lens = [float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:])]
        self.cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
        self.total_len = float(self.cum_s[-1])
        self.lookahead_m = max(0.5, float(lookahead_m))
        self.max_advance_m = max(self.lookahead_m, float(max_advance_m))
        self.s_progress = 0.0

    def point_at_s(self, s: float) -> tuple[np.ndarray, int]:
        if self.total_len <= 1e-6:
            return self.pts[-1].copy(), 0
        sc = float(np.clip(s, 0.0, self.total_len))
        seg_idx = int(np.searchsorted(self.cum_s, sc, side="right")) - 1
        seg_idx = max(0, min(len(self.pts) - 2, seg_idx))
        s0 = float(self.cum_s[seg_idx])
        s1 = float(self.cum_s[seg_idx + 1])
        frac = (sc - s0) / max(s1 - s0, 1e-9)
        pt = (1.0 - frac) * self.pts[seg_idx] + frac * self.pts[seg_idx + 1]
        return pt, seg_idx

    def update_adaptive(
        self,
        p_drone: np.ndarray,
        v_drone: np.ndarray,
        nearest_obs_clearance_m: float,
        horizon_time_s: float,
        fov_max_range_m: float,
    ) -> tuple[np.ndarray, int]:
        p = np.asarray(p_drone, dtype=float).reshape(3)
        v_d = np.asarray(v_drone, dtype=float).reshape(3)
        if self.total_len <= 1e-6:
            return self.pts[-1].copy(), 0

        s_lo = self.s_progress
        s_hi = min(self.total_len, self.s_progress + self.max_advance_m)
        best_s = s_lo
        best_d2 = float("inf")

        for i in range(len(self.pts) - 1):
            a_s = float(self.cum_s[i])
            b_s = float(self.cum_s[i + 1])
            if b_s < s_lo - 1e-9 or a_s > s_hi + 1e-9:
                continue
            seg_len = b_s - a_s
            if seg_len <= 1e-9:
                continue
            a = self.pts[i]
            b = self.pts[i + 1]
            v = b - a
            t_raw = float(np.dot(p - a, v)) / (seg_len * seg_len)
            t_min = max(0.0, (s_lo - a_s) / seg_len)
            t_max = min(1.0, (s_hi - a_s) / seg_len)
            if t_max < t_min:
                continue
            t = float(np.clip(t_raw, t_min, t_max))
            proj = a + t * v
            d2 = float(np.sum((p - proj) ** 2))
            if d2 < best_d2:
                best_d2 = d2
                best_s = a_s + t * seg_len

        self.s_progress = max(self.s_progress, best_s)
        d_rem = max(0.0, self.total_len - self.s_progress)
        v_mag = float(np.linalg.norm(v_d))
        kin_look = float(np.clip(1.6 + 0.55 * float(horizon_time_s) * v_mag, 1.5, 3.6))
        if float(nearest_obs_clearance_m) < 0.75:
            kin_look = min(kin_look, 2.0)
        eff_look = min(kin_look, max(0.85, 0.70 * float(fov_max_range_m)), max(0.9, d_rem))
        s_carrot = min(self.total_len, self.s_progress + eff_look)
        p_target, seg_idx = self.point_at_s(s_carrot)
        return p_target, seg_idx
