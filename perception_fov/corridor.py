"""3D enclosed corridor geometry, goal-wall safety sanitization, and obstacle helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from perception_fov.fov_sensor import obstacle_shape_from_spec
from simulation.control.ccmpc_13state.core import DRONE_RADIUS
from simulation.core.obstacle_motion import normalize_obstacle

VALID_GOAL_CONFLICT_POLICIES = ("clamp", "expand", "error")


@dataclass(frozen=True, slots=True)
class CorridorOptions:
    """Enclosed 3D corridor walls and ceiling configuration."""

    enabled: bool = False
    x_min: float = -2.30
    x_max: float = 3.90
    y_min: float = -1.50
    y_max: float = 16.50
    z_min: float = 0.00
    z_max: float = 4.00
    has_ceiling: bool = True
    wall_thickness_m: float = 0.12
    wall_filter_margin_m: float = 0.16
    goal_wall_margin_m: float = 0.50
    goal_conflict_policy: str = "clamp"
    auto_fit_obstacles: bool = False

    def __post_init__(self) -> None:
        pol = str(self.goal_conflict_policy).strip().lower()
        if pol not in VALID_GOAL_CONFLICT_POLICIES:
            raise ValueError(
                f"corridor.goal_conflict_policy must be in {VALID_GOAL_CONFLICT_POLICIES}, "
                f"got {self.goal_conflict_policy!r}"
            )
        object.__setattr__(self, "goal_conflict_policy", pol)
        if float(self.x_max) <= float(self.x_min) + 1.0:
            raise ValueError("corridor.x_max must exceed corridor.x_min by > 1.0m")
        if float(self.y_max) <= float(self.y_min) + 1.0:
            raise ValueError("corridor.y_max must exceed corridor.y_min by > 1.0m")
        if float(self.z_max) <= float(self.z_min) + 0.8:
            raise ValueError("corridor.z_max must exceed corridor.z_min by > 0.8m")
        if float(self.wall_thickness_m) <= 0.0:
            raise ValueError("corridor.wall_thickness_m must be > 0")
        if float(self.goal_wall_margin_m) < 0.15:
            raise ValueError("corridor.goal_wall_margin_m must be >= 0.15")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> CorridorOptions:
        if not raw:
            return cls(enabled=False)
        return cls(
            enabled=bool(raw.get("enabled", False)),
            x_min=float(raw.get("x_min", -2.30)),
            x_max=float(raw.get("x_max", 3.90)),
            y_min=float(raw.get("y_min", -1.50)),
            y_max=float(raw.get("y_max", 16.50)),
            z_min=float(raw.get("z_min", 0.00)),
            z_max=float(raw.get("z_max", 4.00)),
            has_ceiling=bool(raw.get("has_ceiling", True)),
            wall_thickness_m=float(raw.get("wall_thickness_m", 0.12)),
            wall_filter_margin_m=float(raw.get("wall_filter_margin_m", 0.16)),
            goal_wall_margin_m=float(raw.get("goal_wall_margin_m", 0.50)),
            goal_conflict_policy=str(raw.get("goal_conflict_policy", "clamp")),
            auto_fit_obstacles=bool(raw.get("auto_fit_obstacles", False)),
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "x_min": self.x_min,
            "x_max": self.x_max,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "z_min": self.z_min,
            "z_max": self.z_max,
            "has_ceiling": self.has_ceiling,
            "wall_thickness_m": self.wall_thickness_m,
            "wall_filter_margin_m": self.wall_filter_margin_m,
            "goal_wall_margin_m": self.goal_wall_margin_m,
            "goal_conflict_policy": self.goal_conflict_policy,
            "auto_fit_obstacles": self.auto_fit_obstacles,
        }


def build_corridor_walls_xml(
    corridor: CorridorOptions | None,
    *,
    visual_only: bool = False,
    wall_rgba: str = "0.22 0.30 0.42 0.28",
    ceil_rgba: str = "0.18 0.26 0.38 0.14",
    group: int = 0,
) -> tuple[str, list[str]]:
    """Build MuJoCo XML for enclosed 3D corridor walls (left, right, back, front, optional ceiling)."""
    if corridor is None or not getattr(corridor, "enabled", False):
        return "", []
    x_min, x_max = float(corridor.x_min), float(corridor.x_max)
    y_min, y_max = float(corridor.y_min), float(corridor.y_max)
    z_min, z_max = float(corridor.z_min), float(corridor.z_max)
    t = max(0.04, float(getattr(corridor, "wall_thickness_m", 0.12)))
    ht = 0.5 * t
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    cz = 0.5 * (z_min + z_max)
    hx = 0.5 * (x_max - x_min)
    hy = 0.5 * (y_max - y_min)
    hz = 0.5 * (z_max - z_min)
    ct = "0" if visual_only else "1"
    grp_attr = f' group="{int(group)}"' if visual_only else ""

    specs = [
        ("corridor_wall_left", (x_min - ht, cy, cz), (ht, hy + t, hz), wall_rgba),
        ("corridor_wall_right", (x_max + ht, cy, cz), (ht, hy + t, hz), wall_rgba),
        ("corridor_wall_back", (cx, y_min - ht, cz), (hx + t, ht, hz), wall_rgba),
        ("corridor_wall_front", (cx, y_max + ht, cz), (hx + t, ht, hz), wall_rgba),
    ]
    if getattr(corridor, "has_ceiling", True):
        specs.append(
            ("corridor_wall_ceiling", (cx, cy, z_max + ht), (hx + t, hy + t, ht), ceil_rgba)
        )

    tags: list[str] = []
    names: list[str] = []
    for name, (px, py, pz), (sx, sy, sz), rgba in specs:
        tags.append(
            f'<geom name="{name}" type="box" pos="{px:.4f} {py:.4f} {pz:.4f}" '
            f'size="{sx:.4f} {sy:.4f} {sz:.4f}" rgba="{rgba}"{grp_attr} contype="{ct}" conaffinity="{ct}"/>'
        )
        names.append(name)
    return "\n            ".join(tags), names


def compute_wall_clearance_m(pos_3: np.ndarray, corridor: CorridorOptions | None) -> float:
    """Return surface clearance from drone sphere to nearest inner corridor wall/ceiling."""
    if corridor is None or not getattr(corridor, "enabled", False):
        return math.inf
    x, y, z = float(pos_3[0]), float(pos_3[1]), float(pos_3[2])
    dists = [
        x - float(corridor.x_min),
        float(corridor.x_max) - x,
        y - float(corridor.y_min),
        float(corridor.y_max) - y,
    ]
    if getattr(corridor, "has_ceiling", True):
        dists.append(float(corridor.z_max) - z)
    return float(min(dists) - DRONE_RADIUS)


def sanitize_corridor_and_goal(
    start: Mapping[str, float],
    goal_pos: Mapping[str, float],
    obstacles: tuple[dict[str, Any], ...],
    corridor: CorridorOptions,
) -> tuple[dict[str, float], CorridorOptions, tuple[str, ...]]:
    """Validate corridor geometry against start, dynamic obstacles, and goal."""
    resolved_goal = {k: float(goal_pos[k]) for k in ("x", "y", "z")}
    if not corridor.enabled:
        return resolved_goal, corridor, ()

    warnings_list: list[str] = []
    x_min, x_max = float(corridor.x_min), float(corridor.x_max)
    y_min, y_max = float(corridor.y_min), float(corridor.y_max)
    z_min, z_max = float(corridor.z_min), float(corridor.z_max)
    m_goal = float(corridor.goal_wall_margin_m)
    m_start = 0.25

    obs_pad = 0.20
    for obs in obstacles:
        motion = obs.get("motion", {})
        if motion.get("type") == "sinusoidal":
            cx, cy, cz = (float(v) for v in motion["center"])
            ax, ay, az = (abs(float(v)) for v in motion["amplitude"])
        else:
            pos_o = motion.get("position", obs.get("position", (0.0, 0.0, 1.0)))
            cx, cy, cz = (float(v) for v in pos_o)
            ax, ay, az = 0.0, 0.0, 0.0
        if obs.get("box_size_lwh") is not None:
            hx, hy, hz = (0.5 * float(v) for v in obs["box_size_lwh"])
        else:
            sa = obs.get("semi_axes") or [float(obs.get("radius", 0.35))] * 3
            hx, hy, hz = float(sa[0]), float(sa[1]), float(sa[2])

        o_xmin, o_xmax = cx - ax - hx, cx + ax + hx
        o_ymin, o_ymax = cy - ay - hy, cy + ay + hy
        o_zmax = cz + az + hz
        touches = (
            o_xmin < x_min + 0.05
            or o_xmax > x_max - 0.05
            or o_ymin < y_min + 0.05
            or o_ymax > y_max - 0.05
            or (corridor.has_ceiling and o_zmax > z_max - 0.05)
        )
        if touches and corridor.auto_fit_obstacles:
            x_min = min(x_min, o_xmin - obs_pad)
            x_max = max(x_max, o_xmax + obs_pad)
            y_min = min(y_min, o_ymin - obs_pad)
            y_max = max(y_max, o_ymax + obs_pad)
            if corridor.has_ceiling:
                z_max = max(z_max, o_zmax + obs_pad)
            warnings_list.append(
                f"Auto-expanded corridor walls to fit obstacle '{obs.get('name', '?')}'."
            )

    sx, sy, sz = float(start["x"]), float(start["y"]), float(start["z"])
    if (
        sx < x_min + m_start
        or sx > x_max - m_start
        or sy < y_min + m_start
        or sy > y_max - m_start
        or sz < z_min + 0.20
        or (corridor.has_ceiling and sz > z_max - m_start)
    ):
        raise ValueError(
            f"Start ({sx:.2f}, {sy:.2f}, {sz:.2f}) violates corridor walls "
            f"x=[{x_min:.2f},{x_max:.2f}], y=[{y_min:.2f},{y_max:.2f}], z=[{z_min:.2f},{z_max:.2f}]"
        )

    gx, gy, gz = resolved_goal["x"], resolved_goal["y"], resolved_goal["z"]
    x_lo, x_hi = x_min + m_goal, x_max - m_goal
    y_lo, y_hi = y_min + m_goal, y_max - m_goal
    z_lo = max(z_min + 0.35, 0.35)
    z_hi = (z_max - m_goal) if corridor.has_ceiling else 1e6

    viol_x = gx < x_lo or gx > x_hi
    viol_y = gy < y_lo or gy > y_hi
    viol_z = gz < z_lo or (corridor.has_ceiling and gz > z_hi)

    if viol_x or viol_y or viol_z:
        pol = corridor.goal_conflict_policy
        if pol == "error":
            raise ValueError(
                f"Goal ({gx:.2f}, {gy:.2f}, {gz:.2f}) violates corridor interior"
            )
        if pol == "expand":
            if gx < x_lo:
                x_min = gx - m_goal
            if gx > x_hi:
                x_max = gx + m_goal
            if gy < y_lo:
                y_min = gy - m_goal
            if gy > y_hi:
                y_max = gy + m_goal
            if corridor.has_ceiling and gz > z_hi:
                z_max = gz + m_goal
            if gz < z_lo:
                resolved_goal["z"] = z_lo
        else:
            resolved_goal = {
                "x": float(min(max(gx, x_lo), x_hi)),
                "y": float(min(max(gy, y_lo), y_hi)),
                "z": float(min(max(gz, z_lo), z_hi)),
            }

    resolved_corridor = CorridorOptions(
        enabled=corridor.enabled,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        z_min=z_min,
        z_max=z_max,
        has_ceiling=corridor.has_ceiling,
        wall_thickness_m=corridor.wall_thickness_m,
        wall_filter_margin_m=corridor.wall_filter_margin_m,
        goal_wall_margin_m=corridor.goal_wall_margin_m,
        goal_conflict_policy=corridor.goal_conflict_policy,
        auto_fit_obstacles=corridor.auto_fit_obstacles,
    )
    return resolved_goal, resolved_corridor, tuple(warnings_list)


def normalize_scene_obstacle(raw_obs: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Normalize sphere, box, or ellipsoid obstacle specs (including dynamic_sine_*)."""
    obs = dict(raw_obs)
    if "size" in obs and "size_lwh" not in obs:
        obs["size_lwh"] = obs["size"]
    if "box_size_lwh" in obs and obs["box_size_lwh"] is not None and "size_lwh" not in obs:
        obs["size_lwh"] = obs["box_size_lwh"]

    kind = str(obs.get("type", "static")).lower()
    if kind in {"dynamic_sine_z", "dynamic_sine_x", "dynamic_sine_y"}:
        base_pos = [float(v) for v in obs["base_pos"]]
        freq_hz = float(obs["frequency_hz"])
        if freq_hz <= 0.0:
            raise ValueError(f"obstacles[{index}].frequency_hz must be > 0")
        amp = [
            float(obs.get("amplitude_x", 0.0)),
            float(obs.get("amplitude_y", 0.0)),
            float(obs.get("amplitude_z", 0.0)),
        ]
        obs["type"] = "dynamic"
        obs["motion"] = {
            "type": "sinusoidal",
            "center": base_pos,
            "amplitude": amp,
            "period_s": 1.0 / freq_hz,
            "phase_rad": math.radians(float(obs.get("phase_deg", 0.0))),
        }

    shape = obstacle_shape_from_spec(obs)
    if "radius" not in obs or obs["radius"] is None:
        obs["radius"] = float(shape.bounding_radius_m)

    norm = normalize_obstacle(obs, index=index)
    norm["semi_axes"] = [float(v) for v in shape.semi_axes_abc]
    norm["yaw_deg"] = float(raw_obs.get("yaw_deg", 0.0))
    has_box = "size_lwh" in obs and obs["size_lwh"] is not None
    has_ellipsoid = "semi_axes" in raw_obs and raw_obs["semi_axes"] is not None
    norm["is_ellipsoid"] = bool(has_ellipsoid or has_box)
    norm["box_size_lwh"] = [float(v) for v in obs["size_lwh"]] if has_box else None
    norm["physical_shape"] = (
        "box" if has_box else ("ellipsoid" if has_ellipsoid else "sphere")
    )
    return norm
