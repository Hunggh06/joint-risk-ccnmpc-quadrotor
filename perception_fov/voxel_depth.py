"""Dense MuJoCo Depth Raycaster, Ray-Carving Voxel Grid, and Top-K Voxel Estimator (Option 2)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from perception_fov.fov_sensor import FovCameraOptions
from perception_fov.geometry import quat_to_rot_matrix
from perception_fov.ocbe_fitter import OcbeTracker
from simulation.core.contracts import ObstacleBelief, SphericalObstacle, VehicleBelief
from simulation.estimation.native import (
    ErrorStateEkf,
    EstimationOptions,
    EstimationSnapshot,
    NativeSensorSimulator,
)

VALID_PERCEPTION_MODES = ("voxel_depth", "center_sensor")


@dataclass(frozen=True, slots=True)
class VoxelDepthOptions:
    """Validated configuration for Dense Depth -> Voxel Grid -> Top-K Voxel-Spheres."""

    mode: str = "voxel_depth"
    ray_width: int = 48
    ray_height: int = 36
    omni_ray_yaw: int = 96
    omni_ray_pitch: int = 18
    voxel_size_m: float = 0.25
    ray_depth_sigma_m: float = 0.004
    min_range_m: float = 0.05
    floor_filter_z_m: float = 0.08
    ceiling_filter_z_m: float = 4.5
    unseen_ttl_s: float = 1.8
    static_keep_distance_m: float = 6.5
    dynamic_speed_threshold_mps: float = 0.15
    position_cov_cap_m: float = 0.16
    top_k_voxels: int = 10
    max_map_voxels: int = 300

    def __post_init__(self) -> None:
        m = str(self.mode).strip().lower()
        if m not in VALID_PERCEPTION_MODES:
            raise ValueError(f"perception.mode must be in {VALID_PERCEPTION_MODES}, got {self.mode!r}")
        object.__setattr__(self, "mode", m)
        if int(self.ray_width) < 4 or int(self.ray_height) < 4:
            raise ValueError("perception.ray_width and ray_height must be >= 4")
        if int(self.omni_ray_yaw) < 8 or int(self.omni_ray_pitch) < 3:
            raise ValueError("perception.omni_ray_yaw >= 8 and omni_ray_pitch >= 3")
        if float(self.voxel_size_m) <= 0.05:
            raise ValueError("perception.voxel_size_m must be > 0.05")
        if float(self.ray_depth_sigma_m) < 0.0:
            raise ValueError("perception.ray_depth_sigma_m must be >= 0")
        if float(self.min_range_m) < 0.0:
            raise ValueError("perception.min_range_m must be >= 0")
        if float(self.unseen_ttl_s) <= 0.0:
            raise ValueError("perception.unseen_ttl_s must be > 0")
        if float(self.static_keep_distance_m) <= 0.0:
            raise ValueError("perception.static_keep_distance_m must be > 0")
        if float(self.dynamic_speed_threshold_mps) < 0.0:
            raise ValueError("perception.dynamic_speed_threshold_mps must be >= 0")
        if float(self.position_cov_cap_m) <= 0.0:
            raise ValueError("perception.position_cov_cap_m must be > 0")
        if int(self.top_k_voxels) < 1:
            raise ValueError("perception.top_k_voxels must be >= 1")
        if int(self.max_map_voxels) < int(self.top_k_voxels):
            raise ValueError("perception.max_map_voxels must be >= top_k_voxels")

    @property
    def voxel_circumradius_m(self) -> float:
        """Circumscribed sphere radius sqrt(3)/2 * voxel_size enclosing a full cube."""
        return 0.5 * math.sqrt(3.0) * float(self.voxel_size_m)


@dataclass(slots=True)
class DepthScanFrame:
    """Output of a single simulated depth-camera raycast frame."""

    depth_image: np.ndarray            # (H, W) measured ranges (inf where miss / dropped)
    hit_points_world: np.ndarray       # (N_hit, 3) back-projected 3D hit points above floor
    hit_ranges: np.ndarray             # (N_hit,) measured hit distances
    hit_variances: np.ndarray          # (N_hit,) radial depth variances sigma_d^2
    hit_obs_indices: tuple[int, ...]   # Telemetry only: scene obstacles struck by >=1 ray
    omnidirectional: bool
    tan_h: float
    tan_v: float
    omni_max_el_rad: float


class MuJoCoDepthRaycaster:
    """Vectorized 3D depth raycaster over MuJoCo geometry using ``mj_multiRay``."""

    def __init__(
        self,
        fov_options: FovCameraOptions,
        voxel_options: VoxelDepthOptions,
        seed: int,
        corridor_options: Any = None,
    ) -> None:
        self.fov_options = fov_options
        self.voxel_options = voxel_options
        self.corridor_options = corridor_options
        self._rng = np.random.default_rng(int(seed) + 202)

        # Pinhole FLU ray grid (+X forward, +Y left, +Z up)
        self.tan_h = math.tan(0.5 * math.radians(float(fov_options.hfov_deg)))
        self.tan_v = math.tan(0.5 * math.radians(float(fov_options.vfov_deg)))
        w = int(voxel_options.ray_width)
        h = int(voxel_options.ray_height)
        # Pixel centers in normalized image coordinates (u left->right = +Y->-Y, v bottom->top = -Z->+Z)
        u_vals = np.linspace(self.tan_h * (1.0 - 1.0 / w), -self.tan_h * (1.0 - 1.0 / w), w)
        v_vals = np.linspace(-self.tan_v * (1.0 - 1.0 / h), self.tan_v * (1.0 - 1.0 / h), h)
        uu, vv = np.meshgrid(u_vals, v_vals)  # (H, W)
        dirs_cam = np.stack([np.ones_like(uu), uu, vv], axis=-1)
        dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        self._fov_dirs_b = dirs_cam.reshape(-1, 3)

        # 360-deg omnidirectional ray grid (matching ray count budget for no_fov)
        self.omni_max_el_rad = math.radians(60.0)
        oy = int(voxel_options.omni_ray_yaw)
        op = int(voxel_options.omni_ray_pitch)
        az = np.linspace(-math.pi, math.pi, oy, endpoint=False)
        el = np.linspace(-self.omni_max_el_rad, self.omni_max_el_rad, op)
        az_g, el_g = np.meshgrid(az, el)  # (op, oy)
        ce = np.cos(el_g)
        dirs_omni = np.stack([ce * np.cos(az_g), ce * np.sin(az_g), np.sin(el_g)], axis=-1)
        self._omni_dirs = dirs_omni.reshape(-1, 3)

    def scan(
        self,
        mj_module: Any,
        model: Any,
        data: Any,
        quad_body_id: int,
        obs_geom_to_index: Mapping[int, int],
        mav_pos_w: np.ndarray,
        mav_quat_wxyz: np.ndarray,
        *,
        omnidirectional: bool,
    ) -> DepthScanFrame:
        """Cast rays in MuJoCo and return noisy depth image + filtered 3D point cloud."""
        pnt = np.ascontiguousarray(np.asarray(mav_pos_w, dtype=np.float64).reshape(3))
        if omnidirectional:
            dirs_w = self._omni_dirs
            h_img = int(self.voxel_options.omni_ray_pitch)
            w_img = int(self.voxel_options.omni_ray_yaw)
        else:
            r_wb = quat_to_rot_matrix(mav_quat_wxyz)
            dirs_w = self._fov_dirs_b @ r_wb.T
            h_img = int(self.voxel_options.ray_height)
            w_img = int(self.voxel_options.ray_width)

        nray = int(dirs_w.shape[0])
        vec = np.ascontiguousarray(dirs_w.ravel(), dtype=np.float64)
        geomid = np.empty(nray, dtype=np.int32)
        dist = np.empty(nray, dtype=np.float64)
        max_r = float(self.fov_options.max_range_m)

        mj_module.mj_multiRay(
            model,
            data,
            pnt,
            vec,
            None,
            1,
            int(quad_body_id),
            geomid,
            dist,
            None,
            nray,
            max_r,
        )

        # Valid ray hits inside [min_range_m, max_range_m)
        min_r = float(self.voxel_options.min_range_m)
        raw_hit = (dist >= min_r) & (dist < max_r - 1e-3)
        p_det = float(self.fov_options.prob_detection)
        if p_det < 1.0:
            keep = self._rng.random(nray) <= p_det
            valid_hit = raw_hit & keep
        else:
            valid_hit = raw_hit

        # Build depth map for ray-carving (miss -> max_r, dropped raw hits -> nan so not wrongly carved)
        depth_flat = np.full(nray, max_r, dtype=float)
        dropped = raw_hit & (~valid_hit)
        depth_flat[dropped] = np.nan

        hit_idx = np.flatnonzero(valid_hit)
        if hit_idx.size > 0:
            d_true = dist[hit_idx]
            # Realistic stereo D435 per-pixel quadratic range noise
            sigma_d = float(self.voxel_options.ray_depth_sigma_m) * (1.0 + d_true * d_true)
            noise = self._rng.normal(0.0, sigma_d)
            d_meas = np.clip(d_true + noise, min_r, max_r - 1e-3)
            depth_flat[hit_idx] = d_meas

            pts = pnt[None, :] + d_meas[:, None] * dirs_w[hit_idx]
            # Ground plane / ceiling / planar corridor wall filter with range-adaptive 3-sigma stereo margin
            # (blocks far-range stereo wall speckles from spawning ghost OCBEs while preserving physical occlusion)
            ceil_lim = float(self.voxel_options.ceiling_filter_z_m)
            floor_base = float(self.voxel_options.floor_filter_z_m)
            floor_lim_ray = np.clip(np.maximum(floor_base, 2.5 * sigma_d), floor_base, 0.24)
            corr = self.corridor_options
            if corr is not None and getattr(corr, "enabled", False):
                wm = float(getattr(corr, "wall_filter_margin_m", 0.16))
                wm_ray = np.clip(np.maximum(wm, 3.0 * sigma_d), wm, 0.35)
                if getattr(corr, "has_ceiling", True):
                    ceil_lim_ray = np.minimum(ceil_lim, float(corr.z_max) - wm_ray)
                else:
                    ceil_lim_ray = np.full(pts.shape[0], ceil_lim, dtype=float)
                inside_walls = (
                    (pts[:, 0] > float(corr.x_min) + wm_ray)
                    & (pts[:, 0] < float(corr.x_max) - wm_ray)
                    & (pts[:, 1] > float(corr.y_min) + wm_ray)
                    & (pts[:, 1] < float(corr.y_max) - wm_ray)
                )
            else:
                ceil_lim_ray = np.full(pts.shape[0], ceil_lim, dtype=float)
                inside_walls = np.ones(pts.shape[0], dtype=bool)
            not_floor = (
                (pts[:, 2] > floor_lim_ray)
                & (pts[:, 2] < ceil_lim_ray)
                & inside_walls
            )
            pts_obs = pts[not_floor]
            d_obs = d_meas[not_floor]
            var_obs = (sigma_d[not_floor]) ** 2

            hit_gids = set(int(g) for g in np.unique(geomid[hit_idx]))
            hit_obs = tuple(sorted(obs_geom_to_index[g] for g in hit_gids if g in obs_geom_to_index))
        else:
            pts_obs = np.empty((0, 3), dtype=float)
            d_obs = np.empty((0,), dtype=float)
            var_obs = np.empty((0,), dtype=float)
            hit_obs = ()

        return DepthScanFrame(
            depth_image=depth_flat.reshape(h_img, w_img),
            hit_points_world=pts_obs,
            hit_ranges=d_obs,
            hit_variances=var_obs,
            hit_obs_indices=hit_obs,
            omnidirectional=omnidirectional,
            tan_h=self.tan_h,
            tan_v=self.tan_v,
            omni_max_el_rad=self.omni_max_el_rad,
        )


@dataclass(slots=True)
class _VoxelEntry:
    key: tuple[int, int, int]
    center_w: np.ndarray
    log_odds: float
    pos_var: float
    last_seen_t: float
    confirmed: bool
    is_dynamic: bool = False


def _min_pool_3x3(img: np.ndarray, *, wrap_x: bool) -> np.ndarray:
    """Compute 3x3 local minimum depth ignoring NaNs (nan -> +inf so dropped pixels don't falsely carve)."""
    filled = np.where(np.isfinite(img), img, np.inf)
    h, w = filled.shape
    padded = np.full((h + 2, w + 2), np.inf, dtype=float)
    padded[1:-1, 1:-1] = filled
    padded[0, 1:-1] = filled[0]
    padded[-1, 1:-1] = filled[-1]
    if wrap_x:
        padded[1:-1, 0] = filled[:, -1]
        padded[1:-1, -1] = filled[:, 0]
        padded[0, 0] = filled[0, -1]
        padded[0, -1] = filled[0, 0]
        padded[-1, 0] = filled[-1, -1]
        padded[-1, -1] = filled[-1, 0]
    else:
        padded[:, 0] = padded[:, 1]
        padded[:, -1] = padded[:, -2]

    out = padded[1:-1, 1:-1].copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            cand = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            out = np.minimum(out, cand)
    return out


class VoxelOccupancyMap:
    """Sparse 3D sliding voxel map with inverse ray-carving and bounded anti-amnesia uncertainty."""

    def __init__(
        self,
        fov_options: FovCameraOptions,
        voxel_options: VoxelDepthOptions,
    ) -> None:
        self.fov_options = fov_options
        self.voxel_options = voxel_options
        self._voxels: dict[tuple[int, int, int], _VoxelEntry] = {}
        self._r_voxel = voxel_options.voxel_circumradius_m
        self._quant_var = (0.5 * float(voxel_options.voxel_size_m)) ** 2 / 3.0
        self._ocbe_tracker = OcbeTracker()

    def reset(self) -> None:
        self._voxels.clear()
        self._ocbe_tracker.reset()

    def _quantize(self, points_w: np.ndarray) -> np.ndarray:
        s = float(self.voxel_options.voxel_size_m)
        return np.floor(points_w / s).astype(np.int64)

    def _center_from_key(self, key: tuple[int, int, int]) -> np.ndarray:
        s = float(self.voxel_options.voxel_size_m)
        return (np.array(key, dtype=float) + 0.5) * s

    def update(
        self,
        scan: DepthScanFrame,
        mav_pos_w: np.ndarray,
        mav_quat_wxyz: np.ndarray,
        time_s: float,
        dt: float,
    ) -> None:
        """Carve observed empty voxels, integrate new depth hits, and bound unseen uncertainty."""
        t_now = float(time_s)
        dt_s = max(0.0, float(dt))
        max_var = float(self.voxel_options.position_cov_cap_m) ** 2
        unseen_ttl = float(self.voxel_options.unseen_ttl_s)
        max_keep_dist2 = (float(self.fov_options.max_range_m) + 3.5) ** 2
        mav_p = np.asarray(mav_pos_w, dtype=float).reshape(3)

        # 0. Tag voxels belonging to moving OCBE tracks (v >= dynamic_speed_threshold_mps)
        dyn_regions = self._ocbe_tracker.get_dynamic_track_regions(
            self.voxel_options.dynamic_speed_threshold_mps
        )
        if dyn_regions and self._voxels:
            pad = self._r_voxel + 0.25
            for entry in self._voxels.values():
                if entry.is_dynamic:
                    continue
                c = entry.center_w
                for t_pos, t_axes in dyn_regions:
                    d = np.abs(c - t_pos)
                    if (
                        d[0] <= float(t_axes[0]) + pad
                        and d[1] <= float(t_axes[1]) + pad
                        and d[2] <= float(t_axes[2]) + pad
                    ):
                        entry.is_dynamic = True
                        break

        # 1. Age out expired / far-away voxels and grow unseen variance (anti-amnesia).
        # Static confirmed voxels persist outside FOV until distance > static_keep_distance_m
        # or explicitly cleared by inverse ray-carving; dynamic/unconfirmed voxels use unseen_ttl_s.
        static_keep_dist2 = float(self.voxel_options.static_keep_distance_m) ** 2
        var_growth = 0.04 * dt_s
        to_delete: list[tuple[int, int, int]] = []
        for k, entry in self._voxels.items():
            d2 = float(np.sum((entry.center_w - mav_p) ** 2))
            if entry.confirmed and not entry.is_dynamic:
                if d2 > static_keep_dist2:
                    to_delete.append(k)
                    continue
            else:
                if (t_now - entry.last_seen_t) > unseen_ttl or d2 > max_keep_dist2:
                    to_delete.append(k)
                    continue
            entry.pos_var = min(max_var, entry.pos_var + var_growth)
        for k in to_delete:
            del self._voxels[k]

        # 2. Vectorized Inverse Frustum / 360° Ray-Carving (clears moving obstacle ghosts)
        if self._voxels:
            keys_list = list(self._voxels.keys())
            centers = np.asarray([self._voxels[k].center_w for k in keys_list], dtype=float)
            d_img = scan.depth_image
            h_img, w_img = d_img.shape
            d_min_3x3 = _min_pool_3x3(d_img, wrap_x=scan.omnidirectional)
            rel_w = centers - mav_p[None, :]
            ranges = np.linalg.norm(rel_w, axis=1)

            if scan.omnidirectional:
                az = np.arctan2(rel_w[:, 1], rel_w[:, 0])
                el = np.arcsin(np.clip(rel_w[:, 2] / np.maximum(ranges, 1e-9), -1.0, 1.0))
                in_cone = (
                    (ranges > float(self.voxel_options.min_range_m) + 0.1)
                    & (ranges < float(self.fov_options.max_range_m) - 0.15)
                    & (np.abs(el) < scan.omni_max_el_rad * 0.92)
                )
                cols = np.mod(np.round(((az + math.pi) / (2.0 * math.pi)) * w_img).astype(int), w_img)
                rows = np.clip(
                    np.round(((el + scan.omni_max_el_rad) / (2.0 * scan.omni_max_el_rad)) * (h_img - 1)).astype(int),
                    0,
                    h_img - 1,
                )
            else:
                r_wb = quat_to_rot_matrix(mav_quat_wxyz)
                rel_b = rel_w @ r_wb  # World-to-Body rotation
                xb = np.maximum(rel_b[:, 0], 1e-6)
                ty = rel_b[:, 1] / xb
                tz = rel_b[:, 2] / xb
                in_cone = (
                    (rel_b[:, 0] > float(self.voxel_options.min_range_m) + 0.1)
                    & (ranges < float(self.fov_options.max_range_m) - 0.15)
                    & (np.abs(ty) < scan.tan_h * 0.92)
                    & (np.abs(tz) < scan.tan_v * 0.92)
                )
                cols = np.clip(
                    np.round(((scan.tan_h - ty) / (2.0 * scan.tan_h)) * (w_img - 1)).astype(int),
                    0,
                    w_img - 1,
                )
                rows = np.clip(
                    np.round(((tz + scan.tan_v) / (2.0 * scan.tan_v)) * (h_img - 1)).astype(int),
                    0,
                    h_img - 1,
                )

            carve_margin = 1.25 * self._r_voxel
            for i in np.flatnonzero(in_cone):
                ray_d = float(d_min_3x3[rows[i], cols[i]])
                if math.isfinite(ray_d) and (ranges[i] + carve_margin) < ray_d:
                    vk = keys_list[i]
                    entry = self._voxels[vk]
                    entry.log_odds -= 1.35
                    entry.is_dynamic = True
                    if entry.log_odds <= 0.0:
                        del self._voxels[vk]

        # 3. Integrate observed depth hits into sparse voxel map
        if scan.hit_points_world.shape[0] > 0:
            ijk = self._quantize(scan.hit_points_world)
            uniq_keys, inv, counts = np.unique(ijk, axis=0, return_inverse=True, return_counts=True)
            for u_idx in range(uniq_keys.shape[0]):
                key = (int(uniq_keys[u_idx, 0]), int(uniq_keys[u_idx, 1]), int(uniq_keys[u_idx, 2]))
                mask = inv == u_idx
                cnt = int(counts[u_idx])
                min_d = float(np.min(scan.hit_ranges[mask]))
                min_var = float(np.min(scan.hit_variances[mask]))

                # Close hits (<= 1.6m) or multi-ray hits (>= 2 rays) confirm immediately;
                # isolated single-pixel far hits require corroboration to reject range speckles.
                if cnt >= 2 or min_d <= 1.6:
                    odds_inc = 0.85 * min(cnt, 3)
                    instant_confirm = True
                else:
                    odds_inc = 0.40
                    instant_confirm = False

                meas_var = min(max_var, max(self._quant_var, min_var))
                existing = self._voxels.get(key)
                if existing is not None:
                    existing.log_odds = min(3.5, existing.log_odds + odds_inc)
                    existing.pos_var = min(existing.pos_var, meas_var)
                    existing.last_seen_t = t_now
                    if existing.log_odds >= 0.75 or instant_confirm:
                        existing.confirmed = True
                else:
                    self._voxels[key] = _VoxelEntry(
                        key=key,
                        center_w=self._center_from_key(key),
                        log_odds=min(3.5, odds_inc),
                        pos_var=meas_var,
                        last_seen_t=t_now,
                        confirmed=(instant_confirm or odds_inc >= 0.75),
                    )

        # Keep map bounded by distance to drone if extremely large
        max_v = int(self.voxel_options.max_map_voxels)
        if len(self._voxels) > max_v:
            sorted_items = sorted(
                self._voxels.items(),
                key=lambda kv: float(np.sum((kv[1].center_w - mav_p) ** 2)),
            )
            self._voxels = dict(sorted_items[:max_v])

    def build_obstacle_beliefs(
        self,
        horizon_steps: int,
        mav_pos: np.ndarray | None = None,
        time_s: float = 0.0,
        dt: float = 0.05,
        use_ocbe: bool = True,
    ) -> tuple[ObstacleBelief, ...]:
        """Export confirmed occupied voxels as unified OCBE EllipsoidalObstacle beliefs for CC-MPC."""
        confirmed_entries = [entry for entry in self._voxels.values() if entry.confirmed]
        pos = np.asarray(mav_pos, dtype=float).reshape(3) if mav_pos is not None else np.array([0.0, 0.0, 1.0])

        if use_ocbe:
            if not confirmed_entries:
                return self._ocbe_tracker.update_and_build_beliefs(
                    np.empty((0, 3), dtype=float),
                    np.empty((0,), dtype=float),
                    pos,
                    self._r_voxel,
                    horizon_steps,
                    time_s=float(time_s),
                    dt=float(dt),
                )
            centers = np.asarray([e.center_w for e in confirmed_entries], dtype=float)
            variances = np.asarray([e.pos_var for e in confirmed_entries], dtype=float)
            last_seens = np.asarray([e.last_seen_t for e in confirmed_entries], dtype=float)
            return self._ocbe_tracker.update_and_build_beliefs(
                centers,
                variances,
                pos,
                self._r_voxel,
                horizon_steps,
                time_s=float(time_s),
                dt=float(dt),
                voxel_last_seens=last_seens,
            )

        # Legacy fallback for individual voxel sphere debugging
        r_vox = self._r_voxel
        shape = SphericalObstacle(r_vox)
        beliefs: list[ObstacleBelief] = []
        steps = int(horizon_steps) + 1
        for key, entry in self._voxels.items():
            if not entry.confirmed:
                continue
            mean6 = np.array([entry.center_w[0], entry.center_w[1], entry.center_w[2], 0.0, 0.0, 0.0], dtype=float)
            cov6 = np.diag([entry.pos_var, entry.pos_var, entry.pos_var, 1e-4, 1e-4, 1e-4])
            pred = np.repeat(entry.center_w.reshape(1, 3), steps, axis=0)
            beliefs.append(
                ObstacleBelief(
                    mean_state_6=mean6,
                    covariance_6=cov6,
                    shape=shape,
                    name=f"vox_{key[0]}_{key[1]}_{key[2]}",
                    predicted_positions=pred,
                )
            )
        return tuple(beliefs)


class VoxelDepthEstimator:
    """12D Vehicle ESEKF + Real MuJoCo Depth Raycast Voxel Occupancy Estimator (zero truth leak)."""

    def __init__(
        self,
        estimation_options: EstimationOptions,
        fov_options: FovCameraOptions,
        voxel_options: VoxelDepthOptions,
        n_scene_obstacles: int,
        *,
        horizon_steps: int,
        timestep_s: float,
        omnidirectional: bool,
        corridor_options: Any = None,
    ) -> None:
        self.estimation_options = estimation_options
        self.fov_options = fov_options
        self.voxel_options = voxel_options
        self.corridor_options = corridor_options
        self.n_scene_obstacles = int(n_scene_obstacles)
        self.horizon_steps = int(horizon_steps)
        self.timestep_s = float(timestep_s)
        self.omnidirectional = bool(omnidirectional)

        self.vehicle_sensor = NativeSensorSimulator(estimation_options.sensor, estimation_options.seed)
        self.vehicle_filter = ErrorStateEkf(
            estimation_options.vehicle_filter,
            minimum_covariance_eigenvalue=estimation_options.minimum_covariance_eigenvalue,
        )
        self.raycaster = MuJoCoDepthRaycaster(
            fov_options, voxel_options, estimation_options.seed, corridor_options=corridor_options
        )
        self.voxel_map = VoxelOccupancyMap(fov_options, voxel_options)

        self.tracked_mask = np.zeros(0, dtype=bool)
        self.visible_mask = np.zeros(self.n_scene_obstacles, dtype=bool)
        self.seen_obstacle_ever = np.zeros(self.n_scene_obstacles, dtype=bool)
        self.last_voxel_centers = np.empty((0, 3), dtype=float)
        self.last_hit_points = np.empty((0, 3), dtype=float)

    def _step_voxel_perception(
        self,
        vehicle_belief_or_truth: np.ndarray,
        mj_module: Any,
        model: Any,
        data: Any,
        quad_body_id: int,
        obs_geom_to_index: Mapping[int, int],
        time_s: float,
        dt: float,
    ) -> tuple[ObstacleBelief, ...]:
        mav_pos = np.asarray(vehicle_belief_or_truth, dtype=float)[:3]
        mav_quat = np.asarray(vehicle_belief_or_truth, dtype=float)[6:10]
        scan = self.raycaster.scan(
            mj_module,
            model,
            data,
            quad_body_id,
            obs_geom_to_index,
            mav_pos,
            mav_quat,
            omnidirectional=self.omnidirectional,
        )
        self.voxel_map.update(scan, mav_pos, mav_quat, time_s=time_s, dt=dt)

        # Record strictly for telemetry/visualization (never passed to controller)
        self.visible_mask[:] = False
        for idx in scan.hit_obs_indices:
            if 0 <= idx < self.n_scene_obstacles:
                self.visible_mask[idx] = True
                self.seen_obstacle_ever[idx] = True
        self.last_hit_points = scan.hit_points_world.copy()

        beliefs = self.voxel_map.build_obstacle_beliefs(
            self.horizon_steps,
            mav_pos=mav_pos,
            time_s=time_s,
            dt=dt,
        )
        self.tracked_mask = np.ones(len(beliefs), dtype=bool)
        self.last_voxel_centers = (
            np.asarray([b.mean_state_6[:3] for b in beliefs], dtype=float)
            if beliefs
            else np.empty((0, 3), dtype=float)
        )
        return beliefs

    def reset(
        self,
        vehicle_truth_13: np.ndarray,
        obstacle_truth_positions: np.ndarray,
        *,
        mj_module: Any,
        model: Any,
        data: Any,
        quad_body_id: int,
        obs_geom_to_index: Mapping[int, int],
    ) -> EstimationSnapshot:
        """Reset ESEKF and populate initial voxel map strictly from depth rays at t=0."""
        self.vehicle_sensor.reset(len(obstacle_truth_positions))
        v_frame = self.vehicle_sensor.sample(
            vehicle_truth_13, obstacle_truth_positions, dt=0.0, force_measurements=True
        )
        if v_frame.vehicle is None:
            raise RuntimeError("Vehicle startup measurement unavailable")
        self.vehicle_filter.reset(v_frame.vehicle)
        self.voxel_map.reset()
        self.seen_obstacle_ever[:] = False

        beliefs = self._step_voxel_perception(
            vehicle_truth_13,
            mj_module,
            model,
            data,
            quad_body_id,
            obs_geom_to_index,
            time_s=0.0,
            dt=0.0,
        )
        return EstimationSnapshot(
            vehicle_belief=self.vehicle_filter.belief,
            obstacle_beliefs=beliefs,
            vehicle_measurement_available=True,
            obstacle_measurement_available=self.visible_mask.copy(),
            vehicle_measurement_state_13=v_frame.vehicle.state_13.copy(),
            obstacle_measurement_positions=np.full((self.n_scene_obstacles, 3), np.nan, dtype=float),
        )

    def advance(
        self,
        vehicle_truth_13: np.ndarray,
        obstacle_truth_positions: np.ndarray,
        previous_control_4: np.ndarray,
        *,
        dt: float,
        time_s: float,
        mj_module: Any,
        model: Any,
        data: Any,
        quad_body_id: int,
        obs_geom_to_index: Mapping[int, int],
    ) -> EstimationSnapshot:
        """Advance vehicle ESEKF and voxel grid one control period."""
        self.vehicle_filter.predict(previous_control_4, dt)
        v_frame = self.vehicle_sensor.sample(vehicle_truth_13, obstacle_truth_positions, dt=dt)
        self.vehicle_filter.update(v_frame.vehicle)

        beliefs = self._step_voxel_perception(
            vehicle_truth_13,
            mj_module,
            model,
            data,
            quad_body_id,
            obs_geom_to_index,
            time_s=time_s,
            dt=dt,
        )
        return EstimationSnapshot(
            vehicle_belief=self.vehicle_filter.belief,
            obstacle_beliefs=beliefs,
            vehicle_measurement_available=v_frame.vehicle is not None,
            obstacle_measurement_available=self.visible_mask.copy(),
            vehicle_measurement_state_13=(
                None if v_frame.vehicle is None else v_frame.vehicle.state_13.copy()
            ),
            obstacle_measurement_positions=np.full((self.n_scene_obstacles, 3), np.nan, dtype=float),
        )
