"""Occlusion-Compensated Bounding Ellipsoids (OCBE) Fitter & Spatial Tracker.

Converts sparse occupied/confirmed voxels from 2.5D depth cameras into unified
conservative EllipsoidalObstacle representations (1 obstacle = 1 ellipsoid),
completely resolving the slot-starvation issue in CC-MPC (K=6) without truth leaks
or dependency on high-frequency temporal carving.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from perception_fov.geometry import EllipsoidalObstacle
from simulation.core.contracts import ObstacleBelief


@dataclass
class _TrackRecord:
    track_id: int
    name: str
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    kf_cov: np.ndarray  # (3, 3, 3) decoupled [p, v, a] covariances per axis
    semi_axes: np.ndarray
    pos_var: float
    last_seen_t: float
    hit_count: int = 1
    miss_count: int = 0


def cluster_confirmed_voxels(
    centers: np.ndarray,
    max_dist: float = 0.50,
) -> list[list[int]]:
    """Group 3D voxel centers into connected obstacle clusters using spatial grid hashing.

    Time complexity: O(N), space complexity: O(N).
    Ensures adjacent voxels of the same column are merged while distinct pillars
    separated by > 1.0m are strictly kept separate.
    """
    n = centers.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    cell_size = float(max_dist)
    grid: dict[tuple[int, int, int], list[int]] = {}
    for i in range(n):
        cx = int(math.floor(centers[i, 0] / cell_size))
        cy = int(math.floor(centers[i, 1] / cell_size))
        cz = int(math.floor(centers[i, 2] / cell_size))
        key = (cx, cy, cz)
        grid.setdefault(key, []).append(i)

    visited = np.zeros(n, dtype=bool)
    clusters: list[list[int]] = []
    max_d2 = cell_size * cell_size

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        cluster = [i]
        queue = [i]

        while queue:
            curr_idx = queue.pop(0)
            curr_p = centers[curr_idx]
            cx = int(math.floor(curr_p[0] / cell_size))
            cy = int(math.floor(curr_p[1] / cell_size))
            cz = int(math.floor(curr_p[2] / cell_size))

            # Inspect 27 neighboring spatial hash buckets
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for dk in (-1, 0, 1):
                        neigh_key = (cx + di, cy + dj, cz + dk)
                        bucket = grid.get(neigh_key)
                        if not bucket:
                            continue
                        for cand_idx in bucket:
                            if not visited[cand_idx]:
                                diff = centers[cand_idx] - curr_p
                                if float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]) <= max_d2:
                                    visited[cand_idx] = True
                                    cluster.append(cand_idx)
                                    queue.append(cand_idx)

        clusters.append(cluster)

    return clusters


def fit_instantaneous_ocbe(
    cluster_points: np.ndarray,
    mav_pos: np.ndarray,
    r_voxel: float,
    min_radius_m: float = 0.22,
    max_radius_m: float = 0.45,
    min_semi_z_m: float = 0.25,
    point_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a conservative Z-aligned Bounding Ellipsoid to a 2.5D front-surface point cluster.

    Applies the Instantaneous Lateral Symmetry Prior with optional temporal recency
    weights so self-occluded ghost trails behind moving obstacles cannot bias the centroid:
    1. Computes recency-weighted front-surface centroid in XY.
    2. Measures lateral width W_front on active (high-weight) points perpendicular to LOS.
    3. Estimates radius R_est = 0.65 * W_front + r_voxel, clamped to [min_radius, max_radius].
    4. Offsets centroid backward along LOS by R_est to enclose the occluded rear.
    5. Sets semi-axes to [R_est, R_est, c_z] (Z-aligned isotropic XY cylinder-ellipsoid).

    Returns:
        (center_xyz, semi_axes_abc)
    """
    pts = np.asarray(cluster_points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        raise ValueError("cluster_points must be non-empty (M, 3)")

    if point_weights is not None and len(point_weights) == pts.shape[0]:
        w = np.maximum(np.asarray(point_weights, dtype=float), 0.0)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            w = np.ones(pts.shape[0], dtype=float)
            w_sum = float(pts.shape[0])
        w_norm = w / w_sum
        active_mask = w >= (0.25 * float(np.max(w)))
        pts_active = pts[active_mask] if np.any(active_mask) else pts
    else:
        w_norm = np.full(pts.shape[0], 1.0 / pts.shape[0], dtype=float)
        pts_active = pts

    # 1. Height extents along vertical Z (using active points so stale heights don't distort)
    z_min = float(np.min(pts_active[:, 2])) - float(r_voxel)
    z_max = float(np.max(pts_active[:, 2])) + float(r_voxel)
    c_z = max((z_max - z_min) / 2.0, float(min_semi_z_m))
    mu_z = (z_min + z_max) / 2.0

    # 2. Recency-weighted front surface centroid in XY (smooth, immune to ghost trails)
    mu_front_xy = np.sum(pts[:, :2] * w_norm[:, None], axis=0)

    # 3. Line-of-sight vector from drone to cluster front
    to_obs = mu_front_xy - mav_pos[:2]
    dist_xy = float(np.linalg.norm(to_obs))
    if dist_xy > 1e-4:
        u_ray = to_obs / dist_xy
    else:
        u_ray = np.array([0.0, 1.0], dtype=float)

    # 4. Lateral axis perpendicular to line of sight (evaluated on active points)
    v_lat = np.array([-u_ray[1], u_ray[0]], dtype=float)
    q_lat = (pts_active[:, :2] - mu_front_xy[None, :]) @ v_lat
    w_front = float(np.max(q_lat) - np.min(q_lat))

    # 5. Symmetric radius estimate & Centroid backward offset
    # Use diagonal circumscribing factor (0.65) so box corners never protrude
    r_est = float(np.clip(0.65 * w_front + float(r_voxel), float(min_radius_m), float(max_radius_m)))
    mu_xy = mu_front_xy + r_est * u_ray

    center = np.array([mu_xy[0], mu_xy[1], mu_z], dtype=float)
    semi_axes = np.array([r_est, r_est, c_z], dtype=float)
    return center, semi_axes


def _init_ca_kf_cov(pos_var: float) -> np.ndarray:
    """Initialize 3 decoupled 3x3 Constant-Acceleration KF covariances [p, v, a]."""
    p0 = np.diag([max(float(pos_var), 0.01), 4.0, 16.0]).astype(float)
    return np.repeat(p0[None, :, :], 3, axis=0)


def _ca_kf_predict_update(
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    kf_cov: np.ndarray,
    meas_pos: np.ndarray,
    meas_var: float,
    dt: float,
    *,
    jerk_std_mps3: float = 35.0,
    accel_tau_s: float = 0.35,
    max_velocity_mps: float = 5.5,
    max_accel_mps2: float = 32.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 1 step of 9-state (3x decoupled 3D) Singer-damped Constant-Acceleration KF."""
    dt_s = max(float(dt), 0.01)
    gamma_a = math.exp(-dt_s / max(float(accel_tau_s), 0.05))
    F = np.array(
        [
            [1.0, dt_s, 0.5 * dt_s * dt_s],
            [0.0, 1.0, dt_s],
            [0.0, 0.0, gamma_a],
        ],
        dtype=float,
    )
    q_scale = float(jerk_std_mps3) ** 2
    dt2 = dt_s * dt_s
    dt3 = dt2 * dt_s
    dt4 = dt3 * dt_s
    dt5 = dt4 * dt_s
    Q = q_scale * np.array(
        [
            [dt5 / 20.0, dt4 / 8.0, dt3 / 6.0],
            [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0],
            [dt3 / 6.0, dt2 / 2.0, dt_s],
        ],
        dtype=float,
    )
    r_meas = max(float(meas_var), 0.005)
    new_pos = np.empty(3, dtype=float)
    new_vel = np.empty(3, dtype=float)
    new_acc = np.empty(3, dtype=float)
    new_cov = np.empty((3, 3, 3), dtype=float)

    for axis in range(3):
        s_prev = np.array([pos[axis], vel[axis], acc[axis]], dtype=float)
        s_pred = F @ s_prev
        p_pred = F @ kf_cov[axis] @ F.T + Q
        innov = float(meas_pos[axis]) - s_pred[0]
        S = p_pred[0, 0] + r_meas
        K = p_pred[:, 0] / max(S, 1e-12)
        s_upd = s_pred + K * innov
        I_KH = np.eye(3, dtype=float)
        I_KH[:, 0] -= K
        p_upd = I_KH @ p_pred @ I_KH.T + np.outer(K, K) * r_meas
        p_upd = 0.5 * (p_upd + p_upd.T)
        new_pos[axis] = s_upd[0]
        new_vel[axis] = s_upd[1]
        new_acc[axis] = s_upd[2]
        new_cov[axis] = p_upd

    v_mag = float(np.linalg.norm(new_vel))
    if v_mag > float(max_velocity_mps):
        new_vel = (new_vel / v_mag) * float(max_velocity_mps)
    a_mag = float(np.linalg.norm(new_acc))
    if a_mag > float(max_accel_mps2):
        new_acc = (new_acc / a_mag) * float(max_accel_mps2)
    return new_pos, new_vel, new_acc, new_cov


class OcbeTracker:
    """Multi-obstacle spatial cluster tracker with 9-state CA-KF and anisotropic uncertainty."""

    def __init__(
        self,
        match_dist_threshold_m: float = 0.90,
        max_miss_frames: int = 3,
        velocity_ema_alpha: float = 0.40,
        max_velocity_mps: float = 5.5,
        min_dynamic_track_age: int = 3,
    ) -> None:
        self.match_dist_threshold_m = float(match_dist_threshold_m)
        self.max_miss_frames = int(max_miss_frames)
        self.velocity_ema_alpha = float(velocity_ema_alpha)
        self.max_velocity_mps = float(max_velocity_mps)
        self.min_dynamic_track_age = max(1, int(min_dynamic_track_age))
        self._tracks: dict[int, _TrackRecord] = {}
        self._next_id = 0

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 0

    def get_dynamic_track_regions(
        self,
        speed_threshold_mps: float = 0.15,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return (center_xyz, semi_axes_abc) for tracked clusters moving >= speed_threshold_mps."""
        thr = float(speed_threshold_mps)
        regions: list[tuple[np.ndarray, np.ndarray]] = []
        for rec in self._tracks.values():
            if float(np.linalg.norm(rec.vel)) >= thr:
                regions.append((rec.pos.copy(), rec.semi_axes.copy()))
        return regions

    def update_and_build_beliefs(
        self,
        voxel_centers: np.ndarray,
        voxel_variances: np.ndarray,
        mav_pos: np.ndarray,
        r_voxel: float,
        horizon_steps: int,
        time_s: float,
        dt: float,
        voxel_last_seens: np.ndarray | None = None,
    ) -> tuple[ObstacleBelief, ...]:
        """Convert confirmed voxels into tracked ObstacleBeliefs with EllipsoidalObstacle shapes."""
        n_voxels = voxel_centers.shape[0]
        if n_voxels == 0:
            eff_dt = max(float(dt), 0.01)
            to_remove: list[int] = []
            for tid, rec in self._tracks.items():
                rec.miss_count += 1
                if rec.miss_count > self.max_miss_frames:
                    to_remove.append(tid)
                else:
                    rec.pos += rec.vel * eff_dt
                    rec.pos_var = min(0.16, rec.pos_var + 0.04 * eff_dt)
            for tid in to_remove:
                del self._tracks[tid]

            beliefs: list[ObstacleBelief] = []
            steps = int(horizon_steps) + 1
            sorted_tracks = sorted(self._tracks.values(), key=lambda t: t.track_id)
            for tr in sorted_tracks:
                shape = EllipsoidalObstacle(
                    semi_axes_abc=tr.semi_axes.copy(),
                    yaw_rad=0.0,
                )
                mean6 = np.array([tr.pos[0], tr.pos[1], tr.pos[2], tr.vel[0], tr.vel[1], tr.vel[2]], dtype=float)
                cov6 = np.diag([tr.pos_var, tr.pos_var, tr.pos_var, 0.04, 0.04, 0.04])
                pred = np.array([tr.pos + k * dt * tr.vel for k in range(steps)], dtype=float)
                beliefs.append(
                    ObstacleBelief(
                        mean_state_6=mean6,
                        covariance_6=cov6,
                        shape=shape,
                        name=tr.name,
                        predicted_positions=pred,
                    )
                )
            return tuple(beliefs)

        # 1. Cluster voxels
        clusters = cluster_confirmed_voxels(voxel_centers, max_dist=max(0.45, 1.8 * r_voxel))

        # 2. Fit OCBE for each cluster using smooth exponential recency weighting
        # so self-occluded ghost trails behind moving obstacles decay rapidly without
        # inducing hard-threshold step jitter on static obstacles.
        fresh_window_s = max(2.5 * float(dt), 0.12)
        recency_tau_s = max(2.0 * float(dt), 0.10)
        has_timestamps = (
            voxel_last_seens is not None and len(voxel_last_seens) == n_voxels
        )
        cluster_fits: list[tuple[np.ndarray, np.ndarray, float, bool]] = []
        for c_indices in clusters:
            pts = voxel_centers[c_indices]
            vars_pts = voxel_variances[c_indices]
            is_fresh = True
            weights = None
            if has_timestamps:
                ages = np.maximum(0.0, float(time_s) - np.asarray(voxel_last_seens[c_indices], dtype=float))
                min_age = float(np.min(ages))
                is_fresh = min_age <= fresh_window_s
                rel_ages = ages - min_age
                weights = np.exp(-rel_ages / recency_tau_s)
            center, semi_axes = fit_instantaneous_ocbe(
                pts, mav_pos, r_voxel, point_weights=weights
            )
            pos_var = float(np.min(vars_pts)) if len(vars_pts) else 0.01
            cluster_fits.append((center, semi_axes, pos_var, is_fresh))

        # 3. Associate with existing tracks via greedy nearest neighbor
        matched_cluster_indices: set[int] = set()
        matched_track_ids: set[int] = set()

        if self._tracks and cluster_fits:
            track_ids = list(self._tracks.keys())
            d_mat = np.full((len(track_ids), len(cluster_fits)), np.inf, dtype=float)
            for ti, tid in enumerate(track_ids):
                t_pos = self._tracks[tid].pos
                for ci, (c_pos, _, _, _) in enumerate(cluster_fits):
                    d_mat[ti, ci] = float(np.linalg.norm(t_pos - c_pos))

            # Greedy match in ascending distance order
            while True:
                min_val = float(np.min(d_mat))
                if min_val > self.match_dist_threshold_m or not math.isfinite(min_val):
                    break
                ti, ci = np.unravel_index(np.argmin(d_mat), d_mat.shape)
                tid = track_ids[ti]
                matched_track_ids.add(tid)
                matched_cluster_indices.add(int(ci))

                # Update existing track via 9-state Constant-Acceleration KF
                rec = self._tracks[tid]
                c_pos, c_axes, c_var, is_fresh = cluster_fits[ci]
                eff_dt = max(float(dt), 0.01)
                if is_fresh:
                    _, upd_vel, upd_acc, upd_cov = _ca_kf_predict_update(
                        rec.pos,
                        rec.vel,
                        rec.acc,
                        rec.kf_cov,
                        c_pos,
                        c_var,
                        eff_dt,
                        max_velocity_mps=self.max_velocity_mps,
                    )
                    rec.pos = c_pos.copy()
                    rec.vel = upd_vel
                    rec.acc = upd_acc
                    rec.kf_cov = upd_cov
                    rec.semi_axes = 0.70 * rec.semi_axes + 0.30 * c_axes
                    rec.pos_var = c_var
                    rec.last_seen_t = time_s
                    rec.hit_count += 1
                else:
                    # Unseen cluster (anti-amnesia TTL): keep static pillars frozen,
                    # but coast moving obstacles forward along their estimated velocity
                    # and inflate position variance so blind-spot sweepers are not frozen behind.
                    v_spd = float(np.linalg.norm(rec.vel))
                    if v_spd > 0.15 and rec.hit_count >= self.min_dynamic_track_age:
                        rec.pos = rec.pos + rec.vel * eff_dt
                        rec.vel = 0.94 * rec.vel
                        rec.acc = 0.80 * rec.acc
                        rec.pos_var = min(0.16, max(rec.pos_var, c_var) + 0.12 * eff_dt)
                    else:
                        rec.vel = 0.85 * rec.vel
                        rec.acc = 0.70 * rec.acc
                        rec.pos_var = min(0.16, max(rec.pos_var, c_var) + 0.04 * eff_dt)
                rec.miss_count = 0

                d_mat[ti, :] = np.inf
                d_mat[:, ci] = np.inf

        # 4. Create new tracks for unmatched clusters
        for ci, (c_pos, c_axes, c_var, _is_fresh) in enumerate(cluster_fits):
            if ci not in matched_cluster_indices:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _TrackRecord(
                    track_id=tid,
                    name=f"ocbe_{tid}",
                    pos=c_pos.copy(),
                    vel=np.zeros(3, dtype=float),
                    acc=np.zeros(3, dtype=float),
                    kf_cov=_init_ca_kf_cov(c_var),
                    semi_axes=c_axes.copy(),
                    pos_var=c_var,
                    last_seen_t=time_s,
                    hit_count=1,
                    miss_count=0,
                )

        # 5. Handle unmatched existing tracks (coasting / pruning)
        to_remove: list[int] = []
        for tid, rec in self._tracks.items():
            if tid not in matched_track_ids and tid in self._tracks:
                rec.miss_count += 1
                if rec.miss_count > self.max_miss_frames:
                    to_remove.append(tid)
                else:
                    # Coast linearly for transient occlusion & expand uncertainty
                    eff_dt = max(float(dt), 0.01)
                    rec.pos += rec.vel * eff_dt
                    rec.pos_var = min(0.16, rec.pos_var + 0.04 * eff_dt)
        for tid in to_remove:
            del self._tracks[tid]

        # 6. Build and export ObstacleBelief tuple sorted deterministically by track_id
        beliefs: list[ObstacleBelief] = []
        steps = int(horizon_steps) + 1
        sorted_tracks = sorted(self._tracks.values(), key=lambda t: t.track_id)

        for tr in sorted_tracks:
            v_spd = float(np.linalg.norm(tr.vel))
            a_mag = float(np.linalg.norm(tr.acc))
            # Track-age persistence gate (hit_count >= min_dynamic_track_age) rejects
            # voxel-centroid jitter on static pillars; smooth ramp avoids step discontinuities.
            if tr.hit_count >= self.min_dynamic_track_age and v_spd > 0.18:
                alpha_dyn = float(np.clip((v_spd - 0.18) / 0.32, 0.0, 1.0))
                u_v = tr.vel / v_spd
                rel = tr.pos - mav_pos
                dist_m = float(np.linalg.norm(rel))
                v_close = max(0.0, -float(np.dot(tr.vel, rel / max(dist_m, 1e-3))))
                dt_eff = float(np.clip(dist_m / max(v_close, 0.5), 0.0, 0.6))
                a_along = abs(float(np.dot(tr.acc, u_v)))
                dyn_sweep = alpha_dyn * min(
                    0.28,
                    0.12 * v_spd * (dt_eff / 0.6) + 0.008 * a_along * (dt_eff * dt_eff),
                )
                eff_axes = tr.semi_axes + dyn_sweep * np.abs(u_v)
                outer_uv = np.outer(u_v, u_v)
                p_var_dyn = alpha_dyn * min(0.08, 0.015 * v_spd + 0.0015 * a_mag)
                v_var_dyn = alpha_dyn * min(0.45, 0.08 * v_spd + 0.015 * a_mag)
                cov6 = np.zeros((6, 6), dtype=float)
                cov6[:3, :3] = np.eye(3, dtype=float) * tr.pos_var + p_var_dyn * outer_uv
                cov6[3:, 3:] = np.eye(3, dtype=float) * 0.01 + v_var_dyn * outer_uv
                lead_dt = 0.08 * alpha_dyn
                pos_eff = tr.pos + lead_dt * tr.vel
            else:
                eff_axes = tr.semi_axes.copy()
                cov6 = np.diag([tr.pos_var, tr.pos_var, tr.pos_var, 0.01, 0.01, 0.01])
                pos_eff = tr.pos.copy()

            shape = EllipsoidalObstacle(
                semi_axes_abc=eff_axes,
                yaw_rad=0.0,
            )
            mean6 = np.array([pos_eff[0], pos_eff[1], pos_eff[2], tr.vel[0], tr.vel[1], tr.vel[2]], dtype=float)
            pred = np.array([pos_eff + k * dt * tr.vel for k in range(steps)], dtype=float)

            beliefs.append(
                ObstacleBelief(
                    mean_state_6=mean6,
                    covariance_6=cov6,
                    shape=shape,
                    name=tr.name,
                    predicted_positions=pred,
                )
            )

        return tuple(beliefs)
