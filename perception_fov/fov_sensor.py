"""3D Quaternion Depth Camera (FOV) and Anti-Amnesia Kalman Tracker (ICRA 2020)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from perception_fov.geometry import (
    EllipsoidalObstacle,
    box_to_ellipsoid_axes,
    quat_to_rot_matrix,
)
from simulation.core.contracts import ObstacleBelief, VehicleBelief
from simulation.estimation.native import (
    ConstantVelocityObstacleFilter,
    ErrorStateEkf,
    EstimationOptions,
    EstimationSnapshot,
    NativeSensorSimulator,
    ObstacleMeasurement,
)


@dataclass(frozen=True, slots=True)
class FovCameraOptions:
    """Validated 3D depth-camera FOV and noise parameters."""

    hfov_deg: float = 87.0
    vfov_deg: float = 58.0
    max_range_m: float = 5.0
    depth_sigma_range_m: float = 0.02
    depth_sigma_angular_rad: float = 0.01
    prob_detection: float = 0.98
    velocity_cov_cap_mps2: float = 0.75
    position_cov_cap_m: float = 0.38
    unseen_vel_decay_tau_s: float = 2.0
    association_chi2_gate: float = 25.0
    known_at_start: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 10.0 <= float(self.hfov_deg) <= 170.0:
            raise ValueError("fov.hfov_deg must be in [10, 170]")
        if not 10.0 <= float(self.vfov_deg) <= 170.0:
            raise ValueError("fov.vfov_deg must be in [10, 170]")
        if float(self.max_range_m) <= 0.2:
            raise ValueError("fov.max_range_m must be > 0.2")
        if float(self.depth_sigma_range_m) < 0.0 or float(self.depth_sigma_angular_rad) < 0.0:
            raise ValueError("depth sensor noise stds must be >= 0")
        if not 0.0 < float(self.prob_detection) <= 1.0:
            raise ValueError("fov.prob_detection must be in (0, 1]")
        if float(self.velocity_cov_cap_mps2) <= 0.0:
            raise ValueError("fov.velocity_cov_cap_mps2 must be > 0")
        if float(self.position_cov_cap_m) <= 0.0:
            raise ValueError("fov.position_cov_cap_m must be > 0")
        if float(self.unseen_vel_decay_tau_s) <= 0.0:
            raise ValueError("fov.unseen_vel_decay_tau_s must be > 0")


def obstacle_shape_from_spec(spec: Mapping[str, Any]) -> EllipsoidalObstacle:
    """Build ``EllipsoidalObstacle`` from YAML spec (supports sphere or box/ellipsoid)."""
    yaw_rad = math.radians(float(spec.get("yaw_deg", 0.0)))
    if "semi_axes" in spec and spec["semi_axes"] is not None:
        axes = np.asarray(spec["semi_axes"], dtype=float).reshape(3)
        box_lwh = (
            np.asarray(spec["size_lwh"], dtype=float).reshape(3)
            if "size_lwh" in spec and spec["size_lwh"] is not None
            else None
        )
        return EllipsoidalObstacle(semi_axes_abc=axes, yaw_rad=yaw_rad, box_size_lwh=box_lwh)
    if "size_lwh" in spec and spec["size_lwh"] is not None:
        box_lwh = np.asarray(spec["size_lwh"], dtype=float).reshape(3)
        axes = box_to_ellipsoid_axes(box_lwh)
        return EllipsoidalObstacle(semi_axes_abc=axes, yaw_rad=yaw_rad, box_size_lwh=box_lwh)
    radius = float(spec["radius"])
    return EllipsoidalObstacle(semi_axes_abc=np.full(3, radius, dtype=float), yaw_rad=yaw_rad)


def body_frustum_normals(hfov_deg: float, vfov_deg: float) -> np.ndarray:
    """Return 5 unit inward-normal rows in Body FLU (+X forward, +Y left, +Z up).

    For a body-relative point ``p_B`` inside the frustum, ``N_B @ p_B <= [0, 0, 0, 0, d_max]``.
    """
    tan_h = math.tan(0.5 * math.radians(float(hfov_deg)))
    tan_v = math.tan(0.5 * math.radians(float(vfov_deg)))
    normals = np.array(
        [
            [-tan_h, 1.0, 0.0],    # Left bound:  y_B <= tan_h * x_B
            [-tan_h, -1.0, 0.0],   # Right bound: -y_B <= tan_h * x_B
            [-tan_v, 0.0, 1.0],    # Top bound:   z_B <= tan_v * x_B
            [-tan_v, 0.0, -1.0],   # Bottom bound: -z_B <= tan_v * x_B
            [1.0, 0.0, 0.0],       # Max depth:   x_B <= max_range_m
        ],
        dtype=float,
    )
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / norms


def world_fov_halfspaces(
    mav_pos_w: np.ndarray,
    mav_quat_wxyz: np.ndarray,
    hfov_deg: float,
    vfov_deg: float,
    max_range_m: float,
    apex_tol_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(normals_W (5,3), offsets_m (5,))`` such that ``normals_W @ p <= offsets_m``."""
    r_wb = quat_to_rot_matrix(mav_quat_wxyz)
    normals_b = body_frustum_normals(hfov_deg, vfov_deg)
    normals_w = normals_b @ r_wb.T  # Row-wise R_WB @ n_B
    rhs_local = np.array(
        [apex_tol_m, apex_tol_m, apex_tol_m, apex_tol_m, float(max_range_m)],
        dtype=float,
    )
    p = np.asarray(mav_pos_w, dtype=float).reshape(3)
    offsets_w = normals_w @ p + rhs_local
    return normals_w, offsets_w


class DepthCamera3D:
    """3D quaternion-oriented stereo depth camera model with quadratic range noise."""

    def __init__(self, options: FovCameraOptions, seed: int) -> None:
        self.options = options
        self._rng = np.random.default_rng(int(seed) + 101)
        self._normals_b = body_frustum_normals(options.hfov_deg, options.vfov_deg)

    def is_visible(
        self,
        obstacle_pos_w: np.ndarray,
        effective_radius_or_shape: float | EllipsoidalObstacle,
        mav_pos_w: np.ndarray,
        mav_quat_wxyz: np.ndarray,
    ) -> bool:
        """Check whether an obstacle sphere or 3D rotated ellipsoid intersects the 5-plane FOV frustum."""
        r_wb = quat_to_rot_matrix(mav_quat_wxyz)
        rel_b = r_wb.T @ (np.asarray(obstacle_pos_w, dtype=float) - np.asarray(mav_pos_w, dtype=float))
        if isinstance(effective_radius_or_shape, EllipsoidalObstacle):
            normals_w = self._normals_b @ r_wb.T  # (5, 3) world-frame frustum plane normals
            sup = np.array(
                [effective_radius_or_shape.support_distance(normals_w[j]) for j in range(5)],
                dtype=float,
            )
            fwd_sup = effective_radius_or_shape.support_distance(r_wb[:, 0])
            if float(rel_b[0]) + fwd_sup <= 0.0:
                return False
            rhs = np.array(
                [
                    sup[0],
                    sup[1],
                    sup[2],
                    sup[3],
                    self.options.max_range_m + sup[4],
                ],
                dtype=float,
            )
        else:
            rad = float(effective_radius_or_shape)
            if float(rel_b[0]) + rad <= 0.0:
                return False
            rhs = np.array(
                [
                    rad,
                    rad,
                    rad,
                    rad,
                    self.options.max_range_m + rad,
                ],
                dtype=float,
            )
        return bool(np.all(self._normals_b @ rel_b <= rhs))

    def measure_obstacle(
        self,
        obstacle_index: int,
        obstacle_pos_w: np.ndarray,
        effective_radius_or_shape: float | EllipsoidalObstacle,
        mav_pos_w: np.ndarray,
        mav_quat_wxyz: np.ndarray,
        *,
        omnidirectional: bool,
        force: bool = False,
        precomputed_visible: bool | None = None,
    ) -> ObstacleMeasurement | None:
        """Return noisy 3D world-frame detection if visible and not dropped."""
        if not force:
            visible = (
                precomputed_visible
                if precomputed_visible is not None
                else self.is_visible(
                    obstacle_pos_w, effective_radius_or_shape, mav_pos_w, mav_quat_wxyz
                )
            )
            if not omnidirectional and not visible:
                return None
            if float(self._rng.random()) > float(self.options.prob_detection):
                return None

        r_wb = quat_to_rot_matrix(mav_quat_wxyz)
        rel_b = r_wb.T @ (np.asarray(obstacle_pos_w, dtype=float) - np.asarray(mav_pos_w, dtype=float))
        depth = max(0.25, float(np.linalg.norm(rel_b)))
        sigma_d = float(self.options.depth_sigma_range_m) * (1.0 + depth * depth)
        sigma_lat = max(1e-3, depth * float(self.options.depth_sigma_angular_rad))
        if omnidirectional:
            # Omnidirectional baseline uses nominal isotropic sensor std calibrated at same scale
            iso_std = max(float(self.options.depth_sigma_range_m), 0.05)
            cov_b = np.eye(3, dtype=float) * (iso_std**2)
        else:
            cov_b = np.diag([sigma_d**2, sigma_lat**2, sigma_lat**2])
        cov_w = r_wb @ cov_b @ r_wb.T
        cov_w = 0.5 * (cov_w + cov_w.T)
        noise_w = self._rng.multivariate_normal(np.zeros(3), cov_w)
        z_world = np.asarray(obstacle_pos_w, dtype=float) + noise_w
        return ObstacleMeasurement(
            obstacle_index=int(obstacle_index),
            position_world=z_world,
            covariance_3=cov_w,
        )


class FovBeliefEstimator:
    """Unified 12D Vehicle ESEKF + 6D Anti-Amnesia Ellipsoidal Obstacle Tracker."""

    def __init__(
        self,
        estimation_options: EstimationOptions,
        fov_options: FovCameraOptions,
        obstacle_specs: Sequence[Mapping[str, Any]],
        *,
        horizon_steps: int,
        timestep_s: float,
        omnidirectional: bool,
    ) -> None:
        self.estimation_options = estimation_options
        self.fov_options = fov_options
        self.obstacle_specs = tuple(dict(item) for item in obstacle_specs)
        self.shapes = tuple(obstacle_shape_from_spec(item) for item in self.obstacle_specs)
        self.horizon_steps = int(horizon_steps)
        self.timestep_s = float(timestep_s)
        self.omnidirectional = bool(omnidirectional)

        self.vehicle_sensor = NativeSensorSimulator(estimation_options.sensor, estimation_options.seed)
        self.depth_camera = DepthCamera3D(fov_options, estimation_options.seed)
        self.vehicle_filter = ErrorStateEkf(
            estimation_options.vehicle_filter,
            minimum_covariance_eigenvalue=estimation_options.minimum_covariance_eigenvalue,
        )
        self.obstacle_filters = tuple(
            ConstantVelocityObstacleFilter(
                estimation_options.obstacle_filter,
                minimum_covariance_eigenvalue=estimation_options.minimum_covariance_eigenvalue,
            )
            for _ in self.obstacle_specs
        )
        self.tracked_mask = np.zeros(len(self.obstacle_specs), dtype=bool)
        self.visible_mask = np.zeros(len(self.obstacle_specs), dtype=bool)
        self.last_measurements = np.full((len(self.obstacle_specs), 3), np.nan, dtype=float)

    @staticmethod
    def _cap_block_variance(cov: np.ndarray, indices: tuple[int, ...], max_var: float) -> np.ndarray:
        """Scale rows/columns symmetrically when diagonal variance exceeds ``max_var``."""
        for idx in indices:
            if cov[idx, idx] > max_var:
                scale = math.sqrt(max_var / cov[idx, idx])
                cov[idx, :] *= scale
                cov[:, idx] *= scale
                cov[idx, idx] = max_var
        return cov

    def _cap_velocity_covariance(self, tracker: ConstantVelocityObstacleFilter) -> None:
        """Bound obstacle position & velocity covariance blocks (ICRA 2020 Sec. V-B)."""
        if tracker.covariance_6 is None:
            return
        cov = tracker.covariance_6.copy()
        self._cap_block_variance(cov, (3, 4, 5), float(self.fov_options.velocity_cov_cap_mps2) ** 2)
        self._cap_block_variance(cov, (0, 1, 2), float(self.fov_options.position_cov_cap_m) ** 2)
        tracker.covariance_6 = 0.5 * (cov + cov.T)

    def _associate_ok(
        self, tracker: ConstantVelocityObstacleFilter, meas: ObstacleMeasurement
    ) -> bool:
        """Gaussian Mahalanobis gating before KF update (ICRA 2020 Eq. 5)."""
        assert tracker.state_6 is not None and tracker.covariance_6 is not None
        innov = meas.position_world - tracker.state_6[:3]
        s_mat = tracker.covariance_6[:3, :3] + meas.covariance_3 + np.eye(3) * 1e-6
        d2 = float(innov @ np.linalg.solve(s_mat, innov))
        return d2 <= float(self.fov_options.association_chi2_gate)

    def _build_snapshot(
        self,
        vehicle_meas_avail: bool,
        vehicle_meas_state: np.ndarray | None,
    ) -> EstimationSnapshot:
        beliefs: list[ObstacleBelief] = []
        for idx, (spec, shape, tracker) in enumerate(
            zip(self.obstacle_specs, self.shapes, self.obstacle_filters)
        ):
            if self.tracked_mask[idx] and tracker.state_6 is not None and tracker.covariance_6 is not None:
                positions = np.stack(
                    [
                        (ConstantVelocityObstacleFilter.transition(s * self.timestep_s) @ tracker.state_6)[:3]
                        for s in range(self.horizon_steps + 1)
                    ]
                )
                beliefs.append(
                    ObstacleBelief(
                        mean_state_6=tracker.state_6,
                        covariance_6=tracker.covariance_6,
                        shape=shape,
                        name=str(spec.get("name", f"obstacle_{idx}")),
                        predicted_positions=positions,
                    )
                )
            else:
                # Untracked placeholder parked cleanly outside arena until first FOV detection
                far_mean = np.array([1e3, 1e3 + 10.0 * idx, 1e3, 0.0, 0.0, 0.0], dtype=float)
                far_cov = np.eye(6, dtype=float) * 1e-4
                far_pred = np.repeat(far_mean[:3][None, :], self.horizon_steps + 1, axis=0)
                beliefs.append(
                    ObstacleBelief(
                        mean_state_6=far_mean,
                        covariance_6=far_cov,
                        shape=shape,
                        name=str(spec.get("name", f"obstacle_{idx}")),
                        predicted_positions=far_pred,
                    )
                )
        return EstimationSnapshot(
            vehicle_belief=self.vehicle_filter.belief,
            obstacle_beliefs=tuple(beliefs),
            vehicle_measurement_available=vehicle_meas_avail,
            obstacle_measurement_available=self.visible_mask.copy(),
            vehicle_measurement_state_13=vehicle_meas_state,
            obstacle_measurement_positions=self.last_measurements.copy(),
        )

    def reset(
        self, vehicle_truth_13: np.ndarray, obstacle_truth_positions: np.ndarray
    ) -> EstimationSnapshot:
        """Initialize filters at t=0; only visible or explicitly known obstacles enter tracker."""
        self.vehicle_sensor.reset(len(self.obstacle_specs))
        v_frame = self.vehicle_sensor.sample(
            vehicle_truth_13, obstacle_truth_positions, dt=0.0, force_measurements=True
        )
        if v_frame.vehicle is None:
            raise RuntimeError("Vehicle startup measurement unavailable")
        self.vehicle_filter.reset(v_frame.vehicle)

        self.tracked_mask[:] = False
        self.visible_mask[:] = False
        self.last_measurements[:] = np.nan
        known_names = set(self.fov_options.known_at_start)

        mav_pos = np.asarray(vehicle_truth_13, dtype=float)[:3]
        mav_quat = np.asarray(vehicle_truth_13, dtype=float)[6:10]
        for idx, (spec, shape, tracker) in enumerate(
            zip(self.obstacle_specs, self.shapes, self.obstacle_filters)
        ):
            name = str(spec.get("name", f"obstacle_{idx}"))
            force = self.omnidirectional or (name in known_names)
            in_fov = self.depth_camera.is_visible(
                obstacle_truth_positions[idx], shape, mav_pos, mav_quat
            )
            meas = self.depth_camera.measure_obstacle(
                idx,
                obstacle_truth_positions[idx],
                shape,
                mav_pos,
                mav_quat,
                omnidirectional=self.omnidirectional,
                force=force,
                precomputed_visible=in_fov,
            )
            if meas is not None:
                tracker.reset(meas)
                self.tracked_mask[idx] = True
                self.visible_mask[idx] = True if self.omnidirectional else in_fov
                self.last_measurements[idx] = meas.position_world
        return self._build_snapshot(True, v_frame.vehicle.state_13.copy())

    def advance(
        self,
        vehicle_truth_13: np.ndarray,
        obstacle_truth_positions: np.ndarray,
        previous_control_4: np.ndarray,
        *,
        dt: float,
    ) -> EstimationSnapshot:
        """Advance vehicle ESEKF and anti-amnesia obstacle KF one step."""
        self.vehicle_filter.predict(previous_control_4, dt)
        for idx, tracker in enumerate(self.obstacle_filters):
            if self.tracked_mask[idx]:
                tracker.predict(dt)
                self._cap_velocity_covariance(tracker)

        v_frame = self.vehicle_sensor.sample(
            vehicle_truth_13, obstacle_truth_positions, dt=dt
        )
        self.vehicle_filter.update(v_frame.vehicle)

        mav_pos = np.asarray(vehicle_truth_13, dtype=float)[:3]
        mav_quat = np.asarray(vehicle_truth_13, dtype=float)[6:10]
        self.visible_mask[:] = False
        self.last_measurements[:] = np.nan

        for idx, (shape, tracker) in enumerate(zip(self.shapes, self.obstacle_filters)):
            in_fov = self.depth_camera.is_visible(
                obstacle_truth_positions[idx], shape, mav_pos, mav_quat
            )
            self.visible_mask[idx] = True if self.omnidirectional else in_fov
            meas = self.depth_camera.measure_obstacle(
                idx,
                obstacle_truth_positions[idx],
                shape,
                mav_pos,
                mav_quat,
                omnidirectional=self.omnidirectional,
                force=False,
                precomputed_visible=in_fov,
            )
            if meas is None:
                continue
            self.last_measurements[idx] = meas.position_world
            if not self.tracked_mask[idx]:
                tracker.reset(meas)
                self.tracked_mask[idx] = True
            elif self._associate_ok(tracker, meas):
                tracker.update(meas)
                self._cap_velocity_covariance(tracker)

        # Gently damp unseen velocity & re-enforce covariance caps so passed obstacles
        # behind the FOV never balloon into multi-metre phantom barriers or drift away.
        vel_decay = math.exp(-float(dt) / float(self.fov_options.unseen_vel_decay_tau_s))
        for idx, tracker in enumerate(self.obstacle_filters):
            if not self.tracked_mask[idx]:
                continue
            if not self.visible_mask[idx] and tracker.state_6 is not None:
                tracker.state_6[3:6] *= vel_decay
            self._cap_velocity_covariance(tracker)

        return self._build_snapshot(
            v_frame.vehicle is not None,
            None if v_frame.vehicle is None else v_frame.vehicle.state_13.copy(),
        )
