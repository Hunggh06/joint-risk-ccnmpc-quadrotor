"""Bridge: C Shared Library (ccmpc_controller) driving MuJoCo 3D Physics & Viewer.

Usage:
  python scripts/view_c_mujoco_3d.py
  python scripts/view_c_mujoco_3d.py --headless --duration 55.0
"""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
import math
import pathlib
from statistics import NormalDist
import sys
import time
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
C_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.interfaces.desktop.viewer import load_native_mujoco_config
from simulation.infrastructure.mujoco.plant import MuJoCoPlant

N_OBS = 20
N_CLR = 26
K_SLOTS = 10
INFLATION_M = 0.25
SIGMA_POS_K0_M = math.hypot(0.03, 0.05)  # Fixed k=0 relative position std (ESEKF 0.03m + Obs KF 0.05m)
_STD_NORMAL = NormalDist()


def _k0_envelope_axes(base_axes: np.ndarray, delta_k: float) -> np.ndarray:
    """Compute k=0 safety ellipsoid semi-axes: base_axes + Phi^{-1}(1 - delta) * sigma_p0."""
    dk = min(max(float(delta_k), 1.0e-9), 0.499999)
    z_k = max(0.0, _STD_NORMAL.inv_cdf(1.0 - dk))
    return base_axes + z_k * SIGMA_POS_K0_M


class CcmpcStepOutput(ctypes.Structure):
    _fields_ = [
        ("u_cmd", ctypes.c_double * 4),
        ("u_nmpc", ctypes.c_double * 4),
        ("x_ref_next", ctypes.c_double * 13),
        ("slot_obs_hat", (ctypes.c_double * 6) * K_SLOTS),
        ("slot_semi_axes", (ctypes.c_double * 3) * K_SLOTS),
        ("slot_delta_crit", ctypes.c_double * K_SLOTS),
        ("slot_r_safe_crit", ctypes.c_double * K_SLOTS),
        ("slot_sigma_w_crit", ctypes.c_double * K_SLOTS),
        ("slot_active", ctypes.c_int * K_SLOTS),
        ("slot_track_id", ctypes.c_int * K_SLOTS),
        ("scene_seen_mask", ctypes.c_double * N_OBS),
        ("n_voxels_confirmed", ctypes.c_int),
        ("n_tracks_total", ctypes.c_int),
        ("n_slots_used", ctypes.c_int),
        ("depth_min_m", ctypes.c_double),
        ("depth_max_m", ctypes.c_double),
        ("budget_used", ctypes.c_double),
        ("sum_actual_risk", ctypes.c_double),
        ("fov_max_viol_m", ctypes.c_double),
        ("s_norm_smc", ctypes.c_double),
        ("solve_time_ms", ctypes.c_double),
        ("is_safe", ctypes.c_int),
    ]


def resolve_c_controller_library(build_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Resolve compiled C shared library across Windows (.dll), Linux (.so), and macOS (.dylib)."""
    bdir = build_dir or (C_ROOT / "build")
    if sys.platform == "win32":
        names = ("ccmpc_controller.dll", "libccmpc_controller.dll")
    elif sys.platform == "darwin":
        names = ("libccmpc_controller.dylib", "ccmpc_controller.dylib", "libccmpc_controller.so", "ccmpc_controller.so")
    else:
        names = ("libccmpc_controller.so", "ccmpc_controller.so", "libccmpc_controller.dylib", "ccmpc_controller.dll")
    for sub in (bdir, bdir / "Release"):
        for name in names:
            cand = sub / name
            if cand.exists():
                return cand
    return bdir / names[0]


def load_c_controller(dll_path: pathlib.Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dll_path))
    lib.ccmpc_create.restype = ctypes.c_void_p
    lib.ccmpc_create.argtypes = []
    lib.ccmpc_destroy.restype = None
    lib.ccmpc_destroy.argtypes = [ctypes.c_void_p]
    lib.ccmpc_set_risk_mode.restype = None
    lib.ccmpc_set_risk_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ccmpc_get_risk_mode.restype = ctypes.c_int
    lib.ccmpc_get_risk_mode.argtypes = [ctypes.c_void_p]
    lib.ccmpc_reset.restype = None
    lib.ccmpc_reset.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    lib.ccmpc_step.restype = None
    lib.ccmpc_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(CcmpcStepOutput),
    ]
    lib.ccmpc_get_obs_pos.restype = None
    lib.ccmpc_get_obs_pos.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    lib.ccmpc_get_obs_specs.restype = None
    lib.ccmpc_get_obs_specs.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ccmpc_get_clearance.restype = None
    lib.ccmpc_get_clearance.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    if hasattr(lib, "ccmpc_get_goal"):
        lib.ccmpc_get_goal.restype = None
        lib.ccmpc_get_goal.argtypes = [ctypes.POINTER(ctypes.c_double)]
    if hasattr(lib, "ccmpc_set_scenario"):
        lib.ccmpc_set_scenario.restype = None
        lib.ccmpc_set_scenario.argtypes = [ctypes.c_int]
    if hasattr(lib, "ccmpc_get_scenario"):
        lib.ccmpc_get_scenario.restype = ctypes.c_int
        lib.ccmpc_get_scenario.argtypes = []
    if hasattr(lib, "ccmpc_set_smc_enabled"):
        lib.ccmpc_set_smc_enabled.restype = None
        lib.ccmpc_set_smc_enabled.argtypes = [ctypes.c_void_p, ctypes.c_int]
    if hasattr(lib, "ccmpc_get_smc_enabled"):
        lib.ccmpc_get_smc_enabled.restype = ctypes.c_int
        lib.ccmpc_get_smc_enabled.argtypes = [ctypes.c_void_p]
    return lib


def _quat_wxyz_to_rot(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=float).reshape(4)
    qn = float(np.linalg.norm(q))
    qw, qx, qy, qz = (q / qn) if qn > 1e-12 else (1.0, 0.0, 0.0, 0.0)
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=float,
    )


class CViewerOverlay:
    """Visual overlays and interactive camera/keyboard controls for C-DLL + MuJoCo."""

    def __init__(self, plant: MuJoCoPlant, x_init: np.ndarray, goal_xyz: np.ndarray,
                 obs_sz: np.ndarray, obs_yaw: np.ndarray,
                 fov_max_range_m: float = 3.0, hfov_deg: float = 87.0, vfov_deg: float = 58.0,
                 primary_mode: str = "optimized", dual_mode: bool = False):
        import mujoco
        import mujoco.viewer

        self.mujoco = mujoco
        self.plant = plant
        self.goal_xyz = np.asarray(goal_xyz, dtype=float)
        self.obs_sz = np.asarray(obs_sz, dtype=float)
        self.obs_yaw = np.asarray(obs_yaw, dtype=float)
        self.fov_max_range_m = float(fov_max_range_m)
        self.hfov_deg = float(hfov_deg)
        self.vfov_deg = float(vfov_deg)
        self.primary_mode = str(primary_mode)
        self.dual_mode = bool(dual_mode)
        self.camera_mode = "follow"
        self.follow_target = "optimized"
        self.show_trail = True
        self.show_fov = True
        self.show_envelopes = True
        self.show_uniform_envelopes = bool(dual_mode)
        self.paused = False
        self.trail: deque[np.ndarray] = deque(maxlen=1200)
        self.trail_uni: deque[np.ndarray] = deque(maxlen=1200)
        self.coll_pts_primary: list[np.ndarray] = []
        self.coll_pts_uni: list[np.ndarray] = []
        self.last_follow_lookat: np.ndarray | None = None
        self._fpv_cam_id = int(getattr(plant, "fpv_camera_id", -1))

        self._session = mujoco.viewer.launch_passive(
            plant.model, plant.data, key_callback=self._key_callback
        )
        self.viewer = self._session.__enter__()
        with self.viewer.lock():
            self.viewer.cam.lookat[:] = np.asarray(x_init[:3], dtype=float)
            self.viewer.cam.distance = 7.0
            self.viewer.cam.azimuth = 60.0
            self.viewer.cam.elevation = -30.0
        self.viewer.sync()

    def close(self) -> None:
        self._session.__exit__(None, None, None)

    def is_running(self) -> bool:
        return bool(self.viewer.is_running())

    def sync(self) -> None:
        self.viewer.sync()

    def _key_callback(self, keycode: int) -> None:
        key = int(keycode)
        if key == ord("F"):
            self.camera_mode = "fixed" if self.camera_mode == "follow" else "follow"
            self.last_follow_lookat = None
        elif key == ord("1"):
            self.follow_target = "optimized"
            self.camera_mode = "follow"
            self.last_follow_lookat = None
        elif key == ord("2"):
            self.follow_target = "uniform"
            self.camera_mode = "follow"
            self.last_follow_lookat = None
        elif key == ord("3"):
            self.follow_target = "mid"
            self.camera_mode = "follow"
            self.last_follow_lookat = None
        elif key == ord("V"):
            self.show_fov = not self.show_fov
        elif key == ord("T"):
            self.show_trail = not self.show_trail
        elif key == ord("C"):
            self.show_envelopes = not self.show_envelopes
        elif key == ord("U"):
            self.show_uniform_envelopes = not self.show_uniform_envelopes
        elif key == 32:
            self.paused = not self.paused
        elif key in (ord("="), ord("+"), ord("I"), 334):
            with self.viewer.lock():
                self.viewer.cam.distance = max(0.5, float(self.viewer.cam.distance) * 0.85)
            self.viewer.sync()
        elif key in (ord("-"), ord("_"), ord("O"), 333):
            with self.viewer.lock():
                self.viewer.cam.distance = min(40.0, float(self.viewer.cam.distance) * 1.18)
            self.viewer.sync()

    def _next_geom(self):
        scene = self.viewer.user_scn
        if scene.ngeom >= scene.maxgeom:
            return None
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        return geom

    def _add_sphere(self, pos: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
        geom = self._next_geom()
        if geom is None:
            return
        self.mujoco.mjv_initGeom(
            geom,
            type=self.mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([radius, 0.0, 0.0], dtype=np.float64),
            pos=np.asarray(pos, dtype=np.float64),
            mat=np.eye(3, dtype=np.float64).ravel(),
            rgba=np.asarray(rgba, dtype=np.float32),
        )

    def _add_ellipsoid(self, pos: np.ndarray, semi_axes: np.ndarray, yaw_rad: float,
                       rgba: tuple[float, float, float, float]) -> None:
        geom = self._next_geom()
        if geom is None:
            return
        c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
        rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        axes = np.maximum(np.asarray(semi_axes, dtype=np.float64).reshape(3), 1e-3)
        self.mujoco.mjv_initGeom(
            geom,
            type=self.mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            size=axes,
            pos=np.asarray(pos, dtype=np.float64).reshape(3),
            mat=rot_z.ravel(),
            rgba=np.asarray(rgba, dtype=np.float32),
        )

    def _add_segment(self, start: np.ndarray, end: np.ndarray,
                     rgba: tuple[float, float, float, float], radius: float) -> None:
        start_arr = np.asarray(start, dtype=np.float64)
        end_arr = np.asarray(end, dtype=np.float64)
        if np.linalg.norm(end_arr - start_arr) < 1e-9:
            return
        geom = self._next_geom()
        if geom is None:
            return
        self.mujoco.mjv_initGeom(
            geom,
            type=self.mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.array([radius, 0.0, 0.0], dtype=np.float64),
            pos=np.zeros(3, dtype=np.float64),
            mat=np.eye(3, dtype=np.float64).ravel(),
            rgba=np.asarray(rgba, dtype=np.float32),
        )
        self.mujoco.mjv_connector(
            geom, self.mujoco.mjtGeom.mjGEOM_CAPSULE, radius, start_arr, end_arr
        )

    def _add_polyline(self, points: list[np.ndarray], rgba: tuple[float, float, float, float],
                      radius: float = 0.018, segment_limit: int = 240) -> None:
        if len(points) < 2:
            return
        pts = points
        if len(pts) - 1 > segment_limit:
            idx = np.linspace(0, len(pts) - 1, segment_limit + 1, dtype=int)
            pts = [pts[i] for i in idx]
        for a, b in zip(pts[:-1], pts[1:]):
            self._add_segment(a, b, rgba, radius=radius)

    @staticmethod
    def _record_violation(pts_list: list[np.ndarray], pos3: np.ndarray) -> None:
        if len(pts_list) < 32 and (
            not pts_list or float(np.linalg.norm(pos3 - pts_list[-1])) >= 0.12
        ):
            pts_list.append(pos3.copy())

    def _add_fov_frustum(
        self,
        pos: np.ndarray,
        quat_wxyz: np.ndarray,
        edge_rgba: tuple[float, float, float, float] = (0.05, 0.90, 1.00, 0.65),
        frame_rgba: tuple[float, float, float, float] = (0.05, 0.90, 1.00, 0.80),
        mid_rgba: tuple[float, float, float, float] = (0.05, 0.90, 1.00, 0.35),
        axis_rgba: tuple[float, float, float, float] = (0.40, 1.00, 0.85, 0.85),
    ) -> None:
        R_wb = _quat_wxyz_to_rot(quat_wxyz)
        d = self.fov_max_range_m
        tan_h = math.tan(0.5 * math.radians(self.hfov_deg))
        tan_v = math.tan(0.5 * math.radians(self.vfov_deg))
        corners = np.array(
            [
                [d, +d * tan_h, +d * tan_v],
                [d, -d * tan_h, +d * tan_v],
                [d, -d * tan_h, -d * tan_v],
                [d, +d * tan_h, -d * tan_v],
            ],
            dtype=float,
        )
        far_pts = [pos + R_wb @ c for c in corners]
        mid_pts = [pos + R_wb @ (0.5 * c) for c in corners]
        for pt in far_pts:
            self._add_segment(pos, pt, edge_rgba, radius=0.008)
        for i in range(4):
            j = (i + 1) % 4
            self._add_segment(far_pts[i], far_pts[j], frame_rgba, radius=0.010)
            self._add_segment(mid_pts[i], mid_pts[j], mid_rgba, radius=0.006)
        axis_len = min(1.2, 0.4 * d)
        axis_end = pos + R_wb @ np.array([axis_len, 0.0, 0.0], dtype=float)
        self._add_segment(pos, axis_end, axis_rgba, radius=0.009)

    def update(
        self,
        time_s: float,
        x_true: np.ndarray,
        out: CcmpcStepOutput,
        clr_primary: float = 1.0,
        x_true_uni: np.ndarray | None = None,
        out_uni: CcmpcStepOutput | None = None,
        clr_uni: float = 1.0,
        obs_pos: np.ndarray | None = None,
    ) -> None:
        pos3 = np.asarray(x_true[:3], dtype=float)
        self.trail.append(pos3.copy())
        if clr_primary < 0.0:
            self._record_violation(self.coll_pts_primary, pos3)

        has_uni = self.dual_mode and x_true_uni is not None and out_uni is not None
        pos_uni = np.asarray(x_true_uni[:3], dtype=float) if has_uni else None
        if has_uni and pos_uni is not None:
            self.trail_uni.append(pos_uni.copy())
            if clr_uni < 0.0:
                self._record_violation(self.coll_pts_uni, pos_uni)

        with self.viewer.lock():
            scene = self.viewer.user_scn
            scene.ngeom = 0
            # 1. Goal sphere
            self._add_sphere(self.goal_xyz, 0.12, (1.0, 0.78, 0.05, 0.90))

            # 2. Dual-mode Crazyflie 2 mesh sync + proportionate top beacons
            if self.dual_mode:
                self.plant.set_state_13(x_true, obstacle_positions=obs_pos)
                R_opt = _quat_wxyz_to_rot(np.asarray(x_true[6:10], dtype=float))
                self._add_sphere(
                    pos3 + R_opt @ np.array([0.0, 0.0, 0.032]),
                    0.016,
                    (0.10, 0.65, 1.00, 0.95),
                )
                if clr_primary < 0.0:
                    self._add_sphere(pos3, 0.14, (1.00, 0.05, 0.05, 0.45))
                if has_uni and pos_uni is not None:
                    q_uni = np.asarray(x_true_uni[6:10], dtype=float)
                    self.plant.set_ghost_pose(pos_uni, q_uni)
                    R_uni = _quat_wxyz_to_rot(q_uni)
                    self._add_sphere(
                        pos_uni + R_uni @ np.array([0.0, 0.0, 0.032]),
                        0.016,
                        (1.00, 0.32, 0.12, 0.95),
                    )
                    if clr_uni < 0.0:
                        self._add_sphere(pos_uni, 0.14, (1.00, 0.05, 0.05, 0.45))
            elif clr_primary < 0.0:
                self._add_sphere(pos3, 0.14, (1.00, 0.05, 0.05, 0.45))

            # 3. Persistent red violation markers
            for vpt in self.coll_pts_primary:
                self._add_sphere(vpt, 0.055, (1.00, 0.08, 0.08, 0.88))
            for vpt in self.coll_pts_uni:
                self._add_sphere(vpt, 0.055, (1.00, 0.08, 0.08, 0.88))

            # 4. FOV frustums
            in_fpv = (
                self._fpv_cam_id >= 0
                and self.viewer.cam.type == self.mujoco.mjtCamera.mjCAMERA_FIXED
                and int(self.viewer.cam.fixedcamid) == self._fpv_cam_id
            )
            if self.show_fov and not in_fpv:
                if self.primary_mode == "uniform" and not self.dual_mode:
                    self._add_fov_frustum(
                        pos3,
                        np.asarray(x_true[6:10], dtype=float),
                        edge_rgba=(1.00, 0.45, 0.12, 0.55),
                        frame_rgba=(1.00, 0.45, 0.12, 0.72),
                        mid_rgba=(1.00, 0.45, 0.12, 0.30),
                        axis_rgba=(1.00, 0.72, 0.25, 0.78),
                    )
                else:
                    self._add_fov_frustum(pos3, np.asarray(x_true[6:10], dtype=float))
                if has_uni and pos_uni is not None:
                    self._add_fov_frustum(
                        pos_uni,
                        np.asarray(x_true_uni[6:10], dtype=float),
                        edge_rgba=(1.00, 0.45, 0.12, 0.45),
                        frame_rgba=(1.00, 0.45, 0.12, 0.60),
                        mid_rgba=(1.00, 0.45, 0.12, 0.22),
                        axis_rgba=(1.00, 0.72, 0.25, 0.65),
                    )

            # 5. Trails
            if self.show_trail:
                seg_lim = 180 if self.dual_mode else 240
                primary_trail_rgba = (
                    (1.00, 0.30, 0.14, 0.86)
                    if (self.primary_mode == "uniform" and not self.dual_mode)
                    else (0.15, 0.60, 1.00, 0.86)
                )
                self._add_polyline(list(self.trail), primary_trail_rgba, radius=0.018, segment_limit=seg_lim)
                if has_uni:
                    self._add_polyline(
                        list(self.trail_uni),
                        (1.00, 0.30, 0.14, 0.86),
                        radius=0.018,
                        segment_limit=seg_lim,
                    )

            # 6. Translucent safety envelopes (last, so high-priority geoms are never clipped)
            if self.show_envelopes:
                for s_idx in range(K_SLOTS):
                    if int(out.slot_active[s_idx]) == 0:
                        continue
                    tid = int(out.slot_track_id[s_idx])
                    yaw_s = float(self.obs_yaw[tid - 1]) if 1 <= tid <= N_OBS else 0.0
                    c_est = np.array(
                        [out.slot_obs_hat[s_idx][0], out.slot_obs_hat[s_idx][1], out.slot_obs_hat[s_idx][2]],
                        dtype=float,
                    )
                    semi_est = np.array(
                        [out.slot_semi_axes[s_idx][0], out.slot_semi_axes[s_idx][1], out.slot_semi_axes[s_idx][2]],
                        dtype=float,
                    )
                    base_axes = semi_est + INFLATION_M
                    self._add_ellipsoid(c_est, base_axes, yaw_s, (1.0, 0.45, 0.05, 0.14))
                    dk_opt = float(out.slot_delta_crit[s_idx])
                    if dk_opt > 0.0:
                        if dk_opt > 0.005:
                            opt_rgba = (1.00, 0.88, 0.10, 0.24)  # High risk concentrated (tight squeeze)
                        elif dk_opt > 0.0005:
                            opt_rgba = (0.10, 0.92, 0.45, 0.16)  # Elevated risk (> uniform 0.0005)
                        else:
                            opt_rgba = (0.20, 0.65, 1.00, 0.09)  # Low risk (<= uniform)
                        self._add_ellipsoid(
                            c_est, _k0_envelope_axes(base_axes, dk_opt), yaw_s, opt_rgba
                        )
            if has_uni and self.show_uniform_envelopes:
                for s_idx in range(K_SLOTS):
                    if int(out_uni.slot_active[s_idx]) == 0:
                        continue
                    tid_u = int(out_uni.slot_track_id[s_idx])
                    yaw_u = float(self.obs_yaw[tid_u - 1]) if 1 <= tid_u <= N_OBS else 0.0
                    c_est_u = np.array(
                        [
                            out_uni.slot_obs_hat[s_idx][0],
                            out_uni.slot_obs_hat[s_idx][1],
                            out_uni.slot_obs_hat[s_idx][2],
                        ],
                        dtype=float,
                    )
                    semi_u = np.array(
                        [
                            out_uni.slot_semi_axes[s_idx][0],
                            out_uni.slot_semi_axes[s_idx][1],
                            out_uni.slot_semi_axes[s_idx][2],
                        ],
                        dtype=float,
                    )
                    base_axes_u = semi_u + INFLATION_M
                    dk_uni = float(out_uni.slot_delta_crit[s_idx])
                    if dk_uni > 0.0:
                        self._add_ellipsoid(
                            c_est_u, _k0_envelope_axes(base_axes_u, dk_uni), yaw_u, (1.00, 0.35, 0.20, 0.11)
                        )

            # Camera follow target
            if self.dual_mode and has_uni and pos_uni is not None:
                if self.follow_target == "uniform":
                    follow_pt = pos_uni
                elif self.follow_target == "mid":
                    follow_pt = 0.5 * (pos3 + pos_uni)
                else:
                    follow_pt = pos3
            else:
                follow_pt = pos3

            if self.camera_mode == "follow" and self.viewer.cam.type == self.mujoco.mjtCamera.mjCAMERA_FREE:
                if (
                    self.last_follow_lookat is not None
                    and float(np.linalg.norm(self.viewer.cam.lookat - self.last_follow_lookat)) > 1e-3
                ):
                    self.camera_mode = "fixed"
                    self.last_follow_lookat = None
                else:
                    self.viewer.cam.lookat[:] = follow_pt
                    self.last_follow_lookat = follow_pt.copy()

        self.viewer.sync()


class _BranchRunner:
    """Encapsulates one independent MuJoCoPlant + C controller handle + telemetry accumulators."""

    def __init__(self, lib: ctypes.CDLL, cfg, fov_opts, obs_0: np.ndarray,
                 mode: str, csv_path_str: str = ""):
        self.lib = lib
        self.mode = mode
        self.mode_tag = mode.upper()
        self.mode_id = 1 if mode == "uniform" else (2 if mode == "ira" else 0)
        self.plant = MuJoCoPlant(
            x0_vals=cfg.start,
            goal_pos=cfg.goal_position,
            obstacles=cfg.obstacles,
            mj_dt=0.002,
            corridor_options=cfg.fov_pipeline.corridor_options,
            fpv_vfov_deg=float(fov_opts.vfov_deg),
            include_ghost_drone=False,
        )
        self.ctrl = lib.ccmpc_create()
        self.x_init = self.plant.get_state_13().reshape(-1).astype(np.float64)
        lib.ccmpc_reset(
            self.ctrl,
            self.x_init.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            obs_0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        lib.ccmpc_set_risk_mode(self.ctrl, self.mode_id)
        assert lib.ccmpc_get_risk_mode(self.ctrl) == self.mode_id, (
            f"Failed to set C risk mode for {self.mode_tag}"
        )

        self.out = CcmpcStepOutput()
        self.cvec = np.zeros(N_CLR, dtype=np.float64)
        self.clr_val = ctypes.c_double(0.0)
        self.solve_ms: list[float] = []
        self.clearances: list[float] = []
        self.goal_dists: list[float] = []
        self.collided = False
        self.path_len = 0.0
        self.prev_pos = self.x_init[:3].copy()
        self.safe_ticks = 0
        self.ep_dmin = float("inf")
        self.ep_dmax = 0.0
        self.ep_rtmax = 0.0
        self.max_bgt = 0.0
        self.max_risk = 0.0
        self.max_fov_viol = 0.0
        self.fov_viol_ticks = 0
        self.max_trk = 0
        self.sum_slots = 0
        self.t0_trk = -1
        self.t0_slots = -1
        self.u_cmd_sq_sum = 0.0
        self.rt_near: list[float] = []
        self.rt_near_close: list[float] = []
        self.d_near_close: list[float] = []
        self.min_clr = float("inf")
        self.min_clr_t = 0.0
        self.min_gd = float("inf")
        self.min_gd_t = 0.0

        self.csv_file = None
        if csv_path_str:
            csv_path = pathlib.Path(csv_path_str)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            self.csv_file = csv_path.open("w", encoding="utf-8")
            self.csv_file.write(
                "t,px,py,pz,vx,vy,vz,min_clearance_m,goal_dist_m,budget_used,"
                "s_norm_smc,solve_time_ms,is_safe,delta_min_step1,delta_max_step1,"
                "r_safe_max_step1,delta_nearest,r_safe_nearest,n_voxels,n_tracks,"
                "sum_actual_risk,fov_max_viol_m\n"
            )

    def step_pre(self, k: int, t: float, obs_buf: np.ndarray,
                 goal_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        x_true = np.ascontiguousarray(self.plant.get_state_13().reshape(-1), dtype=np.float64)
        self.lib.ccmpc_step(
            self.ctrl,
            x_true.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(self.out),
        )
        pos3 = np.ascontiguousarray(x_true[:3], dtype=np.float64)
        if k >= 1:
            self.path_len += float(np.linalg.norm(pos3 - self.prev_pos))
        self.prev_pos = pos3.copy()
        self.lib.ccmpc_get_clearance(
            pos3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t,
            self.cvec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(self.clr_val),
        )
        clr_k = float(self.clr_val.value)
        gd_k = float(np.linalg.norm(pos3 - goal_xyz))

        if k == 0:
            self.t0_trk = int(self.out.n_tracks_total)
            self.t0_slots = int(self.out.n_slots_used)
        self.max_trk = max(self.max_trk, int(self.out.n_tracks_total))
        self.sum_slots += int(self.out.n_slots_used)
        self.max_bgt = max(self.max_bgt, float(self.out.budget_used))
        self.max_risk = max(self.max_risk, float(self.out.sum_actual_risk))
        fov_v = float(self.out.fov_max_viol_m)
        self.max_fov_viol = max(self.max_fov_viol, fov_v)
        if fov_v > 0.05:
            self.fov_viol_ticks += 1

        active_deltas: list[float] = []
        active_rsafe: list[float] = []
        best_dw2 = float("inf")
        d_near_k = 0.0
        rt_near_k = 0.0
        for s_idx in range(K_SLOTS):
            if int(self.out.slot_active[s_idx]) == 0:
                continue
            d_s = float(self.out.slot_delta_crit[s_idx])
            r_s = float(self.out.slot_r_safe_crit[s_idx])
            active_deltas.append(d_s)
            active_rsafe.append(r_s)
            ax = max(0.05, float(self.out.slot_semi_axes[s_idx][0]) + INFLATION_M)
            ay = max(0.05, float(self.out.slot_semi_axes[s_idx][1]) + INFLATION_M)
            az = max(0.05, float(self.out.slot_semi_axes[s_idx][2]) + INFLATION_M)
            dw2 = (
                ((pos3[0] - float(self.out.slot_obs_hat[s_idx][0])) / ax) ** 2
                + ((pos3[1] - float(self.out.slot_obs_hat[s_idx][1])) / ay) ** 2
                + ((pos3[2] - float(self.out.slot_obs_hat[s_idx][2])) / az) ** 2
            )
            if dw2 < best_dw2:
                best_dw2 = dw2
                d_near_k = d_s
                rt_near_k = r_s

        if active_deltas:
            dmin_k, dmax_k, rtmax_k = min(active_deltas), max(active_deltas), max(active_rsafe)
            self.ep_dmin = min(self.ep_dmin, dmin_k)
            self.ep_dmax = max(self.ep_dmax, dmax_k)
            self.ep_rtmax = max(self.ep_rtmax, rtmax_k)
            self.rt_near.append(rt_near_k)
            min_obs_c = float(np.min(self.cvec[:N_OBS]))
            if min_obs_c < 1.2:
                self.rt_near_close.append(rt_near_k)
                self.d_near_close.append(d_near_k)
        else:
            dmin_k, dmax_k, rtmax_k = 0.0, 0.0, 0.0

        if clr_k < self.min_clr:
            self.min_clr = clr_k
            self.min_clr_t = t
        if gd_k < self.min_gd:
            self.min_gd = gd_k
            self.min_gd_t = t
        if int(self.out.is_safe) != 0:
            self.safe_ticks += 1
        self.solve_ms.append(float(self.out.solve_time_ms))
        self.clearances.append(clr_k)
        self.goal_dists.append(gd_k)
        if self.csv_file is not None:
            self.csv_file.write(
                f"{t:.3f},{x_true[0]:.5f},{x_true[1]:.5f},{x_true[2]:.5f},"
                f"{x_true[3]:.5f},{x_true[4]:.5f},{x_true[5]:.5f},"
                f"{clr_k:.5f},{gd_k:.5f},{float(self.out.budget_used):.6f},"
                f"{float(self.out.s_norm_smc):.5f},{float(self.out.solve_time_ms):.4f},{int(self.out.is_safe)},"
                f"{dmin_k:.8f},{dmax_k:.8f},{rtmax_k:.5f},{d_near_k:.8f},{rt_near_k:.5f},"
                f"{int(self.out.n_voxels_confirmed)},{int(self.out.n_tracks_total)},"
                f"{float(self.out.sum_actual_risk):.6f},{fov_v:.5f}\n"
            )
        return x_true, pos3, clr_k, gd_k

    def step_post(self, t: float, substeps: int = 25) -> None:
        u = np.array([self.out.u_cmd[i] for i in range(4)], dtype=np.float64)
        self.u_cmd_sq_sum += float(np.dot(u, u)) * 0.05
        self.plant.apply_control_and_step(u, n_substeps=substeps, time_s=t)
        if self.plant.check_collision():
            self.collided = True

    @property
    def u_cmd_l2(self) -> float:
        return math.sqrt(self.u_cmd_sq_sum)

    @property
    def t_reach(self) -> float | None:
        if not self.goal_dists or self.goal_dists[-1] >= 0.35:
            return None
        idx = len(self.goal_dists) - 1
        while idx > 0 and self.goal_dists[idx - 1] < 0.35:
            idx -= 1
        return idx * 0.05

    def close(self) -> None:
        if self.csv_file is not None:
            self.csv_file.close()
            self.csv_file = None
        if self.ctrl is not None:
            self.lib.ccmpc_destroy(self.ctrl)
            self.ctrl = None

    def print_summary(self) -> None:
        s_arr = np.asarray(self.solve_ms, dtype=float)
        rt_near_mean = float(np.mean(self.rt_near)) if self.rt_near else 0.0
        n_close = len(self.rt_near_close)
        rt_close_mean = float(np.mean(self.rt_near_close)) if n_close > 0 else 0.0
        d_close_mean = float(np.mean(self.d_near_close)) if n_close > 0 else 0.0
        ep_dmin_disp = self.ep_dmin if self.rt_near else 0.0
        mean_slots = float(self.sum_slots) / float(max(1, len(s_arr)))
        t_reach_val = self.t_reach
        t_reach_str = f"{t_reach_val:.2f}s" if t_reach_val is not None else "N/A"
        print(
            f"C-DLL [{self.mode_tag}] + MuJoCo ({len(s_arr)} steps): collided={self.collided}, "
            f"min_clearance_m={min(self.clearances):.4f}, min_goal_dist={min(self.goal_dists):.4f}, "
            f"goal_dist_end={self.goal_dists[-1]:.4f}, t_reach={t_reach_str}, path_len_m={self.path_len:.4f}, "
            f"u_cmd_L2={self.u_cmd_l2:.6f}, safe_ticks={self.safe_ticks}/{len(s_arr)}, "
            f"max_bgt={self.max_bgt:.6f}, max_risk={self.max_risk:.6f}, "
            f"delta_range=[{ep_dmin_disp:.6f}, {self.ep_dmax:.6f}], r_safe_max={self.ep_rtmax:.4f}"
        )
        print(
            f"C-DLL [{self.mode_tag}] known_obs/fov: t0_trk={self.t0_trk}/{N_OBS}, "
            f"slots_t0={self.t0_slots}, max_trk={self.max_trk}, mean_slots={mean_slots:.2f}/{K_SLOTS}, "
            f"fov_max_viol_m={self.max_fov_viol:.4f} (ticks>0.05m={self.fov_viol_ticks})"
        )
        print(
            f"C-DLL [{self.mode_tag}] nearest_tight: rt_near_mean={rt_near_mean:.4f}, "
            f"close<1.2m: rt_near={rt_close_mean:.4f}, d_near={d_close_mean:.6f} (n={n_close})"
        )
        print(
            f"C-DLL [{self.mode_tag}] solve_time_ms: min={s_arr.min():.3f}, mean={s_arr.mean():.3f}, "
            f"p95={np.percentile(s_arr,95):.3f}, max={s_arr.max():.3f} (>50ms={(s_arr>50).sum()})"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Pure C CC-NMPC DLL inside MuJoCo 3D")
    parser.add_argument("--headless", action="store_true", help="Run without opening MuJoCo GUI")
    parser.add_argument("--duration", type=float, default=55.0, help="Simulation duration in seconds")
    parser.add_argument(
        "--scenario",
        choices=("standard", "narrow"),
        default="standard",
        help="Corridor map scenario: standard (4.0m wide) or narrow (2.9m super-narrow dense)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Path to scenario YAML configuration (auto-selected from --scenario if omitted)",
    )
    parser.add_argument(
        "--mode",
        choices=("optimized", "uniform", "both"),
        default="optimized",
        help="Risk allocation mode: optimized, uniform, or both simultaneously",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="",
        help="Optional CSV path to save MuJoCo C-DLL telemetry (single-mode)",
    )
    parser.add_argument(
        "--csv-optimized",
        type=str,
        default="",
        help="Optional CSV path for OPTIMIZED branch when --mode both",
    )
    parser.add_argument(
        "--csv-uniform",
        type=str,
        default="",
        help="Optional CSV path for UNIFORM branch when --mode both",
    )
    args = parser.parse_args()

    if (
        not math.isfinite(args.duration)
        or args.duration < 0.0
        or args.duration > 3600.0
        or not math.isfinite(args.duration / 0.05)
    ):
        parser.error(
            f"--duration must be a finite number in [0.0, 3600.0], got {args.duration!r}"
        )

    dll_path = resolve_c_controller_library(C_ROOT / "build")
    if not dll_path.exists():
        build_hint = "build.bat" if sys.platform == "win32" else "make (or cmake -B build && cmake --build build)"
        raise FileNotFoundError(f"Missing shared library {dll_path}. Run `{build_hint}` in ccmpc_c/ first.")

    if args.config:
        cfg_path = pathlib.Path(args.config)
    elif args.scenario == "narrow":
        cfg_path = PROJECT_ROOT / "config" / "scenarios" / "fov_corridor_narrow_dense.yaml"
    else:
        cfg_path = PROJECT_ROOT / "config" / "scenarios" / "fov_corridor_20obs_ira_smc.yaml"
    cfg = load_native_mujoco_config(cfg_path)
    fov_opts = cfg.fov_pipeline.fov_options

    lib = load_c_controller(dll_path)
    if hasattr(lib, "ccmpc_set_scenario"):
        lib.ccmpc_set_scenario(1 if args.scenario == "narrow" else 0)
    obs_buf = np.zeros((N_OBS, 3), dtype=np.float64)
    obs_sz = np.zeros((N_OBS, 3), dtype=np.float64)
    obs_yaw = np.zeros(N_OBS, dtype=np.float64)
    lib.ccmpc_get_obs_pos(0.0, obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    lib.ccmpc_get_obs_specs(
        obs_sz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        obs_yaw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    dual_mode = (args.mode == "both")
    runners: list[_BranchRunner] = []
    if dual_mode:
        csv_opt = args.csv_optimized or str(C_ROOT / "outputs" / "mujoco_c_optimized_telemetry.csv")
        csv_uni = args.csv_uniform or str(C_ROOT / "outputs" / "mujoco_c_uniform_telemetry.csv")
        primary_runner = _BranchRunner(
            lib, cfg, fov_opts, obs_buf, "optimized", csv_path_str=csv_opt,
        )
        uni_runner = _BranchRunner(
            lib, cfg, fov_opts, obs_buf, "uniform", csv_path_str=csv_uni,
        )
        runners = [primary_runner, uni_runner]
    else:
        if args.mode == "uniform":
            csv_single = args.csv or args.csv_uniform or str(C_ROOT / "outputs" / "mujoco_c_uniform_telemetry.csv")
        else:
            csv_single = args.csv or args.csv_optimized or str(C_ROOT / "outputs" / "mujoco_c_optimized_telemetry.csv")
        primary_runner = _BranchRunner(lib, cfg, fov_opts, obs_buf, args.mode, csv_path_str=csv_single)
        uni_runner = None
        runners = [primary_runner]

    goal_xyz = np.array(
        [cfg.goal_position["x"], cfg.goal_position["y"], cfg.goal_position["z"]],
        dtype=np.float64,
    )
    if args.headless:
        overlay = None
    else:
        viewer_plant = (
            MuJoCoPlant(
                x0_vals=cfg.start,
                goal_pos=cfg.goal_position,
                obstacles=cfg.obstacles,
                mj_dt=0.002,
                corridor_options=cfg.fov_pipeline.corridor_options,
                fpv_vfov_deg=float(fov_opts.vfov_deg),
                include_ghost_drone=True,
            )
            if dual_mode
            else primary_runner.plant
        )
        overlay = CViewerOverlay(
            viewer_plant,
            primary_runner.x_init,
            goal_xyz,
            obs_sz,
            obs_yaw,
            fov_max_range_m=float(fov_opts.max_range_m),
            hfov_deg=float(fov_opts.hfov_deg),
            vfov_deg=float(fov_opts.vfov_deg),
            primary_mode=("optimized" if dual_mode else args.mode),
            dual_mode=dual_mode,
        )

    n_steps = int(round(args.duration / 0.05)) + 1
    substeps = 25  # 25 * 0.002s = 0.05s

    try:
        t_wall0 = time.perf_counter()
        for k in range(n_steps):
            if overlay is not None:
                while overlay.paused and overlay.is_running():
                    pause_start = time.perf_counter()
                    overlay.sync()
                    time.sleep(0.02)
                    t_wall0 += time.perf_counter() - pause_start
                if not overlay.is_running():
                    break

            t = k * 0.05
            lib.ccmpc_get_obs_pos(t, obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            x_pri, pos_pri, clr_pri, gd_pri = primary_runner.step_pre(k, t, obs_buf, goal_xyz)
            if uni_runner is not None:
                x_uni, pos_uni, clr_uni, gd_uni = uni_runner.step_pre(k, t, obs_buf, goal_xyz)
            else:
                x_uni, pos_uni, clr_uni, gd_uni = None, None, 1.0, 0.0

            if overlay is not None:
                overlay.update(
                    t,
                    x_pri,
                    primary_runner.out,
                    clr_primary=clr_pri,
                    x_true_uni=x_uni,
                    out_uni=(uni_runner.out if uni_runner is not None else None),
                    clr_uni=clr_uni,
                    obs_pos=obs_buf,
                )
                if k % 10 == 0:
                    if uni_runner is not None and pos_uni is not None:
                        print(
                            f"t={t:5.2f}s | OPT y={pos_pri[1]:5.2f} goal={gd_pri:5.2f} clr={clr_pri:+6.3f} "
                            f"{primary_runner.out.solve_time_ms:5.1f}ms | "
                            f"UNI y={pos_uni[1]:5.2f} goal={gd_uni:5.2f} clr={clr_uni:+6.3f} "
                            f"{uni_runner.out.solve_time_ms:5.1f}ms"
                        )
                    else:
                        print(
                            f"t={t:5.2f}s  pos=({pos_pri[0]:5.2f},{pos_pri[1]:5.2f},{pos_pri[2]:5.2f})  "
                            f"goal={gd_pri:5.2f}m  clr={clr_pri:6.3f}m  "
                            f"solve={primary_runner.out.solve_time_ms:5.2f}ms  "
                            f"known_obs={N_OBS}  slots={primary_runner.out.n_slots_used}/{K_SLOTS}  "
                            f"bgt={primary_runner.out.budget_used:.4f}"
                        )

            if k < n_steps - 1:
                for runner in runners:
                    runner.step_post(t, substeps=substeps)

            if overlay is not None:
                if not overlay.is_running():
                    break
                target = t_wall0 + (k + 1) * 0.05
                rem = target - time.perf_counter()
                if rem > 0.0:
                    time.sleep(rem)

        if overlay is not None:
            print("Mo phong xong. Cua so 3D van giu mo de ban xoay/zoom; dong cua so de thoat.")
            while overlay.is_running():
                overlay.sync()
                time.sleep(0.03)
    finally:
        if overlay is not None:
            overlay.close()
        for runner in runners:
            runner.close()

    for runner in runners:
        runner.print_summary()
    if uni_runner is not None:
        opt_s = np.asarray(primary_runner.solve_ms, dtype=float)
        uni_s = np.asarray(uni_runner.solve_ms, dtype=float)
        opt_reach = f"{primary_runner.t_reach:.2f}s" if primary_runner.t_reach is not None else "N/A"
        uni_reach = f"{uni_runner.t_reach:.2f}s" if uni_runner.t_reach is not None else "N/A"
        opt_dmin = primary_runner.ep_dmin if primary_runner.rt_near else 0.0
        uni_dmin = uni_runner.ep_dmin if uni_runner.rt_near else 0.0
        d_min_clr = primary_runner.min_clr - uni_runner.min_clr
        d_path_len = primary_runner.path_len - uni_runner.path_len
        d_u_l2 = primary_runner.u_cmd_l2 - uni_runner.u_cmd_l2
        d_mean_solve = float(np.mean(opt_s) - np.mean(uni_s))
        print("--------------------------------------------------------------------------------")
        print("Compare (OPTIMIZED vs UNIFORM):")
        print(f"  path_len_m      : OPT={primary_runner.path_len:.4f} vs UNI={uni_runner.path_len:.4f} (diff={d_path_len:+.4f}m)")
        print(f"  t_reach         : OPT={opt_reach} vs UNI={uni_reach}")
        print(f"  min_clearance_m : OPT={primary_runner.min_clr:.4f} vs UNI={uni_runner.min_clr:.4f} (diff={d_min_clr:+.4f}m)")
        print(f"  u_cmd_L2        : OPT={primary_runner.u_cmd_l2:.6f} vs UNI={uni_runner.u_cmd_l2:.6f} (diff={d_u_l2:+.6f})")
        print(f"  max_bgt         : OPT={primary_runner.max_bgt:.6f} vs UNI={uni_runner.max_bgt:.6f}")
        print(f"  max_risk        : OPT={primary_runner.max_risk:.6f} vs UNI={uni_runner.max_risk:.6f}")
        print(f"  delta_range     : OPT=[{opt_dmin:.6f}, {primary_runner.ep_dmax:.6f}] vs UNI=[{uni_dmin:.6f}, {uni_runner.ep_dmax:.6f}]")
        print(f"  fov_max_viol_m  : OPT={primary_runner.max_fov_viol:.4f} vs UNI={uni_runner.max_fov_viol:.4f}")
        print(f"  solve_time_ms   : OPT=(mean={opt_s.mean():.3f}, max={opt_s.max():.3f}) vs UNI=(mean={uni_s.mean():.3f}, max={uni_s.max():.3f}) (d_mean={d_mean_solve:+.3f}ms)")
        print("--------------------------------------------------------------------------------")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
