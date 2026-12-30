"""3D Ellipsoid obstacle geometry and symmetric whitening utilities (Zhu & Alonso-Mora 2019)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from simulation.control.ccmpc_13state.core import quat_rotate
from simulation.core.contracts import ObstacleShape


def rotation_z(yaw_rad: float) -> np.ndarray:
    """Return 3x3 world-from-obstacle rotation matrix about +Z by ``yaw_rad``."""
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def symmetric_matrix_sqrt(matrix: np.ndarray) -> np.ndarray:
    """Return the symmetric PSD square root ``S`` satisfying ``S @ S = matrix``."""
    sym = 0.5 * (np.asarray(matrix, dtype=float) + np.asarray(matrix, dtype=float).T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if float(np.min(eigvals)) < -1e-10:
        raise ValueError(f"Matrix must be positive semidefinite, min eig={np.min(eigvals):.3e}")
    eigvals = np.maximum(eigvals, 0.0)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def box_to_ellipsoid_axes(size_lwh: Sequence[float]) -> np.ndarray:
    """Convert 3D bounding box ``(l, w, h)`` to circumscribing ellipsoid semi-axes (ICRA 2020 Eq. 7)."""
    arr = np.asarray(size_lwh, dtype=float).reshape(3)
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("Box dimensions (l, w, h) must be finite and > 0")
    return (math.sqrt(3.0) / 2.0) * arr


@dataclass(frozen=True, slots=True)
class EllipsoidalObstacle(ObstacleShape):
    """Enclosing 3D ellipsoid obstacle with semi-axes ``(a, b, c)`` and yaw rotation ``R_wo``."""

    semi_axes_abc: np.ndarray
    yaw_rad: float = 0.0
    box_size_lwh: np.ndarray | None = None

    def __post_init__(self) -> None:
        axes = np.asarray(self.semi_axes_abc, dtype=float).reshape(3)
        if not np.all(np.isfinite(axes)) or np.any(axes <= 0.0):
            raise ValueError("EllipsoidalObstacle.semi_axes_abc must be finite and > 0")
        axes = axes.copy()
        axes.setflags(write=False)
        object.__setattr__(self, "semi_axes_abc", axes)
        yaw = float(self.yaw_rad)
        if not np.isfinite(yaw):
            raise ValueError("EllipsoidalObstacle.yaw_rad must be finite")
        object.__setattr__(self, "yaw_rad", yaw)
        if self.box_size_lwh is not None:
            box = np.asarray(self.box_size_lwh, dtype=float).reshape(3)
            if not np.all(np.isfinite(box)) or np.any(box <= 0.0):
                raise ValueError("EllipsoidalObstacle.box_size_lwh must be finite and > 0")
            box = box.copy()
            box.setflags(write=False)
            object.__setattr__(self, "box_size_lwh", box)

    def support_distance(self, unit_normal_world: Sequence[float]) -> float:
        """Exact support h(n) = max_{p in E} n.p of the rotated ellipsoid along world normal ``n``."""
        n_local = self.rotation_wo.T @ np.asarray(unit_normal_world, dtype=float).reshape(3)
        return float(math.sqrt(max(0.0, float(np.sum((self.semi_axes_abc * n_local) ** 2)))))

    def min_enlarged_axis(self, inflation_m: float) -> float:
        """Smallest enlarged semi-axis; converts whitened distance to conservative metres."""
        return float(np.min(self.enlarged_axes(inflation_m)))

    @property
    def bounding_radius_m(self) -> float:
        """Circumscribing sphere radius (max semi-axis) for protocol compatibility."""
        return float(np.max(self.semi_axes_abc))

    @property
    def rotation_wo(self) -> np.ndarray:
        """Obstacle-to-world rotation matrix ``R_wo``."""
        return rotation_z(self.yaw_rad)

    def enlarged_axes(self, inflation_m: float) -> np.ndarray:
        """Return ``(a + r, b + r, c + r)`` where ``r = drone_radius + margin``."""
        r = float(inflation_m)
        if not np.isfinite(r) or r < 0.0:
            raise ValueError("inflation_m must be finite and >= 0")
        enlarged = self.semi_axes_abc + r
        if np.any(enlarged <= 0.0):
            raise ValueError("Enlarged ellipsoid axes must be > 0")
        return enlarged

    def omega_matrix(self, inflation_m: float) -> np.ndarray:
        """Return 3x3 collision metric ``Omega_io`` (RA-L 2019 Eq. 3)."""
        axes = self.enlarged_axes(inflation_m)
        diag_inv_sq = np.diag(1.0 / (axes**2))
        r_wo = self.rotation_wo
        omega = r_wo @ diag_inv_sq @ r_wo.T
        return 0.5 * (omega + omega.T)

    def omega_half(self, inflation_m: float) -> np.ndarray:
        """Return symmetric 3x3 whitening factor ``S_io = Omega_io^(1/2)``."""
        return symmetric_matrix_sqrt(self.omega_matrix(inflation_m))


def pack_symmetric_3x3(mat: np.ndarray) -> np.ndarray:
    """Pack symmetric 3x3 matrix into 6 entries ``[s00, s11, s22, s01, s02, s12]``."""
    m = np.asarray(mat, dtype=float).reshape(3, 3)
    return np.array([m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]], dtype=float)


def unpack_symmetric_3x3(vec6: Sequence[float]) -> np.ndarray:
    """Unpack 6-element symmetric representation back to a 3x3 matrix."""
    s00, s11, s22, s01, s02, s12 = (float(v) for v in vec6)
    return np.array(
        [
            [s00, s01, s02],
            [s01, s11, s12],
            [s02, s12, s22],
        ],
        dtype=float,
    )


def surface_clearance_ellipsoid(
    point_world: np.ndarray,
    center_world: np.ndarray,
    semi_axes_abc: Sequence[float],
    yaw_rad: float,
    drone_radius_m: float,
) -> float:
    """Signed separation from drone sphere of radius ``drone_radius_m`` to ellipsoid obstacle.

    Along the center-to-point ray on the ellipsoid surface this equals Euclidean
    distance minus surface-ray radius minus ``drone_radius_m``; exact for spheres and
    tight monotone signed indicator for ellipsoids.
    """
    diff = np.asarray(point_world, dtype=float).reshape(3) - np.asarray(center_world, dtype=float).reshape(3)
    axes = np.asarray(semi_axes_abc, dtype=float).reshape(3)
    r_ow = rotation_z(yaw_rad).T
    local = r_ow @ diff
    ellip_norm = float(np.sqrt(np.sum((local / axes) ** 2)))
    dist = float(np.linalg.norm(diff))
    if dist < 1e-12:
        return -float(np.min(axes)) - float(drone_radius_m)
    if ellip_norm < 1e-12:
        return -dist - float(drone_radius_m)
    ray_surface_dist = dist / ellip_norm
    return dist - ray_surface_dist - float(drone_radius_m)


def surface_clearance_box(
    point_world: np.ndarray,
    center_world: np.ndarray,
    box_size_lwh: Sequence[float],
    yaw_rad: float,
    drone_radius_m: float,
) -> float:
    """Exact signed distance from a drone sphere to a yaw-rotated box (full sizes ``l, w, h``)."""
    diff = np.asarray(point_world, dtype=float).reshape(3) - np.asarray(center_world, dtype=float).reshape(3)
    local = rotation_z(yaw_rad).T @ diff
    half = 0.5 * np.asarray(box_size_lwh, dtype=float).reshape(3)
    q = np.abs(local) - half
    outside = float(np.linalg.norm(np.maximum(q, 0.0)))
    inside = min(float(np.max(q)), 0.0)
    return outside + inside - float(drone_radius_m)


def quat_to_rot_matrix(q_wxyz: Sequence[float]) -> np.ndarray:
    """Convert quaternion ``[qw, qx, qy, qz]`` to 3x3 rotation matrix ``R_WB``."""
    basis = np.eye(3, dtype=float)
    return np.column_stack([quat_rotate(q_wxyz, basis[:, i]) for i in range(3)])
