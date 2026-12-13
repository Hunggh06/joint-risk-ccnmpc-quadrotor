"""Independent pure-Python mathematical oracles for opaque-box E2E verification.

All constants and formulas here are derived directly from the documented
scenario specifications, 5-face body-fixed FLU frustum geometry, OBB+wall
clearance geometry, Crazyflie 13-state RK4 dynamics, and Gaussian chance
constraint / inverse-CDF risk allocation equations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Iterable

import numpy as np

# Core dimensions & timing
NX = 13
NU = 4
N_OBS = 20
N_CLR = 26
K_SLOTS = 10
HORIZON = 20

MPC_DT = 0.05
PLANT_DT = 0.005
DURATION_S = 55.0
N_SIM_STEPS = 1101

# Physical parameters (Crazyflie 2)
G = 9.81
MASS = 0.027
IXX = 2.3951e-5
IYY = 2.3951e-5
IZZ = 3.2347e-5
D_LIN = 0.30
D_ANG_RP = 4.0e-5
D_ANG_YAW = 1.0e-5

DRONE_R = 0.06
SAFETY_MARGIN = 0.19
INFLATION_M = DRONE_R + SAFETY_MARGIN  # 0.25 m

# 5-Face Body-Fixed FLU FOV parameters
HFOV_DEG = 87.0
VFOV_DEG = 58.0
FOV_APEX_TOL = 0.06
FOV_MAX_RANGE_M = 3.0

# Risk & actuator limits
TOTAL_EPS = 0.10
DELTA_MIN = 1.0e-6
DELTA_MAX = 0.05
UNIFORM_DELTA_20X10 = TOTAL_EPS / (HORIZON * K_SLOTS)  # 5.0e-4

U_LB = np.array([-0.085, -0.002, -0.002, -0.0004], dtype=np.float64)
U_UB = np.array([0.085, 0.002, 0.002, 0.0004], dtype=np.float64)

# Scenario start, goal & corridor bounds
CORRIDOR_X_MIN = -2.00
CORRIDOR_X_MAX = 2.00
CORRIDOR_Y_MIN = -1.50
CORRIDOR_Y_MAX = 29.50
CORRIDOR_Z_MIN = 0.00
CORRIDOR_Z_MAX = 2.80

GOAL_POS = np.array([0.0, 28.0, 1.35], dtype=np.float64)
GOAL_TOL_M = 0.35


def x0_13_default() -> np.ndarray:
    """Default start state: [0, -0.8, 1.25], v=0, yaw=90 deg (+Y), omega=0."""
    c45 = math.cos(math.pi / 4.0)
    return np.array(
        [0.0, -0.8, 1.25, 0.0, 0.0, 0.0, c45, 0.0, 0.0, c45, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )


def euler_to_quat_wxyz(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """ZYX aerospace Euler angles -> unit quaternion [qw, qx, qy, qz]."""
    cr, sr = math.cos(0.5 * roll_rad), math.sin(0.5 * roll_rad)
    cp, sp = math.cos(0.5 * pitch_rad), math.sin(0.5 * pitch_rad)
    cy, sy = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)
    q = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )
    return q / np.linalg.norm(q)


def make_state_13(
    pos: Iterable[float],
    vel: Iterable[float] = (0.0, 0.0, 0.0),
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 90.0,
    omega: Iterable[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Construct a 13-element quadrotor state vector."""
    q = euler_to_quat_wxyz(
        math.radians(roll_deg),
        math.radians(pitch_deg),
        math.radians(yaw_deg),
    )
    return np.concatenate(
        [
            np.asarray(list(pos), dtype=np.float64),
            np.asarray(list(vel), dtype=np.float64),
            q,
            np.asarray(list(omega), dtype=np.float64),
        ]
    )


@dataclass(frozen=True)
class ObstacleSpec:
    name: str
    index: int
    base_pos: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw_deg: float
    is_dynamic: bool
    axis: int = -1       # 0=X, 1=Y, 2=Z, -1=static
    amp_m: float = 0.0
    freq_hz: float = 0.0
    phase_rad: float = 0.0

    @property
    def yaw_rad(self) -> float:
        return math.radians(self.yaw_deg)


OBS_SPECS: tuple[ObstacleSpec, ...] = (
    ObstacleSpec("O1", 0, (-1.18, 2.40, 1.30), (0.48, 0.48, 2.60), 12.0, False),
    ObstacleSpec("O2", 1, (1.18, 2.40, 1.30), (0.48, 0.48, 2.60), -12.0, False),
    ObstacleSpec("O3", 2, (-1.20, 4.55, 1.30), (0.46, 0.46, 2.60), -18.0, False),
    ObstacleSpec("O4", 3, (-0.02, 5.20, 1.30), (0.48, 0.48, 2.60), 20.0, False),
    ObstacleSpec("O5", 4, (0.25, 7.25, 1.25), (0.44, 0.44, 2.20), 0.0, True, axis=0, amp_m=0.85, freq_hz=0.24, phase_rad=0.0),
    ObstacleSpec("O6", 5, (-1.22, 8.05, 1.35), (0.64, 0.42, 0.46), 0.0, True, axis=2, amp_m=0.48, freq_hz=0.32, phase_rad=0.0),
    ObstacleSpec("O7", 6, (1.20, 9.75, 1.30), (0.46, 0.46, 2.60), 22.0, False),
    ObstacleSpec("O8", 7, (0.02, 10.40, 1.30), (0.48, 0.48, 2.60), -25.0, False),
    ObstacleSpec("O9", 8, (-1.12, 12.60, 1.30), (0.48, 0.48, 2.60), 15.0, False),
    ObstacleSpec("O10", 9, (1.06, 12.60, 1.30), (0.48, 0.48, 2.60), -15.0, False),
    ObstacleSpec("O11", 10, (-0.03, 13.85, 1.35), (0.66, 0.42, 0.44), 0.0, True, axis=2, amp_m=0.50, freq_hz=0.35, phase_rad=0.0),
    ObstacleSpec("O12", 11, (0.00, 15.85, 1.30), (0.54, 0.54, 2.60), 45.0, False),
    ObstacleSpec("O13", 12, (-1.16, 17.90, 1.30), (0.48, 0.48, 2.60), -15.0, False),
    ObstacleSpec("O14", 13, (1.16, 17.90, 1.30), (0.48, 0.48, 2.60), 15.0, False),
    ObstacleSpec("O15", 14, (-0.20, 19.40, 1.25), (0.44, 0.44, 2.20), 0.0, True, axis=0, amp_m=0.85, freq_hz=0.28, phase_rad=0.5 * math.pi),
    ObstacleSpec("O16", 15, (-1.20, 21.20, 1.30), (0.46, 0.46, 2.60), 30.0, False),
    ObstacleSpec("O17", 16, (-0.02, 21.85, 1.30), (0.48, 0.48, 2.60), -30.0, False),
    ObstacleSpec("O18", 17, (0.55, 23.60, 1.35), (0.66, 0.42, 0.44), 0.0, True, axis=2, amp_m=0.48, freq_hz=0.38, phase_rad=0.0),
    ObstacleSpec("O19", 18, (-1.12, 25.45, 1.30), (0.48, 0.48, 2.60), -12.0, False),
    ObstacleSpec("O20", 19, (1.12, 25.45, 1.30), (0.48, 0.48, 2.60), 12.0, False),
)

DYNAMIC_PEAK_TIMES: dict[str, tuple[int, float, int, float]] = {
    # obs_name: (obs_idx, peak_t_s, axis_idx, expected_coord_m)
    "O5": (4, 1.0 / (4.0 * 0.24), 0, 1.10),
    "O6": (5, 1.0 / (4.0 * 0.32), 2, 1.83),
    "O11": (10, 1.0 / (4.0 * 0.35), 2, 1.85),
    "O15": (14, 1.0 / (2.0 * 0.28), 0, -1.05),
    "O18": (17, 1.0 / (4.0 * 0.38), 2, 1.83),
}


def obs_sizes_array() -> np.ndarray:
    return np.array([spec.size for spec in OBS_SPECS], dtype=np.float64)


def obs_yaws_array() -> np.ndarray:
    return np.array([spec.yaw_rad for spec in OBS_SPECS], dtype=np.float64)


def obs_positions_at(t: float) -> np.ndarray:
    """Return exact ground-truth (20, 3) obstacle center positions at time t [s]."""
    pos = np.empty((N_OBS, 3), dtype=np.float64)
    tf = float(t)
    for spec in OBS_SPECS:
        x, y, z = spec.base_pos
        if spec.is_dynamic:
            delta = spec.amp_m * math.sin(2.0 * math.pi * spec.freq_hz * tf + spec.phase_rad)
            if spec.axis == 0:
                x += delta
            elif spec.axis == 1:
                y += delta
            elif spec.axis == 2:
                z += delta
        pos[spec.index, 0] = x
        pos[spec.index, 1] = y
        pos[spec.index, 2] = z
    return pos


def obb_corridor_clearance(
    pos: Iterable[float],
    t: float,
    drone_r: float = DRONE_R,
) -> tuple[np.ndarray, float]:
    """Compute exact 26-element clearance vector (20 OBBs + 6 corridor walls) and min."""
    p = np.asarray(list(pos), dtype=np.float64).reshape(3)
    centers = obs_positions_at(t)
    c_vec = np.empty(N_CLR, dtype=np.float64)

    for i, spec in enumerate(OBS_SPECS):
        dx = p[0] - centers[i, 0]
        dy = p[1] - centers[i, 1]
        dz = p[2] - centers[i, 2]
        psi = spec.yaw_rad
        cp = math.cos(psi)
        sp = math.sin(psi)
        lx = cp * dx + sp * dy
        ly = -sp * dx + cp * dy
        lz = dz
        qx = abs(lx) - 0.5 * spec.size[0]
        qy = abs(ly) - 0.5 * spec.size[1]
        qz = abs(lz) - 0.5 * spec.size[2]
        out_dist = math.sqrt(max(qx, 0.0) ** 2 + max(qy, 0.0) ** 2 + max(qz, 0.0) ** 2)
        in_dist = min(max(qx, qy, qz), 0.0)
        c_vec[i] = out_dist + in_dist - drone_r

    c_vec[20] = p[0] - CORRIDOR_X_MIN - drone_r
    c_vec[21] = CORRIDOR_X_MAX - p[0] - drone_r
    c_vec[22] = p[1] - CORRIDOR_Y_MIN - drone_r
    c_vec[23] = CORRIDOR_Y_MAX - p[1] - drone_r
    c_vec[24] = p[2] - CORRIDOR_Z_MIN - drone_r
    c_vec[25] = CORRIDOR_Z_MAX - p[2] - drone_r
    return c_vec, float(np.min(c_vec))


def quat_to_rot(q_wxyz: Iterable[float]) -> np.ndarray:
    """Convert unit quaternion [qw, qx, qy, qz] to 3x3 rotation matrix R_WB."""
    q = np.asarray(list(q_wxyz), dtype=np.float64).reshape(4)
    qn = float(np.linalg.norm(q))
    if qn <= 1e-12:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    else:
        qw, qx, qy, qz = q / qn
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def fov_body_normals(hfov_deg: float = HFOV_DEG, vfov_deg: float = VFOV_DEG) -> np.ndarray:
    """Return (5, 3) unit outward normals for the 5-face body-fixed FLU frustum."""
    th = math.tan(math.radians(0.5 * hfov_deg))
    tv = math.tan(math.radians(0.5 * vfov_deg))
    ih = 1.0 / math.sqrt(th * th + 1.0)
    iv = 1.0 / math.sqrt(tv * tv + 1.0)
    return np.array(
        [
            [-th * ih, +ih, 0.0],
            [-th * ih, -ih, 0.0],
            [-tv * iv, 0.0, +iv],
            [-tv * iv, 0.0, -iv],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )


def fov_face_residuals(
    p_target: Iterable[float],
    p_mav: Iterable[float],
    q_mav: Iterable[float],
    hfov_deg: float = HFOV_DEG,
    vfov_deg: float = VFOV_DEG,
    apex_tol: float = FOV_APEX_TOL,
    max_range_m: float = FOV_MAX_RANGE_M,
) -> np.ndarray:
    """Compute the 5 half-space residuals n_{W,f}^T p_target - m_{W,f} (<= 0 means inside)."""
    pt = np.asarray(list(p_target), dtype=np.float64).reshape(3)
    pm = np.asarray(list(p_mav), dtype=np.float64).reshape(3)
    r_wb = quat_to_rot(q_mav)
    n_b = fov_body_normals(hfov_deg=hfov_deg, vfov_deg=vfov_deg)
    n_w = (r_wb @ n_b.T).T  # (5, 3)
    rhs = np.array([apex_tol, apex_tol, apex_tol, apex_tol, max_range_m], dtype=np.float64)
    return n_w @ (pt - pm) - rhs


def fov_max_violation(
    p_target: Iterable[float],
    p_mav: Iterable[float],
    q_mav: Iterable[float],
    hfov_deg: float = HFOV_DEG,
    vfov_deg: float = VFOV_DEG,
    apex_tol: float = FOV_APEX_TOL,
    max_range_m: float = FOV_MAX_RANGE_M,
) -> float:
    """Return max(0.0, max_f residual_f) in meters."""
    res = fov_face_residuals(
        p_target,
        p_mav,
        q_mav,
        hfov_deg=hfov_deg,
        vfov_deg=vfov_deg,
        apex_tol=apex_tol,
        max_range_m=max_range_m,
    )
    return max(0.0, float(np.max(res)))


def trajectory_fov_violations(
    positions: np.ndarray,
    quats_wxyz: np.ndarray,
    hfov_deg: float = HFOV_DEG,
    vfov_deg: float = VFOV_DEG,
    apex_tol: float = FOV_APEX_TOL,
    max_range_m: float = FOV_MAX_RANGE_M,
) -> np.ndarray:
    """Evaluate consecutive-state FOV violation from (p_k, q_k) to p_{k+1}."""
    pos = np.asarray(positions, dtype=np.float64)
    quats = np.asarray(quats_wxyz, dtype=np.float64)
    if pos.shape[0] != quats.shape[0]:
        raise ValueError("positions and quats_wxyz must have same length")
    if pos.shape[0] < 2:
        return np.zeros(0, dtype=np.float64)
    viols = np.empty(pos.shape[0] - 1, dtype=np.float64)
    for k in range(pos.shape[0] - 1):
        viols[k] = fov_max_violation(
            pos[k + 1],
            pos[k],
            quats[k],
            hfov_deg=hfov_deg,
            vfov_deg=vfov_deg,
            apex_tol=apex_tol,
            max_range_m=max_range_m,
        )
    return viols


_STD_NORMAL = NormalDist(0.0, 1.0)


def required_risk_prob(d_w: float, sigma_w: float) -> float:
    """Gaussian collision probability P_req(d_w, sigma_w) = 0.5 * erfc((d_w - 1)/(sqrt(2)*sigma_w))."""
    sig = max(float(sigma_w), 1e-12)
    return 0.5 * math.erfc((float(d_w) - 1.0) / (math.sqrt(2.0) * sig))


def r_safe_from_delta(delta: float, sigma_w: float) -> float:
    """Tightened normalized threshold r_safe = 1 + Phi^-1(1 - delta) * sigma_w."""
    d_clip = min(max(float(delta), 1.0e-9), 0.499999)
    return 1.0 + _STD_NORMAL.inv_cdf(1.0 - d_clip) * float(sigma_w)


def check_boole_budget(budget_used: float, total_eps: float = TOTAL_EPS, tol: float = 1e-6) -> bool:
    return float(budget_used) <= float(total_eps) + tol


def check_u_bounds(u_cmd: Iterable[float], tol: float = 1e-12) -> bool:
    u = np.asarray(list(u_cmd), dtype=np.float64).reshape(4)
    if not np.all(np.isfinite(u)):
        return False
    return bool(np.all(u >= U_LB - tol) and np.all(u <= U_UB + tol))


def quad_ode_rhs(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """13-state Crazyflie 2 rigid-body ODE matching simulation/control/ccmpc_13state/core.py."""
    vx, vy, vz = float(x[3]), float(x[4]), float(x[5])
    qw, qx, qy, qz = float(x[6]), float(x[7]), float(x[8]), float(x[9])
    wx, wy, wz = float(x[10]), float(x[11]), float(x[12])
    t_dev, taux, tauy, tauz = float(u[0]), float(u[1]), float(u[2]), float(u[3])

    az_body = G + t_dev / MASS
    c1x, c1y, c1z = qy * az_body, -qx * az_body, 0.0
    c2x = qy * c1z - qz * c1y
    c2y = qz * c1x - qx * c1z
    c2z = qx * c1y - qy * c1x
    ax = 2.0 * qw * c1x + 2.0 * c2x
    ay = 2.0 * qw * c1y + 2.0 * c2y
    az = az_body + 2.0 * qw * c1z + 2.0 * c2z

    dx = np.empty(NX, dtype=np.float64)
    dx[0] = vx
    dx[1] = vy
    dx[2] = vz
    dx[3] = ax - D_LIN * vx
    dx[4] = ay - D_LIN * vy
    dx[5] = az - G - D_LIN * vz
    dx[6] = -0.5 * (qx * wx + qy * wy + qz * wz)
    dx[7] = 0.5 * (qw * wx + qy * wz - qz * wy)
    dx[8] = 0.5 * (qw * wy + qz * wx - qx * wz)
    dx[9] = 0.5 * (qw * wz + qx * wy - qy * wx)
    dx[10] = (taux - (IZZ - IYY) * wy * wz - D_ANG_RP * wx) / IXX
    dx[11] = (tauy - (IXX - IZZ) * wz * wx - D_ANG_RP * wy) / IYY
    dx[12] = (tauz - (IYY - IXX) * wx * wy - D_ANG_YAW * wz) / IZZ
    return dx


def quad_rk4_step(x: np.ndarray, u: np.ndarray, dt: float = PLANT_DT) -> np.ndarray:
    """Single RK4 integration step with quaternion renormalization."""
    x0 = np.asarray(x, dtype=np.float64).reshape(NX)
    u0 = np.asarray(u, dtype=np.float64).reshape(NU)
    k1 = quad_ode_rhs(x0, u0)
    k2 = quad_ode_rhs(x0 + 0.5 * dt * k1, u0)
    k3 = quad_ode_rhs(x0 + 0.5 * dt * k2, u0)
    k4 = quad_ode_rhs(x0 + dt * k3, u0)
    xn = x0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    qn = float(np.linalg.norm(xn[6:10]))
    if qn > 1e-12:
        xn[6:10] /= qn
    else:
        xn[6:10] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return xn
