"""Boundary-layer Sliding Mode Control (SMC) trajectory tracker.

Ports ``5_SMC_Trajectory_Tracker`` from ``ccmpc_joint_optimized_smc.slx`` into
the 13-state Python/MuJoCo controller pipeline.  It computes a corrective
control increment ``du_smc`` around the NMPC feedforward command ``u_nmpc``
using the 1-step-delayed NMPC predicted state ``x_ref = X_opt[1]`` and clamps
the resulting command to the actuator bounds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from simulation.core.contracts import CONTROL_SIZE, VEHICLE_STATE_SIZE
from simulation.core.vehicle import DEFAULT_QUADROTOR


def _finite_positive(value: Any, label: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{label} must be finite and > 0")
    return number


def _finite_nonnegative(value: Any, label: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{label} must be finite and >= 0")
    return number


def _vector3(
    value: Any,
    default: tuple[float, float, float],
    label: str,
    *,
    allow_zero: bool = True,
) -> tuple[float, float, float]:
    raw = default if value is None else value
    arr = np.asarray(raw, dtype=float)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain 3 finite numbers")
    if allow_zero:
        if np.any(arr < 0.0):
            raise ValueError(f"{label} must be nonnegative")
    elif np.any(arr <= 0.0):
        raise ValueError(f"{label} must be > 0")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def quat_attitude_error_so3(
    q_ref: Sequence[float] | np.ndarray,
    q_hat: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """SO(3) attitude error ``e_q = 2 * vec(conj(q_hat) * q_ref)`` in body frame.

    Matches ``Quat_Attitude_Error_SO3`` in ``ccmpc_joint_optimized_smc.slx`` with
    double-cover hemisphere alignment on both ``q_ref`` and the error quaternion
    ``q_e`` to prevent unwinding.
    """
    qr = np.asarray(q_ref, dtype=float).reshape(4).copy()
    qh = np.asarray(q_hat, dtype=float).reshape(4).copy()
    qr = qr / max(float(np.linalg.norm(qr)), 1e-9)
    qh = qh / max(float(np.linalg.norm(qh)), 1e-9)
    if float(np.dot(qr, qh)) < 0.0:
        qr = -qr
    qc = np.array([qh[0], -qh[1], -qh[2], -qh[3]], dtype=float)
    qe_w = qc[0] * qr[0] - float(np.dot(qc[1:4], qr[1:4]))
    qe_v = qc[0] * qr[1:4] + qr[0] * qc[1:4] + np.cross(qc[1:4], qr[1:4])
    if qe_w < 0.0:
        qe_v = -qe_v
    return 2.0 * qe_v


@dataclass(frozen=True, slots=True)
class SMCTrajectoryTrackerOptions:
    """Validated parameters for the Simulink-ported boundary-layer SMC."""

    enabled: bool = False
    mass_kg: float = DEFAULT_QUADROTOR.mass_kg
    lambda_p: tuple[float, float, float] = (2.2, 2.2, 2.8)
    lambda_q: tuple[float, float, float] = (4.5, 4.5, 3.0)
    k_vz: float = 1.2
    eta_vz: float = 0.45
    phi_v: float = 0.12
    horizontal_coupling: float = 0.15
    k_w: tuple[float, float, float] = (1.2e-4, 1.2e-4, 3.5e-5)
    eta_w: tuple[float, float, float] = (8.0e-5, 8.0e-5, 2.0e-5)
    phi_w: float = 0.15
    apply_on_fallback: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(
            self,
            "mass_kg",
            _finite_positive(self.mass_kg, "controller.smc_tracker.mass_kg"),
        )
        object.__setattr__(
            self,
            "lambda_p",
            _vector3(self.lambda_p, (2.2, 2.2, 2.8), "controller.smc_tracker.lambda_p"),
        )
        object.__setattr__(
            self,
            "lambda_q",
            _vector3(self.lambda_q, (4.5, 4.5, 3.0), "controller.smc_tracker.lambda_q"),
        )
        object.__setattr__(
            self,
            "k_vz",
            _finite_nonnegative(self.k_vz, "controller.smc_tracker.k_vz"),
        )
        object.__setattr__(
            self,
            "eta_vz",
            _finite_nonnegative(self.eta_vz, "controller.smc_tracker.eta_vz"),
        )
        object.__setattr__(
            self,
            "phi_v",
            _finite_positive(self.phi_v, "controller.smc_tracker.phi_v"),
        )
        object.__setattr__(
            self,
            "horizontal_coupling",
            _finite_nonnegative(
                self.horizontal_coupling,
                "controller.smc_tracker.horizontal_coupling",
            ),
        )
        object.__setattr__(
            self,
            "k_w",
            _vector3(self.k_w, (1.2e-4, 1.2e-4, 3.5e-5), "controller.smc_tracker.k_w"),
        )
        object.__setattr__(
            self,
            "eta_w",
            _vector3(self.eta_w, (8.0e-5, 8.0e-5, 2.0e-5), "controller.smc_tracker.eta_w"),
        )
        object.__setattr__(
            self,
            "phi_w",
            _finite_positive(self.phi_w, "controller.smc_tracker.phi_w"),
        )
        object.__setattr__(self, "apply_on_fallback", bool(self.apply_on_fallback))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> SMCTrajectoryTrackerOptions:
        return cls(
            enabled=bool(raw.get("enabled", False)),
            mass_kg=raw.get("mass_kg", DEFAULT_QUADROTOR.mass_kg),
            lambda_p=_vector3(
                raw.get("lambda_p"),
                (2.2, 2.2, 2.8),
                "controller.smc_tracker.lambda_p",
            ),
            lambda_q=_vector3(
                raw.get("lambda_q"),
                (4.5, 4.5, 3.0),
                "controller.smc_tracker.lambda_q",
            ),
            k_vz=raw.get("k_vz", 1.2),
            eta_vz=raw.get("eta_vz", 0.45),
            phi_v=raw.get("phi_v", 0.12),
            horizontal_coupling=raw.get("horizontal_coupling", 0.15),
            k_w=_vector3(
                raw.get("k_w"),
                (1.2e-4, 1.2e-4, 3.5e-5),
                "controller.smc_tracker.k_w",
            ),
            eta_w=_vector3(
                raw.get("eta_w"),
                (8.0e-5, 8.0e-5, 2.0e-5),
                "controller.smc_tracker.eta_w",
            ),
            phi_w=raw.get("phi_w", 0.15),
            apply_on_fallback=bool(raw.get("apply_on_fallback", False)),
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mass_kg": self.mass_kg,
            "lambda_p": list(self.lambda_p),
            "lambda_q": list(self.lambda_q),
            "k_vz": self.k_vz,
            "eta_vz": self.eta_vz,
            "phi_v": self.phi_v,
            "horizontal_coupling": self.horizontal_coupling,
            "k_w": list(self.k_w),
            "eta_w": list(self.eta_w),
            "phi_w": self.phi_w,
            "apply_on_fallback": self.apply_on_fallback,
        }


class SMCTrajectoryTracker:
    """Outer-loop / inner-loop boundary-layer SMC matching Simulink block 5."""

    def __init__(
        self,
        options: SMCTrajectoryTrackerOptions | None = None,
        *,
        bounds: Mapping[str, float] | None = None,
    ) -> None:
        self.options = SMCTrajectoryTrackerOptions() if options is None else options
        self._default_bounds = dict(bounds) if bounds is not None else None
        self._x_ref_prev: np.ndarray | None = None

    def reset(self, initial_state_13: np.ndarray | None = None) -> None:
        """Reset the 1-step reference delay matching Simulink ``UD_x_ref_prev``."""
        if initial_state_13 is None:
            self._x_ref_prev = None
        else:
            self._x_ref_prev = np.asarray(initial_state_13, dtype=float).reshape(
                VEHICLE_STATE_SIZE
            ).copy()

    def compute(
        self,
        u_nmpc: np.ndarray,
        nominal_states: np.ndarray | None,
        x_hat: np.ndarray,
        bounds: Mapping[str, float] | None = None,
        *,
        fallback_active: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Compute ``u_cmd = sat(u_nmpc + du_smc)`` and sliding norm ``||s||_2``."""
        u_ff = np.asarray(u_nmpc, dtype=float).reshape(CONTROL_SIZE)
        state_est = np.asarray(x_hat, dtype=float).reshape(VEHICLE_STATE_SIZE)

        x_ref = state_est if self._x_ref_prev is None else self._x_ref_prev

        if nominal_states is not None:
            nom_arr = np.asarray(nominal_states, dtype=float)
            if nom_arr.ndim == 2 and nom_arr.shape[0] >= 2 and nom_arr.shape[1] >= VEHICLE_STATE_SIZE:
                self._x_ref_prev = nom_arr[1, :VEHICLE_STATE_SIZE].copy()
            else:
                self._x_ref_prev = state_est.copy()
        else:
            self._x_ref_prev = state_est.copy()

        if not self.options.enabled or (fallback_active and not self.options.apply_on_fallback):
            return u_ff.copy(), 0.0

        active_bounds = self._default_bounds if bounds is None else bounds
        if active_bounds is None:
            raise ValueError("bounds are required when SMCTrajectoryTracker is enabled")

        e_p = x_ref[0:3] - state_est[0:3]
        e_v = x_ref[3:6] - state_est[3:6]
        e_q = quat_attitude_error_so3(x_ref[6:10], state_est[6:10])
        e_w = x_ref[10:13] - state_est[10:13]

        lambda_p = np.asarray(self.options.lambda_p, dtype=float)
        lambda_q = np.asarray(self.options.lambda_q, dtype=float)
        s_v = e_v + lambda_p * e_p
        s_w = e_w + lambda_q * e_q
        s_norm = float(np.linalg.norm(np.concatenate([s_v, s_w])))

        qh = state_est[6:10] / max(float(np.linalg.norm(state_est[6:10])), 1e-9)
        qw, qx, qy, qz = float(qh[0]), float(qh[1]), float(qh[2]), float(qh[3])
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)
        sv_bx = cos_y * float(s_v[0]) + sin_y * float(s_v[1])
        sv_by = -sin_y * float(s_v[0]) + cos_y * float(s_v[1])

        dT_smc = self.options.mass_kg * (
            self.options.k_vz * float(s_v[2])
            + self.options.eta_vz * math.tanh(float(s_v[2]) / self.options.phi_v)
        )
        c = self.options.horizontal_coupling
        sw_eff = s_w + np.array([-c * sv_by, c * sv_bx, 0.0], dtype=float)
        k_w = np.asarray(self.options.k_w, dtype=float)
        eta_w = np.asarray(self.options.eta_w, dtype=float)
        dtau_smc = k_w * sw_eff + eta_w * np.tanh(sw_eff / self.options.phi_w)

        du_smc = np.array([dT_smc, dtau_smc[0], dtau_smc[1], dtau_smc[2]], dtype=float)
        u_ub = np.array(
            [
                float(active_bounds["thrust"]),
                float(active_bounds["torque_rp"]),
                float(active_bounds["torque_rp"]),
                float(active_bounds["torque_yaw"]),
            ],
            dtype=float,
        )
        u_cmd = np.clip(u_ff + du_smc, -u_ub, u_ub)
        return u_cmd, s_norm
