"""CSV telemetry parser and trajectory/risk/FOV/clearance summary validators."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np

from .oracles import (
    DELTA_MIN,
    GOAL_POS,
    GOAL_TOL_M,
    N_OBS,
    N_SIM_STEPS,
    TOTAL_EPS,
    UNIFORM_DELTA_20X10,
    obb_corridor_clearance,
)

EXPECTED_CSV_COLUMNS: list[str] = [
    "t",
    "px",
    "py",
    "pz",
    "vx",
    "vy",
    "vz",
    "min_clearance_m",
    "goal_dist_m",
    "budget_used",
    "s_norm_smc",
    "solve_time_ms",
    "is_safe",
    "delta_min_step1",
    "delta_max_step1",
    "r_safe_max_step1",
    "delta_nearest",
    "r_safe_nearest",
    "n_voxels",
    "n_tracks",
    "sum_actual_risk",
    "fov_max_viol_m",
]


@dataclass
class TelemetryData:
    path: Path
    headers: list[str]
    rows: list[dict[str, float]]
    arrays: dict[str, np.ndarray]

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    @property
    def positions(self) -> np.ndarray:
        return np.column_stack([self.arrays["px"], self.arrays["py"], self.arrays["pz"]])

    @property
    def velocities(self) -> np.ndarray:
        return np.column_stack([self.arrays["vx"], self.arrays["vy"], self.arrays["vz"]])

    @property
    def min_clearance(self) -> float:
        return float(np.min(self.arrays["min_clearance_m"]))

    @property
    def num_neg_clearance(self) -> int:
        return int(np.sum(self.arrays["min_clearance_m"] < 0.0))

    @property
    def min_goal_dist(self) -> float:
        return float(np.min(self.arrays["goal_dist_m"]))

    @property
    def goal_dist_end(self) -> float:
        return float(self.arrays["goal_dist_m"][-1])

    @property
    def max_budget_used(self) -> float:
        return float(np.max(self.arrays["budget_used"]))

    @property
    def mean_budget_used(self) -> float:
        return float(np.mean(self.arrays["budget_used"]))

    @property
    def max_actual_risk(self) -> float:
        return float(np.max(self.arrays["sum_actual_risk"]))

    @property
    def max_fov_viol(self) -> float:
        return float(np.max(self.arrays["fov_max_viol_m"]))

    @property
    def ep_dmin(self) -> float:
        vals = self.arrays["delta_min_step1"]
        pos = vals[vals > 0.0]
        return float(np.min(pos)) if pos.size > 0 else 0.0

    @property
    def ep_dmax(self) -> float:
        return float(np.max(self.arrays["delta_max_step1"]))

    @property
    def delta_spread(self) -> np.ndarray:
        return self.arrays["delta_max_step1"] - self.arrays["delta_min_step1"]

    @property
    def all_finite(self) -> bool:
        return all(bool(np.all(np.isfinite(arr))) for arr in self.arrays.values())


def load_csv_telemetry(csv_path: Path) -> TelemetryData:
    """Parse a 22-column telemetry CSV into typed rows and numpy arrays."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Telemetry CSV does not exist: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        headers = list(reader.fieldnames or [])
        rows: list[dict[str, float]] = []
        for raw_row in reader:
            rows.append({k: float(v) for k, v in raw_row.items()})
    if not rows:
        arrays = {h: np.zeros(0, dtype=np.float64) for h in headers}
    else:
        arrays = {
            h: np.array([row[h] for row in rows], dtype=np.float64)
            for h in headers
        }
    return TelemetryData(path=csv_path, headers=headers, rows=rows, arrays=arrays)


def validate_csv_schema(data: TelemetryData, expected_rows: int | None = None) -> list[str]:
    """Return list of schema/integrity violations (empty list means valid)."""
    errs: list[str] = []
    if data.headers != EXPECTED_CSV_COLUMNS:
        errs.append(f"Header mismatch: got {data.headers}, expected {EXPECTED_CSV_COLUMNS}")
    if expected_rows is not None and data.n_rows != expected_rows:
        errs.append(f"Row count mismatch: got {data.n_rows}, expected {expected_rows}")
    if data.n_rows == 0:
        errs.append("CSV has 0 data rows")
    elif not data.all_finite:
        errs.append("CSV contains NaN or Inf values")
    return errs


def validate_known_obstacles_csv(data: TelemetryData) -> list[str]:
    errs: list[str] = []
    if "n_voxels" in data.arrays:
        max_vox = int(np.max(data.arrays["n_voxels"])) if data.n_rows else -1
        if max_vox != 0:
            errs.append(f"Expected n_voxels == 0 on all rows, got max={max_vox}")
    if "n_tracks" in data.arrays:
        min_trk = int(np.min(data.arrays["n_tracks"])) if data.n_rows else -1
        max_trk = int(np.max(data.arrays["n_tracks"])) if data.n_rows else -1
        if min_trk != N_OBS or max_trk != N_OBS:
            errs.append(f"Expected n_tracks == {N_OBS} on all rows, got [{min_trk}, {max_trk}]")
    return errs


def validate_boole_budget_csv(data: TelemetryData, total_eps: float = TOTAL_EPS) -> list[str]:
    errs: list[str] = []
    if data.max_budget_used > total_eps + 1e-6:
        errs.append(f"Boole budget exceeded: max_budget_used={data.max_budget_used:.8f} > {total_eps}")
    if data.max_actual_risk > total_eps + 1e-4:
        errs.append(f"Actual risk exceeded: max_actual_risk={data.max_actual_risk:.8f} > {total_eps}")
    return errs


def compute_true_min_clearance(data: TelemetryData) -> float:
    """Independently compute minimum OBB+wall clearance across all rows in telemetry."""
    if data.n_rows == 0:
        return -float("inf")
    t_arr = data.arrays["t"]
    pos_arr = data.positions
    min_clr = float("inf")
    for k in range(data.n_rows):
        _, clr = obb_corridor_clearance(pos_arr[k], float(t_arr[k]))
        if clr < min_clr:
            min_clr = clr
    return min_clr


def validate_uniform_risk_csv(data: TelemetryData, total_eps: float = TOTAL_EPS) -> list[str]:
    errs: list[str] = []
    if data.n_rows == 0:
        errs.append("Uniform CSV has 0 data rows")
        return errs
    bgt = data.arrays["budget_used"]
    max_bgt_dev = float(np.max(np.abs(bgt - total_eps)))
    if max_bgt_dev > 1e-6:
        errs.append(
            f"Uniform budget_used != {total_eps} on at least one row: "
            f"min={float(np.min(bgt)):.8f}, max={float(np.max(bgt)):.8f}, max_dev={max_bgt_dev:.3e}"
        )
    dmin = data.arrays["delta_min_step1"]
    dmax = data.arrays["delta_max_step1"]
    max_dmin_dev = float(np.max(np.abs(dmin - UNIFORM_DELTA_20X10)))
    if max_dmin_dev > 1e-10:
        errs.append(
            f"Uniform delta_min_step1 != {UNIFORM_DELTA_20X10} on at least one row: max_dev={max_dmin_dev:.3e}"
        )
    max_dmax_dev = float(np.max(np.abs(dmax - UNIFORM_DELTA_20X10)))
    if max_dmax_dev > 1e-10:
        errs.append(
            f"Uniform delta_max_step1 != {UNIFORM_DELTA_20X10} on at least one row: max_dev={max_dmax_dev:.3e}"
        )
    spread = data.delta_spread
    max_spread = float(np.max(np.abs(spread)))
    if max_spread > 1e-10:
        errs.append(f"Uniform delta spread too large: max |dmax - dmin| = {max_spread:.3e}")
    return errs


def validate_optimized_risk_csv(data: TelemetryData) -> list[str]:
    if data.n_rows == 0:
        return ["Optimized CSV has 0 data rows"]
    errs = validate_boole_budget_csv(data)
    max_step_spread = float(np.max(data.delta_spread))
    if max_step_spread <= 1e-4:
        errs.append(
            f"Optimized mode lacks per-step dynamic risk spread: max(delta_max_step1 - delta_min_step1) = {max_step_spread:.6e}"
        )
    dmin = data.arrays["delta_min_step1"]
    dmax = data.arrays["delta_max_step1"]
    if np.any(dmin < 0.0):
        errs.append(f"Optimized mode has negative delta_min_step1: min={float(np.min(dmin)):.6e}")
    min_dmin = float(np.min(dmin))
    if min_dmin < DELTA_MIN - 1e-12:
        errs.append(f"Optimized delta_min_step1 below DELTA_MIN ({DELTA_MIN}): min={min_dmin:.6e}")
    max_dmax = float(np.max(dmax))
    if max_dmax > 0.20 + 1e-9:
        errs.append(f"Optimized delta_max_step1 above 0.20: max={max_dmax:.6e}")
    if np.any(dmax < dmin - 1e-12):
        errs.append("Optimized mode has delta_max_step1 < delta_min_step1")
    return errs


def validate_closed_loop_flight_csv(
    data: TelemetryData,
    mode: str,
    expected_rows: int = N_SIM_STEPS,
    goal_tol: float = GOAL_TOL_M,
    fov_tol: float = 0.05,
) -> list[str]:
    errs: list[str] = []
    errs.extend(validate_csv_schema(data, expected_rows=expected_rows))
    if data.n_rows == 0:
        return errs
    errs.extend(validate_known_obstacles_csv(data))
    if data.min_clearance <= 0.0:
        errs.append(f"Collision/penetration detected: min_clearance_m={data.min_clearance:.6f} (neg_ticks={data.num_neg_clearance})")
    true_min_clr = compute_true_min_clearance(data)
    if true_min_clr <= 0.0:
        errs.append(f"Independent OBB+wall collision/penetration detected: true_min_clearance={true_min_clr:.6f}")
    if data.min_goal_dist > goal_tol:
        errs.append(f"Did not reach goal tolerance: min_goal_dist={data.min_goal_dist:.4f} > {goal_tol}")
    if data.goal_dist_end > goal_tol:
        errs.append(f"Did not finish at goal: goal_dist_end={data.goal_dist_end:.4f} > {goal_tol}")
    goal_dists = np.linalg.norm(data.positions - GOAL_POS, axis=1)
    true_min_goal_dist = float(np.min(goal_dists))
    true_goal_dist_end = float(goal_dists[-1])
    if true_min_goal_dist > goal_tol:
        errs.append(f"Independent min goal distance exceeded tolerance: {true_min_goal_dist:.4f} > {goal_tol}")
    if true_goal_dist_end > goal_tol:
        errs.append(f"Independent end goal distance exceeded tolerance: {true_goal_dist_end:.4f} > {goal_tol}")
    if data.max_fov_viol > fov_tol:
        errs.append(f"FOV violation exceeded tolerance: max_fov_viol_m={data.max_fov_viol:.5f} > {fov_tol}")
    if mode == "uniform":
        errs.extend(validate_uniform_risk_csv(data))
    else:
        errs.extend(validate_optimized_risk_csv(data))
    return errs


def parse_mujoco_collided(stdout: str) -> dict[str, bool]:
    """Parse `C-DLL [MODE] + MuJoCo (...): collided=True/False` lines from stdout."""
    res: dict[str, bool] = {}
    for m in re.finditer(r"C-DLL\s+\[(\w+)\]\s+\+\s+MuJoCo.*?collided=(True|False)", stdout):
        res[m.group(1).lower()] = (m.group(2) == "True")
    return res
