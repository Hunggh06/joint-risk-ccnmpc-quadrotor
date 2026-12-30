"""Ono & Williams (2008/2011) Iterative Risk Allocation (IRA) for 13-State CC-NMPC.

Pure-Python faithful port of Tester_5_IRA_CC_NMPC ``src/chance_constraints.cpp``:
- Boole-certified risk budget enforcement: ``sum(deltas[first_constrained_step:, :]) <= total_epsilon - 1e-12``.
- Slot-name-aware receding-horizon warm-start shift (``k+1 -> k`` matched by obstacle/voxel name).
- Active/inactive risk classification, inactive shrinking, active floor, and 4-pass capped water-filling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from simulation.control.ccmpc_13state.core import FIRST_CONSTRAINED_NODE


@dataclass(frozen=True, slots=True)
class IraOptions:
    """Ono & Williams (2008/2011) Iterative Risk Allocation outer-loop parameters."""

    max_outer_iters: int = 2
    step_alpha: float = 0.50
    active_margin_sigma: float = 0.35
    delta_min: float = 1.0e-6
    delta_max: float = 0.08
    early_stop_tol: float = 1.0e-4
    warm_start_shift: bool = True
    seed_pre_pass: bool = True
    top_k_voxels: int | None = None

    def __post_init__(self) -> None:
        if int(self.max_outer_iters) < 1:
            raise ValueError("ira.max_outer_iters must be >= 1")
        if not (0.0 < float(self.step_alpha) < 1.0):
            raise ValueError("ira.step_alpha must lie in (0, 1)")
        if float(self.active_margin_sigma) < 0.0:
            raise ValueError("ira.active_margin_sigma must be >= 0")
        if float(self.delta_min) <= 0.0:
            raise ValueError("ira.delta_min must be > 0")
        if float(self.delta_max) <= float(self.delta_min):
            raise ValueError("ira.delta_max must be > ira.delta_min")
        if float(self.early_stop_tol) < 0.0:
            raise ValueError("ira.early_stop_tol must be >= 0")
        if self.top_k_voxels is not None and int(self.top_k_voxels) < 1:
            raise ValueError("ira.top_k_voxels must be >= 1 when specified")


@dataclass(frozen=True, slots=True)
class IraRiskUpdate:
    """Output of one Ono-Williams Iterative Risk Allocation (IRA) update step."""

    deltas: np.ndarray            # (steps, n_slots)
    quantiles: np.ndarray         # (steps, n_slots)
    safe_bounds: np.ndarray       # (steps, n_slots)
    allocated_epsilon: float
    delta_shift_l1: float
    active_constraint_count: int
    converged: bool


def enforce_boole_budget_cap(
    deltas: np.ndarray,
    total_epsilon: float,
    delta_min: float,
    first_constrained_step: int = FIRST_CONSTRAINED_NODE,
) -> np.ndarray:
    """Enforce finite non-negative entries and Boole cap ``sum <= total_epsilon - 1e-12`` in place."""
    steps, n_slots = deltas.shape
    if steps <= first_constrained_step or n_slots <= 0:
        return deltas
    cap = max(0.0, float(total_epsilon) - 1e-12)
    block = deltas[first_constrained_step:, :]
    bad_mask = (~np.isfinite(block)) | (block < 0.0)
    if np.any(bad_mask):
        block[bad_mask] = float(delta_min)
    total_sum = float(np.sum(block))
    if total_sum > cap and total_sum > 0.0:
        block *= cap / total_sum
    return deltas


def init_ira_risk_matrix(
    *,
    steps: int,
    n_slots: int,
    total_epsilon: float,
    slot_active_mask: Sequence[bool],
    current_slot_names: Sequence[str],
    prev_deltas: np.ndarray | None,
    prev_slot_names: Sequence[str],
    ira_options: IraOptions,
    first_constrained_step: int = FIRST_CONSTRAINED_NODE,
) -> np.ndarray:
    """Build feasible Boole-certified initial IRA delta matrix with optional name-aware warm shift."""
    deltas = np.zeros((int(steps), int(n_slots)), dtype=float)
    n_constrained = int(steps) - int(first_constrained_step)
    if n_constrained <= 0 or n_slots <= 0 or float(total_epsilon) <= 0.0:
        return deltas

    eps_cap = max(0.0, float(total_epsilon) - 1e-12)
    total_cells = n_constrained * int(n_slots)
    d_min = min(max(1e-12, float(ira_options.delta_min)), 0.25 * eps_cap / float(total_cells))
    d_max = float(np.clip(float(ira_options.delta_max), d_min, min(0.49, eps_cap)))

    real_flags = [
        bool(slot_active_mask[s]) if s < len(slot_active_mask) else True
        for s in range(n_slots)
    ]
    real_slots = sum(1 for flag in real_flags if flag)
    dummy_cells = n_constrained * (n_slots - real_slots)
    budget_for_real = max(0.0, eps_cap - float(dummy_cells) * d_min)
    uniform_real = (
        float(np.clip(budget_for_real / float(n_constrained * real_slots), d_min, d_max))
        if real_slots > 0
        else d_min
    )

    has_valid_prev = (
        bool(ira_options.warm_start_shift)
        and prev_deltas is not None
        and prev_deltas.shape == (steps, n_slots)
    )
    prev_name_to_slot: dict[str, int] = {}
    if has_valid_prev:
        for ps in range(min(len(prev_slot_names), n_slots)):
            nm = str(prev_slot_names[ps])
            if nm and nm not in prev_name_to_slot:
                prev_name_to_slot[nm] = ps

    for s in range(n_slots):
        if not real_flags[s]:
            deltas[first_constrained_step:, s] = d_min
            continue
        matched_prev_slot = -1
        if has_valid_prev and s < len(current_slot_names):
            cur_nm = str(current_slot_names[s])
            if cur_nm and cur_nm in prev_name_to_slot:
                matched_prev_slot = prev_name_to_slot[cur_nm]
        if matched_prev_slot >= 0:
            assert prev_deltas is not None
            for k in range(first_constrained_step, steps):
                src_k = min(k + 1, steps - 1)
                prev_val = float(prev_deltas[src_k, matched_prev_slot])
                deltas[k, s] = (
                    float(np.clip(prev_val, d_min, d_max))
                    if np.isfinite(prev_val)
                    else uniform_real
                )
        else:
            deltas[first_constrained_step:, s] = uniform_real

    return enforce_boole_budget_cap(deltas, total_epsilon, d_min, first_constrained_step)


def compute_safe_bounds_from_deltas(
    deltas: np.ndarray,
    whitened_sigmas: np.ndarray,
    first_constrained_step: int = FIRST_CONSTRAINED_NODE,
) -> np.ndarray:
    """Compute whitened safe bounds ``1 + Phi^-1(1 - delta) * sigma_w`` from a delta matrix."""
    steps, n_slots = whitened_sigmas.shape
    safe_bounds = np.ones((steps, n_slots), dtype=float)
    if steps <= first_constrained_step or n_slots <= 0:
        return safe_bounds
    d_clip = np.clip(deltas[first_constrained_step:, :], 1e-12, 0.5 - 1e-12)
    sig = np.maximum(0.0, whitened_sigmas[first_constrained_step:, :])
    safe_bounds[first_constrained_step:, :] = 1.0 + ndtri(1.0 - d_clip) * sig
    return safe_bounds


def update_ira_risk_allocation(
    *,
    current_deltas: np.ndarray,
    dist_w_matrix: np.ndarray,
    whitened_sigmas: np.ndarray,
    slot_active_mask: Sequence[bool],
    total_epsilon: float,
    ira_options: IraOptions,
    first_constrained_step: int = FIRST_CONSTRAINED_NODE,
) -> IraRiskUpdate:
    """Perform one Ono-Williams (2008/2011) IRA reallocation preserving ``sum(delta) <= total_epsilon``."""
    steps, n_slots = current_deltas.shape
    out_deltas = np.zeros((steps, n_slots), dtype=float)
    out_quantiles = np.zeros((steps, n_slots), dtype=float)
    out_safe_bounds = np.ones((steps, n_slots), dtype=float)

    n_constrained = steps - int(first_constrained_step)
    if n_constrained <= 0 or n_slots <= 0 or float(total_epsilon) <= 0.0:
        return IraRiskUpdate(
            deltas=out_deltas,
            quantiles=out_quantiles,
            safe_bounds=out_safe_bounds,
            allocated_epsilon=0.0,
            delta_shift_l1=0.0,
            active_constraint_count=0,
            converged=True,
        )

    eps_cap = max(0.0, float(total_epsilon) - 1e-12)
    total_cells = n_constrained * n_slots
    d_min = min(max(1e-12, float(ira_options.delta_min)), 0.25 * eps_cap / float(total_cells))
    d_max = float(np.clip(float(ira_options.delta_max), d_min, min(0.49, eps_cap)))
    alpha = float(np.clip(float(ira_options.step_alpha), 0.1, 0.95))
    margin_sig = max(0.0, float(ira_options.active_margin_sigma))

    active_cells: list[tuple[int, int, float]] = []
    real_cells: list[tuple[int, int]] = []
    tentative_sum = 0.0

    # Vectorized Gaussian quantile & survival evaluation (avoids 2*N*K scalar scipy.stats calls)
    cur_d_block = np.clip(current_deltas[first_constrained_step:, :], d_min, d_max)
    sig_block_in = np.maximum(0.0, whitened_sigmas[first_constrained_step:, :])
    dw_block = dist_w_matrix[first_constrained_step:, :]
    cur_bound_block = 1.0 + ndtri(1.0 - cur_d_block) * sig_block_in
    pos_sig = sig_block_in > 1e-12
    z_block = np.where(pos_sig, (dw_block - 1.0) / np.where(pos_sig, sig_block_in, 1.0), 1e9)
    actual_risk_block = np.where(pos_sig, ndtr(-z_block), 0.0)

    for k in range(first_constrained_step, steps):
        rk = k - first_constrained_step
        for s in range(n_slots):
            is_real = bool(slot_active_mask[s]) if s < len(slot_active_mask) else True
            cur_d = float(cur_d_block[rk, s])
            sig_w = float(sig_block_in[rk, s])
            dw = float(dw_block[rk, s])

            if not is_real:
                out_deltas[k, s] = d_min
                tentative_sum += d_min
                continue
            real_cells.append((k, s))

            if sig_w <= 1e-12:
                out_deltas[k, s] = d_min
                tentative_sum += d_min
                continue

            cur_bound = float(cur_bound_block[rk, s])
            actual_risk = float(actual_risk_block[rk, s])
            is_active = (dw <= cur_bound + margin_sig * sig_w) or (actual_risk >= 0.85 * cur_d)

            if is_active:
                deficit_sig = max(0.0, (cur_bound - dw) / sig_w)
                proximity = 1.0 / max(0.20, dw - 0.85)
                weight = max(0.05, 1.0 + 2.5 * deficit_sig + proximity)
                follow_d = float(np.clip(max(cur_d, actual_risk), d_min, d_max))
                out_deltas[k, s] = follow_d
                tentative_sum += follow_d
                active_cells.append((k, s, weight))
            else:
                target_d = alpha * cur_d + (1.0 - alpha) * actual_risk
                next_d = float(np.clip(target_d, d_min, cur_d))
                out_deltas[k, s] = next_d
                tentative_sum += next_d

    # Reallocate residual budget via 4-pass capped water-filling to active cells (or real cells if none active)
    residual = eps_cap - tentative_sum
    if residual > 1e-12:
        if active_cells:
            for _ in range(4):
                if residual <= 1e-12:
                    break
                w_sum = sum(
                    w for (ck, cs, w) in active_cells if out_deltas[ck, cs] < d_max - 1e-12
                )
                if w_sum <= 1e-12:
                    break
                distributed = 0.0
                for ck, cs, w in active_cells:
                    headroom = d_max - float(out_deltas[ck, cs])
                    if headroom <= 1e-12:
                        continue
                    add = min(headroom, residual * (w / w_sum))
                    out_deltas[ck, cs] += add
                    distributed += add
                if distributed <= 1e-14:
                    break
                residual -= distributed
        elif real_cells:
            add_each = residual / float(len(real_cells))
            for ck, cs in real_cells:
                out_deltas[ck, cs] = min(d_max, float(out_deltas[ck, cs]) + add_each)

    enforce_boole_budget_cap(out_deltas, total_epsilon, d_min, first_constrained_step)

    d_block = np.clip(out_deltas[first_constrained_step:, :], 1e-12, 0.5 - 1e-12)
    q_block = ndtri(1.0 - d_block)
    sig_block = np.maximum(0.0, whitened_sigmas[first_constrained_step:, :])
    out_quantiles[first_constrained_step:, :] = q_block
    out_safe_bounds[first_constrained_step:, :] = 1.0 + q_block * sig_block

    l1_shift = float(
        np.sum(np.abs(out_deltas[first_constrained_step:, :] - current_deltas[first_constrained_step:, :]))
    )
    alloc_sum = float(np.sum(out_deltas[first_constrained_step:, :]))
    converged = l1_shift <= max(1e-9, float(ira_options.early_stop_tol))

    return IraRiskUpdate(
        deltas=out_deltas,
        quantiles=out_quantiles,
        safe_bounds=out_safe_bounds,
        allocated_epsilon=alloc_sum,
        delta_shift_l1=l1_shift,
        active_constraint_count=len(active_cells),
        converged=converged,
    )
