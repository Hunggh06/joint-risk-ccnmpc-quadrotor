"""Pure-Python CasADi + FATROP (O(N) BLASFEO Riccati IPM) Markov OCP Solver with IPOPT Backup.

1:1 mathematical and structural port of Tester_5_IRA_CC_NMPC ``src/casadi_bridge.cpp``
with zero C/C++ files or external DLL compilation required in Tester 3.
"""

from __future__ import annotations

import math
import os
import pathlib
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np

if hasattr(os, "add_dll_directory"):
    _casadi_dir = str(pathlib.Path(ca.__file__).resolve().parent)
    os.add_dll_directory(_casadi_dir)
    if _casadi_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _casadi_dir + os.pathsep + os.environ.get("PATH", "")

from simulation.control.ccmpc_13state.core import (
    _dynamics_ca,
    required_risk_probability,
)


def _rk4_step_ca(xvec: ca.SX, uvec: ca.SX, dt: float) -> ca.SX:
    n_sub = 2 if float(dt) > 0.08 else 1
    h = float(dt) / n_sub
    xn = xvec
    for _ in range(n_sub):
        k1 = _dynamics_ca(xn, uvec)
        k2 = _dynamics_ca(xn + 0.5 * h * k1, uvec)
        k3 = _dynamics_ca(xn + 0.5 * h * k2, uvec)
        k4 = _dynamics_ca(xn + h * k3, uvec)
        xn = xn + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        qnorm = ca.sqrt(xn[6] ** 2 + xn[7] ** 2 + xn[8] ** 2 + xn[9] ** 2)
        xn = ca.vertcat(xn[0:6], xn[6:10] / qnorm, xn[10:13])
    return xn


def _smooth_hinge_sq_ca(v: ca.SX, eps2: float) -> ca.SX:
    h = 0.5 * (v + ca.sqrt(v * v + eps2))
    return h * h


def _extract_return_status(stats: dict[str, Any], ok: bool) -> str:
    urs = stats.get("unified_return_status")
    if isinstance(urs, str) and urs:
        return urs
    rs = stats.get("return_status")
    if isinstance(rs, str) and rs:
        return rs
    if isinstance(rs, (int, np.integer)):
        return f"CODE_{int(rs)}"
    return "SOLVER_RET_SUCCESS" if ok else "SOLVER_RET_UNKNOWN"


@dataclass(frozen=True, slots=True)
class FatropNlpConfig:
    mode_id: int  # 0=no_fov, 1=fov_full, 2=fov_ira
    horizon_steps: int
    n_slots: int
    max_iter: int
    joint_risk_enabled: bool
    obs_soft_constraint: bool
    slack_penalty_mode: str  # "linear", "quadratic", "hinge"
    fov_soft_constraint: bool
    corridor_enabled: bool
    corridor_has_ceiling: bool
    timestep_s: float
    w_pos: tuple[float, float, float]
    w_vel: tuple[float, float, float]
    w_att: float
    w_rate: tuple[float, float, float]
    r_ctrl: tuple[float, float, float, float]
    thrust_down_lim: float
    thrust_up_lim: float
    rp_lim: float
    yaw_lim: float
    total_epsilon: float
    obs_slack_penalty: float
    obs_slack_quadratic_penalty: float
    obs_slack_hinge_deadband_m: float
    fov_slack_penalty: float
    corridor_x_min_pad: float = 0.0
    corridor_x_max_pad: float = 0.0
    corridor_y_min_pad: float = 0.0
    corridor_y_max_pad: float = 0.0
    corridor_z_max_pad: float = 0.0
    stage_dts: tuple[float, ...] | None = None
    delta_max: float = 0.20


@dataclass(slots=True)
class FatropNlpSolveResult:
    u0: np.ndarray
    nom_states: np.ndarray
    nom_controls: np.ndarray
    deltas: np.ndarray | None
    success: bool
    iter_count: int
    return_status: str
    has_primal_res: int  # 1=valid, 0=unavailable, -1=invalid
    has_dual_res: int
    last_inf_pr: float
    last_inf_du: float
    used_ipopt_backup: bool


class FatropNlpSolver:
    """Interleaved stage-wise Markov OCP solved with FATROP (primary) and IPOPT (backup)."""

    def __init__(self, cfg: FatropNlpConfig) -> None:
        self.cfg = cfg
        n = int(cfg.horizon_steps)
        k_slots = int(cfg.n_slots)
        self.n = n
        self.k_slots = k_slots
        self.joint = bool(cfg.joint_risk_enabled) and (k_slots > 0)
        self.has_fov = cfg.mode_id != 0
        self.obs_soft = bool(cfg.obs_soft_constraint)
        self.fov_soft = self.has_fov and bool(cfg.fov_soft_constraint)

        self.base_nx = 14 if self.joint else 13
        self.nx = self.base_nx + 4  # augment u_prev (4) into stage state for pure Markov OCP
        self.nu = (4 + k_slots) if self.joint else 4
        self.n_eps_per_stage = 1 + (k_slots if self.obs_soft else 0) + (5 if self.fov_soft else 0)
        self.stage_stride = self.nx + self.nu + self.n_eps_per_stage
        self.tvp_per_stage = 7 + 11 * k_slots + (21 if self.has_fov else 0)

        self.total_x = n * self.stage_stride + self.nx
        self.g_per_stage = self.nx + (1 if self.joint else 0) + 1 + k_slots + (5 if self.has_fov else 0)
        self.total_g = n * self.g_per_stage
        self.total_p = (n + 1) * self.tvp_per_stage

        self.opt_x_num = np.zeros(self.total_x, dtype=float)
        self.opt_lam_x_num: np.ndarray | None = None
        self.opt_lam_g_num: np.ndarray | None = None

        self._init_bounds()
        nlp = self._build_symbolic_mx_nlp()

        fat_opts: dict[str, Any] = {
            "print_time": 0,
            "expand": True,
            "structure_detection": "auto",
            "equality": self.equality,
            "fatrop": {
                "print_level": 0,
                "max_iter": int(cfg.max_iter),
                "tol": 1e-4,
                "acceptable_tol": 1e-3,
            },
        }
        ip_opts: dict[str, Any] = {
            "print_time": 0,
            "expand": True,
            "ipopt.max_iter": int(cfg.max_iter),
            "ipopt.tol": 1e-4,
            "ipopt.acceptable_tol": 1e-3,
            "ipopt.print_level": 0,
            "ipopt.sb": "yes",
        }

        self.fatrop_solver = ca.nlpsol("fov_fatrop_nmpc", "fatrop", nlp, fat_opts)
        self.ipopt_backup_solver = ca.nlpsol("fov_ipopt_backup", "ipopt", nlp, ip_opts)

        # Exact KKT dual residual evaluator via single O(N) reverse-mode Lagrangian gradient
        # grad_x(f + g^T * lam_g) == grad_f + J_g^T * lam_g (mathematically identical, avoids dense J_g assembly)
        x_sym, p_sym, f_sym, g_sym = nlp["x"], nlp["p"], nlp["f"], nlp["g"]
        lam_g_sym = ca.MX.sym("lam_g", self.total_g)
        grad_l_sym = ca.gradient(f_sym + ca.dot(g_sym, lam_g_sym), x_sym)
        self._kkt_grad_l_fn = ca.Function("kkt_grad_l", [x_sym, p_sym, lam_g_sym], [grad_l_sym]).expand()

        self.fatrop_ok_count = 0
        self.ipopt_backup_count = 0

    def _init_bounds(self) -> None:
        cfg = self.cfg
        n, k_slots = self.n, self.k_slots
        stride, nx, nu = self.stage_stride, self.nx, self.nu

        self.lbx = np.full(self.total_x, -np.inf, dtype=float)
        self.ubx = np.full(self.total_x, np.inf, dtype=float)

        d_min = min(1e-6, 0.5 * float(cfg.total_epsilon) / max(1, n * k_slots))
        d_max = float(np.clip(float(cfg.delta_max), d_min, 0.49))

        for k in range(1, n + 1):
            xb = k * stride
            self.lbx[xb + 2] = 0.04 if k <= 2 else 0.12
            if self.joint:
                self.lbx[xb + 13] = 0.0
                self.ubx[xb + 13] = float(cfg.total_epsilon)

        for k in range(n):
            ub = k * stride + nx
            self.lbx[ub + 0] = -float(cfg.thrust_down_lim)
            self.ubx[ub + 0] = float(cfg.thrust_up_lim)
            self.lbx[ub + 1] = -float(cfg.rp_lim)
            self.ubx[ub + 1] = float(cfg.rp_lim)
            self.lbx[ub + 2] = -float(cfg.rp_lim)
            self.ubx[ub + 2] = float(cfg.rp_lim)
            self.lbx[ub + 3] = -float(cfg.yaw_lim)
            self.ubx[ub + 3] = float(cfg.yaw_lim)
            if self.joint:
                self.lbx[ub + 4 : ub + 4 + k_slots] = d_min
                self.ubx[ub + 4 : ub + 4 + k_slots] = d_max
            eb = ub + nu
            self.lbx[eb : eb + self.n_eps_per_stage] = 0.0
            self.ubx[eb : eb + self.n_eps_per_stage] = np.inf

        lbg_list: list[float] = []
        ubg_list: list[float] = []
        eq_list: list[bool] = []
        for _ in range(n):
            lbg_list.extend([0.0] * nx)
            ubg_list.extend([0.0] * nx)
            eq_list.extend([True] * nx)
            if self.joint:
                lbg_list.append(-np.inf)
                ubg_list.append(float(cfg.total_epsilon))
                eq_list.append(False)
            # Tilt + obstacles + optional 5 FOV planes
            n_ineq = 1 + k_slots + (5 if self.has_fov else 0)
            lbg_list.extend([-np.inf] * n_ineq)
            ubg_list.extend([0.0] * n_ineq)
            eq_list.extend([False] * n_ineq)

        self.lbg = np.asarray(lbg_list, dtype=float)
        self.ubg = np.asarray(ubg_list, dtype=float)
        self._lbg_dm = ca.DM(self.lbg)
        self._ubg_dm = ca.DM(self.ubg)
        self.equality = eq_list
        self._d_min = d_min
        self._d_max = d_max
        self._last_kkt_cache: tuple[ca.DM, ca.DM, ca.DM, ca.DM] | None = None

    def _build_symbolic_mx_nlp(self) -> dict[str, ca.MX]:
        cfg = self.cfg
        n, k_slots = self.n, self.k_slots
        nx, nu, base_nx = self.nx, self.nu, self.base_nx

        def stage_cost_sx(xk: ca.SX, tvpk: ca.SX, is_terminal: bool) -> ca.SX:
            pos_cost = (
                cfg.w_pos[0] * (xk[0] - tvpk[0]) ** 2
                + cfg.w_pos[1] * (xk[1] - tvpk[1]) ** 2
                + cfg.w_pos[2] * (xk[2] - tvpk[2]) ** 2
            )
            vel_cost = cfg.w_vel[0] * xk[3] ** 2 + cfg.w_vel[1] * xk[4] ** 2 + cfg.w_vel[2] * xk[5] ** 2
            dot = xk[6] * tvpk[3] + xk[7] * tvpk[4] + xk[8] * tvpk[5] + xk[9] * tvpk[6]
            att_cost = cfg.w_att * (1.0 - dot * dot)
            rate_cost = cfg.w_rate[0] * xk[10] ** 2 + cfg.w_rate[1] * xk[11] ** 2 + cfg.w_rate[2] * xk[12] ** 2
            base_cost = pos_cost + vel_cost + att_cost + rate_cost

            wall_cost: Any = ca.SX(0.0)
            if cfg.corridor_enabled:
                w_wall = 15000.0
                eps2 = 4.0e-4
                wall_cost = (
                    w_wall * _smooth_hinge_sq_ca(cfg.corridor_x_min_pad - xk[0], eps2)
                    + w_wall * _smooth_hinge_sq_ca(xk[0] - cfg.corridor_x_max_pad, eps2)
                    + w_wall * _smooth_hinge_sq_ca(cfg.corridor_y_min_pad - xk[1], eps2)
                    + w_wall * _smooth_hinge_sq_ca(xk[1] - cfg.corridor_y_max_pad, eps2)
                    + w_wall * _smooth_hinge_sq_ca(0.22 - xk[2], eps2)
                )
                if cfg.corridor_has_ceiling:
                    wall_cost = wall_cost + w_wall * _smooth_hinge_sq_ca(xk[2] - cfg.corridor_z_max_pad, eps2)

            w_lim = 5.0
            w_bar = 250.0
            eps_w2 = 0.04
            rate_guard = (
                w_bar * _smooth_hinge_sq_ca(xk[10] - w_lim, eps_w2)
                + w_bar * _smooth_hinge_sq_ca(-w_lim - xk[10], eps_w2)
                + w_bar * _smooth_hinge_sq_ca(xk[11] - w_lim, eps_w2)
                + w_bar * _smooth_hinge_sq_ca(-w_lim - xk[11], eps_w2)
            )
            if is_terminal:
                return 6.0 * base_cost + 2.0 * wall_cost + rate_guard
            return base_cost + wall_cost + rate_guard

        def _make_stage_fn(dt_stage: float, tag: str) -> ca.Function:
            s_xk = ca.SX.sym("xk", nx, 1)
            s_xk1 = ca.SX.sym("xk1", nx, 1)
            s_uk = ca.SX.sym("uk", nu, 1)
            s_ek = ca.SX.sym("ek", self.n_eps_per_stage, 1)
            s_tvp = ca.SX.sym("tvpk", self.tvp_per_stage, 1)

            u_ctrl = s_uk[0:4]
            x13_next = _rk4_step_ca(s_xk[0:13], u_ctrl, float(dt_stage))

            sg: list[ca.SX] = []
            risk_reg_cost: Any = ca.SX(0.0)
            if self.joint:
                d_vec = s_uk[4 : 4 + k_slots]
                risk_inc = ca.sum1(d_vec)
                risk_reg_cost = ca.sumsqr(d_vec)
                risk_next = s_xk[13] + risk_inc
                sg.append(s_xk1 - ca.vertcat(x13_next, risk_next, u_ctrl))
                sg.append(risk_next)
            else:
                sg.append(s_xk1 - ca.vertcat(x13_next, u_ctrl))

            sf: Any = stage_cost_sx(s_xk, s_tvp, False) + 2.0 * risk_reg_cost
            for r in range(4):
                du = u_ctrl[r] - s_xk[base_nx + r]
                sf = sf + cfg.r_ctrl[r] * du * du

            eps_i = 0
            rot_zz = x13_next[6] ** 2 - x13_next[7] ** 2 - x13_next[8] ** 2 + x13_next[9] ** 2
            eps_tilt = s_ek[eps_i]
            eps_i += 1
            sg.append((0.68 - rot_zz) - eps_tilt)
            # Balanced linear tilt penalty (0.9x obs_slack_penalty, zero Hessian ill-conditioning):
            # prevents upside-down flips without overriding obstacle avoidance on agile 50 deg banks.
            sf = sf + 900000.0 * eps_tilt

            for i in range(k_slots):
                b = 7 + 11 * i
                dx = x13_next[0] - s_tvp[b + 0]
                dy = x13_next[1] - s_tvp[b + 1]
                dz = x13_next[2] - s_tvp[b + 2]
                s00, s11, s22 = s_tvp[b + 3], s_tvp[b + 4], s_tvp[b + 5]
                s01, s02, s12 = s_tvp[b + 6], s_tvp[b + 7], s_tvp[b + 8]
                sig_w = s_tvp[b + 9]
                safe_w = s_tvp[b + 10]

                wx = s00 * dx + s01 * dy + s02 * dz
                wy = s01 * dx + s11 * dy + s12 * dz
                wz = s02 * dx + s12 * dy + s22 * dz
                dist_w = ca.sqrt(wx * wx + wy * wy + wz * wz + 1e-6)

                expr = (
                    required_risk_probability(dist_w, 1.0, sig_w) - s_uk[4 + i]
                    if self.joint
                    else (safe_w - dist_w)
                )
                if self.obs_soft:
                    eps_o = s_ek[eps_i]
                    eps_i += 1
                    sg.append(expr - eps_o)
                    if cfg.slack_penalty_mode == "linear":
                        sf = sf + cfg.obs_slack_penalty * eps_o
                    elif cfg.slack_penalty_mode == "quadratic":
                        sf = sf + cfg.obs_slack_penalty * eps_o + cfg.obs_slack_quadratic_penalty * eps_o * eps_o
                    else:
                        ex = ca.fmax(0.0, eps_o - cfg.obs_slack_hinge_deadband_m)
                        sf = sf + cfg.obs_slack_penalty * eps_o + cfg.obs_slack_quadratic_penalty * ex * ex
                else:
                    sg.append(expr)

            if self.has_fov:
                fb = 7 + 11 * k_slots
                fov_en = s_tvp[fb]
                for j in range(5):
                    pj = fb + 1 + 4 * j
                    f_expr = fov_en * (
                        s_tvp[pj + 0] * x13_next[0]
                        + s_tvp[pj + 1] * x13_next[1]
                        + s_tvp[pj + 2] * x13_next[2]
                        - s_tvp[pj + 3]
                    )
                    if self.fov_soft:
                        eps_f = s_ek[eps_i]
                        eps_i += 1
                        sg.append(f_expr - eps_f)
                        sf = sf + cfg.fov_slack_penalty * eps_f
                    else:
                        sg.append(f_expr)

            return ca.Function(f"stage_eval_{tag}", [s_xk, s_xk1, s_uk, s_ek, s_tvp], [sf, ca.vertcat(*sg)])

        dts = (
            tuple(float(d) for d in cfg.stage_dts)
            if cfg.stage_dts is not None and len(cfg.stage_dts) == n
            else tuple(float(cfg.timestep_s) for _ in range(n))
        )
        stage_fn_cache: dict[float, ca.Function] = {}
        for idx_dt, dt_val in enumerate(dts):
            if dt_val not in stage_fn_cache:
                stage_fn_cache[dt_val] = _make_stage_fn(dt_val, f"{idx_dt}")

        s_xk_t = ca.SX.sym("xk_t", nx, 1)
        s_tvp_t = ca.SX.sym("tvpk_t", self.tvp_per_stage, 1)
        term_fn = ca.Function("term_eval", [s_xk_t, s_tvp_t], [stage_cost_sx(s_xk_t, s_tvp_t, True)])

        x_nodes = [ca.MX.sym(f"X_{k}", nx, 1) for k in range(n + 1)]
        tvp_nodes = [ca.MX.sym(f"TVP_{k}", self.tvp_per_stage, 1) for k in range(n + 1)]
        u_nodes = [ca.MX.sym(f"U_{k}", nu, 1) for k in range(n)]
        eps_nodes = [ca.MX.sym(f"EPS_{k}", self.n_eps_per_stage, 1) for k in range(n)]

        x_interleaved: list[ca.MX] = []
        for k in range(n):
            x_interleaved.extend((x_nodes[k], u_nodes[k], eps_nodes[k]))
        x_interleaved.append(x_nodes[n])

        opt_x = ca.vertcat(*x_interleaved)
        opt_p = ca.vertcat(*tvp_nodes)

        g_list: list[ca.MX] = []
        obj: Any = ca.MX(0.0)
        for k in range(n):
            sf_k, sg_k = stage_fn_cache[dts[k]](x_nodes[k], x_nodes[k + 1], u_nodes[k], eps_nodes[k], tvp_nodes[k])
            obj = obj + sf_k
            g_list.append(sg_k)
        obj = obj + term_fn(x_nodes[n], tvp_nodes[n])

        return {"x": opt_x, "p": opt_p, "f": obj, "g": ca.vertcat(*g_list)}

    def reset_warm_start(self) -> None:
        self.opt_x_num.fill(0.0)
        self.opt_lam_x_num = None
        self.opt_lam_g_num = None

    def shift_warm_start(self) -> None:
        """Shift primal warm-start forward by 1 receding-horizon stage (reset duals for clean IPM step)."""
        n, stride, nx = self.n, self.stage_stride, self.nx
        if n <= 1 or self.opt_x_num.size != self.total_x:
            return
        x_old = self.opt_x_num
        x_new = np.empty_like(x_old)
        last_base = (n - 1) * stride
        x_new[0:last_base] = x_old[stride : n * stride]
        x_new[last_base : last_base + nx] = x_old[n * stride : n * stride + nx]
        x_new[last_base + nx : n * stride] = x_old[last_base + nx : n * stride]
        x_new[n * stride : n * stride + nx] = x_old[n * stride : n * stride + nx]
        if self.joint:
            r0 = float(x_new[13])
            r_max = float(self.cfg.total_epsilon)
            for k in range(n + 1):
                idx = k * stride + 13
                x_new[idx] = float(np.clip(x_new[idx] - r0, 0.0, r_max))
        self.opt_x_num = x_new
        # Clearing shifted duals prevents stale active-set multipliers from stalling FATROP IPM
        # when obstacle slots or contact constraints move between time steps; duals are still reused
        # within same-step IRA outer iterations.
        self.opt_lam_x_num = None
        self.opt_lam_g_num = None

    def apply_seed_guess(
        self,
        seed_states: np.ndarray,
        seed_controls: np.ndarray,
        u_prev: np.ndarray,
        risk_init_val: float,
    ) -> None:
        self.opt_lam_x_num = None
        self.opt_lam_g_num = None
        self.opt_x_num.fill(0.0)
        n, k_slots, stride, nx, base_nx = self.n, self.k_slots, self.stage_stride, self.nx, self.base_nx
        for k in range(n + 1):
            xb = k * stride
            self.opt_x_num[xb : xb + 13] = seed_states[min(k, seed_states.shape[0] - 1)]
            if self.joint:
                self.opt_x_num[xb + 13] = float(k) * float(risk_init_val) * float(k_slots)
            if k == 0 or seed_controls.shape[0] == 0:
                self.opt_x_num[xb + base_nx : xb + base_nx + 4] = u_prev
            else:
                self.opt_x_num[xb + base_nx : xb + base_nx + 4] = seed_controls[
                    min(k - 1, seed_controls.shape[0] - 1)
                ]
        for k in range(n):
            ub = k * stride + nx
            self.opt_x_num[ub : ub + 4] = seed_controls[min(k, seed_controls.shape[0] - 1)]
            if self.joint:
                self.opt_x_num[ub + 4 : ub + 4 + k_slots] = float(risk_init_val)

    def _compute_primal_residual(self, x_sol: np.ndarray, g_sol: np.ndarray) -> tuple[bool, float]:
        if x_sol.size != self.total_x or g_sol.size != self.total_g:
            return False, 0.0
        if not (np.all(np.isfinite(x_sol)) and np.all(np.isfinite(g_sol))):
            return False, 0.0
        vx_lo = np.maximum(0.0, np.where(np.isfinite(self.lbx), self.lbx - x_sol, 0.0))
        vx_hi = np.maximum(0.0, np.where(np.isfinite(self.ubx), x_sol - self.ubx, 0.0))
        vg_lo = np.maximum(0.0, np.where(np.isfinite(self.lbg), self.lbg - g_sol, 0.0))
        vg_hi = np.maximum(0.0, np.where(np.isfinite(self.ubg), g_sol - self.ubg, 0.0))
        inf_pr = float(max(np.max(vx_lo), np.max(vx_hi), np.max(vg_lo), np.max(vg_hi)))
        return math.isfinite(inf_pr) and inf_pr >= 0.0, inf_pr

    def _compute_dual_residual(
        self, x_dm: ca.DM, p_dm: ca.DM, lam_x_dm: ca.DM, lam_g_dm: ca.DM
    ) -> tuple[bool, float]:
        try:
            grad_l = ca.reshape(self._kkt_grad_l_fn(x_dm, p_dm, lam_g_dm), self.total_x, 1)
            r_du = np.asarray((grad_l + lam_x_dm).full(), dtype=float).reshape(-1)
            if r_du.size != self.total_x or not np.all(np.isfinite(r_du)):
                return False, 0.0
            inf_du = float(np.max(np.abs(r_du)))
            return math.isfinite(inf_du) and inf_du >= 0.0, inf_du
        except Exception:
            return False, 0.0

    def compute_last_dual_residual(self) -> tuple[bool, float]:
        """Evaluate KKT dual residual for the most recent cached FATROP solution."""
        if self._last_kkt_cache is None:
            return False, 0.0
        x_dm, p_dm, lam_x_dm, lam_g_dm = self._last_kkt_cache
        return self._compute_dual_residual(x_dm, p_dm, lam_x_dm, lam_g_dm)

    def solve(
        self,
        *,
        x0_13: np.ndarray,
        u_prev_4: np.ndarray,
        apply_warm_start: bool,
        seed_states: np.ndarray,
        seed_controls: np.ndarray,
        risk_init_val: float,
        goal_pos_3: np.ndarray,
        goal_quat_4: np.ndarray,
        slot_positions: np.ndarray,       # (k_slots, N+1, 3)
        slot_s_packed: np.ndarray,        # (k_slots, 6)
        whitened_sigmas: np.ndarray,      # (N+1, k_slots)
        whitened_safe_bounds: np.ndarray, # (N+1, k_slots)
        fov_n_seq: np.ndarray,            # (N, 5, 3)
        fov_m_seq: np.ndarray,            # (N, 5)
        allow_ipopt_backup: bool = True,
        compute_dual_res: bool = True,
    ) -> FatropNlpSolveResult:
        n, k_slots, base_nx, nx, stride = self.n, self.k_slots, self.base_nx, self.nx, self.stage_stride
        self._last_kkt_cache = None

        # Pin stage-0 state bounds: [x0_13, (risk0=0), u_prev_4]
        self.lbx[0:13] = x0_13
        self.ubx[0:13] = x0_13
        if self.joint:
            self.lbx[13] = 0.0
            self.ubx[13] = 0.0
        self.lbx[base_nx : base_nx + 4] = u_prev_4
        self.ubx[base_nx : base_nx + 4] = u_prev_4

        # Relax near-stage floor box bound only when drone is already very low/descending fast
        # so recovery stays primal-feasible while the smooth floor barrier still pushes upward.
        z0 = float(x0_13[2])
        vz0 = float(x0_13[5])
        low_alt = (z0 < 0.25) or (z0 + 0.15 * vz0 < 0.08)
        for k in range(1, n + 1):
            xb = k * stride
            if low_alt:
                self.lbx[xb + 2] = 0.0 if k <= 4 else min(0.12, max(0.0, z0))
            else:
                self.lbx[xb + 2] = 0.04 if k <= 2 else 0.12

        if apply_warm_start:
            self.apply_seed_guess(seed_states, seed_controls, u_prev_4, risk_init_val)

        # Always sync k=0 primal guess to current pinned x0 / u_prev
        self.opt_x_num[0:nx] = self.lbx[0:nx]

        # Vectorized TVP parameter packing
        p_mat = np.zeros((n + 1, self.tvp_per_stage), dtype=float)
        p_mat[:, 0:3] = goal_pos_3
        p_mat[:, 3:7] = goal_quat_4
        nodes = np.minimum(np.arange(n + 1) + 1, n)
        for slot in range(k_slots):
            off = 7 + 11 * slot
            p_mat[:, off : off + 3] = slot_positions[slot, nodes, :]
            p_mat[:, off + 3 : off + 9] = slot_s_packed[slot]
            p_mat[:, off + 9] = whitened_sigmas[nodes, slot]
            p_mat[:, off + 10] = whitened_safe_bounds[nodes, slot]
        if self.has_fov:
            fb = 7 + 11 * k_slots
            p_mat[:, fb] = 1.0
            stages = np.minimum(np.arange(n + 1), n - 1)
            planes = np.concatenate(
                [fov_n_seq[stages], fov_m_seq[stages, :, None]], axis=2
            ).reshape(n + 1, 20)
            p_mat[:, fb + 1 : fb + 21] = planes

        p_dm = ca.DM(p_mat.reshape(-1))
        base_args: dict[str, Any] = {
            "x0": ca.DM(self.opt_x_num),
            "p": p_dm,
            "lbx": ca.DM(self.lbx),
            "ubx": ca.DM(self.ubx),
            "lbg": self._lbg_dm,
            "ubg": self._ubg_dm,
        }

        res: dict[str, Any] = {}
        stats: dict[str, Any] = {}
        ok = False
        used_ipopt_backup = False
        fatrop_inf_pr = 0.0
        fatrop_inf_du = 0.0
        fatrop_pr_valid = False
        fatrop_du_valid = False

        # Primary attempt: FATROP (BLASFEO Riccati O(N) IPM)
        try:
            fat_args = dict(base_args)
            if (
                not apply_warm_start
                and self.opt_lam_x_num is not None
                and self.opt_lam_g_num is not None
                and self.opt_lam_x_num.size == self.total_x
                and self.opt_lam_g_num.size == self.total_g
            ):
                fat_args["lam_x0"] = ca.DM(self.opt_lam_x_num)
                fat_args["lam_g0"] = ca.DM(self.opt_lam_g_num)
            res = self.fatrop_solver(**fat_args)
            stats = dict(self.fatrop_solver.stats())
            ok = bool(stats.get("success", False))
            if ok and "x" in res and "g" in res:
                x_vec = np.asarray(res["x"].full(), dtype=float).reshape(-1)
                g_vec = np.asarray(res["g"].full(), dtype=float).reshape(-1)
                fatrop_pr_valid, fatrop_inf_pr = self._compute_primal_residual(x_vec, g_vec)
                if (not fatrop_pr_valid) or (fatrop_inf_pr > 1e-3):
                    ok = False
                elif "lam_x" in res and "lam_g" in res:
                    if compute_dual_res:
                        fatrop_du_valid, fatrop_inf_du = self._compute_dual_residual(
                            res["x"], p_dm, res["lam_x"], res["lam_g"]
                        )
                    else:
                        self._last_kkt_cache = (res["x"], p_dm, res["lam_x"], res["lam_g"])
            else:
                ok = False
        except Exception:
            ok = False

        # Safety backup: IPOPT invoked only on hard/failed FATROP ticks (when enabled)
        if not ok and allow_ipopt_backup:
            used_ipopt_backup = True
            self.ipopt_backup_count += 1
            try:
                res = self.ipopt_backup_solver(**base_args)
                stats = dict(self.ipopt_backup_solver.stats())
                ok = bool(stats.get("success", False))
            except Exception:
                ok = False
        elif ok:
            self.fatrop_ok_count += 1

        if "x" in res:
            x_sol = np.asarray(res["x"].full(), dtype=float).reshape(-1)
            if x_sol.size == self.total_x:
                self.opt_x_num = x_sol
        if ok and "lam_x" in res and "lam_g" in res:
            lx = np.asarray(res["lam_x"].full(), dtype=float).reshape(-1)
            lg = np.asarray(res["lam_g"].full(), dtype=float).reshape(-1)
            if (
                lx.size == self.total_x
                and lg.size == self.total_g
                and np.all(np.isfinite(lx))
                and np.all(np.isfinite(lg))
            ):
                self.opt_lam_x_num = lx
                self.opt_lam_g_num = lg
            else:
                self.opt_lam_x_num = None
                self.opt_lam_g_num = None
        elif not ok:
            self.opt_lam_x_num = None
            self.opt_lam_g_num = None

        iter_count = max(0, int(stats.get("iter_count", 0)))
        prefix = "IPOPT_BACKUP:" if used_ipopt_backup else "FATROP:"
        full_status = prefix + _extract_return_status(stats, ok)

        has_pr = 0
        has_du = 0
        inf_pr = 0.0
        inf_du = 0.0
        if not used_ipopt_backup:
            if fatrop_pr_valid:
                has_pr = 1
                inf_pr = fatrop_inf_pr
            else:
                has_pr = -1
            if fatrop_du_valid:
                has_du = 1
                inf_du = fatrop_inf_du
        else:
            iters_dict = stats.get("iterations") or {}
            raw_pr = iters_dict.get("inf_pr")
            if raw_pr is not None and len(raw_pr) > 0:
                arr = np.asarray(raw_pr, dtype=float)
                if np.all(np.isfinite(arr)) and np.all(arr >= 0.0):
                    has_pr = 1
                    inf_pr = float(arr[-1])
                else:
                    has_pr = -1
            raw_du = iters_dict.get("inf_du")
            if raw_du is not None and len(raw_du) > 0:
                arr = np.asarray(raw_du, dtype=float)
                if np.all(np.isfinite(arr)) and np.all(arr >= 0.0):
                    has_du = 1
                    inf_du = float(arr[-1])
                else:
                    has_du = -1

        u0 = self.opt_x_num[nx : nx + 4].copy()
        nom_states = np.empty((n + 1, 13), dtype=float)
        for k in range(n + 1):
            xb = k * stride
            nom_states[k] = self.opt_x_num[xb : xb + 13]
        nom_controls = np.empty((n, 4), dtype=float)
        deltas_out = np.empty((n, k_slots), dtype=float) if self.joint else None
        for k in range(n):
            ub = k * stride + nx
            nom_controls[k] = self.opt_x_num[ub : ub + 4]
            if self.joint and deltas_out is not None:
                deltas_out[k] = self.opt_x_num[ub + 4 : ub + 4 + k_slots]

        return FatropNlpSolveResult(
            u0=u0,
            nom_states=nom_states,
            nom_controls=nom_controls,
            deltas=deltas_out,
            success=ok,
            iter_count=iter_count,
            return_status=full_status,
            has_primal_res=has_pr,
            has_dual_res=has_du,
            last_inf_pr=inf_pr,
            last_inf_du=inf_du,
            used_ipopt_backup=used_ipopt_backup,
        )
