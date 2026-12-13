#include "ccmpc_api.h"
#include "env_corridor.h"
#include "quad_dynamics.h"
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
#else
  #include <time.h>
#endif

CCMPC_API double ccmpc_now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int init = 0;
    LARGE_INTEGER cnt;
    if (!init) {
        QueryPerformanceFrequency(&freq);
        init = 1;
    }
    QueryPerformanceCounter(&cnt);
    return 1000.0 * (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    return 1000.0 * (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

CCMPC_API CcmpcController* ccmpc_create(void) {
    CcmpcController *ctrl = (CcmpcController*)calloc(1, sizeof(CcmpcController));
    double obs0[CCMPC_N_OBS][3];
    if (!ctrl) return NULL;
    ctrl->smc_enabled = 1;
    env_get_start_state(ctrl->x_start);
    env_get_goal_state(ctrl->goal_state);
    env_get_obs_pos_true(0.0, obs0);
    ccmpc_reset(ctrl, ctrl->x_start, &obs0[0][0]);
    return ctrl;
}

CCMPC_API void ccmpc_destroy(CcmpcController *ctrl) {
    if (ctrl) free(ctrl);
}

CCMPC_API void ccmpc_set_risk_mode(CcmpcController *ctrl, int risk_mode) {
    if (!ctrl) return;
    ctrl->nmpc.risk_mode = (risk_mode == CCMPC_RISK_MODE_UNIFORM)
        ? CCMPC_RISK_MODE_UNIFORM
        : CCMPC_RISK_MODE_OPTIMIZED;
}

CCMPC_API int ccmpc_get_risk_mode(const CcmpcController *ctrl) {
    if (!ctrl) return CCMPC_RISK_MODE_OPTIMIZED;
    return ctrl->nmpc.risk_mode;
}

CCMPC_API void ccmpc_set_smc_enabled(CcmpcController *ctrl, int enabled) {
    if (!ctrl) return;
    ctrl->smc_enabled = enabled ? 1 : 0;
}

CCMPC_API int ccmpc_get_smc_enabled(const CcmpcController *ctrl) {
    if (!ctrl) return 1;
    return ctrl->smc_enabled;
}

CCMPC_API void ccmpc_reset(CcmpcController *ctrl,
                           const double *x0_13,
                           const double *obs0_20x3) {
    double x0[CCMPC_NX];
    double obs0[CCMPC_N_OBS][3];
    int saved_mode;
    int saved_smc;
    int i, j;
    if (!ctrl) return;
    saved_mode = ctrl->nmpc.risk_mode;
    saved_smc = ctrl->smc_enabled;
    if (x0_13) {
        for (i = 0; i < CCMPC_NX; ++i) x0[i] = x0_13[i];
    } else {
        env_get_start_state(x0);
    }
    if (obs0_20x3) {
        for (i = 0; i < CCMPC_N_OBS; ++i) {
            for (j = 0; j < 3; ++j) obs0[i][j] = obs0_20x3[i*3 + j];
        }
    } else {
        env_get_obs_pos_true(0.0, obs0);
    }
    env_get_goal_state(ctrl->goal_state);
    memset(ctrl->u_prev, 0, sizeof(ctrl->u_prev));
    memset(&ctrl->horizon, 0, sizeof(ctrl->horizon));
    for (i = 0; i < CCMPC_K_SLOTS; ++i) ctrl->horizon.slot_track_id[i] = -1;
    ctrl->step_count = 0;
    perception_init(&ctrl->perc, x0, obs0);
    joint_nmpc_init(&ctrl->nmpc);
    ctrl->nmpc.risk_mode = saved_mode;
    ctrl->smc_enabled = saved_smc;
    smc_init(&ctrl->smc, x0);
}

CCMPC_API void ccmpc_step(CcmpcController *ctrl,
                          const double *x_true_13,
                          const double *obs_pos_true_20x3,
                          CcmpcStepOutput *out) {
    double obs_pos[CCMPC_N_OBS][3];
    double seed_states[CCMPC_STEPS][CCMPC_NX];
    double dt_p;
    int i, j, slot_idx;
    if (!ctrl || !x_true_13 || !obs_pos_true_20x3 || !out) return;

    memset(out, 0, sizeof(*out));
    for (i = 0; i < CCMPC_N_OBS; ++i) {
        for (j = 0; j < 3; ++j) obs_pos[i][j] = obs_pos_true_20x3[i*3 + j];
    }

    dt_p = (ctrl->step_count == 0) ? 0.0 : CCMPC_MPC_DT;

    /* Stage 2: 12D Vehicle ESEKF + Known-at-t=0 6D CV KF Obstacle Beliefs */
    vehicle_esekf_step(&ctrl->perc, x_true_13, ctrl->u_prev);
    perception_step_known_obs(&ctrl->perc, obs_pos, dt_p);

    /* Stage 3: Build Rollout Seed + Horizon Vehicle/Obstacle Covariance & Top-K Selection */
    joint_nmpc_build_seed_states(&ctrl->nmpc, ctrl->perc.x_hat, ctrl->goal_state, seed_states);
    horizon_predict_and_project(ctrl->perc.beliefs, ctrl->perc.n_beliefs,
                                ctrl->perc.x_hat, ctrl->perc.P_veh,
                                seed_states, ctrl->horizon.slot_track_id,
                                &ctrl->horizon);

    /* Stage 4: Joint NMPC with Linearized 5-Plane FOV, Tilt, & Optimized / Uniform */
    joint_nmpc_step(&ctrl->nmpc, ctrl->goal_state, &ctrl->horizon, ctrl->perc.x_hat,
                    out->u_nmpc, out->x_ref_next,
                    out->slot_delta_crit, out->slot_r_safe_crit, out->slot_sigma_w_crit,
                    &out->budget_used, &out->sum_actual_risk, &out->fov_max_viol_m,
                    &out->is_safe, &out->solve_time_ms);

    /* Stage 5: 6-DOF Quaternion SMC Attitude/Thrust Tracker (optional bypass for ablation) */
    if (ctrl->smc_enabled) {
        smc_track_step(&ctrl->smc, out->u_nmpc, out->x_ref_next, ctrl->perc.x_hat,
                       out->u_cmd, &out->s_norm_smc);
    } else {
        double u_lb[4] = {CCMPC_U_LB_0, CCMPC_U_LB_RP, CCMPC_U_LB_RP, CCMPC_U_LB_YAW};
        double u_ub[4] = {CCMPC_U_UB_0, CCMPC_U_UB_RP, CCMPC_U_UB_RP, CCMPC_U_UB_YAW};
        for (j = 0; j < CCMPC_NU; ++j) {
            out->u_cmd[j] = ccmpc_clamp(out->u_nmpc[j], u_lb[j], u_ub[j]);
        }
        out->s_norm_smc = 0.0;
        /* Keep SMC reference delayed state synchronized */
        for (j = 0; j < CCMPC_NX; ++j) ctrl->smc.x_ref_prev[j] = out->x_ref_next[j];
    }

    for (j = 0; j < CCMPC_NU; ++j) ctrl->u_prev[j] = out->u_cmd[j];

    for (slot_idx = 0; slot_idx < CCMPC_K_SLOTS; ++slot_idx) {
        out->slot_active[slot_idx] = ctrl->horizon.slot_active[slot_idx];
        out->slot_track_id[slot_idx] = ctrl->horizon.slot_track_id[slot_idx];
        for (j = 0; j < 3; ++j) {
            out->slot_obs_hat[slot_idx][j] = ctrl->horizon.slot_pred[slot_idx][0][j];
            out->slot_obs_hat[slot_idx][3 + j] = ctrl->horizon.slot_vel[slot_idx][j];
            out->slot_semi_axes[slot_idx][j] = ctrl->horizon.slot_semi_axes[slot_idx][j];
        }
        if (ctrl->horizon.slot_active[slot_idx]) {
            out->n_slots_used++;
        }
    }

    for (i = 0; i < CCMPC_N_OBS; ++i) {
        out->scene_seen_mask[i] = ctrl->perc.scene_seen_mask[i];
    }

    out->n_voxels_confirmed = 0;
    out->n_tracks_total = ctrl->perc.n_beliefs;
    out->depth_min_m = 0.0;
    out->depth_max_m = 0.0;

    ctrl->step_count++;
}

CCMPC_API void ccmpc_get_obs_pos(double t, double *obs_pos_20x3) {
    double obs[CCMPC_N_OBS][3];
    int i, j;
    if (!obs_pos_20x3) return;
    env_get_obs_pos_true(t, obs);
    for (i = 0; i < CCMPC_N_OBS; ++i) {
        for (j = 0; j < 3; ++j) obs_pos_20x3[i*3 + j] = obs[i][j];
    }
}

CCMPC_API void ccmpc_get_obs_specs(double *obs_sz_20x3, double *obs_yaw_rad_20) {
    double sz[CCMPC_N_OBS][3], yaw[CCMPC_N_OBS];
    int i, j;
    env_get_obs_specs(sz, yaw);
    if (obs_sz_20x3) {
        for (i = 0; i < CCMPC_N_OBS; ++i) {
            for (j = 0; j < 3; ++j) obs_sz_20x3[i*3 + j] = sz[i][j];
        }
    }
    if (obs_yaw_rad_20) {
        for (i = 0; i < CCMPC_N_OBS; ++i) obs_yaw_rad_20[i] = yaw[i];
    }
}

CCMPC_API void ccmpc_get_clearance(const double *pos_3, double t,
                                   double *c_vec_26, double *min_clr_out) {
    double cv[CCMPC_N_CLR];
    int i;
    if (!pos_3) return;
    env_compute_clearance_vec(pos_3, t, cv, min_clr_out);
    if (c_vec_26) {
        for (i = 0; i < CCMPC_N_CLR; ++i) c_vec_26[i] = cv[i];
    }
}

CCMPC_API void ccmpc_get_goal(double *goal_state_7) {
    if (!goal_state_7) return;
    env_get_goal_state(goal_state_7);
}

CCMPC_API void ccmpc_set_scenario(int scenario_id) {
    env_set_scenario(scenario_id);
}

CCMPC_API int ccmpc_get_scenario(void) {
    return env_get_scenario();
}
