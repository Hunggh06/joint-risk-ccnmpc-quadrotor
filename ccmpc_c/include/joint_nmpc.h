#ifndef JOINT_NMPC_H
#define JOINT_NMPC_H

#include "ccmpc_types.h"
#include "horizon_cov.h"

typedef struct {
    double s_prog;
    double U_prev[CCMPC_HORIZON][CCMPC_NU];
    double X_prev[CCMPC_STEPS][CCMPC_NX];
    int    has_u_prev;
    double delta_prev[CCMPC_HORIZON][CCMPC_K_SLOTS];
    int    has_delta_prev;
    int    prev_slot_ids[CCMPC_K_SLOTS];
    double prev_target_yaw;
    int    has_target_yaw;
    double prev_lane_x;
    int    has_lane_x;
    int    z_mode;
    int    risk_mode;
    unsigned char track_dyn[CCMPC_MAX_TRACKS];
} CcmpcNmpcState;

void joint_nmpc_init(CcmpcNmpcState *st);

void joint_nmpc_build_seed_states(
    const CcmpcNmpcState *st,
    const double x_hat[CCMPC_NX],
    const double goal_state[7],
    double seed_states[CCMPC_STEPS][CCMPC_NX]
);

void joint_nmpc_step(
    CcmpcNmpcState *st,
    const double goal_state[7],
    const CcmpcHorizonContext *hctx,
    const double x_hat[CCMPC_NX],
    double u_nmpc[CCMPC_NU],
    double x_ref_next[CCMPC_NX],
    double delta_crit_out[CCMPC_K_SLOTS],
    double r_safe_crit_out[CCMPC_K_SLOTS],
    double sigma_w_crit_out[CCMPC_K_SLOTS],
    double *budget_used,
    double *sum_actual_risk_out,
    double *fov_max_viol_out,
    int *is_safe,
    double *solve_time_ms
);

#endif /* JOINT_NMPC_H */
