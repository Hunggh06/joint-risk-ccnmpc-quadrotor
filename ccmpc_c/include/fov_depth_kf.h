#ifndef FOV_DEPTH_KF_H
#define FOV_DEPTH_KF_H

#include "ccmpc_types.h"
#include "voxel_ocbe.h"

typedef struct {
    double s_veh_rng;
    int    veh_kf_init;
    int    veh_upd_init;
    double x_hat[CCMPC_NX];
    double P_veh[CCMPC_NE * CCMPC_NE];

    /* Known-at-t=0 obstacle 6D CV KF state (no depth raycast/voxels) */
    double obs_state6[CCMPC_N_OBS][6];
    double obs_cov_ax[CCMPC_N_OBS][3][4]; /* per-axis 2x2 [pp, pv, vp, vv] */
    double obs_semi_axes[CCMPC_N_OBS][3];
    double scene_seen_mask[CCMPC_N_OBS];
    double obs_r_meas_est;
    CcmpcObsBelief beliefs[CCMPC_MAX_TRACKS];
    int    n_beliefs;
} CcmpcPerceptionState;

void perception_init(CcmpcPerceptionState *st,
                     const double x_true0[CCMPC_NX],
                     const double obs0[CCMPC_N_OBS][3]);

void perception_step_known_obs(CcmpcPerceptionState *st,
                               const double obs_pos_true[CCMPC_N_OBS][3],
                               double dt);

void vehicle_esekf_step(CcmpcPerceptionState *st,
                        const double x_true[CCMPC_NX],
                        const double u_prev[CCMPC_NU]);

#endif /* FOV_DEPTH_KF_H */
