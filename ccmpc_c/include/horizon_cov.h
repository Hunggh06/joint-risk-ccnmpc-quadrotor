#ifndef HORIZON_COV_H
#define HORIZON_COV_H

#include "ccmpc_types.h"
#include "voxel_ocbe.h"

typedef struct {
    double seed_states[CCMPC_STEPS][CCMPC_NX];
    double P_veh_pos[CCMPC_STEPS][9];

    double slot_pred[CCMPC_K_SLOTS][CCMPC_STEPS][3];
    double slot_vel[CCMPC_K_SLOTS][3];
    double slot_semi_axes[CCMPC_K_SLOTS][3];
    double slot_s_diag[CCMPC_K_SLOTS][3];
    double slot_s_mat[CCMPC_K_SLOTS][9];
    double slot_yaw_rad[CCMPC_K_SLOTS];
    double slot_sigma_w[CCMPC_STEPS][CCMPC_K_SLOTS];
    double slot_Po_pos[CCMPC_STEPS][CCMPC_K_SLOTS][9];
    int    slot_active[CCMPC_K_SLOTS];
    int    slot_track_id[CCMPC_K_SLOTS];
    int    n_slots_used;

    double fov_n[CCMPC_HORIZON][5][3];
    double fov_m[CCMPC_HORIZON][5];

    /* Scratch moved off stack to keep Windows lcc64 stack tiny */
    double all_means[CCMPC_MAX_TRACKS][CCMPC_STEPS][3];
    double all_s_diag[CCMPC_MAX_TRACKS][3];
    double all_s_mat[CCMPC_MAX_TRACKS][9];
    double dw_mat[CCMPC_MAX_TRACKS][CCMPC_HORIZON];
    double obs_sz_scratch[CCMPC_N_OBS][3];
    double obs_yaw_scratch[CCMPC_N_OBS];
} CcmpcHorizonContext;

void horizon_predict_and_project(
    const CcmpcObsBelief beliefs[CCMPC_MAX_TRACKS],
    int n_beliefs,
    const double x_hat[CCMPC_NX],
    const double P_veh[CCMPC_NE * CCMPC_NE],
    const double seed_states[CCMPC_STEPS][CCMPC_NX],
    const int prev_slot_ids[CCMPC_K_SLOTS],
    CcmpcHorizonContext *ctx
);

#endif /* HORIZON_COV_H */
