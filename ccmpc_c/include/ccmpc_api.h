#ifndef CCMPC_API_H
#define CCMPC_API_H

#include "ccmpc_types.h"
#include "fov_depth_kf.h"
#include "horizon_cov.h"
#include "joint_nmpc.h"
#include "smc_tracker.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CcmpcController {
    CcmpcPerceptionState perc;
    CcmpcHorizonContext horizon;
    CcmpcNmpcState nmpc;
    CcmpcSmcState smc;
    double u_prev[CCMPC_NU];
    double goal_state[7];
    double x_start[CCMPC_NX];
    int step_count;
    int smc_enabled;
} CcmpcController;

CCMPC_API double ccmpc_now_ms(void);
CCMPC_API CcmpcController* ccmpc_create(void);
CCMPC_API void ccmpc_destroy(CcmpcController *ctrl);
CCMPC_API void ccmpc_set_risk_mode(CcmpcController *ctrl, int risk_mode);
CCMPC_API int  ccmpc_get_risk_mode(const CcmpcController *ctrl);
CCMPC_API void ccmpc_set_smc_enabled(CcmpcController *ctrl, int enabled);
CCMPC_API int  ccmpc_get_smc_enabled(const CcmpcController *ctrl);
CCMPC_API void ccmpc_reset(CcmpcController *ctrl,
                           const double *x0_13,
                           const double *obs0_20x3);
CCMPC_API void ccmpc_step(CcmpcController *ctrl,
                          const double *x_true_13,
                          const double *obs_pos_true_20x3,
                          CcmpcStepOutput *out);
CCMPC_API void ccmpc_get_obs_pos(double t, double *obs_pos_20x3);
CCMPC_API void ccmpc_get_obs_specs(double *obs_sz_20x3, double *obs_yaw_rad_20);
CCMPC_API void ccmpc_get_clearance(const double *pos_3, double t,
                                   double *c_vec_26, double *min_clr_out);
CCMPC_API void ccmpc_get_goal(double *goal_state_7);
CCMPC_API void ccmpc_set_scenario(int scenario_id);
CCMPC_API int  ccmpc_get_scenario(void);

#ifdef __cplusplus
}
#endif

#endif /* CCMPC_API_H */
