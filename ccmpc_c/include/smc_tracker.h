#ifndef SMC_TRACKER_H
#define SMC_TRACKER_H

#include "ccmpc_types.h"

typedef struct {
    double x_ref_prev[CCMPC_NX];
} CcmpcSmcState;

void smc_init(CcmpcSmcState *st, const double x0[CCMPC_NX]);

void smc_track_step(
    CcmpcSmcState *st,
    const double u_nmpc[CCMPC_NU],
    const double x_ref_nmpc[CCMPC_NX],
    const double x_hat[CCMPC_NX],
    double u_cmd[CCMPC_NU],
    double *s_norm_out
);

#endif /* SMC_TRACKER_H */
