#include "smc_tracker.h"
#include "quad_dynamics.h"
#include <math.h>
#include <string.h>

static double safe_tanh(double x) {
    double e2;
    if (x > 20.0) return 1.0;
    if (x < -20.0) return -1.0;
    e2 = exp(2.0 * x);
    return (e2 - 1.0) / (e2 + 1.0);
}

void smc_init(CcmpcSmcState *st, const double x0[CCMPC_NX]) {
    int i;
    for (i = 0; i < CCMPC_NX; ++i) st->x_ref_prev[i] = x0[i];
    ccmpc_quat_norm(&st->x_ref_prev[6]);
}

void smc_track_step(
    CcmpcSmcState *st,
    const double u_nmpc[CCMPC_NU],
    const double x_ref_nmpc[CCMPC_NX],
    const double x_hat[CCMPC_NX],
    double u_cmd[CCMPC_NU],
    double *s_norm_out
) {
    double lambda_p[3] = {1.0, 1.0, 1.5};
    double lambda_q[3] = {2.5, 2.5, 1.8};
    double kw[3]       = {1.2e-4, 1.2e-4, 3.5e-5};
    double eta_w[3]    = {8.0e-5, 8.0e-5, 2.0e-5};
    double u_lb[4]     = {CCMPC_U_LB_0, CCMPC_U_LB_RP, CCMPC_U_LB_RP, CCMPC_U_LB_YAW};
    double u_ub[4]     = {CCMPC_U_UB_0, CCMPC_U_UB_RP, CCMPC_U_UB_RP, CCMPC_U_UB_YAW};
    double e_q[3], s_v[3], s_w[3], sw_eff[3], du_smc[4];
    double r, p, yaw, sv_bx, sv_by, s2 = 0.0;
    int i;

    for (i = 0; i < 3; ++i) {
        double ep = st->x_ref_prev[i]     - x_hat[i];
        double ev = st->x_ref_prev[3 + i] - x_hat[3 + i];
        s_v[i] = lambda_p[i] * ep + ev;
    }

    ccmpc_quat_error_so3(&st->x_ref_prev[6], &x_hat[6], e_q);
    for (i = 0; i < 3; ++i) {
        double ew = st->x_ref_prev[10 + i] - x_hat[10 + i];
        s_w[i] = lambda_q[i] * e_q[i] + ew;
    }

    ccmpc_quat_to_euler(&x_hat[6], &r, &p, &yaw);
    (void)r; (void)p;
    sv_bx =  cos(yaw)*s_v[0] + sin(yaw)*s_v[1];
    sv_by = -sin(yaw)*s_v[0] + cos(yaw)*s_v[1];

    du_smc[0] = CCMPC_MASS * (0.6 * s_v[2] + 0.20 * safe_tanh(s_v[2] / 0.12));
    sw_eff[0] = s_w[0] - 0.15 * sv_by;
    sw_eff[1] = s_w[1] + 0.15 * sv_bx;
    sw_eff[2] = s_w[2];

    for (i = 0; i < 3; ++i) {
        du_smc[1 + i] = kw[i] * sw_eff[i] + eta_w[i] * safe_tanh(sw_eff[i] / 0.15);
    }

    for (i = 0; i < CCMPC_NU; ++i) {
        u_cmd[i] = ccmpc_clamp(u_nmpc[i] + du_smc[i], u_lb[i], u_ub[i]);
    }
    for (i = 0; i < 3; ++i) s2 += s_v[i]*s_v[i] + s_w[i]*s_w[i];
    if (s_norm_out) *s_norm_out = sqrt(s2);

    /* Update UnitDelay x_ref_prev for next step */
    for (i = 0; i < CCMPC_NX; ++i) st->x_ref_prev[i] = x_ref_nmpc[i];
}
