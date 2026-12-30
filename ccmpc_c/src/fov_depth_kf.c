#include "fov_depth_kf.h"
#include "env_corridor.h"
#include "quad_dynamics.h"
#include <math.h>
#include <string.h>

static double lcg_next_u01(double *state) {
    *state = fmod((*state) * 1664525.0 + 1013904223.0, 4294967296.0);
    return (*state) / 4294967296.0;
}

static double lcg_randn(double *state) {
    double u1 = lcg_next_u01(state);
    double u2 = lcg_next_u01(state);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * CCMPC_PI * u2);
}

static int solve_12x12_right(const double S[144], const double P[144], double K[144]) {
    /* Solve K * S = P <=> S^T * K^T = P^T (S is symmetric 12x12) */
    double M[12][24];
    int i, j, k, piv;
    for (i = 0; i < 12; ++i) {
        for (j = 0; j < 12; ++j) {
            M[i][j] = S[j*12 + i];
            M[i][12 + j] = P[j*12 + i];
        }
    }
    for (i = 0; i < 12; ++i) {
        double maxv = fabs(M[i][i]);
        double invd;
        piv = i;
        for (k = i + 1; k < 12; ++k) {
            if (fabs(M[k][i]) > maxv) {
                maxv = fabs(M[k][i]);
                piv = k;
            }
        }
        if (maxv < 1e-18) return -1;
        if (piv != i) {
            for (j = i; j < 24; ++j) {
                double tmp = M[i][j];
                M[i][j] = M[piv][j];
                M[piv][j] = tmp;
            }
        }
        invd = 1.0 / M[i][i];
        for (j = i; j < 24; ++j) M[i][j] *= invd;
        for (k = 0; k < 12; ++k) {
            if (k != i && fabs(M[k][i]) > 0.0) {
                double f = M[k][i];
                for (j = i; j < 24; ++j) M[k][j] -= f * M[i][j];
            }
        }
    }
    for (i = 0; i < 12; ++i) {
        for (j = 0; j < 12; ++j) {
            K[j*12 + i] = M[i][12 + j];
        }
    }
    return 0;
}

#define SINGER_TAU_A     0.45
#define SINGER_SIG_MIN   0.10
#define SINGER_SIG_MAX   2.50

static void singer_build_fq_unit(double dt, double tau_a, double F[9], double Q_unit[9]) {
    double alpha = 1.0 / tau_a;
    double ad = alpha * dt;
    double ea = exp(-ad);
    double ea2 = exp(-2.0 * ad);
    double a2 = alpha * alpha;
    double a3 = a2 * alpha;
    double a4 = a3 * alpha;
    double a5 = a4 * alpha;
    double ad2 = ad * ad;
    double ad3 = ad2 * ad;
    double scale = 2.0 * alpha;
    double q11, q12, q13, q22, q23, q33;

    F[0] = 1.0; F[1] = dt;  F[2] = (ad - 1.0 + ea) / a2;
    F[3] = 0.0; F[4] = 1.0; F[5] = (1.0 - ea) / alpha;
    F[6] = 0.0; F[7] = 0.0; F[8] = ea;

    q11 = (1.0 - ea2 + 2.0*ad + (2.0/3.0)*ad3 - 2.0*ad2 - 4.0*ad*ea) / (2.0 * a5);
    q12 = (ea2 + 1.0 - 2.0*ea + 2.0*ad*ea - 2.0*ad + ad2) / (2.0 * a4);
    q13 = (1.0 - ea2 - 2.0*ad*ea) / (2.0 * a3);
    q22 = (4.0*ea - 3.0 - ea2 + 2.0*ad) / (2.0 * a3);
    q23 = (ea2 + 1.0 - 2.0*ea) / (2.0 * a2);
    q33 = (1.0 - ea2) / (2.0 * alpha);

    Q_unit[0] = scale * q11; Q_unit[1] = scale * q12; Q_unit[2] = scale * q13;
    Q_unit[3] = scale * q12; Q_unit[4] = scale * q22; Q_unit[5] = scale * q23;
    Q_unit[6] = scale * q13; Q_unit[7] = scale * q23; Q_unit[8] = scale * q33;
}

#define HARM_Q_ACC  0.15
#define HARM_Q_C    0.01
#define HARM_Q_W2   0.05

static void harmonic_step_and_jac(const double x[4], double dt, double xn[4], double F[16]) {
    double p = x[0], v = x[1], c = x[2];
    double w2 = ccmpc_clamp(x[3], 0.0, 16.0);
    double dp = p - c;
    int r;
    for (r = 0; r < 16; ++r) F[r] = 0.0;
    F[10] = 1.0;
    F[15] = 1.0;
    if (w2 < 1.0e-6) {
        double dt2 = dt * dt;
        xn[0] = p + v * dt - 0.5 * w2 * dp * dt2;
        xn[1] = v - w2 * dp * dt;
        xn[2] = c;
        xn[3] = w2;
        F[0] = 1.0 - 0.5 * w2 * dt2; F[1] = dt;  F[2] = 0.5 * w2 * dt2; F[3] = -0.5 * dp * dt2;
        F[4] = -w2 * dt;             F[5] = 1.0; F[6] = w2 * dt;        F[7] = -dp * dt;
    } else {
        double w = sqrt(w2);
        double wt = w * dt;
        double cw = cos(wt);
        double sw = sin(wt);
        double sw_w = sw / w;
        double dp_dw = -dp * dt * sw + v * (dt * cw / w - sw / w2);
        double dv_dw = -dp * (sw + wt * cw) - v * dt * sw;
        double inv_2w = 0.5 / w;
        xn[0] = c + dp * cw + v * sw_w;
        xn[1] = -dp * w * sw + v * cw;
        xn[2] = c;
        xn[3] = w2;
        F[0] = cw;      F[1] = sw_w; F[2] = 1.0 - cw; F[3] = dp_dw * inv_2w;
        F[4] = -w * sw; F[5] = cw;   F[6] = w * sw;   F[7] = dv_dw * inv_2w;
    }
}

static void sync_known_obs_beliefs(CcmpcPerceptionState *st) {
    int obs_is_dyn[CCMPC_N_OBS];
    int i, j, ax;
    env_get_obs_is_dynamic(obs_is_dyn);
    st->n_beliefs = CCMPC_N_OBS;
    for (i = 0; i < CCMPC_N_OBS; ++i) {
        CcmpcObsBelief *bf = &st->beliefs[i];
        bf->track_id = i + 1;
        for (j = 0; j < 6; ++j) {
            bf->mean6[j] = st->obs_state6[i][j];
        }
        for (j = 0; j < 3; ++j) {
            bf->semi_axes[j] = st->obs_semi_axes[i][j];
        }
        memset(bf->cov6, 0, sizeof(bf->cov6));
        for (ax = 0; ax < 3; ++ax) {
            bf->cov6[ax * 6 + ax]             = st->obs_cov_ax[i][ax][0];
            bf->cov6[ax * 6 + (3 + ax)]       = st->obs_cov_ax[i][ax][1];
            bf->cov6[(3 + ax) * 6 + ax]       = st->obs_cov_ax[i][ax][2];
            bf->cov6[(3 + ax) * 6 + (3 + ax)] = st->obs_cov_ax[i][ax][3];
        }
        bf->use_singer = (st->pred_model == 1 && obs_is_dyn[i]) ? 1 : 0;
        bf->use_harmonic = (st->pred_model == 2 && obs_is_dyn[i]) ? 1 : 0;
        for (ax = 0; ax < 3; ++ax) {
            double v_ema = st->obs_singer_var_ema[i][ax];
            if (v_ema < SINGER_SIG_MIN * SINGER_SIG_MIN) v_ema = SINGER_SIG_MIN * SINGER_SIG_MIN;
            if (v_ema > SINGER_SIG_MAX * SINGER_SIG_MAX) v_ema = SINGER_SIG_MAX * SINGER_SIG_MAX;
            bf->acc[ax] = st->obs_acc[i][ax];
            bf->singer_sig_a[ax] = sqrt(v_ema);
            for (j = 0; j < 9; ++j) {
                bf->cov3_ax[ax][j] = st->obs_cov3_ax[i][ax][j];
            }
            for (j = 0; j < 4; ++j) {
                bf->harm_state[ax][j] = st->obs_harm_state[i][ax][j];
            }
            for (j = 0; j < 16; ++j) {
                bf->harm_cov[ax][j] = st->obs_harm_cov[i][ax][j];
            }
        }
    }
}

void perception_init(CcmpcPerceptionState *st,
                     const double x_true0[CCMPC_NX],
                     const double obs0[CCMPC_N_OBS][3]) {
    double obs_sz[CCMPC_N_OBS][3], obs_yaw[CCMPC_N_OBS];
    double scale_ellip;
    int i, ax;
    if (!st || !x_true0 || !obs0) return;

    memset(st, 0, sizeof(*st));
    st->s_veh_rng = 7.0;
    st->veh_kf_init = 0;
    st->veh_upd_init = 0;
    st->obs_r_meas_est = 0.003 * 0.003;
    for (i = 0; i < CCMPC_NX; ++i) st->x_hat[i] = x_true0[i];
    ccmpc_quat_norm(&st->x_hat[6]);
    for (i = 0; i < 3; ++i)  st->P_veh[i*12 + i] = 0.08 * 0.08;
    for (i = 3; i < 6; ++i)  st->P_veh[i*12 + i] = 0.12 * 0.12;
    for (i = 6; i < 9; ++i)  st->P_veh[i*12 + i] = 0.04 * 0.04;
    for (i = 9; i < 12; ++i) st->P_veh[i*12 + i] = 0.08 * 0.08;

    env_get_obs_specs(obs_sz, obs_yaw);
    (void)obs_yaw;
    scale_ellip = 0.5 * sqrt(3.0);

    for (i = 0; i < CCMPC_N_OBS; ++i) {
        st->scene_seen_mask[i] = 1.0;
        st->obs_state6[i][0] = obs0[i][0];
        st->obs_state6[i][1] = obs0[i][1];
        st->obs_state6[i][2] = obs0[i][2];
        st->obs_state6[i][3] = 0.0;
        st->obs_state6[i][4] = 0.0;
        st->obs_state6[i][5] = 0.0;
        for (ax = 0; ax < 3; ++ax) {
            st->obs_semi_axes[i][ax] = scale_ellip * obs_sz[i][ax];
            st->obs_cov_ax[i][ax][0] = 0.02 * 0.02;
            st->obs_cov_ax[i][ax][1] = 0.0;
            st->obs_cov_ax[i][ax][2] = 0.0;
            st->obs_cov_ax[i][ax][3] = 0.065 * 0.065;
            st->obs_acc[i][ax] = 0.0;
            memset(st->obs_cov3_ax[i][ax], 0, sizeof(st->obs_cov3_ax[i][ax]));
            st->obs_cov3_ax[i][ax][0] = 0.02 * 0.02;
            st->obs_cov3_ax[i][ax][4] = 0.50 * 0.50;
            st->obs_cov3_ax[i][ax][8] = 1.50 * 1.50;
            st->obs_singer_var_ema[i][ax] = 1.40 * 1.40;
            /* Causal Harmonic EKF init from obs0[i][ax] ONLY (no prior freq/center) */
            st->obs_harm_state[i][ax][0] = obs0[i][ax];
            st->obs_harm_state[i][ax][1] = 0.0;
            st->obs_harm_state[i][ax][2] = obs0[i][ax];
            st->obs_harm_state[i][ax][3] = 2.0;
            memset(st->obs_harm_cov[i][ax], 0, sizeof(st->obs_harm_cov[i][ax]));
            st->obs_harm_cov[i][ax][0]  = 0.05 * 0.05 + 0.02 * 0.02;
            st->obs_harm_cov[i][ax][5]  = 1.00 * 1.00;
            st->obs_harm_cov[i][ax][10] = 0.60 * 0.60;
            st->obs_harm_cov[i][ax][15] = 4.00 * 4.00;
        }
    }
    sync_known_obs_beliefs(st);
}

void perception_step_known_obs(CcmpcPerceptionState *st,
                               const double obs_pos_true[CCMPC_N_OBS][3],
                               double dt) {
    int obs_is_dyn[CCMPC_N_OBS];
    double r_nom = 0.003 * 0.003;
    double r_max = 0.15 * 0.15;
    double r_meas;
    int i, ax;
    if (!st || !obs_pos_true) return;

    if (st->obs_r_meas_est < r_nom) st->obs_r_meas_est = r_nom;
    r_meas = st->obs_r_meas_est;

    env_get_obs_is_dynamic(obs_is_dyn);
    if (dt > 1.0e-9) {
        double dt2 = dt * dt;
        double dt3 = dt2 * dt;
        double dt4 = dt3 * dt;
        double sum_static = 0.0;
        double sum_all = 0.0;
        int cnt_static = 0;
        int cnt_all = 0;
        double r_inst;

        /* Innovation-based adaptive measurement variance (IAKF) */
        for (i = 0; i < CCMPC_N_OBS; ++i) {
            double sigma_a = obs_is_dyn[i] ? 0.60 : 0.05;
            double q00 = (sigma_a * sigma_a) * dt4 * 0.25;
            for (ax = 0; ax < 3; ++ax) {
                double p = st->obs_state6[i][ax];
                double v = st->obs_state6[i][3 + ax];
                double p00 = st->obs_cov_ax[i][ax][0];
                double p01 = st->obs_cov_ax[i][ax][1];
                double p10 = st->obs_cov_ax[i][ax][2];
                double p11 = st->obs_cov_ax[i][ax][3];
                double p_p = p + dt * v;
                double Pp00 = p00 + dt * (p10 + p01) + dt2 * p11 + q00;
                double innov = obs_pos_true[i][ax] - p_p;
                double diff_var = innov * innov - Pp00;
                if (!obs_is_dyn[i]) {
                    sum_static += diff_var;
                    cnt_static += 1;
                }
                sum_all += diff_var;
                cnt_all += 1;
            }
        }
        if (cnt_static > 0) {
            r_inst = sum_static / (double)cnt_static;
        } else if (cnt_all > 0) {
            r_inst = sum_all / (double)cnt_all;
        } else {
            r_inst = r_nom;
        }
        r_inst = ccmpc_clamp(r_inst, r_nom, r_max);
        st->obs_r_meas_est = 0.80 * st->obs_r_meas_est + 0.20 * r_inst;
        r_meas = st->obs_r_meas_est;

        for (i = 0; i < CCMPC_N_OBS; ++i) {
            if (st->pred_model == 2 && obs_is_dyn[i]) {
                double Q4[16];
                double qa2 = HARM_Q_ACC * HARM_Q_ACC;
                int r, c, m;
                memset(Q4, 0, sizeof(Q4));
                Q4[0]  = qa2 * dt4 * 0.25;
                Q4[1]  = qa2 * dt3 * 0.5;
                Q4[4]  = qa2 * dt3 * 0.5;
                Q4[5]  = qa2 * dt2;
                Q4[10] = (HARM_Q_C * HARM_Q_C) * dt;
                Q4[15] = (HARM_Q_W2 * HARM_Q_W2) * dt;
                for (ax = 0; ax < 3; ++ax) {
                    double xp[4], F4[16], FP[16], Pp[16], K[4], IKH[16], tmp[16], Pu[16];
                    double innov, S;
                    harmonic_step_and_jac(st->obs_harm_state[i][ax], dt, xp, F4);
                    for (r = 0; r < 4; ++r) {
                        for (c = 0; c < 4; ++c) {
                            double sm = 0.0;
                            for (m = 0; m < 4; ++m) sm += F4[r*4 + m] * st->obs_harm_cov[i][ax][m*4 + c];
                            FP[r*4 + c] = sm;
                        }
                    }
                    for (r = 0; r < 4; ++r) {
                        for (c = 0; c < 4; ++c) {
                            double sm = 0.0;
                            for (m = 0; m < 4; ++m) sm += FP[r*4 + m] * F4[c*4 + m];
                            Pp[r*4 + c] = sm + Q4[r*4 + c];
                        }
                    }
                    innov = obs_pos_true[i][ax] - xp[0];
                    S = Pp[0] + r_meas;
                    if (S < 1.0e-12) S = 1.0e-12;
                    for (r = 0; r < 4; ++r) K[r] = Pp[r*4 + 0] / S;

                    st->obs_harm_state[i][ax][0] = xp[0] + K[0] * innov;
                    st->obs_harm_state[i][ax][1] = ccmpc_clamp(xp[1] + K[1] * innov, -3.5, 3.5);
                    st->obs_harm_state[i][ax][2] = xp[2] + K[2] * innov;
                    st->obs_harm_state[i][ax][3] = ccmpc_clamp(xp[3] + K[3] * innov, 0.0, 16.0);

                    /* Joseph-form 4x4 covariance update */
                    for (r = 0; r < 4; ++r) {
                        for (c = 0; c < 4; ++c) {
                            IKH[r*4 + c] = (r == c ? 1.0 : 0.0) - (c == 0 ? K[r] : 0.0);
                        }
                    }
                    for (r = 0; r < 4; ++r) {
                        for (c = 0; c < 4; ++c) {
                            double sm = 0.0;
                            for (m = 0; m < 4; ++m) sm += IKH[r*4 + m] * Pp[m*4 + c];
                            tmp[r*4 + c] = sm;
                        }
                    }
                    for (r = 0; r < 4; ++r) {
                        for (c = 0; c < 4; ++c) {
                            double sm = 0.0;
                            for (m = 0; m < 4; ++m) sm += tmp[r*4 + m] * IKH[c*4 + m];
                            Pu[r*4 + c] = sm + K[r] * r_meas * K[c];
                        }
                    }
                    for (r = 0; r < 4; ++r) {
                        for (c = 0; c < 4; ++c) {
                            st->obs_harm_cov[i][ax][r*4 + c] = 0.5 * (Pu[r*4 + c] + Pu[c*4 + r]) + (r == c ? 1.0e-12 : 0.0);
                        }
                    }
                    st->obs_state6[i][ax]     = st->obs_harm_state[i][ax][0];
                    st->obs_state6[i][3 + ax] = st->obs_harm_state[i][ax][1];
                    st->obs_cov_ax[i][ax][0]  = st->obs_harm_cov[i][ax][0];
                    st->obs_cov_ax[i][ax][1]  = st->obs_harm_cov[i][ax][1];
                    st->obs_cov_ax[i][ax][2]  = st->obs_harm_cov[i][ax][4];
                    st->obs_cov_ax[i][ax][3]  = st->obs_harm_cov[i][ax][5];
                }
            } else if (st->pred_model == 1 && obs_is_dyn[i]) {
                double F3[9], Q3u[9];
                singer_build_fq_unit(dt, SINGER_TAU_A, F3, Q3u);
                for (ax = 0; ax < 3; ++ax) {
                    double x0[3], xp[3], P0[9], FP[9], Pp[9], K[3], IKH[9], tmp[9], Pu[9];
                    double v_ema, sig_a2, innov, S, a_sq;
                    int r, c, m;
                    v_ema = st->obs_singer_var_ema[i][ax];
                    if (v_ema < SINGER_SIG_MIN * SINGER_SIG_MIN) v_ema = SINGER_SIG_MIN * SINGER_SIG_MIN;
                    if (v_ema > SINGER_SIG_MAX * SINGER_SIG_MAX) v_ema = SINGER_SIG_MAX * SINGER_SIG_MAX;
                    sig_a2 = v_ema;

                    x0[0] = st->obs_state6[i][ax];
                    x0[1] = st->obs_state6[i][3 + ax];
                    x0[2] = st->obs_acc[i][ax];
                    for (r = 0; r < 9; ++r) P0[r] = st->obs_cov3_ax[i][ax][r];

                    /* Predict: xp = F3 * x0, Pp = F3 * P0 * F3^T + sig_a2 * Q3u */
                    for (r = 0; r < 3; ++r) {
                        xp[r] = F3[r*3 + 0]*x0[0] + F3[r*3 + 1]*x0[1] + F3[r*3 + 2]*x0[2];
                        for (c = 0; c < 3; ++c) {
                            FP[r*3 + c] = F3[r*3 + 0]*P0[0*3 + c] + F3[r*3 + 1]*P0[1*3 + c] + F3[r*3 + 2]*P0[2*3 + c];
                        }
                    }
                    for (r = 0; r < 3; ++r) {
                        for (c = 0; c < 3; ++c) {
                            Pp[r*3 + c] = FP[r*3 + 0]*F3[c*3 + 0] + FP[r*3 + 1]*F3[c*3 + 1] + FP[r*3 + 2]*F3[c*3 + 2]
                                        + sig_a2 * Q3u[r*3 + c];
                        }
                    }

                    /* Update (H = [1, 0, 0]) */
                    innov = obs_pos_true[i][ax] - xp[0];
                    S = Pp[0] + r_meas;
                    if (S < 1.0e-12) S = 1.0e-12;
                    K[0] = Pp[0] / S;
                    K[1] = Pp[3] / S;
                    K[2] = Pp[6] / S;

                    st->obs_state6[i][ax]     = xp[0] + K[0] * innov;
                    st->obs_state6[i][3 + ax] = ccmpc_clamp(xp[1] + K[1] * innov, -3.5, 3.5);
                    st->obs_acc[i][ax]        = ccmpc_clamp(xp[2] + K[2] * innov, -8.0, 8.0);

                    /* Joseph-form covariance update */
                    for (r = 0; r < 3; ++r) {
                        for (c = 0; c < 3; ++c) {
                            IKH[r*3 + c] = (r == c ? 1.0 : 0.0) - (c == 0 ? K[r] : 0.0);
                        }
                    }
                    for (r = 0; r < 3; ++r) {
                        for (c = 0; c < 3; ++c) {
                            double sm = 0.0;
                            for (m = 0; m < 3; ++m) sm += IKH[r*3 + m] * Pp[m*3 + c];
                            tmp[r*3 + c] = sm;
                        }
                    }
                    for (r = 0; r < 3; ++r) {
                        for (c = 0; c < 3; ++c) {
                            double sm = 0.0;
                            for (m = 0; m < 3; ++m) sm += tmp[r*3 + m] * IKH[c*3 + m];
                            Pu[r*3 + c] = sm + K[r] * r_meas * K[c];
                        }
                    }
                    for (r = 0; r < 3; ++r) {
                        for (c = 0; c < 3; ++c) {
                            st->obs_cov3_ax[i][ax][r*3 + c] = 0.5 * (Pu[r*3 + c] + Pu[c*3 + r]) + (r == c ? 1.0e-12 : 0.0);
                        }
                    }

                    /* Online Bayesian second moment EMA: E[a^2 | z] = a_hat^2 + P_aa */
                    a_sq = st->obs_acc[i][ax] * st->obs_acc[i][ax] + st->obs_cov3_ax[i][ax][8];
                    st->obs_singer_var_ema[i][ax] = 0.94 * st->obs_singer_var_ema[i][ax] + 0.06 * a_sq;

                    /* Mirror top-left 2x2 into obs_cov_ax for backward compatibility */
                    st->obs_cov_ax[i][ax][0] = st->obs_cov3_ax[i][ax][0];
                    st->obs_cov_ax[i][ax][1] = st->obs_cov3_ax[i][ax][1];
                    st->obs_cov_ax[i][ax][2] = st->obs_cov3_ax[i][ax][3];
                    st->obs_cov_ax[i][ax][3] = st->obs_cov3_ax[i][ax][4];
                }
            } else {
                double sigma_a = obs_is_dyn[i] ? 0.60 : 0.05;
                double q_acc = sigma_a * sigma_a;
                double q00 = q_acc * dt4 * 0.25;
                double q01 = q_acc * dt3 * 0.5;
                double q11 = q_acc * dt2;
                for (ax = 0; ax < 3; ++ax) {
                    double p = st->obs_state6[i][ax];
                    double v = st->obs_state6[i][3 + ax];
                    double p00 = st->obs_cov_ax[i][ax][0];
                    double p01 = st->obs_cov_ax[i][ax][1];
                    double p10 = st->obs_cov_ax[i][ax][2];
                    double p11 = st->obs_cov_ax[i][ax][3];
                    double p_p, v_p, Pp00, Pp01, Pp10, Pp11;
                    double innov, S, K0, K1;
                    double a00, a01, a10, a11, u00, u01, u10, u11;

                    /* Predict */
                    p_p = p + dt * v;
                    v_p = v;
                    Pp00 = p00 + dt * (p10 + p01) + dt2 * p11 + q00;
                    Pp01 = p01 + dt * p11 + q01;
                    Pp10 = p10 + dt * p11 + q01;
                    Pp11 = p11 + q11;

                    /* Update (H = [1, 0]) */
                    innov = obs_pos_true[i][ax] - p_p;
                    S = Pp00 + r_meas;
                    if (S < 1.0e-12) S = 1.0e-12;
                    K0 = Pp00 / S;
                    K1 = Pp10 / S;

                    st->obs_state6[i][ax] = p_p + K0 * innov;
                    st->obs_state6[i][3 + ax] = ccmpc_clamp(v_p + K1 * innov, -3.5, 3.5);

                    /* Joseph-form covariance update */
                    a00 = (1.0 - K0) * Pp00;
                    a01 = (1.0 - K0) * Pp01;
                    a10 = -K1 * Pp00 + Pp10;
                    a11 = -K1 * Pp01 + Pp11;

                    u00 = a00 * (1.0 - K0) + K0 * r_meas * K0;
                    u01 = a00 * (-K1) + a01 + K0 * r_meas * K1;
                    u10 = a10 * (1.0 - K0) + K1 * r_meas * K0;
                    u11 = a10 * (-K1) + a11 + K1 * r_meas * K1;

                    st->obs_cov_ax[i][ax][0] = u00 + 1.0e-12;
                    st->obs_cov_ax[i][ax][1] = 0.5 * (u01 + u10);
                    st->obs_cov_ax[i][ax][2] = st->obs_cov_ax[i][ax][1];
                    st->obs_cov_ax[i][ax][3] = u11 + 1.0e-12;
                }
            }
        }
    } else {
        for (i = 0; i < CCMPC_N_OBS; ++i) {
            for (ax = 0; ax < 3; ++ax) {
                st->obs_state6[i][ax] = obs_pos_true[i][ax];
            }
        }
    }

    for (i = 0; i < CCMPC_N_OBS; ++i) {
        st->scene_seen_mask[i] = 1.0;
    }
    sync_known_obs_beliefs(st);
}

void vehicle_esekf_step(CcmpcPerceptionState *st,
                        const double x_true[CCMPC_NX],
                        const double u_prev[CCMPC_NU]) {
    double n12[12], rv[3], dq[4], q[4], qm[4], z_quad[CCMPC_NX];
    double x_pred[CCMPC_NX], P_pred[144];
    double dt = CCMPC_MPC_DT;
    int i, j, k;

    /* 1. Vehicle_Sensor_Noise */
    for (i = 0; i < 12; ++i) n12[i] = lcg_randn(&st->s_veh_rng);
    rv[0] = 0.015 * n12[6]; rv[1] = 0.015 * n12[7]; rv[2] = 0.015 * n12[8];
    {
        double ang = ccmpc_norm3(rv);
        if (ang < 1e-10) {
            dq[0] = 1.0; dq[1] = 0.5*rv[0]; dq[2] = 0.5*rv[1]; dq[3] = 0.5*rv[2];
        } else {
            double sa = sin(0.5*ang) / ang;
            dq[0] = cos(0.5*ang); dq[1] = sa*rv[0]; dq[2] = sa*rv[1]; dq[3] = sa*rv[2];
        }
    }
    for (i = 0; i < 4; ++i) q[i] = x_true[6 + i];
    qm[0] = q[0]*dq[0] - (q[1]*dq[1] + q[2]*dq[2] + q[3]*dq[3]);
    qm[1] = q[0]*dq[1] + dq[0]*q[1] + (q[2]*dq[3] - q[3]*dq[2]);
    qm[2] = q[0]*dq[2] + dq[0]*q[2] + (q[3]*dq[1] - q[1]*dq[3]);
    qm[3] = q[0]*dq[3] + dq[0]*q[3] + (q[1]*dq[2] - q[2]*dq[1]);
    ccmpc_quat_norm(qm);
    for (i = 0; i < 3; ++i) z_quad[i]     = x_true[i]     + 0.03 * n12[i];
    for (i = 0; i < 3; ++i) z_quad[3 + i] = x_true[3 + i] + 0.06 * n12[3 + i];
    for (i = 0; i < 4; ++i) z_quad[6 + i] = qm[i];
    for (i = 0; i < 3; ++i) z_quad[10+ i] = x_true[10+ i] + 0.02 * n12[9 + i];

    /* 2. ESEKF_Nominal_and_Cov_Predict */
    if (!st->veh_kf_init) {
        st->veh_kf_init = 1;
        for (i = 0; i < CCMPC_NX; ++i) x_pred[i] = x_true[i];
        ccmpc_quat_norm(&x_pred[6]);
        memset(P_pred, 0, sizeof(P_pred));
        for (i = 0; i < 3; ++i)  P_pred[i*12 + i] = 0.08 * 0.08;
        for (i = 3; i < 6; ++i)  P_pred[i*12 + i] = 0.12 * 0.12;
        for (i = 6; i < 9; ++i)  P_pred[i*12 + i] = 0.04 * 0.04;
        for (i = 9; i < 12; ++i) P_pred[i*12 + i] = 0.08 * 0.08;
    } else {
        double R[9], F[144], FP[144], Q[144];
        double om[3], Ivec[3], Dvec[3], Iom[3], sk[9], skI[9], S[9];
        double azb = CCMPC_G + u_prev[0] / CCMPC_MASS;
        double dt2 = dt*dt, dt3 = dt2*dt, dt4 = dt3*dt;

        quad_rk4_step(st->x_hat, u_prev, dt, x_pred);
        ccmpc_quat_to_rot(&st->x_hat[6], R);
        om[0] = st->x_hat[10]; om[1] = st->x_hat[11]; om[2] = st->x_hat[12];
        Ivec[0] = CCMPC_IXX; Ivec[1] = CCMPC_IYY; Ivec[2] = CCMPC_IZZ;
        Dvec[0] = CCMPC_D_ANG_X; Dvec[1] = CCMPC_D_ANG_Y; Dvec[2] = CCMPC_D_ANG_Z;
        Iom[0] = Ivec[0]*om[0]; Iom[1] = Ivec[1]*om[1]; Iom[2] = Ivec[2]*om[2];

        sk[0] =  0.0;    sk[1] = -om[2]; sk[2] =  om[1];
        sk[3] =  om[2];  sk[4] =  0.0;   sk[5] = -om[0];
        sk[6] = -om[1];  sk[7] =  om[0]; sk[8] =  0.0;

        skI[0] =  0.0;     skI[1] = -Iom[2]; skI[2] =  Iom[1];
        skI[3] =  Iom[2];  skI[4] =  0.0;    skI[5] = -Iom[0];
        skI[6] = -Iom[1];  skI[7] =  Iom[0]; skI[8] =  0.0;

        memset(F, 0, sizeof(F));
        for (i = 0; i < 12; ++i) F[i*12 + i] = 1.0;
        for (i = 0; i < 3; ++i) {
            F[i*12 + (3 + i)] += dt;
            F[(3 + i)*12 + (3 + i)] += -dt * CCMPC_D_LIN;
            /* -azb * R * [0,-1,0; 1,0,0; 0,0,0] = -azb * [R(:,1), -R(:,0), 0] */
            F[(3 + i)*12 + 6] += dt * (-azb * R[i*3 + 1]);
            F[(3 + i)*12 + 7] += dt * ( azb * R[i*3 + 0]);
            F[(6 + i)*12 + (9 + i)] += dt;
        }
        for (i = 0; i < 3; ++i) {
            for (j = 0; j < 3; ++j) {
                F[(6 + i)*12 + (6 + j)] += -dt * sk[i*3 + j];
                F[(9 + i)*12 + (9 + j)] += dt * (skI[i*3 + j] - sk[i*3 + j]*Ivec[j] - (i==j ? Dvec[i] : 0.0)) / Ivec[i];
            }
        }
        memset(Q, 0, sizeof(Q));
        for (i = 0; i < 3; ++i) {
            Q[i*12 + i]               = (0.35*0.35) * dt4 / 4.0;
            Q[i*12 + (3+i)]           = (0.35*0.35) * dt3 / 2.0;
            Q[(3+i)*12 + i]           = (0.35*0.35) * dt3 / 2.0;
            Q[(3+i)*12 + (3+i)]       = (0.35*0.35) * dt2;
            Q[(6+i)*12 + (6+i)]       = (0.60*0.60) * dt4 / 4.0;
            Q[(6+i)*12 + (9+i)]       = (0.60*0.60) * dt3 / 2.0;
            Q[(9+i)*12 + (6+i)]       = (0.60*0.60) * dt3 / 2.0;
            Q[(9+i)*12 + (9+i)]       = (0.60*0.60) * dt2;
        }
        (void)S;
        for (i = 0; i < 12; ++i) {
            for (j = 0; j < 12; ++j) {
                double s = 0.0;
                for (k = 0; k < 12; ++k) s += F[i*12 + k] * st->P_veh[k*12 + j];
                FP[i*12 + j] = s;
            }
        }
        for (i = 0; i < 12; ++i) {
            for (j = 0; j < 12; ++j) {
                double s = 0.0;
                for (k = 0; k < 12; ++k) s += FP[i*12 + k] * F[j*12 + k];
                P_pred[i*12 + j] = s + Q[i*12 + j];
            }
        }
    }

    /* 3. ESEKF_Update_and_Quat_Inject */
    if (!st->veh_upd_init) {
        st->veh_upd_init = 1;
        for (i = 0; i < CCMPC_NX; ++i) st->x_hat[i] = x_pred[i];
        for (i = 0; i < 144; ++i) st->P_veh[i] = P_pred[i];
        return;
    }

    {
        double qp[4], qc[4], dq_e[4], dth[3], res[12], R_cov[144], S_cov[144], K[144], dx[12];
        double rvi[3], dqi[4], qn[4], IK[144], IKP[144], Pu[144], Gr[144], GrPu[144], GrPuGr[144];
        double vn, ang;

        for (i = 0; i < 4; ++i) qp[i] = x_pred[6 + i];
        qc[0] = qp[0]; qc[1] = -qp[1]; qc[2] = -qp[2]; qc[3] = -qp[3];
        dq_e[0] = qc[0]*z_quad[6] - (qc[1]*z_quad[7] + qc[2]*z_quad[8] + qc[3]*z_quad[9]);
        dq_e[1] = qc[0]*z_quad[7] + z_quad[6]*qc[1] + (qc[2]*z_quad[9] - qc[3]*z_quad[8]);
        dq_e[2] = qc[0]*z_quad[8] + z_quad[6]*qc[2] + (qc[3]*z_quad[7] - qc[1]*z_quad[9]);
        dq_e[3] = qc[0]*z_quad[9] + z_quad[6]*qc[3] + (qc[1]*z_quad[8] - qc[2]*z_quad[7]);
        if (dq_e[0] < 0.0) {
            dq_e[0] = -dq_e[0]; dq_e[1] = -dq_e[1]; dq_e[2] = -dq_e[2]; dq_e[3] = -dq_e[3];
        }
        vn = ccmpc_norm3(&dq_e[1]);
        if (vn < 1e-10) {
            dth[0] = 2.0*dq_e[1]; dth[1] = 2.0*dq_e[2]; dth[2] = 2.0*dq_e[3];
        } else {
            double sc = 2.0 * atan2(vn, ccmpc_clamp(dq_e[0], -1.0, 1.0)) / vn;
            dth[0] = sc*dq_e[1]; dth[1] = sc*dq_e[2]; dth[2] = sc*dq_e[3];
        }
        for (i = 0; i < 3; ++i) res[i]     = z_quad[i]     - x_pred[i];
        for (i = 0; i < 3; ++i) res[3 + i] = z_quad[3 + i] - x_pred[3 + i];
        for (i = 0; i < 3; ++i) res[6 + i] = dth[i];
        for (i = 0; i < 3; ++i) res[9 + i] = z_quad[10 + i] - x_pred[10 + i];

        memset(R_cov, 0, sizeof(R_cov));
        for (i = 0; i < 3; ++i)  R_cov[i*12 + i]         = 0.03 * 0.03;
        for (i = 3; i < 6; ++i)  R_cov[i*12 + i]         = 0.06 * 0.06;
        for (i = 6; i < 9; ++i)  R_cov[i*12 + i]         = 0.015 * 0.015;
        for (i = 9; i < 12; ++i) R_cov[i*12 + i]         = 0.02 * 0.02;
        for (i = 0; i < 144; ++i) S_cov[i] = P_pred[i] + R_cov[i];
        solve_12x12_right(S_cov, P_pred, K);

        for (i = 0; i < 12; ++i) {
            double s = 0.0;
            for (j = 0; j < 12; ++j) s += K[i*12 + j] * res[j];
            dx[i] = s;
        }
        rvi[0] = dx[6]; rvi[1] = dx[7]; rvi[2] = dx[8];
        ang = ccmpc_norm3(rvi);
        if (ang < 1e-10) {
            dqi[0] = 1.0; dqi[1] = 0.5*rvi[0]; dqi[2] = 0.5*rvi[1]; dqi[3] = 0.5*rvi[2];
        } else {
            double sa = sin(0.5*ang) / ang;
            dqi[0] = cos(0.5*ang); dqi[1] = sa*rvi[0]; dqi[2] = sa*rvi[1]; dqi[3] = sa*rvi[2];
        }
        qn[0] = qp[0]*dqi[0] - (qp[1]*dqi[1] + qp[2]*dqi[2] + qp[3]*dqi[3]);
        qn[1] = qp[0]*dqi[1] + dqi[0]*qp[1] + (qp[2]*dqi[3] - qp[3]*dqi[2]);
        qn[2] = qp[0]*dqi[2] + dqi[0]*qp[2] + (qp[3]*dqi[1] - qp[1]*dqi[3]);
        qn[3] = qp[0]*dqi[3] + dqi[0]*qp[3] + (qp[1]*dqi[2] - qp[2]*dqi[1]);
        ccmpc_quat_norm(qn);

        for (i = 0; i < 3; ++i) st->x_hat[i]      = x_pred[i]      + dx[i];
        for (i = 0; i < 3; ++i) st->x_hat[3 + i]  = x_pred[3 + i]  + dx[3 + i];
        for (i = 0; i < 4; ++i) st->x_hat[6 + i]  = qn[i];
        for (i = 0; i < 3; ++i) st->x_hat[10 + i] = x_pred[10 + i] + dx[9 + i];

        for (i = 0; i < 12; ++i) {
            for (j = 0; j < 12; ++j) IK[i*12 + j] = (i == j ? 1.0 : 0.0) - K[i*12 + j];
        }
        for (i = 0; i < 12; ++i) {
            for (j = 0; j < 12; ++j) {
                double s = 0.0;
                for (k = 0; k < 12; ++k) s += IK[i*12 + k] * P_pred[k*12 + j];
                IKP[i*12 + j] = s;
            }
        }
        for (i = 0; i < 12; ++i) {
            for (j = 0; j < 12; ++j) {
                double s = 0.0;
                for (k = 0; k < 12; ++k) s += IKP[i*12 + k] * IK[j*12 + k] + K[i*12 + k] * R_cov[k*12 + k] * K[j*12 + k];
                Pu[i*12 + j] = s;
            }
        }
        memset(Gr, 0, sizeof(Gr));
        for (i = 0; i < 12; ++i) Gr[i*12 + i] = 1.0;
        Gr[6*12 + 7] =  0.5*rvi[2]; Gr[6*12 + 8] = -0.5*rvi[1];
        Gr[7*12 + 6] = -0.5*rvi[2]; Gr[7*12 + 8] =  0.5*rvi[0];
        Gr[8*12 + 6] =  0.5*rvi[1]; Gr[8*12 + 7] = -0.5*rvi[0];

        for (i = 0; i < 12; ++i) {
            for (j = 0; j < 12; ++j) {
                double s = 0.0;
                for (k = 0; k < 12; ++k) s += Gr[i*12 + k] * Pu[k*12 + j];
                GrPu[i*12 + j] = s;
            }
        }
        for (i = 0; i < 12; ++i) {
            for (j = 0; j < 12; ++j) {
                double s = 0.0;
                for (k = 0; k < 12; ++k) s += GrPu[i*12 + k] * Gr[j*12 + k];
                GrPuGr[i*12 + j] = s;
            }
        }
        for (i = 0; i < 12; ++i) {
            for (j = 0; j < 12; ++j) {
                st->P_veh[i*12 + j] = 0.5 * (GrPuGr[i*12 + j] + GrPuGr[j*12 + i]) + (i == j ? 1e-12 : 0.0);
            }
        }
    }
}
