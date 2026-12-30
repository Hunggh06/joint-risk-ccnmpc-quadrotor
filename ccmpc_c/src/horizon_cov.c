#include "horizon_cov.h"
#include "env_corridor.h"
#include "quad_dynamics.h"
#include <math.h>
#include <string.h>

#define HORIZON_SINGER_TAU_A 0.45
#define HORIZON_HARM_Q_ACC   0.15
#define HORIZON_HARM_Q_C     0.01
#define HORIZON_HARM_Q_W2    0.05

static void horizon_harm_step_and_jac(const double x[4], double dt, double xn[4], double F[16]) {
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

static void horizon_singer_fq_unit(double dt, double tau_a, double F[9], double Q_unit[9]) {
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

static void fallback_dir_3x3(const double Cw[9], double nw_out[3]) {
    double A[3][3], V[3][3];
    int r, c, sweep, p, q, best_i;
    double best_val, nm;

    for (r = 0; r < 3; ++r) {
        for (c = 0; c < 3; ++c) {
            A[r][c] = 0.5 * (Cw[r*3 + c] + Cw[c*3 + r]);
            V[r][c] = (r == c) ? 1.0 : 0.0;
        }
    }

    for (sweep = 0; sweep < 10; ++sweep) {
        for (p = 0; p < 2; ++p) {
            for (q = p + 1; q < 3; ++q) {
                double apq = A[p][q];
                double tau, t_val, c_val, s_val, app, aqq;
                if (fabs(apq) < 1.0e-15) continue;
                tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                t_val = (tau >= 0.0)
                    ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                c_val = 1.0 / sqrt(1.0 + t_val * t_val);
                s_val = t_val * c_val;

                app = A[p][p];
                aqq = A[q][q];
                A[p][p] = app - t_val * apq;
                A[q][q] = aqq + t_val * apq;
                A[p][q] = 0.0;
                A[q][p] = 0.0;

                for (r = 0; r < 3; ++r) {
                    double arp, arq, vrp, vrq;
                    if (r != p && r != q) {
                        arp = A[r][p];
                        arq = A[r][q];
                        A[r][p] = c_val * arp - s_val * arq;
                        A[p][r] = A[r][p];
                        A[r][q] = s_val * arp + c_val * arq;
                        A[q][r] = A[r][q];
                    }
                    vrp = V[r][p];
                    vrq = V[r][q];
                    V[r][p] = c_val * vrp - s_val * vrq;
                    V[r][q] = s_val * vrp + c_val * vrq;
                }
            }
        }
    }

    best_i = 0;
    best_val = A[0][0];
    if (A[1][1] > best_val) { best_val = A[1][1]; best_i = 1; }
    if (A[2][2] > best_val) { best_val = A[2][2]; best_i = 2; }

    nw_out[0] = V[0][best_i];
    nw_out[1] = V[1][best_i];
    nw_out[2] = V[2][best_i];
    nm = ccmpc_norm3(nw_out);
    if (nm > 1.0e-12) {
        nw_out[0] /= nm;
        nw_out[1] /= nm;
        nw_out[2] /= nm;
    } else {
        nw_out[0] = 1.0;
        nw_out[1] = 0.0;
        nw_out[2] = 0.0;
    }
}

static void build_body_fov_normals(double n_b[5][3]) {
    double tan_h = tan(0.5 * CCMPC_HFOV_DEG * (CCMPC_PI / 180.0));
    double tan_v = tan(0.5 * CCMPC_VFOV_DEG * (CCMPC_PI / 180.0));
    int f;

    n_b[0][0] = -tan_h; n_b[0][1] =  1.0; n_b[0][2] =  0.0;
    n_b[1][0] = -tan_h; n_b[1][1] = -1.0; n_b[1][2] =  0.0;
    n_b[2][0] = -tan_v; n_b[2][1] =  0.0; n_b[2][2] =  1.0;
    n_b[3][0] = -tan_v; n_b[3][1] =  0.0; n_b[3][2] = -1.0;
    n_b[4][0] =  1.0;   n_b[4][1] =  0.0; n_b[4][2] =  0.0;

    for (f = 0; f < 5; ++f) {
        double nm = ccmpc_norm3(n_b[f]);
        if (nm > 1.0e-12) {
            n_b[f][0] /= nm;
            n_b[f][1] /= nm;
            n_b[f][2] /= nm;
        }
    }
}

void horizon_predict_and_project(
    const CcmpcObsBelief beliefs[CCMPC_MAX_TRACKS],
    int n_beliefs,
    const double x_hat[CCMPC_NX],
    const double P_veh[CCMPC_NE * CCMPC_NE],
    const double seed_states[CCMPC_STEPS][CCMPC_NX],
    const int prev_slot_ids[CCMPC_K_SLOTS],
    CcmpcHorizonContext *ctx
) {
    double dt = CCMPC_MPC_DT;
    double dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt;
    double n_b[5][3];
    double min_dw_arr[CCMPC_MAX_TRACKS];
    int obs_is_dyn[CCMPC_N_OBS];
    int chosen[CCMPC_K_SLOTS], chosen_used[CCMPC_MAX_TRACKS];
    int slot_assign[CCMPC_K_SLOTS], assigned_m[CCMPC_MAX_TRACKS];
    int n_chosen = 0;
    int m, k, r, c, j, s, f;

    if (n_beliefs < 0) n_beliefs = 0;
    if (n_beliefs > CCMPC_MAX_TRACKS) n_beliefs = CCMPC_MAX_TRACKS;

    memcpy(ctx->seed_states, seed_states, sizeof(ctx->seed_states));
    env_get_obs_specs(ctx->obs_sz_scratch, ctx->obs_yaw_scratch);
    env_get_obs_is_dynamic(obs_is_dyn);

    /* 1. Vehicle 20-step Error-State Covariance Propagation along seed_states */
    {
        double Pc12[144], Q12[144], F12[144], FP12[144], FPF12[144];
        double Ivec[3], Dvec[3];
        Ivec[0] = CCMPC_IXX; Ivec[1] = CCMPC_IYY; Ivec[2] = CCMPC_IZZ;
        Dvec[0] = CCMPC_D_ANG_X; Dvec[1] = CCMPC_D_ANG_Y; Dvec[2] = CCMPC_D_ANG_Z;

        memset(Q12, 0, sizeof(Q12));
        for (r = 0; r < 3; ++r) {
            Q12[r*12 + r]           = (0.35*0.35) * dt4 / 4.0;
            Q12[r*12 + (3+r)]       = (0.35*0.35) * dt3 / 2.0;
            Q12[(3+r)*12 + r]       = (0.35*0.35) * dt3 / 2.0;
            Q12[(3+r)*12 + (3+r)]   = (0.35*0.35) * dt2;
            Q12[(6+r)*12 + (6+r)]   = (0.60*0.60) * dt4 / 4.0;
            Q12[(6+r)*12 + (9+r)]   = (0.60*0.60) * dt3 / 2.0;
            Q12[(9+r)*12 + (6+r)]   = (0.60*0.60) * dt3 / 2.0;
            Q12[(9+r)*12 + (9+r)]   = (0.60*0.60) * dt2;
        }
        for (r = 0; r < 12; ++r) {
            for (c = 0; c < 12; ++c) {
                Pc12[r*12 + c] = 0.5 * (P_veh[r*12 + c] + P_veh[c*12 + r]) + (r == c ? 1.0e-12 : 0.0);
            }
        }

        for (k = 0; k < CCMPC_STEPS; ++k) {
            double R[9], om[3], Iom[3], sk[9], skI[9];
            for (r = 0; r < 3; ++r) {
                for (c = 0; c < 3; ++c) ctx->P_veh_pos[k][r*3 + c] = Pc12[r*12 + c];
            }
            if (k == CCMPC_STEPS - 1) break;

            ccmpc_quat_to_rot(&ctx->seed_states[k][6], R);
            om[0] = ctx->seed_states[k][10];
            om[1] = ctx->seed_states[k][11];
            om[2] = ctx->seed_states[k][12];
            Iom[0] = Ivec[0]*om[0]; Iom[1] = Ivec[1]*om[1]; Iom[2] = Ivec[2]*om[2];

            sk[0] =  0.0;   sk[1] = -om[2]; sk[2] =  om[1];
            sk[3] =  om[2]; sk[4] =  0.0;   sk[5] = -om[0];
            sk[6] = -om[1]; sk[7] =  om[0]; sk[8] =  0.0;

            skI[0] =  0.0;    skI[1] = -Iom[2]; skI[2] =  Iom[1];
            skI[3] =  Iom[2]; skI[4] =  0.0;    skI[5] = -Iom[0];
            skI[6] = -Iom[1]; skI[7] =  Iom[0]; skI[8] =  0.0;

            memset(F12, 0, sizeof(F12));
            for (r = 0; r < 12; ++r) F12[r*12 + r] = 1.0;
            for (r = 0; r < 3; ++r) {
                F12[r*12 + (3 + r)]     += dt;
                F12[(3 + r)*12 + (3+r)] += -dt * CCMPC_D_LIN;
                F12[(3 + r)*12 + 6]     += dt * (-CCMPC_G * R[r*3 + 1]);
                F12[(3 + r)*12 + 7]     += dt * ( CCMPC_G * R[r*3 + 0]);
                F12[(6 + r)*12 + (9+r)] += dt;
            }
            for (r = 0; r < 3; ++r) {
                for (c = 0; c < 3; ++c) {
                    F12[(6 + r)*12 + (6 + c)] += -dt * sk[r*3 + c];
                    F12[(9 + r)*12 + (9 + c)] += dt * (skI[r*3 + c] - sk[r*3 + c]*Ivec[c] - (r==c ? Dvec[r] : 0.0)) / Ivec[r];
                }
            }
            for (r = 0; r < 12; ++r) {
                for (c = 0; c < 12; ++c) {
                    double sum = 0.0;
                    for (j = 0; j < 12; ++j) sum += F12[r*12 + j] * Pc12[j*12 + c];
                    FP12[r*12 + c] = sum;
                }
            }
            for (r = 0; r < 12; ++r) {
                for (c = 0; c < 12; ++c) {
                    double sum = 0.0;
                    for (j = 0; j < 12; ++j) sum += FP12[r*12 + j] * F12[c*12 + j];
                    FPF12[r*12 + c] = sum + Q12[r*12 + c];
                }
            }
            for (r = 0; r < 12; ++r) {
                for (c = 0; c < 12; ++c) {
                    Pc12[r*12 + c] = 0.5 * (FPF12[r*12 + c] + FPF12[c*12 + r]) + (r == c ? 1.0e-12 : 0.0);
                }
            }
        }
    }
    (void)x_hat;

    /* 2. Build yaw-aware whitened factors & mean predictions for all beliefs */
    for (m = 0; m < n_beliefs; ++m) {
        double v[3], vn, yaw_i, cy, sy, d0, d1, d2;
        int obs_idx;
        v[0] = beliefs[m].mean6[3];
        v[1] = beliefs[m].mean6[4];
        v[2] = beliefs[m].mean6[5];
        vn = ccmpc_norm3(v);
        if (vn > 3.5) {
            double sc = 3.5 / vn;
            v[0] *= sc; v[1] *= sc; v[2] *= sc;
        }
        for (j = 0; j < 3; ++j) {
            double rad = beliefs[m].semi_axes[j] + CCMPC_INFLATION_M;
            ctx->all_s_diag[m][j] = 1.0 / (rad > 1.0e-6 ? rad : 1.0e-6);
        }
        obs_idx = beliefs[m].track_id - 1;
        yaw_i = (obs_idx >= 0 && obs_idx < CCMPC_N_OBS) ? ctx->obs_yaw_scratch[obs_idx] : 0.0;
        cy = cos(yaw_i);
        sy = sin(yaw_i);
        d0 = ctx->all_s_diag[m][0];
        d1 = ctx->all_s_diag[m][1];
        d2 = ctx->all_s_diag[m][2];
        ctx->all_s_mat[m][0] = d0 * cy * cy + d1 * sy * sy;
        ctx->all_s_mat[m][1] = (d0 - d1) * cy * sy;
        ctx->all_s_mat[m][2] = 0.0;
        ctx->all_s_mat[m][3] = ctx->all_s_mat[m][1];
        ctx->all_s_mat[m][4] = d0 * sy * sy + d1 * cy * cy;
        ctx->all_s_mat[m][5] = 0.0;
        ctx->all_s_mat[m][6] = 0.0;
        ctx->all_s_mat[m][7] = 0.0;
        ctx->all_s_mat[m][8] = d2;

        if (beliefs[m].use_harmonic) {
            double xh[3][4];
            for (j = 0; j < 3; ++j) {
                int q;
                for (q = 0; q < 4; ++q) xh[j][q] = beliefs[m].harm_state[j][q];
            }
            for (k = 0; k < CCMPC_STEPS; ++k) {
                for (j = 0; j < 3; ++j) {
                    ctx->all_means[m][k][j] = xh[j][0];
                }
                if (k < CCMPC_STEPS - 1) {
                    for (j = 0; j < 3; ++j) {
                        double xn[4], Ftmp[16];
                        int q;
                        horizon_harm_step_and_jac(xh[j], dt, xn, Ftmp);
                        (void)Ftmp;
                        xn[1] = ccmpc_clamp(xn[1], -3.5, 3.5);
                        for (q = 0; q < 4; ++q) xh[j][q] = xn[q];
                    }
                }
            }
        } else if (beliefs[m].use_singer) {
            double F3[9], Q3u[9];
            double pk[3], vk[3], ak[3];
            horizon_singer_fq_unit(dt, HORIZON_SINGER_TAU_A, F3, Q3u);
            (void)Q3u;
            for (j = 0; j < 3; ++j) {
                pk[j] = beliefs[m].mean6[j];
                vk[j] = v[j];
                ak[j] = beliefs[m].acc[j];
            }
            for (k = 0; k < CCMPC_STEPS; ++k) {
                for (j = 0; j < 3; ++j) {
                    ctx->all_means[m][k][j] = pk[j];
                }
                if (k < CCMPC_STEPS - 1) {
                    for (j = 0; j < 3; ++j) {
                        double pn = F3[0]*pk[j] + F3[1]*vk[j] + F3[2]*ak[j];
                        double vn_j = F3[3]*pk[j] + F3[4]*vk[j] + F3[5]*ak[j];
                        double an = F3[6]*pk[j] + F3[7]*vk[j] + F3[8]*ak[j];
                        pk[j] = pn;
                        vk[j] = ccmpc_clamp(vn_j, -3.5, 3.5);
                        ak[j] = an;
                    }
                }
            }
        } else {
            for (k = 0; k < CCMPC_STEPS; ++k) {
                double tk = (double)k * dt;
                for (j = 0; j < 3; ++j) {
                    ctx->all_means[m][k][j] = beliefs[m].mean6[j] + tk * v[j];
                }
            }
        }
    }

    /* 3. 3-Tier Top-K Selection (K=10) with track-ID hysteresis & slot pinning */
    for (m = 0; m < n_beliefs; ++m) {
        int in_prev = 0;
        double hyst, md = 1.0e9;
        const double *Sm = ctx->all_s_mat[m];
        for (s = 0; s < CCMPC_K_SLOTS; ++s) {
            if (prev_slot_ids[s] >= 0 && prev_slot_ids[s] == beliefs[m].track_id) {
                in_prev = 1;
                break;
            }
        }
        hyst = in_prev ? (-CCMPC_SLOT_HYST) : 0.0;
        for (k = 1; k < CCMPC_STEPS; ++k) {
            double dx0 = ctx->seed_states[k][0] - ctx->all_means[m][k][0];
            double dx1 = ctx->seed_states[k][1] - ctx->all_means[m][k][1];
            double dx2 = ctx->seed_states[k][2] - ctx->all_means[m][k][2];
            double y0 = Sm[0]*dx0 + Sm[1]*dx1 + Sm[2]*dx2;
            double y1 = Sm[3]*dx0 + Sm[4]*dx1 + Sm[5]*dx2;
            double y2 = Sm[6]*dx0 + Sm[7]*dx1 + Sm[8]*dx2;
            double dw = sqrt(y0*y0 + y1*y1 + y2*y2) + hyst;
            ctx->dw_mat[m][k - 1] = dw;
            if (dw < md) md = dw;
        }
        min_dw_arr[m] = md;
        chosen_used[m] = 0;
        assigned_m[m] = 0;
    }
    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
        chosen[s] = -1;
        slot_assign[s] = -1;
    }

    if (n_beliefs <= CCMPC_K_SLOTS) {
        for (m = 0; m < n_beliefs; ++m) {
            chosen[n_chosen++] = m;
            chosen_used[m] = 1;
        }
    } else {
        int near_lim = (CCMPC_HORIZON < 8) ? CCMPC_HORIZON : 8;
        /* Tier 1: Trajectory spine sweep (closest track at each step k=1..N) */
        for (k = 0; k < CCMPC_HORIZON && n_chosen < CCMPC_K_SLOTS; ++k) {
            int best_m = -1;
            double best_dw = 1.0e18;
            for (m = 0; m < n_beliefs; ++m) {
                if (ctx->dw_mat[m][k] < best_dw) {
                    best_dw = ctx->dw_mat[m][k];
                    best_m = m;
                }
            }
            if (best_m >= 0 && !chosen_used[best_m]) {
                chosen[n_chosen++] = best_m;
                chosen_used[best_m] = 1;
            }
        }
        /* Tier 2: Secondary clusters within immediate threat range (near_dw <= 1.75) */
        while (n_chosen < CCMPC_K_SLOTS) {
            int best_m = -1;
            double best_near = 1.75;
            for (m = 0; m < n_beliefs; ++m) {
                double ndw = 1.0e9;
                if (chosen_used[m]) continue;
                for (k = 0; k < near_lim; ++k) {
                    if (ctx->dw_mat[m][k] < ndw) ndw = ctx->dw_mat[m][k];
                }
                if (ndw <= best_near) {
                    best_near = ndw;
                    best_m = m;
                }
            }
            if (best_m < 0) break;
            chosen[n_chosen++] = best_m;
            chosen_used[best_m] = 1;
        }
        /* Tier 3: Global min_dw fill */
        while (n_chosen < CCMPC_K_SLOTS) {
            int best_m = -1;
            double best_md = 1.0e18;
            for (m = 0; m < n_beliefs; ++m) {
                if (!chosen_used[m] && min_dw_arr[m] < best_md) {
                    best_md = min_dw_arr[m];
                    best_m = m;
                }
            }
            if (best_m < 0) break;
            chosen[n_chosen++] = best_m;
            chosen_used[best_m] = 1;
        }
    }

    /* Slot pinning by track_id */
    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
        int pid = prev_slot_ids[s];
        if (pid < 0) continue;
        for (j = 0; j < n_chosen; ++j) {
            int m_idx = chosen[j];
            if (!assigned_m[m_idx] && beliefs[m_idx].track_id == pid) {
                slot_assign[s] = m_idx;
                assigned_m[m_idx] = 1;
                break;
            }
        }
    }
    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
        if (slot_assign[s] >= 0) continue;
        for (j = 0; j < n_chosen; ++j) {
            int m_idx = chosen[j];
            if (!assigned_m[m_idx]) {
                slot_assign[s] = m_idx;
                assigned_m[m_idx] = 1;
                break;
            }
        }
    }

    /* 4. Propagate anisotropic obstacle covariance & whitened collision sigma (Eq. 12-14) */
    ctx->n_slots_used = 0;
    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
        int m_idx = slot_assign[s];
        double Po[36], F6[36], Q6[36], FP[36];
        double v_spd, sigma_base = 0.60;

        if (m_idx < 0) {
            ctx->slot_active[s] = 0;
            ctx->slot_track_id[s] = -1;
            ctx->slot_yaw_rad[s] = 0.0;
            for (j = 0; j < 3; ++j) {
                ctx->slot_vel[s][j] = 0.0;
                ctx->slot_semi_axes[s][j] = 0.25;
                ctx->slot_s_diag[s][j] = 1.0;
            }
            for (j = 0; j < 9; ++j) ctx->slot_s_mat[s][j] = (j == 0 || j == 4 || j == 8) ? 1.0 : 0.0;
            for (k = 0; k < CCMPC_STEPS; ++k) {
                ctx->slot_pred[s][k][0] = 1000.0;
                ctx->slot_pred[s][k][1] = 1000.0 + 10.0 * (double)s;
                ctx->slot_pred[s][k][2] = 1000.0;
                ctx->slot_sigma_w[k][s] = 0.0;
            }
            continue;
        }

        ctx->slot_active[s] = 1;
        ctx->slot_track_id[s] = beliefs[m_idx].track_id;
        {
            int obs_idx = beliefs[m_idx].track_id - 1;
            ctx->slot_yaw_rad[s] = (obs_idx >= 0 && obs_idx < CCMPC_N_OBS) ? ctx->obs_yaw_scratch[obs_idx] : 0.0;
        }
        ctx->n_slots_used++;
        for (j = 0; j < 3; ++j) {
            ctx->slot_vel[s][j] = beliefs[m_idx].mean6[3 + j];
            ctx->slot_semi_axes[s][j] = beliefs[m_idx].semi_axes[j];
            ctx->slot_s_diag[s][j] = ctx->all_s_diag[m_idx][j];
        }
        for (j = 0; j < 9; ++j) {
            ctx->slot_s_mat[s][j] = ctx->all_s_mat[m_idx][j];
        }
        for (r = 0; r < 6; ++r) {
            for (c = 0; c < 6; ++c) {
                Po[r*6 + c] = 0.5 * (beliefs[m_idx].cov6[r*6 + c] + beliefs[m_idx].cov6[c*6 + r])
                            + (r == c ? 1.0e-12 : 0.0);
            }
        }

        /* Constant-velocity F6 and anisotropic Q6 along motion direction */
        memset(F6, 0, sizeof(F6));
        memset(Q6, 0, sizeof(Q6));
        for (r = 0; r < 6; ++r) F6[r*6 + r] = 1.0;
        for (r = 0; r < 3; ++r) F6[r*6 + (3 + r)] = dt;

        v_spd = ccmpc_norm3(ctx->slot_vel[s]);
        {
            int obs_idx = beliefs[m_idx].track_id - 1;
            int is_dyn = (obs_idx >= 0 && obs_idx < CCMPC_N_OBS) ? obs_is_dyn[obs_idx] : (v_spd > 0.18);
            if (!is_dyn) {
                double v_q = 0.10 * 0.10;
                for (r = 0; r < 3; ++r) {
                    Q6[r*6 + r]           = v_q * dt4 / 4.0;
                    Q6[r*6 + (3 + r)]     = v_q * dt3 / 2.0;
                    Q6[(3 + r)*6 + r]     = v_q * dt3 / 2.0;
                    Q6[(3 + r)*6 + (3+r)] = v_q * dt2;
                }
            } else if (v_spd <= 0.18) {
                double v_q = sigma_base * sigma_base;
                for (r = 0; r < 3; ++r) {
                    Q6[r*6 + r]           = v_q * dt4 / 4.0;
                    Q6[r*6 + (3 + r)]     = v_q * dt3 / 2.0;
                    Q6[(3 + r)*6 + r]     = v_q * dt3 / 2.0;
                    Q6[(3 + r)*6 + (3+r)] = v_q * dt2;
                }
            } else {
                double alpha_a = ccmpc_clamp((v_spd - 0.18) / 0.32, 0.0, 1.0);
                double boost = 0.75 * v_spd;
                double sigma_along, sig0_2, d_sig2;
                double uv[3], Sa[9];
                if (boost > 3.5) boost = 3.5;
                sigma_along = sigma_base + alpha_a * boost;
                sig0_2 = sigma_base * sigma_base;
                d_sig2 = sigma_along * sigma_along - sig0_2;
                uv[0] = ctx->slot_vel[s][0] / v_spd;
                uv[1] = ctx->slot_vel[s][1] / v_spd;
                uv[2] = ctx->slot_vel[s][2] / v_spd;
                for (r = 0; r < 3; ++r) {
                    for (c = 0; c < 3; ++c) {
                        Sa[r*3 + c] = (r == c ? sig0_2 : 0.0) + d_sig2 * uv[r] * uv[c];
                        Q6[r*6 + c]             = Sa[r*3 + c] * (dt4 / 4.0);
                        Q6[r*6 + (3 + c)]       = Sa[r*3 + c] * (dt3 / 2.0);
                        Q6[(3 + r)*6 + c]       = Sa[r*3 + c] * (dt3 / 2.0);
                        Q6[(3 + r)*6 + (3 + c)] = Sa[r*3 + c] * dt2;
                    }
                }
            }
        }

        {
            int use_singer_slot = beliefs[m_idx].use_singer;
            int use_harm_slot = beliefs[m_idx].use_harmonic;
            double F3s[9], Q3us[9], P3s[3][9], sig_a2_s[3];
            double xh_s[3][4], P4s[3][16], Q4s[16];
            if (use_harm_slot) {
                int ax_i;
                double qa2 = HORIZON_HARM_Q_ACC * HORIZON_HARM_Q_ACC;
                memset(Q4s, 0, sizeof(Q4s));
                Q4s[0]  = qa2 * dt4 * 0.25;
                Q4s[1]  = qa2 * dt3 * 0.5;
                Q4s[4]  = qa2 * dt3 * 0.5;
                Q4s[5]  = qa2 * dt2;
                Q4s[10] = (HORIZON_HARM_Q_C * HORIZON_HARM_Q_C) * dt;
                Q4s[15] = (HORIZON_HARM_Q_W2 * HORIZON_HARM_Q_W2) * dt;
                for (ax_i = 0; ax_i < 3; ++ax_i) {
                    for (j = 0; j < 4; ++j) xh_s[ax_i][j] = beliefs[m_idx].harm_state[ax_i][j];
                    for (j = 0; j < 16; ++j) P4s[ax_i][j] = beliefs[m_idx].harm_cov[ax_i][j];
                }
            } else if (use_singer_slot) {
                int ax_i;
                horizon_singer_fq_unit(dt, HORIZON_SINGER_TAU_A, F3s, Q3us);
                for (ax_i = 0; ax_i < 3; ++ax_i) {
                    double sa = beliefs[m_idx].singer_sig_a[ax_i];
                    sig_a2_s[ax_i] = sa * sa;
                    for (j = 0; j < 9; ++j) {
                        P3s[ax_i][j] = beliefs[m_idx].cov3_ax[ax_i][j];
                    }
                }
            }

        for (k = 0; k < CCMPC_STEPS; ++k) {
            const double *S = ctx->slot_s_mat[s];
            double dx[3], yk[3], ynorm, nw[3], zv[3], sig_w2 = 0.0;
            double P_rel[3][3];
            for (j = 0; j < 3; ++j) {
                ctx->slot_pred[s][k][j] = ctx->all_means[m_idx][k][j];
                dx[j] = ctx->seed_states[k][j] - ctx->slot_pred[s][k][j];
            }
            yk[0] = S[0]*dx[0] + S[1]*dx[1] + S[2]*dx[2];
            yk[1] = S[3]*dx[0] + S[4]*dx[1] + S[5]*dx[2];
            yk[2] = S[6]*dx[0] + S[7]*dx[1] + S[8]*dx[2];
            if (use_harm_slot) {
                for (r = 0; r < 3; ++r) {
                    for (c = 0; c < 3; ++c) {
                        double po_rc = (r == c) ? P4s[r][0] : 0.0;
                        ctx->slot_Po_pos[k][s][r*3 + c] = po_rc;
                        P_rel[r][c] = 0.5 * (ctx->P_veh_pos[k][r*3 + c] + ctx->P_veh_pos[k][c*3 + r]) + po_rc;
                    }
                }
            } else if (use_singer_slot) {
                for (r = 0; r < 3; ++r) {
                    for (c = 0; c < 3; ++c) {
                        double po_rc = (r == c) ? P3s[r][0] : 0.0;
                        ctx->slot_Po_pos[k][s][r*3 + c] = po_rc;
                        P_rel[r][c] = 0.5 * (ctx->P_veh_pos[k][r*3 + c] + ctx->P_veh_pos[k][c*3 + r]) + po_rc;
                    }
                }
            } else {
                for (r = 0; r < 3; ++r) {
                    for (c = 0; c < 3; ++c) {
                        double po_rc = 0.5 * (Po[r*6 + c] + Po[c*6 + r]);
                        ctx->slot_Po_pos[k][s][r*3 + c] = po_rc;
                        P_rel[r][c] = 0.5 * (ctx->P_veh_pos[k][r*3 + c] + ctx->P_veh_pos[k][c*3 + r]) + po_rc;
                    }
                }
            }

            ynorm = ccmpc_norm3(yk);
            if (ynorm > 1.0e-8) {
                nw[0] = yk[0] / ynorm; nw[1] = yk[1] / ynorm; nw[2] = yk[2] / ynorm;
            } else {
                /* Largest eigenvector of C_w = S * P_rel * S */
                double SP[9], Cw[9];
                for (r = 0; r < 3; ++r) {
                    for (c = 0; c < 3; ++c) {
                        SP[r*3 + c] = S[r*3 + 0]*P_rel[0][c] + S[r*3 + 1]*P_rel[1][c] + S[r*3 + 2]*P_rel[2][c];
                    }
                }
                for (r = 0; r < 3; ++r) {
                    for (c = 0; c < 3; ++c) {
                        Cw[r*3 + c] = SP[r*3 + 0]*S[0*3 + c] + SP[r*3 + 1]*S[1*3 + c] + SP[r*3 + 2]*S[2*3 + c];
                    }
                }
                fallback_dir_3x3(Cw, nw);
            }

            /* Since S is symmetric: nw^T (S P_rel S) nw = (S nw)^T P_rel (S nw) */
            zv[0] = S[0]*nw[0] + S[1]*nw[1] + S[2]*nw[2];
            zv[1] = S[3]*nw[0] + S[4]*nw[1] + S[5]*nw[2];
            zv[2] = S[6]*nw[0] + S[7]*nw[1] + S[8]*nw[2];
            for (r = 0; r < 3; ++r) {
                for (c = 0; c < 3; ++c) {
                    sig_w2 += zv[r] * P_rel[r][c] * zv[c];
                }
            }
            ctx->slot_sigma_w[k][s] = sqrt(sig_w2 > 1.0e-12 ? sig_w2 : 1.0e-12);

            if (k == CCMPC_STEPS - 1) break;
            if (use_harm_slot) {
                int ax_i;
                for (ax_i = 0; ax_i < 3; ++ax_i) {
                    double xn[4], F4[16], FP4[16], Pn4[16];
                    int q;
                    horizon_harm_step_and_jac(xh_s[ax_i], dt, xn, F4);
                    xn[1] = ccmpc_clamp(xn[1], -3.5, 3.5);
                    for (q = 0; q < 4; ++q) xh_s[ax_i][q] = xn[q];
                    for (r = 0; r < 4; ++r) {
                        for (c = 0; c < 4; ++c) {
                            double sm = 0.0;
                            for (j = 0; j < 4; ++j) sm += F4[r*4 + j] * P4s[ax_i][j*4 + c];
                            FP4[r*4 + c] = sm;
                        }
                    }
                    for (r = 0; r < 4; ++r) {
                        for (c = 0; c < 4; ++c) {
                            double sm = 0.0;
                            for (j = 0; j < 4; ++j) sm += FP4[r*4 + j] * F4[c*4 + j];
                            Pn4[r*4 + c] = sm + Q4s[r*4 + c];
                        }
                    }
                    for (r = 0; r < 4; ++r) {
                        for (c = 0; c < 4; ++c) {
                            P4s[ax_i][r*4 + c] = 0.5 * (Pn4[r*4 + c] + Pn4[c*4 + r]);
                        }
                    }
                }
            } else if (use_singer_slot) {
                int ax_i;
                for (ax_i = 0; ax_i < 3; ++ax_i) {
                    double FP3[9], Pn3[9];
                    for (r = 0; r < 3; ++r) {
                        for (c = 0; c < 3; ++c) {
                            FP3[r*3 + c] = F3s[r*3 + 0]*P3s[ax_i][0*3 + c]
                                         + F3s[r*3 + 1]*P3s[ax_i][1*3 + c]
                                         + F3s[r*3 + 2]*P3s[ax_i][2*3 + c];
                        }
                    }
                    for (r = 0; r < 3; ++r) {
                        for (c = 0; c < 3; ++c) {
                            Pn3[r*3 + c] = FP3[r*3 + 0]*F3s[c*3 + 0]
                                         + FP3[r*3 + 1]*F3s[c*3 + 1]
                                         + FP3[r*3 + 2]*F3s[c*3 + 2]
                                         + sig_a2_s[ax_i] * Q3us[r*3 + c];
                        }
                    }
                    for (r = 0; r < 3; ++r) {
                        for (c = 0; c < 3; ++c) {
                            P3s[ax_i][r*3 + c] = 0.5 * (Pn3[r*3 + c] + Pn3[c*3 + r]);
                        }
                    }
                }
            } else {
                for (r = 0; r < 6; ++r) {
                    for (c = 0; c < 6; ++c) {
                        double sum = 0.0;
                        for (j = 0; j < 6; ++j) sum += F6[r*6 + j] * Po[j*6 + c];
                        FP[r*6 + c] = sum;
                    }
                }
                for (r = 0; r < 6; ++r) {
                    for (c = 0; c < 6; ++c) {
                        double sum = 0.0;
                        for (j = 0; j < 6; ++j) sum += FP[r*6 + j] * F6[c*6 + j];
                        Po[r*6 + c] = 0.5 * (sum + Q6[r*6 + c]) + 0.5 * (sum + Q6[c*6 + r]);
                    }
                }
            }
        }
        }
    }

    /* 5. Build 5-plane linearized FOV half-spaces around seed_states (Eq. 4, 23) */
    build_body_fov_normals(n_b);
    for (k = 0; k < CCMPC_HORIZON; ++k) {
        double R_wb[9];
        double rhs_loc[5];
        rhs_loc[0] = CCMPC_FOV_APEX_TOL;
        rhs_loc[1] = CCMPC_FOV_APEX_TOL;
        rhs_loc[2] = CCMPC_FOV_APEX_TOL;
        rhs_loc[3] = CCMPC_FOV_APEX_TOL;
        rhs_loc[4] = CCMPC_RANGE_MAX;
        ccmpc_quat_to_rot(&ctx->seed_states[k][6], R_wb);
        for (f = 0; f < 5; ++f) {
            double nw0 = R_wb[0]*n_b[f][0] + R_wb[1]*n_b[f][1] + R_wb[2]*n_b[f][2];
            double nw1 = R_wb[3]*n_b[f][0] + R_wb[4]*n_b[f][1] + R_wb[5]*n_b[f][2];
            double nw2 = R_wb[6]*n_b[f][0] + R_wb[7]*n_b[f][1] + R_wb[8]*n_b[f][2];
            ctx->fov_n[k][f][0] = nw0;
            ctx->fov_n[k][f][1] = nw1;
            ctx->fov_n[k][f][2] = nw2;
            ctx->fov_m[k][f] = nw0 * ctx->seed_states[k][0]
                             + nw1 * ctx->seed_states[k][1]
                             + nw2 * ctx->seed_states[k][2]
                             + rhs_loc[f];
        }
    }
}
