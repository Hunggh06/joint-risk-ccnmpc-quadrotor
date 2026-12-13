#include "joint_nmpc.h"
#include "env_corridor.h"
#include "quad_dynamics.h"
#include "ccmpc_api.h"
#include <math.h>
#include <string.h>

#define DP_LAYERS 10
#define DP_LANES  15

/* Signed surface separation from sphere of radius r_drone_margin to yaw-rotated ellipsoid */
static double ellip_surface_clearance(
    const double p[3],
    const double center[3],
    const double semi_axes[3],
    double yaw_rad,
    double r_drone_margin
) {
    double dx = p[0] - center[0];
    double dy = p[1] - center[1];
    double dz = p[2] - center[2];
    double cy = cos(yaw_rad);
    double sy = sin(yaw_rad);
    double lx =  cy * dx + sy * dy;
    double ly = -sy * dx + cy * dy;
    double lz = dz;
    double a0 = (semi_axes[0] > 1.0e-3) ? semi_axes[0] : 1.0e-3;
    double a1 = (semi_axes[1] > 1.0e-3) ? semi_axes[1] : 1.0e-3;
    double a2 = (semi_axes[2] > 1.0e-3) ? semi_axes[2] : 1.0e-3;
    double nx = lx / a0;
    double ny = ly / a1;
    double nz = lz / a2;
    double en = sqrt(nx*nx + ny*ny + nz*nz);
    double dist = sqrt(dx*dx + dy*dy + dz*dz);
    if (dist < 1.0e-12) {
        double m_ax = a0;
        if (a1 < m_ax) m_ax = a1;
        if (a2 < m_ax) m_ax = a2;
        return -m_ax - r_drone_margin;
    }
    if (en < 1.0e-12) {
        return -dist - r_drone_margin;
    }
    return dist - (dist / en) - r_drone_margin;
}

/* Signed surface clearance + outward unit normal for APF guidance */
static double ellip_surface_dist_and_normal(
    const double p[3],
    const double center[3],
    const double semi_axes[3],
    double yaw_rad,
    double r_drone_margin,
    double n_out[3]
) {
    double d_surf = ellip_surface_clearance(p, center, semi_axes, yaw_rad, r_drone_margin);
    double dx = p[0] - center[0];
    double dy = p[1] - center[1];
    double dz = p[2] - center[2];
    double cy = cos(yaw_rad);
    double sy = sin(yaw_rad);
    double lx =  cy * dx + sy * dy;
    double ly = -sy * dx + cy * dy;
    double lz = dz;
    double a0 = (semi_axes[0] > 1.0e-3) ? semi_axes[0] : 1.0e-3;
    double a1 = (semi_axes[1] > 1.0e-3) ? semi_axes[1] : 1.0e-3;
    double a2 = (semi_axes[2] > 1.0e-3) ? semi_axes[2] : 1.0e-3;
    double gxl = lx / (a0 * a0);
    double gyl = ly / (a1 * a1);
    double gzl = lz / (a2 * a2);
    double gx = cy * gxl - sy * gyl;
    double gy = sy * gxl + cy * gyl;
    double gz = gzl;
    double gn = sqrt(gx*gx + gy*gy + gz*gz);
    if (gn > 1.0e-9) {
        n_out[0] = gx / gn; n_out[1] = gy / gn; n_out[2] = gz / gn;
    } else {
        n_out[0] = 0.0; n_out[1] = -1.0; n_out[2] = 0.0;
    }
    return d_surf;
}

static void compute_whitened_dist(
    const double p[3],
    const double obs[3],
    const double S[9],
    double y_out[3],
    double *dw_out
) {
    double dx0 = p[0] - obs[0];
    double dx1 = p[1] - obs[1];
    double dx2 = p[2] - obs[2];
    double y0 = S[0]*dx0 + S[1]*dx1 + S[2]*dx2;
    double y1 = S[3]*dx0 + S[4]*dx1 + S[5]*dx2;
    double y2 = S[6]*dx0 + S[7]*dx1 + S[8]*dx2;
    y_out[0] = y0; y_out[1] = y1; y_out[2] = y2;
    *dw_out = sqrt(y0*y0 + y1*y1 + y2*y2 + CCMPC_DIST_SMOOTH_M2);
}

static double probe_free_slots(
    const double pp[3],
    const CcmpcHorizonContext *hctx,
    int k_idx,
    int self_s
) {
    double b[6], fs, d1, d2, d3;
    int s;
    env_get_corridor_bounds(b);
    fs = pp[0] - b[0];
    d1 = b[1] - pp[0];
    d2 = pp[2] - b[4];
    d3 = b[5] - pp[2];
    if (d1 < fs) fs = d1;
    if (d2 < fs) fs = d2;
    if (d3 < fs) fs = d3;

    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
        double ds;
        if (s == self_s || !hctx->slot_active[s]) continue;
        ds = ellip_surface_clearance(pp, hctx->slot_pred[s][k_idx], hctx->slot_semi_axes[s],
                                     hctx->slot_yaw_rad[s], CCMPC_INFLATION_M);
        if (ds < fs) fs = ds;
    }
    return fs;
}

static double dp_point_clearance(
    double px,
    double py,
    double pz,
    int k_idx,
    const CcmpcHorizonContext *hctx,
    const double b[6]
) {
    double p[3];
    double clr, wr;
    int s;

    p[0] = px; p[1] = py; p[2] = pz;
    clr = px - b[0];
    wr = b[1] - px;
    if (wr < clr) clr = wr;
    if (k_idx < 1) k_idx = 1;
    if (k_idx > CCMPC_HORIZON) k_idx = CCMPC_HORIZON;

    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
        int k_fwd = (k_idx + 6 <= CCMPC_HORIZON) ? (k_idx + 6) : CCMPC_HORIZON;
        const double *po0, *po, *po_f;
        double dj, yaw_s, vspd;
        if (!hctx->slot_active[s]) continue;
        po0 = hctx->slot_pred[s][0];
        po = hctx->slot_pred[s][k_idx];
        po_f = hctx->slot_pred[s][k_fwd];
        yaw_s = hctx->slot_yaw_rad[s];
        vspd = ccmpc_norm3(hctx->slot_vel[s]);
        if (fabs(py - po[1]) > 2.4 && fabs(py - po0[1]) > 2.4) continue;
        {
            double dp_r = (fabs(hctx->slot_vel[s][0]) > 0.35) ? 0.18 : 0.06;
            dj = ellip_surface_clearance(p, po, hctx->slot_semi_axes[s], yaw_s, dp_r);
            if (dj < clr) clr = dj;
            if (k_idx <= 12 || vspd < 0.70) {
                double dj0 = ellip_surface_clearance(p, po0, hctx->slot_semi_axes[s], yaw_s, dp_r);
                if (dj0 < clr) clr = dj0;
            }
            if (k_fwd > k_idx && (fabs(po_f[0] - po[0]) > 0.08 || fabs(po_f[2] - po[2]) > 0.08)) {
                double dj_f = ellip_surface_clearance(p, po_f, hctx->slot_semi_axes[s], yaw_s, dp_r);
                if (dj_f < clr) clr = dj_f;
            }
            /* Guard against sinusoidal turnaround for vertically oscillating obstacles */
            if (fabs(hctx->slot_vel[s][2]) > 0.15 || (hctx->slot_semi_axes[s][2] < 0.56 && vspd > 0.02)) {
                double p_mid[3];
                double dj_m;
                p_mid[0] = po0[0]; p_mid[1] = po0[1]; p_mid[2] = 1.35;
                dj_m = ellip_surface_clearance(p, p_mid, hctx->slot_semi_axes[s], yaw_s, 0.06);
                if (dj_m < clr) clr = dj_m;
            }
        }
    }
    return clr;
}

static double dp_segment_min_clearance(
    double x0, double y0, double z0,
    double x1, double y1, double z1,
    int k0, int k1,
    double s_start,
    const CcmpcHorizonContext *hctx,
    const double b[6]
) {
    double dx = x1 - x0;
    double dy = y1 - y0;
    double seg_len = sqrt(dx * dx + dy * dy);
    int n_samp = 1 + (int)(seg_len / 0.22);
    double min_c = 1.0e9;
    int s;

    if (n_samp < 1) n_samp = 1;
    if (n_samp > 12) n_samp = 12;

    for (s = 1; s <= n_samp; ++s) {
        double frac = s_start + (1.0 - s_start) * ((double)s / (double)n_samp);
        double px = x0 + frac * (x1 - x0);
        double py = y0 + frac * (y1 - y0);
        double pz = z0 + frac * (z1 - z0);
        int k_idx = k0 + (int)((double)(k1 - k0) * frac + 0.5);
        double c;
        if (k_idx < 1) k_idx = 1;
        if (k_idx > CCMPC_HORIZON) k_idx = CCMPC_HORIZON;
        c = dp_point_clearance(px, py, pz, k_idx, hctx, b);
        if (c < min_c) min_c = c;
    }
    return min_c;
}

static void compute_corridor_dp_subgoal(
    CcmpcNmpcState *st,
    const double x_hat[CCMPC_NX],
    const double p_start[3],
    const double pg_full[3],
    const CcmpcHorizonContext *hctx,
    const double b[6],
    double pg_out[3]
) {
    double r_req = CCMPC_INFLATION_M + 0.25;
    double r_pref = 0.88;
    double y_span, rem_y, clr_now, los_thresh;
    double dp_span, dp_dy, max_los_d;
    double z_band, short_y_end, z_los_start;
    double x_min_g, x_max_g;
    double x_grid[DP_LANES], y_grid[DP_LAYERS], z_grid[DP_LAYERS];
    int k_grid[DP_LAYERS];
    double nc[DP_LAYERS][DP_LANES];
    double dp[DP_LAYERS][DP_LANES];
    int par[DP_LAYERS][DP_LANES];
    double x_path[DP_LAYERS];
    int best_m, cur_m, chosen_l, has_short_ahead;
    int s, l, m, mp;

    dp_span = (CCMPC_RANGE_MAX > 1.2) ? (CCMPC_RANGE_MAX - 0.15) : 1.05;
    dp_dy = dp_span / (double)(DP_LAYERS - 2);
    max_los_d = 0.80 * CCMPC_RANGE_MAX;

    y_span = pg_full[1] - p_start[1];
    if (y_span < 1.0e-6) y_span = 1.0e-6;
    rem_y = pg_full[1] - x_hat[1];
    clr_now = dp_point_clearance(x_hat[0], x_hat[1], x_hat[2], 1, hctx, b);
    los_thresh = (clr_now - 0.02 < 0.48) ? ccmpc_clamp(clr_now - 0.02, 0.30, 0.48) : 0.48;

    /* Online 3D over/under check for low/high horizontal bars using ONLY OCBE estimates */
    has_short_ahead = 0;
    short_y_end = -1.0e9;
    z_band = p_start[2] + (pg_full[2] - p_start[2]) * ccmpc_clamp((x_hat[1] - p_start[1]) / y_span, 0.0, 1.0);
    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
        const double *po0, *po_mid;
        double dy_obs, vfov_half;
        int fits_in_vfov, keep_latched;
        if (!hctx->slot_active[s]) continue;
        po0 = hctx->slot_pred[s][1];
        po_mid = hctx->slot_pred[s][12];
        dy_obs = po0[1] - x_hat[1];
        vfov_half = tan(0.5 * CCMPC_VFOV_DEG * (CCMPC_PI / 180.0)) * ((dy_obs > 0.4) ? dy_obs : 0.4);
        fits_in_vfov = ((dy_obs >= 1.15) &&
            (fabs(po0[2] - x_hat[2]) + hctx->slot_semi_axes[s][2] < 0.90 * vfov_half))
            || (fabs(hctx->slot_vel[s][2]) > 0.35);
        keep_latched = (st->z_mode != 0) && (dy_obs >= -0.45) && (dy_obs < 1.25);
        if (hctx->slot_semi_axes[s][2] < 0.56 && (fits_in_vfov || keep_latched) &&
            dy_obs >= -0.45 && dy_obs <= (CCMPC_RANGE_MAX - 0.20) &&
            fabs(po0[0] - x_hat[0]) < hctx->slot_semi_axes[s][0] + 0.65) {
            double z_mid_corr = 0.5 * (b[4] + b[5]);
            has_short_ahead = 1;
            short_y_end = po0[1] + 0.55;
            if (st->z_mode == 0) {
                st->z_mode = (po_mid[2] <= z_mid_corr) ? 1 : -1;
            } else if (dy_obs > 1.25) {
                double z_cur = (st->z_mode > 0) ? (b[5] - 0.65) : (b[4] + 0.65);
                if (fabs(z_cur - po_mid[2]) < 0.50) {
                    st->z_mode = (po_mid[2] <= z_mid_corr) ? 1 : -1;
                }
            }
            z_band = (st->z_mode > 0) ? (b[5] - 0.65) : (b[4] + 0.65);
            break;
        }
    }
    if (!has_short_ahead) {
        st->z_mode = 0;
    }

    if (rem_y <= max_los_d) {
        double c_goal = dp_segment_min_clearance(
            x_hat[0], x_hat[1], x_hat[2],
            pg_full[0], pg_full[1], pg_full[2],
            1, CCMPC_HORIZON, 0.15, hctx, b
        );
        if (c_goal >= los_thresh) {
            pg_out[0] = pg_full[0];
            pg_out[1] = pg_full[1];
            pg_out[2] = pg_full[2];
            st->prev_lane_x = pg_full[0];
            st->has_lane_x = 1;
            return;
        }
    }

    x_min_g = b[0] + 0.56;
    x_max_g = b[1] - 0.56;
    for (m = 0; m < DP_LANES; ++m) {
        x_grid[m] = x_min_g + (x_max_g - x_min_g) * ((double)m / (double)(DP_LANES - 1));
    }

    y_grid[0] = x_hat[1];
    y_grid[1] = (x_hat[1] < pg_full[1]) ? x_hat[1] : pg_full[1];
    for (l = 2; l < DP_LAYERS; ++l) {
        double yv = x_hat[1] + (double)(l - 1) * dp_dy;
        if (yv > pg_full[1]) yv = pg_full[1];
        y_grid[l] = yv;
    }

    for (l = 1; l < DP_LAYERS; ++l) {
        double fy = ccmpc_clamp((y_grid[l] - p_start[1]) / y_span, 0.0, 1.0);
        double z_nom_l = p_start[2] + (pg_full[2] - p_start[2]) * fy;
        int kk = (int)((y_grid[l] - x_hat[1]) / (1.20 * CCMPC_MPC_DT) + 0.5);
        z_grid[l] = (has_short_ahead && y_grid[l] <= short_y_end) ? z_band : z_nom_l;
        if (kk < 1) kk = 1;
        if (kk > CCMPC_HORIZON) kk = CCMPC_HORIZON;
        k_grid[l] = kk;
    }

    for (l = 1; l < DP_LAYERS; ++l) {
        for (m = 0; m < DP_LANES; ++m) {
            double c = dp_point_clearance(x_grid[m], y_grid[l], z_grid[l], k_grid[l], hctx, b);
            double cost = 0.0;
            double dx_c = x_grid[m] - pg_full[0];
            if (c < r_req) {
                double d = r_req - c;
                cost = 500.0 + 2000.0 * d * d;
            } else if (c < r_pref) {
                double d = r_pref - c;
                cost = 20.0 * d * d;
            }
            cost += 0.12 * dx_c * dx_c;
            if (l == DP_LAYERS - 1 && rem_y <= dp_span + 0.1) {
                cost += 6.0 * dx_c * dx_c;
            }
            if (l == 5 && st->has_lane_x) {
                double dx_h = x_grid[m] - st->prev_lane_x;
                cost += 5.5 * dx_h * dx_h;
            }
            nc[l][m] = cost;
        }
    }

    for (m = 0; m < DP_LANES; ++m) {
        double dx = x_grid[m] - x_hat[0];
        double c_seg;
        double epen;
        if (fabs(dx) > 0.15) {
            c_seg = dp_segment_min_clearance(
                x_hat[0], x_hat[1], z_grid[1],
                x_grid[m], y_grid[1], z_grid[1],
                1, 1, 0.15, hctx, b
            );
        } else {
            c_seg = dp_point_clearance(x_grid[m], y_grid[1], z_grid[1], 1, hctx, b);
        }
        epen = 0.7 * dx * dx;
        if (c_seg < r_req) {
            double d = r_req - c_seg;
            epen += 500.0 + 2000.0 * d * d;
        }
        dp[1][m] = epen + nc[1][m];
        par[1][m] = m;
    }

    for (l = 2; l < DP_LAYERS; ++l) {
        for (m = 0; m < DP_LANES; ++m) {
            int mp_lo = (m - 4 > 0) ? (m - 4) : 0;
            int mp_hi = (m + 4 < DP_LANES - 1) ? (m + 4) : (DP_LANES - 1);
            dp[l][m] = 1.0e18;
            par[l][m] = m;
            for (mp = mp_lo; mp <= mp_hi; ++mp) {
                double dx = x_grid[m] - x_grid[mp];
                double c_seg = dp_segment_min_clearance(
                    x_grid[mp], y_grid[l - 1], z_grid[l - 1],
                    x_grid[m], y_grid[l], z_grid[l],
                    k_grid[l - 1], k_grid[l], 0.0, hctx, b
                );
                double epen = 0.7 * dx * dx;
                double cand;
                if (c_seg < r_req) {
                    double d = r_req - c_seg;
                    epen += 500.0 + 2000.0 * d * d;
                } else if (c_seg < r_pref) {
                    double d = r_pref - c_seg;
                    epen += 4.0 * d * d;
                }
                cand = dp[l - 1][mp] + epen + nc[l][m];
                if (cand < dp[l][m]) {
                    dp[l][m] = cand;
                    par[l][m] = mp;
                }
            }
        }
    }

    best_m = 0;
    for (m = 1; m < DP_LANES; ++m) {
        if (dp[DP_LAYERS - 1][m] < dp[DP_LAYERS - 1][best_m]) best_m = m;
    }
    cur_m = best_m;
    for (l = DP_LAYERS - 1; l >= 1; --l) {
        x_path[l] = x_grid[cur_m];
        cur_m = par[l][cur_m];
    }

    chosen_l = 1;
    z_los_start = (has_short_ahead && fabs(x_hat[2] - z_band) > 0.35) ? z_band : x_hat[2];
    for (l = DP_LAYERS - 2; l >= 1; --l) {
        double dxl = x_path[l] - x_hat[0];
        double dyl = y_grid[l] - x_hat[1];
        double dist2 = sqrt(dxl * dxl + dyl * dyl);
        double c_los;
        if (l > 1 && dist2 > max_los_d) continue;
        c_los = dp_segment_min_clearance(
            x_hat[0], x_hat[1], z_los_start,
            x_path[l], y_grid[l], z_grid[l],
            1, k_grid[l], 0.15, hctx, b
        );
        if (c_los >= los_thresh) {
            chosen_l = l;
            break;
        }
    }
    if (chosen_l == 1) {
        double x_tgt = x_path[4];
        double y_esc = (x_hat[1] + 0.25 < pg_full[1]) ? (x_hat[1] + 0.25) : pg_full[1];
        if (fabs(x_tgt - x_hat[0]) < 0.35) x_tgt = x_path[5];
        pg_out[0] = ccmpc_clamp(x_tgt, x_min_g, x_max_g);
        pg_out[1] = y_esc;
        pg_out[2] = z_grid[1];
    } else {
        pg_out[0] = x_path[chosen_l];
        pg_out[1] = y_grid[chosen_l];
        pg_out[2] = z_grid[chosen_l];
    }
    st->prev_lane_x = x_path[5];
    st->has_lane_x = 1;
}

/* Smooth lookahead d_look yaw steering (Eq. 24) with corridor cone guard */
static double compute_d_look_yaw_ref(
    double px, double py,
    double vx, double vy,
    const double pg[3],
    const double g_full[3],
    double yaw_goal
) {
    double dx_f = g_full[0] - px;
    double dy_f = g_full[1] - py;
    double dist_f = sqrt(dx_f * dx_f + dy_f * dy_f);

    if (dist_f <= 0.45) return yaw_goal;

    {
        double dx_p = pg[0] - px;
        double dy_p = pg[1] - py;
        double dist_p = sqrt(dx_p * dx_p + dy_p * dy_p);
        double ug[2], uv[2], vnorm, v_prog, w_vel, dlx, dly, yr;
        if (dist_p > 0.35) {
            if (dy_p < 0.20) dy_p = 0.20;
            ug[0] = dx_p / sqrt(dx_p*dx_p + dy_p*dy_p);
            ug[1] = dy_p / sqrt(dx_p*dx_p + dy_p*dy_p);
        } else {
            if (dy_f < 0.20) dy_f = 0.20;
            ug[0] = dx_f / sqrt(dx_f*dx_f + dy_f*dy_f);
            ug[1] = dy_f / sqrt(dx_f*dx_f + dy_f*dy_f);
        }
        vnorm = sqrt(vx * vx + vy * vy);
        v_prog = vx * ug[0] + vy * ug[1];
        if (v_prog < 0.0) v_prog = 0.0;
        w_vel = 0.40 * ccmpc_clamp(v_prog / 0.60, 0.0, 1.0);
        if (vnorm > 1.0e-4 && w_vel > 0.0) {
            uv[0] = vx / vnorm;
            uv[1] = vy / vnorm;
            dlx = (1.0 - w_vel) * ug[0] + w_vel * uv[0];
            dly = (1.0 - w_vel) * ug[1] + w_vel * uv[1];
            if (dly < 0.20) dly = 0.20;
            yr = atan2(dly, dlx);
        } else {
            yr = atan2(ug[1], ug[0]);
        }
        if (dist_f < 0.85) {
            double blend = ccmpc_clamp((dist_f - 0.30) / 0.55, 0.0, 1.0);
            double diff = atan2(sin(yr - yaw_goal), cos(yr - yaw_goal));
            yr = yaw_goal + blend * diff;
        }
        return ccmpc_clamp(yr, 0.22 * CCMPC_PI, 0.78 * CCMPC_PI);
    }
}

static void build_t0_pd_controls(
    const double x_hat[CCMPC_NX],
    const double goal_state[7],
    double U_out[CCMPC_HORIZON][CCMPC_NU],
    double X_out[CCMPC_STEPS][CCMPC_NX]
) {
    double xc[CCMPC_NX];
    double qg[4], yaw_g;
    int k, i;
    qg[0] = goal_state[3]; qg[1] = goal_state[4]; qg[2] = goal_state[5]; qg[3] = goal_state[6];
    yaw_g = atan2(2.0*(qg[0]*qg[3] + qg[1]*qg[2]), 1.0 - 2.0*(qg[2]*qg[2] + qg[3]*qg[3]));
    for (i = 0; i < CCMPC_NX; ++i) {
        xc[i] = x_hat[i];
        X_out[0][i] = x_hat[i];
    }
    for (k = 0; k < CCMPC_HORIZON; ++k) {
        double roll, pitch, yaw, dg, axb, ayb, rd, pd, yaw_tgt, ye;
        double pe[3], vd[3], ad[3], uk[4];
        ccmpc_quat_to_euler(&xc[6], &roll, &pitch, &yaw);
        pe[0] = goal_state[0] - xc[0];
        pe[1] = goal_state[1] - xc[1];
        pe[2] = goal_state[2] - xc[2];
        dg = ccmpc_norm3(pe);
        if (dg > 1.2) {
            double sc = 1.20 / dg;
            vd[0] = sc * pe[0]; vd[1] = sc * pe[1]; vd[2] = sc * pe[2];
        } else {
            vd[0] = 0.90 * pe[0]; vd[1] = 0.90 * pe[1]; vd[2] = 0.90 * pe[2];
        }
        ad[0] = 2.2 * (vd[0] - xc[3]);
        ad[1] = 2.2 * (vd[1] - xc[4]);
        ad[2] = 3.5 * pe[2] - 2.4 * xc[5];
        axb =  cos(yaw)*ad[0] + sin(yaw)*ad[1];
        ayb = -sin(yaw)*ad[0] + cos(yaw)*ad[1];
        rd = ccmpc_clamp(-ayb / CCMPC_G, -0.25, 0.25);
        pd = ccmpc_clamp( axb / CCMPC_G, -0.25, 0.25);
        yaw_tgt = compute_d_look_yaw_ref(xc[0], xc[1], xc[3], xc[4], goal_state, goal_state, yaw_g);
        ye = atan2(sin(yaw_tgt - yaw), cos(yaw_tgt - yaw));
        uk[0] = ccmpc_clamp(CCMPC_MASS * ad[2], CCMPC_U_LB_0, CCMPC_U_UB_0);
        uk[1] = ccmpc_clamp(0.0045*(rd - roll)  - 0.0009*xc[10], CCMPC_U_LB_RP,  CCMPC_U_UB_RP);
        uk[2] = ccmpc_clamp(0.0045*(pd - pitch) - 0.0009*xc[11], CCMPC_U_LB_RP,  CCMPC_U_UB_RP);
        uk[3] = ccmpc_clamp(0.0006*ye           - 0.0003*xc[12], CCMPC_U_LB_YAW, CCMPC_U_UB_YAW);
        U_out[k][0] = uk[0]; U_out[k][1] = uk[1]; U_out[k][2] = uk[2]; U_out[k][3] = uk[3];
        quad_rk4_step(xc, uk, CCMPC_MPC_DT, xc);
        for (i = 0; i < CCMPC_NX; ++i) X_out[k + 1][i] = xc[i];
    }
}

void joint_nmpc_build_seed_states(
    const CcmpcNmpcState *st,
    const double x_hat[CCMPC_NX],
    const double goal_state[7],
    double seed_states[CCMPC_STEPS][CCMPC_NX]
) {
    int k, i;
    if (st->has_u_prev) {
        double xc[CCMPC_NX];
        for (i = 0; i < CCMPC_NX; ++i) {
            seed_states[0][i] = x_hat[i];
            xc[i] = x_hat[i];
        }
        for (k = 0; k < CCMPC_HORIZON; ++k) {
            int src_u = (k + 1 < CCMPC_HORIZON) ? (k + 1) : (CCMPC_HORIZON - 1);
            quad_rk4_step(xc, st->U_prev[src_u], CCMPC_MPC_DT, xc);
            for (i = 0; i < CCMPC_NX; ++i) seed_states[k + 1][i] = xc[i];
        }
        return;
    }

    {
        double U_tmp[CCMPC_HORIZON][CCMPC_NU];
        build_t0_pd_controls(x_hat, goal_state, U_tmp, seed_states);
    }
}

static void guidance_warmstart_generator(
    CcmpcNmpcState *st,
    const double goal_state[7],
    const CcmpcHorizonContext *hctx,
    const double x_hat[CCMPC_NX],
    double pg_out[3],
    double U_init[CCMPC_HORIZON][CCMPC_NU]
) {
    double p_start[3], pg_full[3], qg[4], seg[3], dir[3], pg[3];
    double x0[CCMPC_NX], b[6];
    double L, s_proj, yaw_g;
    double xc[13];
    double dt = CCMPC_MPC_DT;
    int s, i, k;

    env_get_start_state(x0);
    env_get_corridor_bounds(b);

    p_start[0] = x0[0]; p_start[1] = x0[1]; p_start[2] = x0[2];
    pg_full[0] = goal_state[0]; pg_full[1] = goal_state[1]; pg_full[2] = goal_state[2];
    qg[0] = goal_state[3]; qg[1] = goal_state[4]; qg[2] = goal_state[5]; qg[3] = goal_state[6];

    seg[0] = pg_full[0] - p_start[0];
    seg[1] = pg_full[1] - p_start[1];
    seg[2] = pg_full[2] - p_start[2];
    L = ccmpc_norm3(seg);
    if (L < 1.0e-6) L = 1.0e-6;
    dir[0] = seg[0] / L; dir[1] = seg[1] / L; dir[2] = seg[2] / L;

    s_proj = (x_hat[0] - p_start[0])*dir[0] + (x_hat[1] - p_start[1])*dir[1] + (x_hat[2] - p_start[2])*dir[2];
    if (s_proj > st->s_prog) st->s_prog = ccmpc_clamp(s_proj, 0.0, L);

    compute_corridor_dp_subgoal(st, x_hat, p_start, pg_full, hctx, b, pg);
    pg_out[0] = pg[0]; pg_out[1] = pg[1]; pg_out[2] = pg[2];

    yaw_g = atan2(2.0*(qg[0]*qg[3] + qg[1]*qg[2]), 1.0 - 2.0*(qg[2]*qg[2] + qg[3]*qg[3]));
    for (i = 0; i < 13; ++i) xc[i] = x_hat[i];

    for (k = 0; k < CCMPC_HORIZON; ++k) {
        double roll, pitch, yaw;
        double pe[3], vd[3], ad[3];
        double dg, axb, ayb, rd, pd, yaw_tgt, ye;
        double uk[4];

        ccmpc_quat_to_euler(&xc[6], &roll, &pitch, &yaw);
        pe[0] = pg[0] - xc[0]; pe[1] = pg[1] - xc[1]; pe[2] = pg[2] - xc[2];
        dg = ccmpc_norm3(pe);
        if (dg > 1.2) {
            double sc = 1.35 / dg;
            vd[0] = sc*pe[0]; vd[1] = sc*pe[1]; vd[2] = sc*pe[2];
        } else {
            vd[0] = 0.95*pe[0]; vd[1] = 0.95*pe[1]; vd[2] = 0.95*pe[2];
        }
        ad[0] = 2.5 * (vd[0] - xc[3]);
        ad[1] = 2.5 * (vd[1] - xc[4]);
        ad[2] = 4.0 * pe[2] - 2.6 * xc[5];

        for (s = 0; s < CCMPC_K_SLOTS; ++s) {
            const double *po;
            double nd[3], d_surf, sig_est, rs, ir;
            if (!hctx->slot_active[s]) continue;
            po = hctx->slot_pred[s][k + 1];
            d_surf = ellip_surface_dist_and_normal(xc, po, hctx->slot_semi_axes[s],
                                                   hctx->slot_yaw_rad[s], CCMPC_DRONE_R, nd);
            if (d_surf < 2.0) {
                double df = sqrt((pg_full[0]-xc[0])*(pg_full[0]-xc[0]) +
                                 (pg_full[1]-xc[1])*(pg_full[1]-xc[1]) +
                                 (pg_full[2]-xc[2])*(pg_full[2]-xc[2]));
                double t_df = df / 0.8;
                double rad_xy = 0.5 * (hctx->slot_semi_axes[s][0] + hctx->slot_semi_axes[s][1]) + CCMPC_INFLATION_M;
                sig_est = hctx->slot_sigma_w[k + 1][s] * rad_xy;
                if (sig_est > 0.35) sig_est = 0.35;
                if (t_df > 1.0) t_df = 1.0;
                rs = CCMPC_SAFETY_MARGIN + 2.0 * sig_est;
                ir = rs + 0.30 * t_df;
                if (d_surf < ir) {
                    double tz = 0.30;
                    double t1[3], t2[3], pe_u[3], p1[3], p2[3], tg[3];
                    double n1, n2, dg_s, fs1, fs2, sc1, sc2, pen, gain_r;
                    if (hctx->slot_semi_axes[s][2] < 0.72) {
                        tz = (xc[2] >= po[2] - 0.05) ? 0.55 : -0.45;
                    }
                    t1[0] = -nd[1]; t1[1] = nd[0]; t1[2] = tz;
                    n1 = ccmpc_norm3(t1); if (n1 < 1e-6) n1 = 1e-6;
                    t1[0] /= n1; t1[1] /= n1; t1[2] /= n1;
                    t2[0] =  nd[1]; t2[1] = -nd[0]; t2[2] = tz;
                    n2 = ccmpc_norm3(t2); if (n2 < 1e-6) n2 = 1e-6;
                    t2[0] /= n2; t2[1] /= n2; t2[2] /= n2;
                    dg_s = dg > 0.1 ? dg : 0.1;
                    pe_u[0] = pe[0] / dg_s; pe_u[1] = pe[1] / dg_s; pe_u[2] = pe[2] / dg_s;
                    p1[0] = xc[0] + 0.85*t1[0]; p1[1] = xc[1] + 0.85*t1[1]; p1[2] = xc[2] + 0.85*t1[2];
                    p2[0] = xc[0] + 0.85*t2[0]; p2[1] = xc[1] + 0.85*t2[1]; p2[2] = xc[2] + 0.85*t2[2];
                    fs1 = probe_free_slots(p1, hctx, k + 1, s);
                    fs2 = probe_free_slots(p2, hctx, k + 1, s);
                    sc1 = ccmpc_dot(t1, pe_u, 3) + 1.2 * ccmpc_clamp(fs1, 0.0, 1.5);
                    sc2 = ccmpc_dot(t2, pe_u, 3) + 1.2 * ccmpc_clamp(fs2, 0.0, 1.5);
                    if (sc1 >= sc2) {
                        tg[0] = t1[0]; tg[1] = t1[1]; tg[2] = t1[2];
                    } else {
                        tg[0] = t2[0]; tg[1] = t2[1]; tg[2] = t2[2];
                    }
                    pen = (ir - d_surf) / ((d_surf - CCMPC_SAFETY_MARGIN + 0.16) > 0.12 ? (d_surf - CCMPC_SAFETY_MARGIN + 0.16) : 0.12);
                    gain_r = (4.4 * pen < 7.2) ? (4.4 * pen) : 7.2;
                    ad[0] += gain_r * (0.65*nd[0] + 0.35*tg[0]);
                    ad[1] += gain_r * (0.65*nd[1] + 0.35*tg[1]);
                    ad[2] += gain_r * (0.65*nd[2] + 0.35*tg[2]);
                }
            }
        }

        if (xc[0] < b[0] + 0.35) ad[0] += 4.5 * ((b[0] + 0.35) - xc[0]);
        if (xc[0] > b[1] - 0.35) ad[0] -= 4.5 * (xc[0] - (b[1] - 0.35));
        if (xc[2] < b[4] + 0.35) ad[2] += 5.0 * ((b[4] + 0.35) - xc[2]);
        if (xc[2] > b[5] - 0.35) ad[2] -= 5.0 * (xc[2] - (b[5] - 0.35));

        axb =  cos(yaw)*ad[0] + sin(yaw)*ad[1];
        ayb = -sin(yaw)*ad[0] + cos(yaw)*ad[1];
        {
            double vb_fwd = cos(yaw)*xc[3] + sin(yaw)*xc[4];
            double tilt_lim = (vb_fwd < -0.25) ? 0.44 : 0.28;
            if (dg > 0.45 && vb_fwd <= 0.10 && axb < -0.25) {
                axb = -0.25;
            }
            rd = ccmpc_clamp(-ayb / CCMPC_G, -tilt_lim, tilt_lim);
            pd = ccmpc_clamp( axb / CCMPC_G, -tilt_lim, tilt_lim);
        }

        yaw_tgt = compute_d_look_yaw_ref(xc[0], xc[1], xc[3], xc[4], pg, pg_full, yaw_g);
        ye = atan2(sin(yaw_tgt - yaw), cos(yaw_tgt - yaw));

        uk[0] = ccmpc_clamp(CCMPC_MASS * ad[2], CCMPC_U_LB_0, CCMPC_U_UB_0);
        uk[1] = ccmpc_clamp(0.0045*(rd - roll)  - 0.0009*xc[10], CCMPC_U_LB_RP,  CCMPC_U_UB_RP);
        uk[2] = ccmpc_clamp(0.0045*(pd - pitch) - 0.0009*xc[11], CCMPC_U_LB_RP,  CCMPC_U_UB_RP);
        uk[3] = ccmpc_clamp(0.0006*ye           - 0.0003*xc[12], CCMPC_U_LB_YAW, CCMPC_U_UB_YAW);

        U_init[k][0] = uk[0]; U_init[k][1] = uk[1]; U_init[k][2] = uk[2]; U_init[k][3] = uk[3];
        quad_rk4_step(xc, uk, dt, xc);
    }
}

/* 3-branch Left / Right / Over-Top homotopy sine seed (Eq. 24) */
static void roll_homotopy_branch(
    const double x_hat[CCMPC_NX],
    const double pg[3],
    const double g_full[3],
    const double qg[4],
    const double off[3],
    double U_out[CCMPC_HORIZON][CCMPC_NU]
) {
    double xc[13];
    double yaw_g = atan2(2.0*(qg[0]*qg[3] + qg[1]*qg[2]), 1.0 - 2.0*(qg[2]*qg[2] + qg[3]*qg[3]));
    double dt = CCMPC_MPC_DT;
    int i, k;

    for (i = 0; i < 13; ++i) xc[i] = x_hat[i];
    for (k = 0; k < CCMPC_HORIZON; ++k) {
        double frac = (double)(k + 1) / (double)CCMPC_HORIZON;
        double ramp = sin(0.5 * CCMPC_PI * frac);
        double wp_k[3], pe[3], vd[3], ad[3], uk[4];
        double roll, pitch, yaw, dg, axb, ayb, rd, pd, yaw_tgt, ye;

        wp_k[0] = pg[0] + ramp * off[0];
        wp_k[1] = pg[1] + ramp * off[1];
        wp_k[2] = pg[2] + ramp * off[2];
        pe[0] = wp_k[0] - xc[0]; pe[1] = wp_k[1] - xc[1]; pe[2] = wp_k[2] - xc[2];
        dg = ccmpc_norm3(pe);
        if (dg > 1.2) {
            double sc = 1.35 / dg;
            vd[0] = sc*pe[0]; vd[1] = sc*pe[1]; vd[2] = sc*pe[2];
        } else {
            vd[0] = 0.95*pe[0]; vd[1] = 0.95*pe[1]; vd[2] = 0.95*pe[2];
        }
        ad[0] = 2.6 * (vd[0] - xc[3]);
        ad[1] = 2.6 * (vd[1] - xc[4]);
        ad[2] = 4.0 * pe[2] - 2.6 * xc[5];

        ccmpc_quat_to_euler(&xc[6], &roll, &pitch, &yaw);
        axb =  cos(yaw)*ad[0] + sin(yaw)*ad[1];
        ayb = -sin(yaw)*ad[0] + cos(yaw)*ad[1];
        {
            double vb_fwd = cos(yaw)*xc[3] + sin(yaw)*xc[4];
            double tilt_lim = (vb_fwd < -0.25) ? 0.44 : 0.28;
            if (dg > 0.45 && vb_fwd <= 0.10 && axb < -0.25) {
                axb = -0.25;
            }
            rd = ccmpc_clamp(-ayb / CCMPC_G, -tilt_lim, tilt_lim);
            pd = ccmpc_clamp( axb / CCMPC_G, -tilt_lim, tilt_lim);
        }
        yaw_tgt = compute_d_look_yaw_ref(xc[0], xc[1], xc[3], xc[4], wp_k, g_full, yaw_g);
        ye = atan2(sin(yaw_tgt - yaw), cos(yaw_tgt - yaw));

        uk[0] = ccmpc_clamp(CCMPC_MASS * ad[2], CCMPC_U_LB_0, CCMPC_U_UB_0);
        uk[1] = ccmpc_clamp(0.0045*(rd - roll)  - 0.0009*xc[10], CCMPC_U_LB_RP,  CCMPC_U_UB_RP);
        uk[2] = ccmpc_clamp(0.0045*(pd - pitch) - 0.0009*xc[11], CCMPC_U_LB_RP,  CCMPC_U_UB_RP);
        uk[3] = ccmpc_clamp(0.0006*ye           - 0.0003*xc[12], CCMPC_U_LB_YAW, CCMPC_U_UB_YAW);

        U_out[k][0] = uk[0]; U_out[k][1] = uk[1]; U_out[k][2] = uk[2]; U_out[k][3] = uk[3];
        quad_rk4_step(xc, uk, dt, xc);
    }
}

static void roll_trajectory(const double x0[CCMPC_NX],
                            const double U[CCMPC_HORIZON][CCMPC_NU],
                            double dt,
                            double X[CCMPC_STEPS][CCMPC_NX]) {
    int k, i;
    for (i = 0; i < CCMPC_NX; ++i) X[0][i] = x0[i];
    for (k = 0; k < CCMPC_HORIZON; ++k) {
        quad_rk4_step(X[k], U[k], dt, X[k + 1]);
    }
}

static double c1_hinge_penalty(
    double g,
    double w1,
    double eta,
    double w2,
    double *dp,
    double *dpp
) {
    if (g <= 0.0) {
        *dp = 0.0;
        *dpp = 0.0;
        return 0.0;
    }
    if (g < eta) {
        double k1 = w1 / eta;
        *dp = k1 * g + 2.0 * w2 * g;
        *dpp = k1 + 2.0 * w2;
        return (0.5 * k1 + w2) * g * g;
    }
    *dp = w1 + 2.0 * w2 * g;
    *dpp = 2.0 * w2;
    return w1 * (g - 0.5 * eta) + w2 * g * g;
}

static void build_traj_fov_normals(
    const double X[CCMPC_STEPS][CCMPC_NX],
    double fov_n_out[CCMPC_HORIZON][5][3]
) {
    double th = tan(0.5 * CCMPC_HFOV_DEG * (CCMPC_PI / 180.0));
    double tv = tan(0.5 * CCMPC_VFOV_DEG * (CCMPC_PI / 180.0));
    double ih = 1.0 / sqrt(th * th + 1.0);
    double iv = 1.0 / sqrt(tv * tv + 1.0);
    double n_b[5][3];
    int k, f;
    n_b[0][0] = -th * ih; n_b[0][1] =  ih; n_b[0][2] = 0.0;
    n_b[1][0] = -th * ih; n_b[1][1] = -ih; n_b[1][2] = 0.0;
    n_b[2][0] = -tv * iv; n_b[2][1] = 0.0; n_b[2][2] =  iv;
    n_b[3][0] = -tv * iv; n_b[3][1] = 0.0; n_b[3][2] = -iv;
    n_b[4][0] =  1.0;     n_b[4][1] = 0.0; n_b[4][2] = 0.0;
    for (k = 0; k < CCMPC_HORIZON; ++k) {
        double R_wb[9];
        ccmpc_quat_to_rot(&X[k][6], R_wb);
        for (f = 0; f < 5; ++f) {
            fov_n_out[k][f][0] = R_wb[0]*n_b[f][0] + R_wb[1]*n_b[f][1] + R_wb[2]*n_b[f][2];
            fov_n_out[k][f][1] = R_wb[3]*n_b[f][0] + R_wb[4]*n_b[f][1] + R_wb[5]*n_b[f][2];
            fov_n_out[k][f][2] = R_wb[6]*n_b[f][0] + R_wb[7]*n_b[f][1] + R_wb[8]*n_b[f][2];
        }
    }
}

static double compute_fov_max_viol(
    const double X[CCMPC_STEPS][CCMPC_NX],
    const CcmpcHorizonContext *hctx
) {
    double fov_n_cur[CCMPC_HORIZON][5][3];
    double max_v = 0.0;
    int k, f;
    (void)hctx;
    build_traj_fov_normals(X, fov_n_cur);
    for (k = 0; k < CCMPC_HORIZON; ++k) {
        double dx = X[k + 1][0] - X[k][0];
        double dy = X[k + 1][1] - X[k][1];
        double dz = X[k + 1][2] - X[k][2];
        for (f = 0; f < 5; ++f) {
            double rhs_f = (f < 4) ? CCMPC_FOV_APEX_TOL : CCMPC_RANGE_MAX;
            double vf = fov_n_cur[k][f][0] * dx
                      + fov_n_cur[k][f][1] * dy
                      + fov_n_cur[k][f][2] * dz
                      - rhs_f;
            if (vf > max_v) max_v = vf;
        }
    }
    return max_v;
}

static void compute_q_tgt_seq(
    const CcmpcNmpcState *st,
    const CcmpcHorizonContext *hctx,
    const double pg[3],
    const double g_full[3],
    const double qg[4],
    double yaw_g,
    double q_tgt_seq[CCMPC_STEPS][4],
    double *yaw_step1_out
) {
    double max_step0 = 12.0 * (CCMPC_PI / 180.0);
    double max_step_h = 8.0 * (CCMPC_PI / 180.0);
    double prev_yr = st->has_target_yaw ? st->prev_target_yaw : yaw_g;
    int k;

    for (k = 0; k < CCMPC_STEPS; ++k) {
        int k_la = (k + 3 < CCMPC_STEPS) ? (k + 3) : (CCMPC_STEPS - 1);
        double px = hctx->seed_states[k][0];
        double py = hctx->seed_states[k][1];
        double vx = hctx->seed_states[k_la][3];
        double vy = hctx->seed_states[k_la][4];
        double dx_f = g_full[0] - px;
        double dy_f = g_full[1] - py;
        double dist_f = sqrt(dx_f * dx_f + dy_f * dy_f);
        if (dist_f > 0.65) {
            double yr_raw = compute_d_look_yaw_ref(px, py, vx, vy, pg, g_full, yaw_g);
            double yr = yr_raw;
            if (k == 0 && st->has_target_yaw) {
                double dyaw = atan2(sin(yr_raw - prev_yr), cos(yr_raw - prev_yr));
                dyaw = ccmpc_clamp(dyaw, -max_step0, max_step0);
                yr = prev_yr + dyaw;
            } else if (k > 0) {
                double dyaw = atan2(sin(yr_raw - prev_yr), cos(yr_raw - prev_yr));
                dyaw = ccmpc_clamp(dyaw, -max_step_h, max_step_h);
                yr = prev_yr + dyaw;
            }
            prev_yr = yr;
            q_tgt_seq[k][0] = cos(0.5 * yr);
            q_tgt_seq[k][1] = 0.0;
            q_tgt_seq[k][2] = 0.0;
            q_tgt_seq[k][3] = sin(0.5 * yr);
        } else {
            prev_yr = yaw_g;
            q_tgt_seq[k][0] = qg[0];
            q_tgt_seq[k][1] = qg[1];
            q_tgt_seq[k][2] = qg[2];
            q_tgt_seq[k][3] = qg[3];
        }
        if (k == 0) *yaw_step1_out = prev_yr;
    }
}

static int build_active_cell_list(
    const CcmpcHorizonContext *hctx,
    int act_k[CCMPC_HORIZON * CCMPC_K_SLOTS],
    int act_s[CCMPC_HORIZON * CCMPC_K_SLOTS]
) {
    int cnt = 0, k, s;
    for (k = 0; k < CCMPC_HORIZON; ++k) {
        for (s = 0; s < CCMPC_K_SLOTS; ++s) {
            if (hctx->slot_active[s] && hctx->slot_sigma_w[k + 1][s] > 1.0e-12) {
                act_k[cnt] = k;
                act_s[cnt] = s;
                cnt++;
            }
        }
    }
    return cnt;
}

static void get_delta_bounds(
    int n_active,
    double *d_min_out,
    double *d_max_out,
    double *eps_cap_out
) {
    double eps_cap = CCMPC_TOTAL_EPS - 1.0e-12;
    double denom = (n_active > 0) ? (double)n_active : 1.0;
    double d_min_cap = 0.25 * eps_cap / denom;
    double d_min = (CCMPC_DELTA_MIN < d_min_cap) ? CCMPC_DELTA_MIN : d_min_cap;
    double d_max = ccmpc_clamp(CCMPC_DELTA_MAX, d_min, eps_cap < 0.49 ? eps_cap : 0.49);
    *d_min_out = d_min;
    *d_max_out = d_max;
    *eps_cap_out = eps_cap;
}

/* Exact D_delta^{-1}-weighted bisection projection onto capped simplex */
static void project_delta_weighted_simplex(
    const double delta[CCMPC_HORIZON][CCMPC_K_SLOTS],
    const double gdelta[CCMPC_HORIZON][CCMPC_K_SLOTS],
    const double hdelta[CCMPC_HORIZON][CCMPC_K_SLOTS],
    const int act_k[CCMPC_HORIZON * CCMPC_K_SLOTS],
    const int act_s[CCMPC_HORIZON * CCMPC_K_SLOTS],
    int n_act,
    double alpha,
    double d_min,
    double d_max,
    double eps_cap,
    double out_delta[CCMPC_HORIZON][CCMPC_K_SLOTS]
) {
    double w_act[CCMPC_HORIZON * CCMPC_K_SLOTS];
    double v_act[CCMPC_HORIZON * CCMPC_K_SLOTS];
    double sum0 = 0.0;
    double nu_lo = 0.0, nu_hi = 0.0;
    int i, it;

    memset(out_delta, 0, sizeof(double) * CCMPC_HORIZON * CCMPC_K_SLOTS);
    if (n_act <= 0) return;

    for (i = 0; i < n_act; ++i) {
        int k = act_k[i];
        int s = act_s[i];
        double hval = (hdelta[k][s] > 4.0) ? hdelta[k][s] : 4.0;
        double wk = alpha / hval;
        double vk = delta[k][s] - wk * gdelta[k][s];
        double ck = ccmpc_clamp(vk, d_min, d_max);
        w_act[i] = wk;
        v_act[i] = vk;
        out_delta[k][s] = ck;
        sum0 += ck;
    }

    if (sum0 <= eps_cap) {
        return;
    }

    for (i = 0; i < n_act; ++i) {
        double cand = (v_act[i] - d_min) / w_act[i];
        if (cand > nu_hi) nu_hi = cand;
    }

    for (it = 0; it < 36; ++it) {
        double nu_mid = 0.5 * (nu_lo + nu_hi);
        double sum_mid = 0.0;
        for (i = 0; i < n_act; ++i) {
            sum_mid += ccmpc_clamp(v_act[i] - nu_mid * w_act[i], d_min, d_max);
        }
        if (sum_mid > eps_cap) {
            nu_lo = nu_mid;
        } else {
            nu_hi = nu_mid;
        }
    }

    for (i = 0; i < n_act; ++i) {
        out_delta[act_k[i]][act_s[i]] = ccmpc_clamp(v_act[i] - nu_hi * w_act[i], d_min, d_max);
    }
}

static void init_risk_matrix(
    const CcmpcNmpcState *st,
    const CcmpcHorizonContext *hctx,
    const int act_k[CCMPC_HORIZON * CCMPC_K_SLOTS],
    const int act_s[CCMPC_HORIZON * CCMPC_K_SLOTS],
    int n_act,
    double deltas[CCMPC_HORIZON][CCMPC_K_SLOTS]
) {
    double d_min, d_max, eps_cap;
    double uni_val;
    int k, s, ps;

    get_delta_bounds(n_act, &d_min, &d_max, &eps_cap);
    uni_val = (n_act > 0) ? ccmpc_clamp(eps_cap / (double)n_act, d_min, d_max) : 0.0;

    if (st->risk_mode == CCMPC_RISK_MODE_UNIFORM || !st->has_delta_prev) {
        for (k = 0; k < CCMPC_HORIZON; ++k) {
            for (s = 0; s < CCMPC_K_SLOTS; ++s) {
                if (hctx->slot_active[s] && hctx->slot_sigma_w[k + 1][s] > 1.0e-12) {
                    deltas[k][s] = uni_val;
                } else {
                    deltas[k][s] = 0.0;
                }
            }
        }
        return;
    }

    /* Warm-start shift in OPTIMIZED mode matching track IDs */
    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
        int tid = hctx->slot_track_id[s];
        int match_ps = -1;
        if (!hctx->slot_active[s]) {
            for (k = 0; k < CCMPC_HORIZON; ++k) deltas[k][s] = 0.0;
            continue;
        }
        if (tid >= 0) {
            for (ps = 0; ps < CCMPC_K_SLOTS; ++ps) {
                if (st->prev_slot_ids[ps] == tid) {
                    match_ps = ps;
                    break;
                }
            }
        }
        for (k = 0; k < CCMPC_HORIZON; ++k) {
            if (hctx->slot_sigma_w[k + 1][s] <= 1.0e-12) {
                deltas[k][s] = 0.0;
            } else if (match_ps >= 0) {
                int src_k = (k + 1 < CCMPC_HORIZON) ? (k + 1) : (CCMPC_HORIZON - 1);
                double pv = st->delta_prev[src_k][match_ps];
                deltas[k][s] = (pv >= 0.0 && pv <= 1.0)
                    ? ccmpc_clamp(pv, d_min, d_max)
                    : uni_val;
            } else {
                deltas[k][s] = uni_val;
            }
        }
    }
    {
        double zero_g[CCMPC_HORIZON][CCMPC_K_SLOTS];
        double four_h[CCMPC_HORIZON][CCMPC_K_SLOTS];
        double proj[CCMPC_HORIZON][CCMPC_K_SLOTS];
        for (k = 0; k < CCMPC_HORIZON; ++k) {
            for (s = 0; s < CCMPC_K_SLOTS; ++s) {
                zero_g[k][s] = 0.0;
                four_h[k][s] = 4.0;
            }
        }
        project_delta_weighted_simplex(deltas, zero_g, four_h, act_k, act_s, n_act, 1.0, d_min, d_max, eps_cap, proj);
        memcpy(deltas, proj, sizeof(proj));
    }
}

static void compute_z_req_matrix(
    const CcmpcHorizonContext *hctx,
    const double delta_fixed[CCMPC_HORIZON][CCMPC_K_SLOTS],
    double z_req[CCMPC_HORIZON][CCMPC_K_SLOTS]
) {
    double sqrt2 = 1.41421356237309504880;
    int k, s;

    for (k = 0; k < CCMPC_HORIZON; ++k) {
        for (s = 0; s < CCMPC_K_SLOTS; ++s) {
            if (!hctx->slot_active[s] || hctx->slot_sigma_w[k + 1][s] <= 1.0e-12) {
                z_req[k][s] = 0.0;
            } else {
                double dv = ccmpc_clamp(delta_fixed[k][s], 1.0e-9, 0.499999);
                z_req[k][s] = sqrt2 * ccmpc_erfinv(1.0 - 2.0 * dv);
            }
        }
    }
}

static double fast_erfc_n(double x, int n_ser, int n_cf) {
    double inv_sqrt_pi = 0.56418958354775628695;
    if (x < 0.0) {
        return 2.0 - fast_erfc_n(-x, n_ser, n_cf);
    }
    if (x < 2.0) {
        double x2 = x * x;
        double term = x;
        double sum = x;
        double denom = 1.0;
        int k;
        for (k = 0; k < n_ser; ++k) {
            denom += 2.0;
            term *= (2.0 * x2) / denom;
            sum += term;
        }
        return 1.0 - (2.0 * inv_sqrt_pi * exp(-x2) * sum);
    }
    {
        double cf = 0.0;
        int k;
        for (k = n_cf; k >= 1; --k) {
            cf = (0.5 * (double)k) / (x + cf);
        }
        return (inv_sqrt_pi * exp(-x * x)) / (x + cf);
    }
}

static double fast_erfc(double x) {
    return fast_erfc_n(x, 26, 16);
}

static double compute_traj_sum_risk(
    const double X[CCMPC_STEPS][CCMPC_NX],
    const CcmpcHorizonContext *hctx
) {
    double inv_sqrt2 = 0.70710678118654752440;
    double sr = 0.0;
    int k, s;
    for (k = 1; k < CCMPC_STEPS; ++k) {
        for (s = 0; s < CCMPC_K_SLOTS; ++s) {
            double sw = hctx->slot_sigma_w[k][s];
            double y[3], dw, z;
            if (!hctx->slot_active[s] || sw <= 1.0e-12) continue;
            compute_whitened_dist(X[k], hctx->slot_pred[s][k], hctx->slot_s_mat[s], y, &dw);
            z = (dw - 1.0) / sw;
            if (z <= 6.5) sr += 0.5 * fast_erfc(z * inv_sqrt2);
        }
    }
    return sr;
}

static double cost_only(
    const double X[CCMPC_STEPS][CCMPC_NX],
    const double U[CCMPC_HORIZON][CCMPC_NU],
    const double delta[CCMPC_HORIZON][CCMPC_K_SLOTS],
    const double pg[3],
    const CcmpcHorizonContext *hctx,
    const double z_req_mat[CCMPC_HORIZON][CCMPC_K_SLOTS],
    const double q_tgt_seq[CCMPC_STEPS][4],
    const double fov_n_cur[CCMPC_HORIZON][5][3],
    const int slot_is_dyn[CCMPC_K_SLOTS],
    int risk_mode
) {
    double b[6];
    double x_lo, x_hi, z_lo, z_hi;
    double wp[3] = {2.2, 2.2, 3.0};
    double wv[3] = {1.5, 1.5, 1.8};
    double wa = 80.0;
    double wr[3] = {2.0, 2.0, 0.5};
    double rc[4] = {0.05, 10.0, 10.0, 5.0};
    double rdu[4] = {0.05, 120.0, 120.0, 20.0};
    double wk_core_arr[CCMPC_HORIZON];
    double inv_sqrt2 = 0.70710678118654752440;
    double J = 0.0;
    int k, s, j, f;

    env_get_corridor_bounds(b);
    x_lo = b[0] + 0.30; x_hi = b[1] - 0.30;
    z_lo = b[4] + 0.28; z_hi = b[5] - 0.28;
    for (k = 0; k < CCMPC_HORIZON; ++k) {
        wk_core_arr[k] = 1.0 + 1.5 * exp(-0.35 * (double)k);
    }

    for (k = 0; k < CCMPC_STEPS; ++k) {
        double sc = (k == CCMPC_HORIZON) ? 6.0 : 1.0;
        double qd, e_term = 0.0, r33;

        qd = X[k][6]*q_tgt_seq[k][0] + X[k][7]*q_tgt_seq[k][1]
           + X[k][8]*q_tgt_seq[k][2] + X[k][9]*q_tgt_seq[k][3];
        for (j = 0; j < 3; ++j) {
            double ep = X[k][j] - pg[j];
            e_term += wp[j]*ep*ep + wv[j]*X[k][3+j]*X[k][3+j] + wr[j]*X[k][10+j]*X[k][10+j];
        }
        J += sc * (e_term + wa * (1.0 - qd * qd));
        if (k >= 1) {
            double v_spd = sqrt(X[k][3]*X[k][3] + X[k][4]*X[k][4] + X[k][5]*X[k][5] + 1.0e-8);
            if (v_spd > CCMPC_SPEED_CAP_MPS) {
                double dp_v, dpp_v;
                J += c1_hinge_penalty(v_spd - CCMPC_SPEED_CAP_MPS, 4000.0, 0.15, 2.0e4, &dp_v, &dpp_v);
            }
            if (X[k][4] < -0.20) {
                double ev = X[k][4] + 0.20;
                J += 10.0 * ev * ev;
            }
        }

        if (X[k][0] < x_lo) { double v = X[k][0] - x_lo; J += 3.0e5 * v * v; }
        if (X[k][0] > x_hi) { double v = X[k][0] - x_hi; J += 3.0e5 * v * v; }
        if (X[k][2] < z_lo) { double v = X[k][2] - z_lo; J += 3.0e5 * v * v; }
        if (X[k][2] > z_hi) { double v = X[k][2] - z_hi; J += 3.0e5 * v * v; }

        if (k >= 1) {
            r33 = X[k][6]*X[k][6] - X[k][7]*X[k][7] - X[k][8]*X[k][8] + X[k][9]*X[k][9];
            if (r33 < CCMPC_TILT_COS_MIN) {
                double vt = CCMPC_TILT_COS_MIN - r33;
                J += CCMPC_TILT_WEIGHT * vt * vt;
            }

            for (s = 0; s < CCMPC_K_SLOTS; ++s) {
                double y[3], dw, sig_w;
                if (!hctx->slot_active[s]) continue;
                compute_whitened_dist(X[k], hctx->slot_pred[s][k], hctx->slot_s_mat[s], y, &dw);
                sig_w = hctx->slot_sigma_w[k][s];

                if (sig_w > 1.0e-12) {
                    double dk = delta[k - 1][s];
                    double r_safe = 1.0 + z_req_mat[k - 1][s] * sig_w;
                    double gw = r_safe - dw;
                    double z = (dw - 1.0) / sig_w;
                    double dp, dpp;
                    if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED) {
                        J += 2.0 * dk * dk;
                    }
                    if (gw > 0.0) {
                        J += c1_hinge_penalty(gw, 1700.0, 0.02, 1100.0, &dp, &dpp);
                    }
                    if (z <= 6.5) {
                        double p_req = 0.5 * fast_erfc(z * inv_sqrt2);
                        double g = p_req - dk;
                        if (g > 0.0) {
                            J += c1_hinge_penalty(g, 42000.0, 0.003, 4.5e5, &dp, &dpp);
                        }
                    }
                }

                {
                    double core_on = slot_is_dyn[s] ? (CCMPC_CORE_ONSET_W + 0.06) : CCMPC_CORE_ONSET_W;
                    if (dw < core_on) {
                        double gc = core_on - dw;
                        J += (wk_core_arr[k - 1] * CCMPC_CORE_WHITENED_WEIGHT) * gc * gc;
                    }
                }
            }

            /* 5-plane body-fixed FOV frustum half-space constraint (trajectory-consistent X[k-1]->X[k]) */
            for (f = 0; f < 5; ++f) {
                double rhs_f = (f < 4) ? CCMPC_FOV_APEX_TOL : CCMPC_RANGE_MAX;
                double vf = fov_n_cur[k - 1][f][0] * (X[k][0] - X[k - 1][0])
                          + fov_n_cur[k - 1][f][1] * (X[k][1] - X[k - 1][1])
                          + fov_n_cur[k - 1][f][2] * (X[k][2] - X[k - 1][2])
                          - rhs_f;
                double vf_eff = vf + 0.016;
                if (vf_eff > 0.0) {
                    double dp, dpp;
                    J += c1_hinge_penalty(vf_eff, 122000.0, 0.017, 1.25e6, &dp, &dpp);
                }
            }
        }
    }

    for (k = 0; k < CCMPC_HORIZON; ++k) {
        for (j = 0; j < CCMPC_NU; ++j) {
            J += rc[j] * U[k][j] * U[k][j];
            if (k < CCMPC_HORIZON - 1) {
                double duk = U[k + 1][j] - U[k][j];
                J += rdu[j] * duk * duk;
            }
        }
    }
    return J;
}

static double adj_grad(
    const double X[CCMPC_STEPS][CCMPC_NX],
    const double U[CCMPC_HORIZON][CCMPC_NU],
    const double delta[CCMPC_HORIZON][CCMPC_K_SLOTS],
    const double pg[3],
    const CcmpcHorizonContext *hctx,
    const double z_req_mat[CCMPC_HORIZON][CCMPC_K_SLOTS],
    const double q_tgt_seq[CCMPC_STEPS][4],
    const double fov_n_cur[CCMPC_HORIZON][5][3],
    const int slot_is_dyn[CCMPC_K_SLOTS],
    int risk_mode,
    double gU[CCMPC_HORIZON][CCMPC_NU],
    double gdelta[CCMPC_HORIZON][CCMPC_K_SLOTS],
    double hdelta[CCMPC_HORIZON][CCMPC_K_SLOTS]
) {
    double b[6];
    double x_lo, x_hi, z_lo, z_hi;
    double wp[3] = {2.2, 2.2, 3.0};
    double wv[3] = {1.5, 1.5, 1.8};
    double wa = 80.0;
    double wr[3] = {2.0, 2.0, 0.5};
    double rc[4] = {0.05, 10.0, 10.0, 5.0};
    double rdu[4] = {0.05, 120.0, 120.0, 20.0};
    double wk_core_arr[CCMPC_HORIZON];
    double dX[CCMPC_STEPS][CCMPC_NX];
    double lam[CCMPC_NX];
    double inv_sqrt2 = 0.70710678118654752440;
    double inv_sqrt2pi = 0.39894228040143267794;
    double J = 0.0;
    int k, s, i, j, f;

    env_get_corridor_bounds(b);
    x_lo = b[0] + 0.30; x_hi = b[1] - 0.30;
    z_lo = b[4] + 0.28; z_hi = b[5] - 0.28;
    for (k = 0; k < CCMPC_HORIZON; ++k) {
        wk_core_arr[k] = 1.0 + 1.5 * exp(-0.35 * (double)k);
    }

    for (k = 0; k < CCMPC_HORIZON; ++k) {
        for (s = 0; s < CCMPC_K_SLOTS; ++s) {
            gdelta[k][s] = 0.0;
            hdelta[k][s] = 4.0;
        }
    }

    for (k = 0; k < CCMPC_STEPS; ++k) {
        double sc = (k == CCMPC_HORIZON) ? 6.0 : 1.0;
        double qd, e_term = 0.0;

        qd = X[k][6]*q_tgt_seq[k][0] + X[k][7]*q_tgt_seq[k][1]
           + X[k][8]*q_tgt_seq[k][2] + X[k][9]*q_tgt_seq[k][3];
        for (j = 0; j < 3; ++j) {
            double ep = X[k][j] - pg[j];
            e_term += wp[j]*ep*ep + wv[j]*X[k][3+j]*X[k][3+j] + wr[j]*X[k][10+j]*X[k][10+j];
            dX[k][j]     = sc * 2.0 * wp[j] * ep;
            dX[k][3 + j] = sc * 2.0 * wv[j] * X[k][3 + j];
            dX[k][10+ j] = sc * 2.0 * wr[j] * X[k][10 + j];
        }
        for (j = 0; j < 4; ++j) {
            dX[k][6 + j] = -sc * 2.0 * wa * qd * q_tgt_seq[k][j];
        }
        J += sc * (e_term + wa * (1.0 - qd * qd));
        if (k >= 1) {
            double v_spd = sqrt(X[k][3]*X[k][3] + X[k][4]*X[k][4] + X[k][5]*X[k][5] + 1.0e-8);
            if (v_spd > CCMPC_SPEED_CAP_MPS) {
                double dp_v, dpp_v, cv;
                J += c1_hinge_penalty(v_spd - CCMPC_SPEED_CAP_MPS, 4000.0, 0.15, 2.0e4, &dp_v, &dpp_v);
                cv = dp_v / v_spd;
                dX[k][3] += cv * X[k][3];
                dX[k][4] += cv * X[k][4];
                dX[k][5] += cv * X[k][5];
            }
            if (X[k][4] < -0.20) {
                double ev = X[k][4] + 0.20;
                J += 10.0 * ev * ev;
                dX[k][4] += 20.0 * ev;
            }
        }

        if (X[k][0] < x_lo) { double v = X[k][0] - x_lo; J += 3.0e5 * v * v; dX[k][0] += 6.0e5 * v; }
        if (X[k][0] > x_hi) { double v = X[k][0] - x_hi; J += 3.0e5 * v * v; dX[k][0] += 6.0e5 * v; }
        if (X[k][2] < z_lo) { double v = X[k][2] - z_lo; J += 3.0e5 * v * v; dX[k][2] += 6.0e5 * v; }
        if (X[k][2] > z_hi) { double v = X[k][2] - z_hi; J += 3.0e5 * v * v; dX[k][2] += 6.0e5 * v; }

        if (k >= 1) {
            double r33 = X[k][6]*X[k][6] - X[k][7]*X[k][7] - X[k][8]*X[k][8] + X[k][9]*X[k][9];
            if (r33 < CCMPC_TILT_COS_MIN) {
                double vt = CCMPC_TILT_COS_MIN - r33;
                double ct = -2.0 * CCMPC_TILT_WEIGHT * vt;
                J += CCMPC_TILT_WEIGHT * vt * vt;
                dX[k][6] += ct * ( 2.0 * X[k][6]);
                dX[k][7] += ct * (-2.0 * X[k][7]);
                dX[k][8] += ct * (-2.0 * X[k][8]);
                dX[k][9] += ct * ( 2.0 * X[k][9]);
            }

            for (s = 0; s < CCMPC_K_SLOTS; ++s) {
                double y[3], dw, sig_w, coeff = 0.0;
                if (!hctx->slot_active[s]) continue;
                compute_whitened_dist(X[k], hctx->slot_pred[s][k], hctx->slot_s_mat[s], y, &dw);
                sig_w = hctx->slot_sigma_w[k][s];

                if (sig_w > 1.0e-12) {
                    double dk = delta[k - 1][s];
                    double r_safe = 1.0 + z_req_mat[k - 1][s] * sig_w;
                    double gw = r_safe - dw;
                    double z = (dw - 1.0) / sig_w;
                    if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED) {
                        J += 2.0 * dk * dk;
                    }
                    if (gw > 0.0) {
                        double dp_gw, dpp_gw;
                        J += c1_hinge_penalty(gw, 1700.0, 0.02, 1100.0, &dp_gw, &dpp_gw);
                        coeff += -dp_gw / dw;
                    }
                    if (z <= 6.5) {
                        double p_req = 0.5 * fast_erfc(z * inv_sqrt2);
                        double g = p_req - dk;
                        double dp = 0.0, dpp = 0.0;
                        if (g > 0.0) {
                            double dp_ddw = -(inv_sqrt2pi / sig_w) * exp(-0.5 * z * z);
                            J += c1_hinge_penalty(g, 42000.0, 0.003, 4.5e5, &dp, &dpp);
                            coeff += (dp * dp_ddw) / dw;
                        }
                        if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED) {
                            gdelta[k - 1][s] = -dp + 4.0 * dk;
                            hdelta[k - 1][s] = 4.0 + dpp;
                        }
                    } else if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED) {
                        gdelta[k - 1][s] = 4.0 * dk;
                        hdelta[k - 1][s] = 4.0;
                    }
                }

                {
                    double core_on = slot_is_dyn[s] ? (CCMPC_CORE_ONSET_W + 0.06) : CCMPC_CORE_ONSET_W;
                    if (dw < core_on) {
                        double wk_core = wk_core_arr[k - 1];
                        double gc = core_on - dw;
                        J += (wk_core * CCMPC_CORE_WHITENED_WEIGHT) * gc * gc;
                        coeff += -2.0 * (wk_core * CCMPC_CORE_WHITENED_WEIGHT) * gc / dw;
                    }
                }

                if (coeff != 0.0) {
                    const double *S = hctx->slot_s_mat[s];
                    dX[k][0] += coeff * (S[0]*y[0] + S[1]*y[1] + S[2]*y[2]);
                    dX[k][1] += coeff * (S[3]*y[0] + S[4]*y[1] + S[5]*y[2]);
                    dX[k][2] += coeff * (S[6]*y[0] + S[7]*y[1] + S[8]*y[2]);
                }
            }

            for (f = 0; f < 5; ++f) {
                double rhs_f = (f < 4) ? CCMPC_FOV_APEX_TOL : CCMPC_RANGE_MAX;
                double vf = fov_n_cur[k - 1][f][0] * (X[k][0] - X[k - 1][0])
                          + fov_n_cur[k - 1][f][1] * (X[k][1] - X[k - 1][1])
                          + fov_n_cur[k - 1][f][2] * (X[k][2] - X[k - 1][2])
                          - rhs_f;
                double vf_eff = vf + 0.016;
                if (vf_eff > 0.0) {
                    double gf, gf_pp;
                    J += c1_hinge_penalty(vf_eff, 122000.0, 0.017, 1.25e6, &gf, &gf_pp);
                    dX[k][0] += gf * fov_n_cur[k - 1][f][0];
                    dX[k][1] += gf * fov_n_cur[k - 1][f][1];
                    dX[k][2] += gf * fov_n_cur[k - 1][f][2];
                    dX[k - 1][0] -= gf * fov_n_cur[k - 1][f][0];
                    dX[k - 1][1] -= gf * fov_n_cur[k - 1][f][1];
                    dX[k - 1][2] -= gf * fov_n_cur[k - 1][f][2];
                }
            }
        }
    }

    for (j = 0; j < CCMPC_NX; ++j) lam[j] = dX[CCMPC_HORIZON][j];

    for (k = CCMPC_HORIZON - 1; k >= 0; --k) {
        double Ak[CCMPC_NX * CCMPC_NX], Bk[CCMPC_NX * CCMPC_NU];
        double lam_new[CCMPC_NX];
        for (j = 0; j < CCMPC_NU; ++j) {
            double uk = U[k][j];
            J += rc[j] * uk * uk;
            gU[k][j] = 2.0 * rc[j] * uk;
            if (k < CCMPC_HORIZON - 1) {
                double duk = U[k + 1][j] - uk;
                J += rdu[j] * duk * duk;
                gU[k][j] -= 2.0 * rdu[j] * duk;
            }
            if (k > 0) {
                double duk_p = uk - U[k - 1][j];
                gU[k][j] += 2.0 * rdu[j] * duk_p;
            }
        }
        quad_rk4_jacobian(X[k], U[k], CCMPC_MPC_DT, Ak, Bk);
        for (j = 0; j < CCMPC_NU; ++j) {
            double s_val = 0.0;
            for (i = 0; i < CCMPC_NX; ++i) s_val += Bk[i * CCMPC_NU + j] * lam[i];
            gU[k][j] += s_val;
        }
        for (j = 0; j < CCMPC_NX; ++j) {
            double s_val = dX[k][j];
            for (i = 0; i < CCMPC_NX; ++i) s_val += Ak[i * CCMPC_NX + j] * lam[i];
            lam_new[j] = s_val;
        }
        for (j = 0; j < CCMPC_NX; ++j) lam[j] = lam_new[j];
    }

    return J;
}

static double eval_kkt_delta_from_p(
    double pi,
    double nu,
    double a_c,
    double w1_c,
    double eta_c,
    double w2_c,
    double ks_c,
    double denom_mid,
    double denom_hi
) {
    if (pi <= 1.0e-15) return 0.0;
    if (pi <= eta_c) {
        return (a_c * ks_c * pi - nu) / denom_mid;
    } else {
        double d_mid = (pi - eta_c) / a_c;
        double g_mid = 4.0 * d_mid + nu - a_c * (w1_c + 2.0 * w2_c * eta_c);
        return (g_mid >= 0.0)
            ? ((a_c * (w1_c + 2.0 * w2_c * pi) - nu) / denom_hi)
            : ((a_c * ks_c * pi - nu) / denom_mid);
    }
}

static void solve_delta_kkt_exact(
    const double X[CCMPC_STEPS][CCMPC_NX],
    const CcmpcHorizonContext *hctx,
    const int act_k[CCMPC_HORIZON * CCMPC_K_SLOTS],
    const int act_s[CCMPC_HORIZON * CCMPC_K_SLOTS],
    int n_act,
    double d_min,
    double d_max,
    double eps_cap,
    double delta[CCMPC_HORIZON][CCMPC_K_SLOTS],
    double z_req_mat[CCMPC_HORIZON][CCMPC_K_SLOTS]
) {
    double inv_sqrt2 = 0.70710678118654752440;
    double sqrt2 = 1.41421356237309504880;
    double a_c = 1.0, w1_c = 42000.0, eta_c = 0.003, w2_c = 4.5e5;
    double ks_c = w1_c / eta_c + 2.0 * w2_c;
    double denom_mid = 4.0 + a_c * a_c * ks_c;
    double denom_hi = 4.0 + 2.0 * a_c * a_c * w2_c;
    double p_act[CCMPC_HORIZON * CCMPC_K_SLOTS];
    double sum0 = 0.0, nu_lo = 0.0, nu_hi = 0.0, nu_use = 0.0;
    int idx, bit;

    memset(delta, 0, sizeof(double) * CCMPC_HORIZON * CCMPC_K_SLOTS);
    if (z_req_mat) memset(z_req_mat, 0, sizeof(double) * CCMPC_HORIZON * CCMPC_K_SLOTS);
    if (n_act <= 0) return;

    for (idx = 0; idx < n_act; ++idx) {
        int ak = act_k[idx];
        int as = act_s[idx];
        double y_a[3], dw_a, z_a, pi, d0, c_hi;
        compute_whitened_dist(X[ak + 1], hctx->slot_pred[as][ak + 1], hctx->slot_s_mat[as], y_a, &dw_a);
        z_a = (dw_a - 1.0) / hctx->slot_sigma_w[ak + 1][as];
        pi = (z_a <= 6.5) ? (0.5 * fast_erfc(z_a * inv_sqrt2)) : 0.0;
        p_act[idx] = pi;
        if (pi <= 1.0e-15) {
            d0 = d_min;
            c_hi = 1.0;
        } else {
            d0 = eval_kkt_delta_from_p(pi, 0.0, a_c, w1_c, eta_c, w2_c, ks_c, denom_mid, denom_hi);
            c_hi = a_c * ks_c * pi + 1.0;
        }
        sum0 += ccmpc_clamp(d0, d_min, d_max);
        if (c_hi > nu_hi) nu_hi = c_hi;
    }

    if (sum0 > eps_cap) {
        for (bit = 0; bit < 54; ++bit) {
            double nu_m = 0.5 * (nu_lo + nu_hi);
            double s_m = 0.0;
            for (idx = 0; idx < n_act; ++idx) {
                double pi = p_act[idx];
                double dm = (pi <= 1.0e-15)
                    ? d_min
                    : eval_kkt_delta_from_p(pi, nu_m, a_c, w1_c, eta_c, w2_c, ks_c, denom_mid, denom_hi);
                s_m += ccmpc_clamp(dm, d_min, d_max);
            }
            if (s_m > eps_cap) {
                nu_lo = nu_m;
            } else {
                nu_hi = nu_m;
                if (bit >= 18 && (eps_cap - s_m) <= 1.0e-7) break;
            }
        }
        nu_use = nu_hi;
    }

    for (idx = 0; idx < n_act; ++idx) {
        int ak = act_k[idx];
        int as = act_s[idx];
        double pi = p_act[idx];
        double df = (pi <= 1.0e-15)
            ? d_min
            : eval_kkt_delta_from_p(pi, nu_use, a_c, w1_c, eta_c, w2_c, ks_c, denom_mid, denom_hi);
        double dc = ccmpc_clamp(df, d_min, d_max);
        delta[ak][as] = dc;
        if (z_req_mat) {
            if (p_act[idx] > a_c * dc) {
                double dv = ccmpc_clamp(a_c * dc, 1.0e-9, 0.499999);
                z_req_mat[ak][as] = sqrt2 * ccmpc_erfinv(1.0 - 2.0 * dv);
            } else {
                z_req_mat[ak][as] = 0.0;
            }
        }
    }
}

static void run_spg_opt(
    const double x_hat[CCMPC_NX],
    double U[CCMPC_HORIZON][CCMPC_NU],
    double X[CCMPC_STEPS][CCMPC_NX],
    double delta[CCMPC_HORIZON][CCMPC_K_SLOTS],
    const double pg[3],
    const CcmpcHorizonContext *hctx,
    double z_req_mat[CCMPC_HORIZON][CCMPC_K_SLOTS],
    const double q_tgt_seq[CCMPC_STEPS][4],
    const int slot_is_dyn[CCMPC_K_SLOTS],
    const int act_k[CCMPC_HORIZON * CCMPC_K_SLOTS],
    const int act_s[CCMPC_HORIZON * CCMPC_K_SLOTS],
    int n_act,
    int risk_mode,
    int min_iters,
    int hard_iters,
    double d_min,
    double d_max,
    double eps_cap
) {
    double Uc[CCMPC_HORIZON][CCMPC_NU];
    double Xc[CCMPC_STEPS][CCMPC_NX];
    double gU[CCMPC_HORIZON][CCMPC_NU];
    double gdelta[CCMPC_HORIZON][CCMPC_K_SLOTS];
    double hdelta[CCMPC_HORIZON][CCMPC_K_SLOTS];
    double U_prev_it[CCMPC_HORIZON][CCMPC_NU];
    double gU_prev_it[CCMPC_HORIZON][CCMPC_NU];
    double fov_n_cur[CCMPC_HORIZON][5][3];
    double D_sc[CCMPC_NU] = {5.0e-3, 1.5e-6, 1.5e-6, 3.0e-7};
    double step_lim[CCMPC_NU] = {0.05, 0.0012, 0.0012, 0.0003};
    double alphas[9] = {1.0, 0.4, 0.16, 0.06, 0.02, 0.006, 0.0015, 0.0003, 0.00005};
    double u_lb[CCMPC_NU] = {CCMPC_U_LB_0, CCMPC_U_LB_RP, CCMPC_U_LB_RP, CCMPC_U_LB_YAW};
    double u_ub[CCMPC_NU] = {CCMPC_U_UB_0, CCMPC_U_UB_RP, CCMPC_U_UB_RP, CCMPC_U_UB_YAW};
    int has_prev_it = 0;
    double prev_alpha = 1.0;
    int k, j, it, ai;

    build_traj_fov_normals(X, fov_n_cur);
    if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED && n_act > 0) {
        solve_delta_kkt_exact(X, hctx, act_k, act_s, n_act, d_min, d_max, eps_cap, delta, z_req_mat);
    }

    for (it = 0; it < hard_iters; ++it) {
        double c0, gamma_U = 1.0;
        double chan_sc[CCMPC_NU];
        int imp = 0;

        if (it >= min_iters) {
            double sr_tol = 0.015;
            double fv_tol = 0.012;
            double sr = compute_traj_sum_risk(X, hctx);
            double fv = compute_fov_max_viol(X, hctx);
            if (sr <= sr_tol && fv <= fv_tol) break;
        }

        c0 = adj_grad(X, U, delta, pg, hctx, z_req_mat, q_tgt_seq, fov_n_cur, slot_is_dyn, risk_mode, gU, gdelta, hdelta);

        if (has_prev_it) {
            double sDs = 0.0, sy = 0.0, yDy = 0.0;
            for (k = 0; k < CCMPC_HORIZON; ++k) {
                for (j = 0; j < CCMPC_NU; ++j) {
                    double su = U[k][j] - U_prev_it[k][j];
                    double yu = gU[k][j] - gU_prev_it[k][j];
                    sDs += (su * su) / D_sc[j];
                    sy  += su * yu;
                    yDy += D_sc[j] * yu * yu;
                }
            }
            if (sy > 1.0e-16 && sDs > 1.0e-20 && yDy > 1.0e-20) {
                gamma_U = ((it % 2) == 1) ? (sy / yDy) : (sDs / sy);
                gamma_U = ccmpc_clamp(gamma_U, 0.06, 8.0);
            }
            if (prev_alpha < 0.20) {
                gamma_U *= 0.5;
            }
        }

        for (j = 0; j < CCMPC_NU; ++j) {
            double max_r = 1.0;
            for (k = 0; k < CCMPC_HORIZON; ++k) {
                double r = (gamma_U * D_sc[j] * fabs(gU[k][j])) / step_lim[j];
                if (r > max_r) max_r = r;
            }
            chan_sc[j] = (gamma_U * D_sc[j]) / max_r;
        }

        for (ai = 0; ai < 9; ++ai) {
            double alpha = alphas[ai];
            double gd_dot = 0.0, c_new;
            for (k = 0; k < CCMPC_HORIZON; ++k) {
                for (j = 0; j < CCMPC_NU; ++j) {
                    double u_cand = ccmpc_clamp(U[k][j] - alpha * chan_sc[j] * gU[k][j], u_lb[j], u_ub[j]);
                    double du = u_cand - U[k][j];
                    Uc[k][j] = u_cand;
                    gd_dot += gU[k][j] * du;
                }
            }

            if (gd_dot >= -1.0e-15) {
                break;
            }

            roll_trajectory(x_hat, Uc, CCMPC_MPC_DT, Xc);
            c_new = cost_only(Xc, Uc, delta, pg, hctx, z_req_mat, q_tgt_seq, fov_n_cur, slot_is_dyn, risk_mode);
            if (c_new <= c0 + 1.0e-4 * gd_dot || c_new < c0 - 1.0e-10) {
                memcpy(U_prev_it, U, sizeof(U_prev_it));
                memcpy(gU_prev_it, gU, sizeof(gU_prev_it));
                has_prev_it = 1;
                prev_alpha = alpha;
                memcpy(U, Uc, sizeof(Uc));
                memcpy(X, Xc, sizeof(Xc));
                imp = 1;
                break;
            }
        }

        if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED && n_act > 0 && imp) {
            solve_delta_kkt_exact(X, hctx, act_k, act_s, n_act, d_min, d_max, eps_cap, delta, z_req_mat);
        }

        if (!imp) {
            if (has_prev_it) {
                has_prev_it = 0;
                prev_alpha = 1.0;
                continue;
            }
            break;
        }
    }

    if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED && n_act > 0) {
        solve_delta_kkt_exact(X, hctx, act_k, act_s, n_act, d_min, d_max, eps_cap, delta, z_req_mat);
    }
}

void joint_nmpc_init(CcmpcNmpcState *st) {
    int s;
    memset(st, 0, sizeof(*st));
    for (s = 0; s < CCMPC_K_SLOTS; ++s) st->prev_slot_ids[s] = -1;
}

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
) {
    double t_start = ccmpc_now_ms();
    double pg[3], qg[4], pg_full[3], yaw_g, yaw_step1 = 0.0;
    double q_tgt_seq[CCMPC_STEPS][4];
    double U_init[CCMPC_HORIZON][CCMPC_NU];
    double U_hom[CCMPC_HORIZON][CCMPC_NU];
    double U[CCMPC_HORIZON][CCMPC_NU];
    double X[CCMPC_STEPS][CCMPC_NX], X_cand[CCMPC_STEPS][CCMPC_NX];
    double delta_alloc[CCMPC_HORIZON][CCMPC_K_SLOTS];
    double z_req_uni[CCMPC_HORIZON][CCMPC_K_SLOTS];
    double min_dw_s[CCMPC_K_SLOTS];
    int c_node_s[CCMPC_K_SLOTS];
    double best_cost, cand_cost, best_fov_viol, cand_fov_viol;
    double b_used = 0.0, sum_req = 0.0, fov_viol_max = 0.0;
    double inv_sqrt2 = 0.70710678118654752440;
    double sqrt2 = 1.41421356237309504880;
    double d_min, d_max, eps_cap;
    int act_k[CCMPC_HORIZON * CCMPC_K_SLOTS];
    int act_s[CCMPC_HORIZON * CCMPC_K_SLOTS];
    int slot_is_dyn[CCMPC_K_SLOTS];
    int n_act;
    int risk_mode = (st->risk_mode == CCMPC_RISK_MODE_UNIFORM)
        ? CCMPC_RISK_MODE_UNIFORM
        : CCMPC_RISK_MODE_OPTIMIZED;
    int k, s, j;

    pg_full[0] = goal_state[0]; pg_full[1] = goal_state[1]; pg_full[2] = goal_state[2];
    qg[0] = goal_state[3]; qg[1] = goal_state[4]; qg[2] = goal_state[5]; qg[3] = goal_state[6];
    yaw_g = atan2(2.0*(qg[0]*qg[3] + qg[1]*qg[2]), 1.0 - 2.0*(qg[2]*qg[2] + qg[3]*qg[3]));

    /* 1. DP+APF warm-start generator + per-stage precomputed lookahead yaw target */
    guidance_warmstart_generator(st, goal_state, hctx, x_hat, pg, U_init);
    compute_q_tgt_seq(st, hctx, pg, pg_full, qg, yaw_g, q_tgt_seq, &yaw_step1);
    st->prev_target_yaw = yaw_step1;
    st->has_target_yaw = 1;

    /* Pure shifted U_prev without blending against U_init */
    if (st->has_u_prev) {
        for (k = 0; k < CCMPC_HORIZON; ++k) {
            int src_k = (k + 1 < CCMPC_HORIZON) ? (k + 1) : (CCMPC_HORIZON - 1);
            for (j = 0; j < CCMPC_NU; ++j) {
                U[k][j] = st->U_prev[src_k][j];
            }
        }
    } else {
        double X_tmp[CCMPC_STEPS][CCMPC_NX];
        roll_trajectory(x_hat, U_init, CCMPC_MPC_DT, X_tmp);
        if (compute_fov_max_viol(X_tmp, hctx) <= 0.030 || compute_traj_sum_risk(X_tmp, hctx) <= 0.10) {
            memcpy(U, U_init, sizeof(U));
        } else {
            double U_pd[CCMPC_HORIZON][CCMPC_NU];
            build_t0_pd_controls(x_hat, goal_state, U_pd, X_tmp);
            if (compute_traj_sum_risk(X_tmp, hctx) < 0.25) {
                memcpy(U, U_pd, sizeof(U));
            } else {
                memcpy(U, U_init, sizeof(U));
            }
        }
    }

    /* 2. Init Risk Allocation Matrix + Candidate Seed & FOV-Gated Homotopy */
    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
        int is_d = 0;
        if (hctx->slot_active[s]) {
            double vs = ccmpc_norm3(hctx->slot_vel[s]);
            int tid = hctx->slot_track_id[s];
            if (tid >= 1 && tid <= CCMPC_MAX_TRACKS) {
                if (vs > CCMPC_DYN_SPEED_THR) st->track_dyn[tid - 1] = 1;
                is_d = (int)st->track_dyn[tid - 1];
            } else if (vs > CCMPC_DYN_SPEED_THR) {
                is_d = 1;
            }
        }
        slot_is_dyn[s] = is_d;
    }
    n_act = build_active_cell_list(hctx, act_k, act_s);
    get_delta_bounds(n_act, &d_min, &d_max, &eps_cap);
    if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED) {
        eps_cap = 0.092;
    }
    init_risk_matrix(st, hctx, act_k, act_s, n_act, delta_alloc);
    compute_z_req_matrix(hctx, delta_alloc, z_req_uni);

    {
        double fov_n_tmp[CCMPC_HORIZON][5][3];
        roll_trajectory(x_hat, U, CCMPC_MPC_DT, X);
        if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED && n_act > 0) {
            solve_delta_kkt_exact(X, hctx, act_k, act_s, n_act, d_min, d_max, eps_cap, delta_alloc, z_req_uni);
        }
        build_traj_fov_normals(X, fov_n_tmp);
        best_cost = cost_only(X, U, delta_alloc, pg, hctx, z_req_uni, q_tgt_seq, fov_n_tmp, slot_is_dyn, risk_mode);
        best_fov_viol = compute_fov_max_viol(X, hctx);
    }

    if (st->has_u_prev) {
        double best_sr = compute_traj_sum_risk(X, hctx);
        double cand_delta[CCMPC_HORIZON][CCMPC_K_SLOTS];
        double cand_zreq[CCMPC_HORIZON][CCMPC_K_SLOTS];
        double cand_fov_n[CCMPC_HORIZON][5][3];
        roll_trajectory(x_hat, U_init, CCMPC_MPC_DT, X_cand);
        build_traj_fov_normals(X_cand, cand_fov_n);
        if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED && n_act > 0) {
            solve_delta_kkt_exact(X_cand, hctx, act_k, act_s, n_act, d_min, d_max, eps_cap, cand_delta, cand_zreq);
            cand_cost = cost_only(X_cand, U_init, cand_delta, pg, hctx, cand_zreq, q_tgt_seq, cand_fov_n, slot_is_dyn, risk_mode);
        } else {
            cand_cost = cost_only(X_cand, U_init, delta_alloc, pg, hctx, z_req_uni, q_tgt_seq, cand_fov_n, slot_is_dyn, risk_mode);
        }
        cand_fov_viol = compute_fov_max_viol(X_cand, hctx);
        if (((best_sr > 0.08 || best_fov_viol > 0.020) && cand_cost < best_cost && cand_fov_viol <= best_fov_viol) ||
            (cand_cost < best_cost && (cand_fov_viol <= 0.008 || cand_fov_viol < best_fov_viol))) {
            best_cost = cand_cost;
            best_fov_viol = cand_fov_viol;
            memcpy(U, U_init, sizeof(U));
            memcpy(X, X_cand, sizeof(X));
            if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED && n_act > 0) {
                memcpy(delta_alloc, cand_delta, sizeof(delta_alloc));
                memcpy(z_req_uni, cand_zreq, sizeof(z_req_uni));
            }
        }
    }

    /* Evaluate Left/Right/Over homotopy branches only if unsafe or high FOV violation */
    {
        double best_obs_viol = 0.0;
        double best_sr_h = compute_traj_sum_risk(X, hctx);
        int do_hom = 0;
        for (k = 1; k < CCMPC_STEPS; ++k) {
            for (s = 0; s < CCMPC_K_SLOTS; ++s) {
                double y[3], dw, vv;
                if (!hctx->slot_active[s]) continue;
                compute_whitened_dist(X[k], hctx->slot_pred[s][k], hctx->slot_s_mat[s], y, &dw);
                vv = 1.05 - dw;
                if (vv > best_obs_viol) best_obs_viol = vv;
            }
        }
        do_hom = (best_obs_viol > 0.05 || best_sr_h > 0.08 || best_fov_viol > 0.03);
        if (do_hom) {
            double fwd[2], fn, ux, uy;
            double offs[3][3];
            int b_idx;
            fwd[0] = pg_full[0] - x_hat[0];
            fwd[1] = pg_full[1] - x_hat[1];
            fn = sqrt(fwd[0]*fwd[0] + fwd[1]*fwd[1]);
            if (fn > 1.0e-4) { ux = fwd[0] / fn; uy = fwd[1] / fn; }
            else { ux = 0.0; uy = 1.0; }
            offs[0][0] = -0.85 * uy; offs[0][1] =  0.85 * ux; offs[0][2] = 0.0;
            offs[1][0] =  0.85 * uy; offs[1][1] = -0.85 * ux; offs[1][2] = 0.0;
            offs[2][0] =  0.0;       offs[2][1] =  0.0;       offs[2][2] = 0.75;
            for (b_idx = 0; b_idx < 3; ++b_idx) {
                double cand_obs_viol = 0.0;
                double cand_sr_h;
                int fov_ok, better_obs, better_fov;
                roll_homotopy_branch(x_hat, pg, pg_full, qg, offs[b_idx], U_hom);
                roll_trajectory(x_hat, U_hom, CCMPC_MPC_DT, X_cand);
                for (k = 1; k < CCMPC_STEPS; ++k) {
                    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
                        double y[3], dw, vv;
                        if (!hctx->slot_active[s]) continue;
                        compute_whitened_dist(X_cand[k], hctx->slot_pred[s][k], hctx->slot_s_mat[s], y, &dw);
                        vv = 1.05 - dw;
                        if (vv > cand_obs_viol) cand_obs_viol = vv;
                    }
                }
                cand_sr_h = compute_traj_sum_risk(X_cand, hctx);
                if (risk_mode == CCMPC_RISK_MODE_OPTIMIZED && n_act > 0) {
                    double h_delta[CCMPC_HORIZON][CCMPC_K_SLOTS];
                    double h_zreq[CCMPC_HORIZON][CCMPC_K_SLOTS];
                    double h_fov_n[CCMPC_HORIZON][5][3];
                    build_traj_fov_normals(X_cand, h_fov_n);
                    solve_delta_kkt_exact(X_cand, hctx, act_k, act_s, n_act, d_min, d_max, eps_cap, h_delta, h_zreq);
                    cand_cost = cost_only(X_cand, U_hom, h_delta, pg, hctx, h_zreq, q_tgt_seq, h_fov_n, slot_is_dyn, risk_mode);
                    cand_fov_viol = compute_fov_max_viol(X_cand, hctx);
                    fov_ok = (cand_fov_viol <= 0.008 || cand_fov_viol <= best_fov_viol + 0.001);
                    better_obs = (cand_obs_viol < best_obs_viol - 0.05 && cand_cost < best_cost);
                    better_fov = (best_fov_viol > 0.02 && cand_fov_viol < best_fov_viol - 0.02 && cand_obs_viol <= best_obs_viol + 0.02);
                    if (fov_ok && (better_obs || better_fov)) {
                        best_cost = cand_cost;
                        best_obs_viol = cand_obs_viol;
                        best_sr_h = cand_sr_h;
                        best_fov_viol = cand_fov_viol;
                        memcpy(U, U_hom, sizeof(U));
                        memcpy(X, X_cand, sizeof(X));
                        memcpy(delta_alloc, h_delta, sizeof(delta_alloc));
                        memcpy(z_req_uni, h_zreq, sizeof(z_req_uni));
                    }
                } else {
                    double h_fov_n[CCMPC_HORIZON][5][3];
                    build_traj_fov_normals(X_cand, h_fov_n);
                    cand_cost = cost_only(X_cand, U_hom, delta_alloc, pg, hctx, z_req_uni, q_tgt_seq, h_fov_n, slot_is_dyn, risk_mode);
                    cand_fov_viol = compute_fov_max_viol(X_cand, hctx);
                    fov_ok = (cand_fov_viol <= 0.008 || cand_fov_viol <= best_fov_viol + 0.001);
                    better_obs = (cand_obs_viol < best_obs_viol - 0.05 && cand_cost < best_cost);
                    better_fov = (best_fov_viol > 0.02 && cand_fov_viol < best_fov_viol - 0.02 && cand_obs_viol <= best_obs_viol + 0.02);
                    if (fov_ok && (better_obs || better_fov)) {
                        best_cost = cand_cost;
                        best_obs_viol = cand_obs_viol;
                        best_sr_h = cand_sr_h;
                        best_fov_viol = cand_fov_viol;
                        memcpy(U, U_hom, sizeof(U));
                        memcpy(X, X_cand, sizeof(X));
                    }
                }
            }
        }
    }

    /* 3. Simultaneous (U, delta) SPG Optimization (OPTIMIZED) vs Fixed-Delta SPG (UNIFORM) */
    {
        int min_i = 26;
        int hard_i = st->has_u_prev ? 64 : 80;
        run_spg_opt(
            x_hat, U, X, delta_alloc, pg, hctx, z_req_uni, q_tgt_seq, slot_is_dyn,
            act_k, act_s, n_act, risk_mode, min_i, hard_i, d_min, d_max, eps_cap
        );
    }

    /* 4. Evaluate Boole budget, actual joint risk, FOV violations & per-slot critical output */
    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
        min_dw_s[s] = 1.0e9;
        c_node_s[s] = 0;
        st->prev_slot_ids[s] = hctx->slot_track_id[s];
    }
    fov_viol_max = compute_fov_max_viol(X, hctx);
    for (k = 0; k < CCMPC_HORIZON; ++k) {
        for (s = 0; s < CCMPC_K_SLOTS; ++s) {
            double dk = delta_alloc[k][s];
            if (!hctx->slot_active[s] || hctx->slot_sigma_w[k + 1][s] <= 1.0e-12) continue;
            b_used += dk;
            {
                double y[3], dw, sw;
                compute_whitened_dist(X[k + 1], hctx->slot_pred[s][k + 1], hctx->slot_s_mat[s], y, &dw);
                sw = hctx->slot_sigma_w[k + 1][s];
                sum_req += 0.5 * ccmpc_erfc(((dw - 1.0) / sw) * inv_sqrt2);
                if (dw < min_dw_s[s]) { min_dw_s[s] = dw; c_node_s[s] = k; }
            }
        }
    }

    for (s = 0; s < CCMPC_K_SLOTS; ++s) {
        if (!hctx->slot_active[s]) {
            delta_crit_out[s] = 0.0;
            sigma_w_crit_out[s] = 0.0;
            r_safe_crit_out[s] = 1.0;
        } else {
            int kc = c_node_s[s];
            double dk = delta_alloc[kc][s];
            double sw = hctx->slot_sigma_w[kc + 1][s];
            double z_k = (sw > 1.0e-12 && dk > 0.0)
                ? (sqrt2 * ccmpc_erfinv(1.0 - 2.0 * ccmpc_clamp(dk, 1.0e-9, 0.499999)))
                : 0.0;
            delta_crit_out[s] = dk;
            sigma_w_crit_out[s] = sw;
            r_safe_crit_out[s] = 1.0 + z_k * sw;
        }
    }

    *budget_used = b_used;
    *sum_actual_risk_out = sum_req;
    *fov_max_viol_out = fov_viol_max;
    *is_safe = (b_used <= CCMPC_TOTAL_EPS + 1.0e-8) &&
               (sum_req <= CCMPC_TOTAL_EPS + 0.005) &&
               (fov_viol_max <= 0.02);

    /* Store state for receding horizon & export U[0], X[1] with NaN guard */
    memcpy(st->delta_prev, delta_alloc, sizeof(delta_alloc));
    st->has_delta_prev = 1;
    memcpy(st->U_prev, U, sizeof(U));
    memcpy(st->X_prev, X, sizeof(X));
    st->has_u_prev = 1;

    {
        double u_lb[CCMPC_NU] = {CCMPC_U_LB_0, CCMPC_U_LB_RP, CCMPC_U_LB_RP, CCMPC_U_LB_YAW};
        double u_ub[CCMPC_NU] = {CCMPC_U_UB_0, CCMPC_U_UB_RP, CCMPC_U_UB_RP, CCMPC_U_UB_YAW};
        int finite_ok = 1;
        for (j = 0; j < CCMPC_NU; ++j) {
            if (!(U[0][j] >= -1.0e6 && U[0][j] <= 1.0e6)) finite_ok = 0;
        }
        if (finite_ok) {
            for (j = 0; j < CCMPC_NU; ++j) u_nmpc[j] = ccmpc_clamp(U[0][j], u_lb[j], u_ub[j]);
            for (k = 0; k < CCMPC_NX; ++k) x_ref_next[k] = X[1][k];
        } else {
            for (j = 0; j < CCMPC_NU; ++j) u_nmpc[j] = 0.0;
            for (k = 0; k < CCMPC_NX; ++k) x_ref_next[k] = x_hat[k];
        }
    }

    *solve_time_ms = ccmpc_now_ms() - t_start;
}
