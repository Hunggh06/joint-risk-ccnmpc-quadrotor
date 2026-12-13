#include "ccmpc_api.h"
#include "env_corridor.h"
#include "quad_dynamics.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #define MKDIR(d) CreateDirectoryA(d, NULL)
#else
  #include <sys/stat.h>
  #define MKDIR(d) mkdir(d, 0755)
#endif

#ifndef CCMPC_DEFAULT_RISK_MODE
  #define CCMPC_DEFAULT_RISK_MODE CCMPC_RISK_MODE_OPTIMIZED
#endif

static int cmp_double(const void *a, const void *b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

static int parse_positive_finite_double(const char *s, double *out_val) {
    const char *p = s;
    double mantissa = 0.0;
    long frac_exp = 0L;
    long exp10 = 0L;
    int digits = 0;
    int sig_digits = 0;
    int seen_dot = 0;
    double val = 0.0;

    if (!s || !out_val || s[0] == '\0') return 0;

    if (*p == '+') {
        ++p;
    } else if (*p == '-') {
        return 0;
    }

    while (*p != '\0') {
        if (*p >= '0' && *p <= '9') {
            int d = *p - '0';
            ++digits;
            if (sig_digits == 0 && d == 0) {
                if (seen_dot) {
                    if (frac_exp <= -1000000L) return 0;
                    --frac_exp;
                }
            } else if (sig_digits < 15) {
                mantissa = mantissa * 10.0 + (double)d;
                ++sig_digits;
                if (seen_dot) {
                    if (frac_exp <= -1000000L) return 0;
                    --frac_exp;
                }
            } else {
                if (!seen_dot) {
                    if (frac_exp >= 1000000L) return 0;
                    ++frac_exp;
                }
            }
            ++p;
        } else if (*p == '.' && !seen_dot) {
            seen_dot = 1;
            ++p;
        } else {
            break;
        }
    }

    if (digits == 0) return 0;

    exp10 = frac_exp;
    if (*p == 'e' || *p == 'E') {
        int exp_sign = 1;
        int exp_digits = 0;
        long exp_val = 0L;
        ++p;
        if (*p == '+') {
            ++p;
        } else if (*p == '-') {
            exp_sign = -1;
            ++p;
        }
        while (*p >= '0' && *p <= '9') {
            ++exp_digits;
            if (exp_val < 10000000L) {
                exp_val = exp_val * 10L + (long)(*p - '0');
            }
            ++p;
        }
        if (exp_digits == 0) return 0;
        exp10 += (long)exp_sign * exp_val;
    }

    if (*p != '\0') return 0;
    if (mantissa <= 0.0) return 0;

    while (mantissa >= 10.0) {
        mantissa /= 10.0;
        ++exp10;
    }

    /* Bound base-10 exponent strictly before scaling to avoid overflow/underflow/UB. */
    if (exp10 > 308L || (exp10 == 308L && mantissa >= 1.7976931348623)) {
        return 0;
    }
    if (exp10 < -307L) {
        return 0;
    }

    if (exp10 >= 0L) {
        double scale = 1.0;
        double base = 10.0;
        long e = exp10;
        while (e > 0L) {
            if (e & 1L) scale *= base;
            e >>= 1;
            if (e > 0L) base *= base;
        }
        val = mantissa * scale;
    } else {
        double scale = 1.0;
        double base = 10.0;
        long e = -exp10;
        while (e > 0L) {
            if (e & 1L) scale *= base;
            e >>= 1;
            if (e > 0L) base *= base;
        }
        val = mantissa / scale;
    }

    if (!(val > 0.0) || val != val) return 0;
    *out_val = val;
    return 1;
}

static void print_usage(const char *prog) {
    fprintf(stderr, "Usage: %s [--mode optimized|uniform] [--out <csv_path>] [--duration <sec>]\n", prog);
}

int main(int argc, char **argv) {
    double sim_duration = CCMPC_DURATION_S;
    int n_mpc_steps = CCMPC_N_SIM_STEPS;
    const int substeps = 10;
    int risk_mode = CCMPC_DEFAULT_RISK_MODE;
    const char *csv_path = NULL;
    double x_true[CCMPC_NX], obs_pos[CCMPC_N_OBS][3], goal_state[7], c_vec[CCMPC_N_CLR];
    double solve_times[CCMPC_N_SIM_STEPS];
    double prev_pos[3];
    CcmpcController *ctrl;
    CcmpcStepOutput out;
    FILE *fp;
    double min_clr_global = 1e9, min_clr_t = 0.0, min_clr_pos[3] = {0, 0, 0};
    double min_gd = 1e9, min_gd_t = 0.0, gd_end = 0.0, path_len = 0.0, t_reach = -1.0;
    double max_bgt = 0.0, max_risk = 0.0, max_fov_v = 0.0, max_sn = 0.0;
    double u_cmd_sq_sum = 0.0;
    double ep_dmin = 1e9, ep_dmax = 0.0, ep_rtmax = 0.0;
    double sum_rt_near = 0.0, sum_rt_near_close = 0.0, sum_d_near_close = 0.0;
    int num_neg = 0, gt50 = 0, safe_ticks = 0, cnt_close = 0, cnt_active_ticks = 0;
    int max_trk = 0, sum_slots = 0, fov_viol_ticks = 0;
    int t0_trk = -1, t0_slots = -1;
    int k, s, i, argi;
    double t_wall0, t_wall_ms;

    for (argi = 1; argi < argc; ++argi) {
        if (strcmp(argv[argi], "--mode") == 0) {
            if (argi + 1 >= argc) {
                print_usage(argv[0]);
                return 2;
            }
            ++argi;
            if (strcmp(argv[argi], "uniform") == 0) {
                risk_mode = CCMPC_RISK_MODE_UNIFORM;
            } else if (strcmp(argv[argi], "optimized") == 0) {
                risk_mode = CCMPC_RISK_MODE_OPTIMIZED;
            } else {
                print_usage(argv[0]);
                return 2;
            }
        } else if (strcmp(argv[argi], "uniform") == 0) {
            risk_mode = CCMPC_RISK_MODE_UNIFORM;
        } else if (strcmp(argv[argi], "optimized") == 0) {
            risk_mode = CCMPC_RISK_MODE_OPTIMIZED;
        } else if (strcmp(argv[argi], "--out") == 0) {
            if (argi + 1 >= argc) {
                print_usage(argv[0]);
                return 2;
            }
            csv_path = argv[++argi];
        } else if (strcmp(argv[argi], "--duration") == 0) {
            const char *dur_str;
            double dur_val = 0.0;
            if (argi + 1 >= argc) {
                print_usage(argv[0]);
                return 2;
            }
            dur_str = argv[++argi];
            if (!parse_positive_finite_double(dur_str, &dur_val)) {
                print_usage(argv[0]);
                return 2;
            }
            if (dur_val < CCMPC_MPC_DT) dur_val = CCMPC_MPC_DT;
            if (dur_val > CCMPC_DURATION_S) dur_val = CCMPC_DURATION_S;
            sim_duration = dur_val;
            n_mpc_steps = (int)floor(sim_duration / CCMPC_MPC_DT + 0.5) + 1;
            if (n_mpc_steps < 2) n_mpc_steps = 2;
            if (n_mpc_steps > CCMPC_N_SIM_STEPS) n_mpc_steps = CCMPC_N_SIM_STEPS;
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!csv_path) {
        csv_path = (risk_mode == CCMPC_RISK_MODE_UNIFORM)
            ? "outputs/ccmpc_c_uniform_telemetry.csv"
            : "outputs/ccmpc_c_optimized_telemetry.csv";
    }

    MKDIR("outputs");
    ctrl = ccmpc_create();
    if (!ctrl) {
        fprintf(stderr, "Failed to allocate CcmpcController\n");
        return 1;
    }
    ccmpc_set_risk_mode(ctrl, risk_mode);

    env_get_start_state(x_true);
    env_get_goal_state(goal_state);
    prev_pos[0] = x_true[0]; prev_pos[1] = x_true[1]; prev_pos[2] = x_true[2];

    fp = fopen(csv_path, "w");
    if (fp) {
        fprintf(fp, "t,px,py,pz,vx,vy,vz,min_clearance_m,goal_dist_m,budget_used,s_norm_smc,solve_time_ms,is_safe,delta_min_step1,delta_max_step1,r_safe_max_step1,delta_nearest,r_safe_nearest,n_voxels,n_tracks,sum_actual_risk,fov_max_viol_m\n");
    }

    t_wall0 = ccmpc_now_ms();
    for (k = 0; k < n_mpc_steps; ++k) {
        double t = (double)k * CCMPC_MPC_DT;
        double clr_k = 0.0, gd_k = 0.0;
        double dmin_k = 1e9, dmax_k = 0.0, rtmax_k = 0.0;
        double min_obs_c = 1e9, d_near_k = 0.0, rt_near_k = 0.0;
        double best_dw2 = 1e18;
        int s_near = -1;

        env_get_obs_pos_true(t, obs_pos);
        ccmpc_step(ctrl, x_true, &obs_pos[0][0], &out);

        if (k == 0) {
            t0_trk = out.n_tracks_total;
            t0_slots = out.n_slots_used;
        }
        if (out.n_tracks_total > max_trk) max_trk = out.n_tracks_total;
        sum_slots += out.n_slots_used;

        solve_times[k] = out.solve_time_ms;
        if (out.solve_time_ms > 50.0) gt50++;
        if (out.is_safe != 0) safe_ticks++;
        if (out.budget_used > max_bgt) max_bgt = out.budget_used;
        if (out.sum_actual_risk > max_risk) max_risk = out.sum_actual_risk;
        if (out.fov_max_viol_m > max_fov_v) max_fov_v = out.fov_max_viol_m;
        if (out.fov_max_viol_m > 0.05) fov_viol_ticks++;
        if (out.s_norm_smc > max_sn) max_sn = out.s_norm_smc;
        for (i = 0; i < CCMPC_K_SLOTS; ++i) {
            if (out.slot_active[i] != 0) {
                double ax = out.slot_semi_axes[i][0] + CCMPC_INFLATION_M;
                double ay = out.slot_semi_axes[i][1] + CCMPC_INFLATION_M;
                double az = out.slot_semi_axes[i][2] + CCMPC_INFLATION_M;
                double dx = (x_true[0] - out.slot_obs_hat[i][0]) / ((ax > 0.05) ? ax : 0.05);
                double dy = (x_true[1] - out.slot_obs_hat[i][1]) / ((ay > 0.05) ? ay : 0.05);
                double dz = (x_true[2] - out.slot_obs_hat[i][2]) / ((az > 0.05) ? az : 0.05);
                double dw2 = dx * dx + dy * dy + dz * dz;
                if (out.slot_delta_crit[i] < dmin_k) dmin_k = out.slot_delta_crit[i];
                if (out.slot_delta_crit[i] > dmax_k) dmax_k = out.slot_delta_crit[i];
                if (out.slot_r_safe_crit[i] > rtmax_k) rtmax_k = out.slot_r_safe_crit[i];
                if (dw2 < best_dw2) {
                    best_dw2 = dw2;
                    s_near = i;
                }
            }
        }
        if (s_near >= 0) {
            d_near_k = out.slot_delta_crit[s_near];
            rt_near_k = out.slot_r_safe_crit[s_near];
            if (dmin_k < ep_dmin) ep_dmin = dmin_k;
            if (dmax_k > ep_dmax) ep_dmax = dmax_k;
            if (rtmax_k > ep_rtmax) ep_rtmax = rtmax_k;
            sum_rt_near += rt_near_k;
            cnt_active_ticks++;
        } else {
            dmin_k = 0.0;
            dmax_k = 0.0;
            rtmax_k = 0.0;
        }

        if (k >= 1) {
            double dx = x_true[0] - prev_pos[0];
            double dy = x_true[1] - prev_pos[1];
            double dz = x_true[2] - prev_pos[2];
            path_len += sqrt(dx * dx + dy * dy + dz * dz);
        }
        prev_pos[0] = x_true[0]; prev_pos[1] = x_true[1]; prev_pos[2] = x_true[2];

        env_compute_clearance_vec(x_true, t, c_vec, &clr_k);
        for (i = 0; i < CCMPC_N_OBS; ++i) {
            if (c_vec[i] < min_obs_c) min_obs_c = c_vec[i];
        }
        if (s_near >= 0 && min_obs_c < 1.2) {
            sum_rt_near_close += rt_near_k;
            sum_d_near_close += d_near_k;
            cnt_close++;
        }
        gd_k = sqrt((x_true[0] - goal_state[0])*(x_true[0] - goal_state[0]) +
                    (x_true[1] - goal_state[1])*(x_true[1] - goal_state[1]) +
                    (x_true[2] - goal_state[2])*(x_true[2] - goal_state[2]));

        if (clr_k < 0.0) num_neg++;
        if (clr_k < min_clr_global) {
            min_clr_global = clr_k; min_clr_t = t;
            min_clr_pos[0] = x_true[0]; min_clr_pos[1] = x_true[1]; min_clr_pos[2] = x_true[2];
        }
        if (gd_k < min_gd) { min_gd = gd_k; min_gd_t = t; }
        if (gd_k < 0.35) {
            if (t_reach < 0.0) t_reach = t;
        } else {
            t_reach = -1.0;
        }
        gd_end = gd_k;

        if (fp) {
            fprintf(fp, "%.3f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.6f,%.5f,%.4f,%d,%.8f,%.8f,%.5f,%.8f,%.5f,%d,%d,%.6f,%.5f\n",
                    t, x_true[0], x_true[1], x_true[2], x_true[3], x_true[4], x_true[5],
                    clr_k, gd_k, out.budget_used, out.s_norm_smc, out.solve_time_ms, out.is_safe,
                    dmin_k, dmax_k, rtmax_k, d_near_k, rt_near_k,
                    out.n_voxels_confirmed, out.n_tracks_total, out.sum_actual_risk, out.fov_max_viol_m);
        }

        if (k < n_mpc_steps - 1) {
            double u2 = out.u_cmd[0]*out.u_cmd[0] + out.u_cmd[1]*out.u_cmd[1]
                      + out.u_cmd[2]*out.u_cmd[2] + out.u_cmd[3]*out.u_cmd[3];
            u_cmd_sq_sum += u2 * CCMPC_MPC_DT;
            for (s = 0; s < substeps; ++s) {
                double ts = t + (double)s * CCMPC_PLANT_DT;
                double clr_sub = 0.0;
                quad_rk4_step(x_true, out.u_cmd, CCMPC_PLANT_DT, x_true);
                env_compute_clearance_vec(x_true, ts + CCMPC_PLANT_DT, c_vec, &clr_sub);
                if (clr_sub < min_clr_global) {
                    min_clr_global = clr_sub; min_clr_t = ts + CCMPC_PLANT_DT;
                    min_clr_pos[0] = x_true[0]; min_clr_pos[1] = x_true[1]; min_clr_pos[2] = x_true[2];
                }
            }
        }
    }
    t_wall_ms = ccmpc_now_ms() - t_wall0;

    if (fp) fclose(fp);

    {
        double sorted[CCMPC_N_SIM_STEPS], sum = 0.0, mean_st, med_st, p95_st;
        int p95_idx = (int)(0.95 * n_mpc_steps) - 1;
        for (k = 0; k < n_mpc_steps; ++k) {
            sorted[k] = solve_times[k];
            sum += solve_times[k];
        }
        qsort(sorted, (size_t)n_mpc_steps, sizeof(double), cmp_double);
        mean_st = sum / (double)n_mpc_steps;
        med_st = sorted[n_mpc_steps / 2];
        if (p95_idx < 0) p95_idx = 0;
        if (p95_idx >= n_mpc_steps) p95_idx = n_mpc_steps - 1;
        p95_st = sorted[p95_idx];

        printf("================================================================\n");
        if (risk_mode == CCMPC_RISK_MODE_UNIFORM) {
            printf("  CC-NMPC UNIFORM (Fixed delta=0.000500) + Known-Obs + 5-Face FOV + SMC (Pure C)\n");
        } else {
            printf("  CC-NMPC OPTIMIZED (Joint Risk) + Known-Obs + 5-Face FOV + SMC (Pure C)\n");
        }
        printf("================================================================\n");
        printf("Total %.2fs runtime : %.2f ms (%.3f s)\n", sim_duration, t_wall_ms, t_wall_ms / 1000.0);
        printf("min_clearance_m     : %.4f m at t=%.2f s, pos=[%.2f, %.2f, %.2f]\n",
               min_clr_global, min_clr_t, min_clr_pos[0], min_clr_pos[1], min_clr_pos[2]);
        printf("num_neg_clearance   : %d\n", num_neg);
        printf("min_goal_dist       : %.4f m at t=%.2f s (t_reach=%.2f s)\n", min_gd, min_gd_t, t_reach);
        printf("goal_dist_end       : %.4f m, pos_end=[%.2f, %.2f, %.2f]\n",
               gd_end, x_true[0], x_true[1], x_true[2]);
        printf("path_length_m       : %.4f m (u_cmd_L2=%.6f)\n", path_len, sqrt(u_cmd_sq_sum));
        printf("safe_ticks          : %d / %d\n", safe_ticks, n_mpc_steps);
        printf("max_budget_used     : %.6f (sum_actual_risk_max=%.6f)\n", max_bgt, max_risk);
        printf("known_obs_t0        : tracks=%d/%d (max=%d), slots_t0=%d/%d, mean_slots_used=%.2f/%d\n",
               t0_trk, CCMPC_N_OBS, max_trk, t0_slots, CCMPC_K_SLOTS,
               (double)sum_slots / (double)n_mpc_steps, CCMPC_K_SLOTS);
        printf("fov_5face_constraint: fov_max_viol_m=%.4f m (ticks>0.05m=%d)\n", max_fov_v, fov_viol_ticks);
        printf("delta_step1_range   : [%.6f, %.6f]\n",
               (cnt_active_ticks > 0) ? ep_dmin : 0.0, ep_dmax);
        printf("r_safe_step1_max    : %.4f\n", ep_rtmax);
        printf("nearest_tight       : mean=%.4f (close<1.2m: mean=%.4f, mean_delta=%.6f, n=%d)\n",
               (cnt_active_ticks > 0) ? (sum_rt_near / (double)cnt_active_ticks) : 0.0,
               (cnt_close > 0) ? (sum_rt_near_close / (double)cnt_close) : 0.0,
               (cnt_close > 0) ? (sum_d_near_close / (double)cnt_close) : 0.0,
               cnt_close);
        printf("max_s_norm          : %.4f\n", max_sn);
        printf("solve_time_ms (%d) : min=%.3f, mean=%.3f, median=%.3f, p95=%.3f, max=%.3f ms (>50ms=%d)\n",
               n_mpc_steps, sorted[0], mean_st, med_st, p95_st, sorted[n_mpc_steps - 1], gt50);
        printf("CSV saved           : %s\n", csv_path);
    }

    ccmpc_destroy(ctrl);
    return 0;
}
