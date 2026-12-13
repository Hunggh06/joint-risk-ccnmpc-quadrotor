#ifndef QUAD_DYNAMICS_H
#define QUAD_DYNAMICS_H

#include "ccmpc_types.h"

double ccmpc_erf(double x);
double ccmpc_erfc(double x);
double ccmpc_erfinv(double x);
double ccmpc_clamp(double v, double lo, double hi);
double ccmpc_norm3(const double v[3]);
double ccmpc_dot(const double *a, const double *b, int n);
void ccmpc_quat_norm(double q[4]);
void ccmpc_quat_to_rot(const double q[4], double R[9]);
void ccmpc_quat_to_euler(const double q[4], double *roll, double *pitch, double *yaw);
void ccmpc_quat_error_so3(const double q_ref[4], const double q_hat[4], double e_q[3]);

void quad_ode(const double x[CCMPC_NX], const double u[CCMPC_NU], double dx[CCMPC_NX]);
void quad_rk4_step(const double x[CCMPC_NX], const double u[CCMPC_NU], double dt, double x_next[CCMPC_NX]);
void quad_cj(const double x[CCMPC_NX], const double u[CCMPC_NU],
             double Jc[CCMPC_NX * CCMPC_NX], double Bc[CCMPC_NX * CCMPC_NU]);
void quad_rk4_jacobian(const double x[CCMPC_NX], const double u[CCMPC_NU], double dt,
                       double Ak[CCMPC_NX * CCMPC_NX], double Bk[CCMPC_NX * CCMPC_NU]);

#endif /* QUAD_DYNAMICS_H */
