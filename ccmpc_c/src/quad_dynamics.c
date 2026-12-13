#include "quad_dynamics.h"
#include <math.h>
#include <string.h>

double ccmpc_clamp(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

double ccmpc_norm3(const double v[3]) {
    return sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
}

double ccmpc_dot(const double *a, const double *b, int n) {
    double s = 0.0;
    int i;
    for (i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

static double erfc_pos_series(double x) {
    /* All-positive term series for erf(x) on 0 <= x < 2.0 */
    double inv_sqrt_pi = 0.56418958354775628695;
    double x2 = x * x;
    double term = x;
    double sum = x;
    double denom = 1.0;
    int k;
    for (k = 1; k <= 60; ++k) {
        denom += 2.0;
        term *= (2.0 * x2) / denom;
        sum += term;
        if (fabs(term) < 1e-16 * fabs(sum)) {
            break;
        }
    }
    return 1.0 - (2.0 * inv_sqrt_pi * exp(-x2) * sum);
}

static double erfc_pos_cf(double x) {
    /* Continued fraction for erfc(x) when x >= 2.0 */
    double inv_sqrt_pi = 0.56418958354775628695;
    double cf = 0.0;
    int k;
    for (k = 60; k >= 1; --k) {
        cf = (0.5 * (double)k) / (x + cf);
    }
    return (inv_sqrt_pi * exp(-x * x)) / (x + cf);
}

double ccmpc_erfc(double x) {
    if (x < 0.0) {
        double ax = -x;
        if (ax < 2.0) return 2.0 - erfc_pos_series(ax);
        return 2.0 - erfc_pos_cf(ax);
    }
    if (x < 2.0) return erfc_pos_series(x);
    return erfc_pos_cf(x);
}

double ccmpc_erf(double x) {
    return 1.0 - ccmpc_erfc(x);
}

double ccmpc_erfinv(double x) {
    double a = 0.147;
    double xc, ln, t1, y, two_over_sqrt_pi;
    int m;
    xc = ccmpc_clamp(x, -0.999999999999, 0.999999999999);
    ln = log(1.0 - xc * xc > 1e-15 ? 1.0 - xc * xc : 1e-15);
    t1 = 2.0 / (CCMPC_PI * a) + 0.5 * ln;
    y = sqrt(t1 * t1 - ln / a > 0.0 ? sqrt(t1 * t1 - ln / a) - t1 : 0.0);
    if (xc < 0.0) y = -y;
    two_over_sqrt_pi = 1.12837916709551257390;
    for (m = 0; m < 2; ++m) {
        double err = ccmpc_erf(y) - xc;
        double deriv = two_over_sqrt_pi * exp(-y * y);
        if (fabs(deriv) > 1e-15) {
            y -= err / deriv;
        }
    }
    return y;
}

void ccmpc_quat_norm(double q[4]) {
    double n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (n < 1e-9) {
        q[0] = 1.0; q[1] = 0.0; q[2] = 0.0; q[3] = 0.0;
    } else {
        double inv = 1.0 / n;
        q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
    }
}

void ccmpc_quat_to_rot(const double q_in[4], double R[9]) {
    double q[4];
    double qw, qx, qy, qz;
    q[0] = q_in[0]; q[1] = q_in[1]; q[2] = q_in[2]; q[3] = q_in[3];
    ccmpc_quat_norm(q);
    qw = q[0]; qx = q[1]; qy = q[2]; qz = q[3];
    R[0] = 1.0 - 2.0*(qy*qy + qz*qz);
    R[1] = 2.0*(qx*qy - qz*qw);
    R[2] = 2.0*(qx*qz + qy*qw);
    R[3] = 2.0*(qx*qy + qz*qw);
    R[4] = 1.0 - 2.0*(qx*qx + qz*qz);
    R[5] = 2.0*(qy*qz - qx*qw);
    R[6] = 2.0*(qx*qz - qy*qw);
    R[7] = 2.0*(qy*qz + qx*qw);
    R[8] = 1.0 - 2.0*(qx*qx + qy*qy);
}

void ccmpc_quat_to_euler(const double q_in[4], double *roll, double *pitch, double *yaw) {
    double q[4];
    double qw, qx, qy, qz, s_p;
    q[0] = q_in[0]; q[1] = q_in[1]; q[2] = q_in[2]; q[3] = q_in[3];
    ccmpc_quat_norm(q);
    qw = q[0]; qx = q[1]; qy = q[2]; qz = q[3];
    *roll = atan2(2.0*(qw*qx + qy*qz), 1.0 - 2.0*(qx*qx + qy*qy));
    s_p = ccmpc_clamp(2.0*(qw*qy - qz*qx), -1.0, 1.0);
    *pitch = asin(s_p);
    *yaw = atan2(2.0*(qw*qz + qx*qy), 1.0 - 2.0*(qy*qy + qz*qz));
}

void ccmpc_quat_error_so3(const double q_ref[4], const double q_hat[4], double e_q[3]) {
    double qr[4], qh[4], qc[4], qe[4];
    double d;
    int i;
    for (i = 0; i < 4; ++i) {
        qr[i] = q_ref[i];
        qh[i] = q_hat[i];
    }
    ccmpc_quat_norm(qr);
    ccmpc_quat_norm(qh);
    d = qr[0]*qh[0] + qr[1]*qh[1] + qr[2]*qh[2] + qr[3]*qh[3];
    if (d < 0.0) {
        for (i = 0; i < 4; ++i) qr[i] = -qr[i];
    }
    qc[0] = qh[0]; qc[1] = -qh[1]; qc[2] = -qh[2]; qc[3] = -qh[3];
    qe[0] = qc[0]*qr[0] - (qc[1]*qr[1] + qc[2]*qr[2] + qc[3]*qr[3]);
    qe[1] = qc[0]*qr[1] + qr[0]*qc[1] + (qc[2]*qr[3] - qc[3]*qr[2]);
    qe[2] = qc[0]*qr[2] + qr[0]*qc[2] + (qc[3]*qr[1] - qc[1]*qr[3]);
    qe[3] = qc[0]*qr[3] + qr[0]*qc[3] + (qc[1]*qr[2] - qc[2]*qr[1]);
    if (qe[0] < 0.0) {
        qe[0] = -qe[0]; qe[1] = -qe[1]; qe[2] = -qe[2]; qe[3] = -qe[3];
    }
    e_q[0] = 2.0 * qe[1];
    e_q[1] = 2.0 * qe[2];
    e_q[2] = 2.0 * qe[3];
}

void quad_ode(const double x[CCMPC_NX], const double u[CCMPC_NU], double dx[CCMPC_NX]) {
    double q[4];
    double qw, qx, qy, qz, wx, wy, wz, azb;
    double ax, ay, az;
    q[0] = x[6]; q[1] = x[7]; q[2] = x[8]; q[3] = x[9];
    ccmpc_quat_norm(q);
    qw = q[0]; qx = q[1]; qy = q[2]; qz = q[3];
    wx = x[10]; wy = x[11]; wz = x[12];
    azb = CCMPC_G + u[0] / CCMPC_MASS;
    ax = 2.0 * (qx*qz + qw*qy) * azb;
    ay = 2.0 * (qy*qz - qw*qx) * azb;
    az = (1.0 - 2.0*(qx*qx + qy*qy)) * azb;

    dx[0] = x[3];
    dx[1] = x[4];
    dx[2] = x[5];
    dx[3] = ax - CCMPC_D_LIN * x[3];
    dx[4] = ay - CCMPC_D_LIN * x[4];
    dx[5] = (az - CCMPC_G) - CCMPC_D_LIN * x[5];

    dx[6] = 0.5 * (-qx*wx - qy*wy - qz*wz);
    dx[7] = 0.5 * ( qw*wx + qy*wz - qz*wy);
    dx[8] = 0.5 * ( qw*wy + qz*wx - qx*wz);
    dx[9] = 0.5 * ( qw*wz + qx*wy - qy*wx);

    dx[10] = (u[1] - (CCMPC_IZZ - CCMPC_IYY)*wy*wz - CCMPC_D_ANG_X*wx) / CCMPC_IXX;
    dx[11] = (u[2] - (CCMPC_IXX - CCMPC_IZZ)*wz*wx - CCMPC_D_ANG_Y*wy) / CCMPC_IYY;
    dx[12] = (u[3] - (CCMPC_IYY - CCMPC_IXX)*wx*wy - CCMPC_D_ANG_Z*wz) / CCMPC_IZZ;
}

void quad_rk4_step(const double x[CCMPC_NX], const double u[CCMPC_NU], double dt, double x_next[CCMPC_NX]) {
    double k1[CCMPC_NX], k2[CCMPC_NX], k3[CCMPC_NX], k4[CCMPC_NX], xt[CCMPC_NX];
    int i;
    quad_ode(x, u, k1);
    for (i = 0; i < CCMPC_NX; ++i) xt[i] = x[i] + 0.5*dt*k1[i];
    quad_ode(xt, u, k2);
    for (i = 0; i < CCMPC_NX; ++i) xt[i] = x[i] + 0.5*dt*k2[i];
    quad_ode(xt, u, k3);
    for (i = 0; i < CCMPC_NX; ++i) xt[i] = x[i] + dt*k3[i];
    quad_ode(xt, u, k4);
    for (i = 0; i < CCMPC_NX; ++i) {
        x_next[i] = x[i] + (dt / 6.0) * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]);
    }
    ccmpc_quat_norm(&x_next[6]);
}

void quad_cj(const double x[CCMPC_NX], const double u[CCMPC_NU],
             double Jc[CCMPC_NX * CCMPC_NX], double Bc[CCMPC_NX * CCMPC_NU]) {
    double qw, qx, qy, qz, wx, wy, wz, azb;
    double dIxx, dIyy, dIzz;
    memset(Jc, 0, sizeof(double) * CCMPC_NX * CCMPC_NX);
    memset(Bc, 0, sizeof(double) * CCMPC_NX * CCMPC_NU);

    qw = x[6]; qx = x[7]; qy = x[8]; qz = x[9];
    wx = x[10]; wy = x[11]; wz = x[12];
    azb = CCMPC_G + u[0] / CCMPC_MASS;

    /* Jc(0:2, 3:5) = I_3 */
    Jc[0*13 + 3] = 1.0; Jc[1*13 + 4] = 1.0; Jc[2*13 + 5] = 1.0;
    /* Jc(3:5, 3:5) = -0.30 * I_3 */
    Jc[3*13 + 3] = -CCMPC_D_LIN; Jc[4*13 + 4] = -CCMPC_D_LIN; Jc[5*13 + 5] = -CCMPC_D_LIN;

    /* Jc(3:5, 6:9) */
    Jc[3*13 + 6] = 2.0*azb*qy;  Jc[3*13 + 7] = 2.0*azb*qz;  Jc[3*13 + 8] = 2.0*azb*qw;  Jc[3*13 + 9] = 2.0*azb*qx;
    Jc[4*13 + 6] = -2.0*azb*qx; Jc[4*13 + 7] = -2.0*azb*qw; Jc[4*13 + 8] = 2.0*azb*qz;  Jc[4*13 + 9] = 2.0*azb*qy;
    Jc[5*13 + 7] = -4.0*azb*qx; Jc[5*13 + 8] = -4.0*azb*qy;

    /* Jc(6:9, 6:12) */
    Jc[6*13 + 6] = 0.0;      Jc[6*13 + 7] = -0.5*wx; Jc[6*13 + 8] = -0.5*wy; Jc[6*13 + 9] = -0.5*wz;
    Jc[6*13 + 10] = -0.5*qx; Jc[6*13 + 11] = -0.5*qy; Jc[6*13 + 12] = -0.5*qz;

    Jc[7*13 + 6] = 0.5*wx;   Jc[7*13 + 7] = 0.0;     Jc[7*13 + 8] = 0.5*wz;  Jc[7*13 + 9] = -0.5*wy;
    Jc[7*13 + 10] = 0.5*qw;  Jc[7*13 + 11] = -0.5*qz; Jc[7*13 + 12] = 0.5*qy;

    Jc[8*13 + 6] = 0.5*wy;   Jc[8*13 + 7] = -0.5*wz; Jc[8*13 + 8] = 0.0;     Jc[8*13 + 9] = 0.5*wx;
    Jc[8*13 + 10] = 0.5*qz;  Jc[8*13 + 11] = 0.5*qw; Jc[8*13 + 12] = -0.5*qx;

    Jc[9*13 + 6] = 0.5*wz;   Jc[9*13 + 7] = 0.5*wy;  Jc[9*13 + 8] = -0.5*wx; Jc[9*13 + 9] = 0.0;
    Jc[9*13 + 10] = -0.5*qy; Jc[9*13 + 11] = 0.5*qx; Jc[9*13 + 12] = 0.5*qw;

    /* Jc(10:12, 10:12) */
    dIxx = (CCMPC_IZZ - CCMPC_IYY) / CCMPC_IXX;
    dIyy = (CCMPC_IXX - CCMPC_IZZ) / CCMPC_IYY;
    dIzz = (CCMPC_IYY - CCMPC_IXX) / CCMPC_IZZ;
    Jc[10*13 + 10] = -CCMPC_D_ANG_X / CCMPC_IXX; Jc[10*13 + 11] = -dIxx * wz; Jc[10*13 + 12] = -dIxx * wy;
    Jc[11*13 + 10] = -dIyy * wz; Jc[11*13 + 11] = -CCMPC_D_ANG_Y / CCMPC_IYY; Jc[11*13 + 12] = -dIyy * wx;
    Jc[12*13 + 10] = -dIzz * wy; Jc[12*13 + 11] = -dIzz * wx; Jc[12*13 + 12] = -CCMPC_D_ANG_Z / CCMPC_IZZ;

    /* Bc (13x4) */
    Bc[3*4 + 0] = 2.0 * (qw*qy + qx*qz) / CCMPC_MASS;
    Bc[4*4 + 0] = 2.0 * (qy*qz - qw*qx) / CCMPC_MASS;
    Bc[5*4 + 0] = (1.0 - 2.0*(qx*qx + qy*qy)) / CCMPC_MASS;
    Bc[10*4 + 1] = 1.0 / CCMPC_IXX;
    Bc[11*4 + 2] = 1.0 / CCMPC_IYY;
    Bc[12*4 + 3] = 1.0 / CCMPC_IZZ;
}

static void mat13_mul(const double *A, const double *B, double *C) {
    int i, j, k;
    memset(C, 0, sizeof(double) * 169);
    for (i = 0; i < 13; ++i) {
        for (k = 0; k < 13; ++k) {
            double aik = A[i*13 + k];
            if (aik != 0.0) {
                for (j = 0; j < 13; ++j) C[i*13 + j] += aik * B[k*13 + j];
            }
        }
    }
}

static void mat13x4_mul(const double *A, const double *B, double *C) {
    int i, j, k;
    memset(C, 0, sizeof(double) * 52);
    for (i = 0; i < 13; ++i) {
        for (k = 0; k < 13; ++k) {
            double aik = A[i*13 + k];
            if (aik != 0.0) {
                for (j = 0; j < 4; ++j) C[i*4 + j] += aik * B[k*4 + j];
            }
        }
    }
}

void quad_rk4_jacobian(const double x[CCMPC_NX], const double u[CCMPC_NU], double dt,
                       double Ak[CCMPC_NX * CCMPC_NX], double Bk[CCMPC_NX * CCMPC_NU]) {
    double k1[13], k2[13], k3[13], x2[13], x3[13], x4[13];
    double J1[169], J2[169], J3[169], J4[169];
    double B1[52],  B2[52],  B3[52],  B4[52];
    double Dx2[169], Dx3[169], tmpA[169];
    double Du2[52],  Du3[52],  tmpB[52];
    int i;

    quad_ode(x, u, k1);
    quad_cj(x, u, J1, B1);

    for (i = 0; i < 13; ++i) x2[i] = x[i] + 0.5*dt*k1[i];
    quad_ode(x2, u, k2);
    quad_cj(x2, u, J2, B2);

    for (i = 0; i < 169; ++i) tmpA[i] = 0.5*dt*J1[i];
    for (i = 0; i < 13; ++i) tmpA[i*13 + i] += 1.0;
    mat13_mul(J2, tmpA, Dx2);

    mat13x4_mul(J2, B1, tmpB);
    for (i = 0; i < 52; ++i) Du2[i] = B2[i] + 0.5*dt*tmpB[i];

    for (i = 0; i < 13; ++i) x3[i] = x[i] + 0.5*dt*k2[i];
    quad_ode(x3, u, k3);
    quad_cj(x3, u, J3, B3);

    for (i = 0; i < 169; ++i) tmpA[i] = 0.5*dt*Dx2[i];
    for (i = 0; i < 13; ++i) tmpA[i*13 + i] += 1.0;
    mat13_mul(J3, tmpA, Dx3);

    mat13x4_mul(J3, Du2, tmpB);
    for (i = 0; i < 52; ++i) Du3[i] = B3[i] + 0.5*dt*tmpB[i];

    for (i = 0; i < 13; ++i) x4[i] = x[i] + dt*k3[i];
    quad_cj(x4, u, J4, B4);

    for (i = 0; i < 169; ++i) tmpA[i] = dt*Dx3[i];
    for (i = 0; i < 13; ++i) tmpA[i*13 + i] += 1.0;
    mat13_mul(J4, tmpA, Ak); /* temporarily holds J4*(I+dt*Dx3) */
    for (i = 0; i < 169; ++i) {
        Ak[i] = (dt / 6.0) * (J1[i] + 2.0*Dx2[i] + 2.0*Dx3[i] + Ak[i]);
    }
    for (i = 0; i < 13; ++i) Ak[i*13 + i] += 1.0;

    mat13x4_mul(J4, Du3, tmpB);
    for (i = 0; i < 52; ++i) {
        Bk[i] = (dt / 6.0) * (B1[i] + 2.0*Du2[i] + 2.0*Du3[i] + B4[i] + dt*tmpB[i]);
    }
}
