#ifndef VOXEL_OCBE_H
#define VOXEL_OCBE_H

#include "ccmpc_types.h"

typedef struct {
    int    track_id;
    double mean6[6];
    double cov6[36];
    double semi_axes[3];
    /* Online Axis-Adaptive Singer 9D KF (pred_model=1) & 4-State Harmonic EKF (pred_model=2) */
    int    use_singer;
    int    use_harmonic;
    double acc[3];
    double cov3_ax[3][9];
    double singer_sig_a[3];
    double harm_state[3][4];  /* per-axis [p, v, c, w2] */
    double harm_cov[3][16];   /* per-axis 4x4 covariance */
} CcmpcObsBelief;

void voxel_ocbe_retired_stub(void);

#endif /* VOXEL_OCBE_H */
