#ifndef VOXEL_OCBE_H
#define VOXEL_OCBE_H

#include "ccmpc_types.h"

typedef struct {
    int    track_id;
    double mean6[6];
    double cov6[36];
    double semi_axes[3];
} CcmpcObsBelief;

void voxel_ocbe_retired_stub(void);

#endif /* VOXEL_OCBE_H */
