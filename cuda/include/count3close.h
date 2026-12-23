#ifndef _CUCOUNT_COUNT3CLOSE_
#define _CUCOUNT_COUNT3CLOSE_

#include <math.h>
#include <stdio.h>
#include <cuda.h>
#include <sm_20_atomic_functions.h>
#include "common.h"
#include "layout.h"
#include "args.h"


#define ELLMAX 7
#define MMAX_SIZE 8


typedef enum {
    CLOSE_PAIR_12,
    CLOSE_PAIR_13,
    CLOSE_PAIR_23
} CLOSE_PAIR;


// Count3PoleLayout and make_count3_pole_layout live in the shared
// include/layout.h.


void count3close(
    FLOAT *counts,
    Mesh mesh1,
    Mesh mesh2,
    Mesh mesh3,
    const Count3Attrs &attrs,
    CLOSE_PAIR close_pair,
    DeviceMemoryBuffer *buffer,
    cudaStream_t stream);



#define DEFINE_BUILD_LOS_FRAME                                                     \
__device__ inline void normalize(FLOAT *out, const FLOAT *x)                       \
{                                                                                  \
    FLOAT norm = (FLOAT)0.;                                                        \
    _Pragma("unroll")                                                              \
    for (int icoord = 0; icoord < NDIM; icoord++) {                                \
        norm += x[icoord] * x[icoord];                                             \
    }                                                                              \
    norm = sqrt(norm);                                                             \
                                                                                   \
    if (norm > (FLOAT)0.) {                                                        \
        _Pragma("unroll")                                                          \
        for (int icoord = 0; icoord < NDIM; icoord++) {                            \
            out[icoord] = x[icoord] / norm;                                        \
        }                                                                          \
    }                                                                              \
    else {                                                                         \
        _Pragma("unroll")                                                          \
        for (int icoord = 0; icoord < NDIM; icoord++) {                            \
            out[icoord] = (FLOAT)0.;                                               \
        }                                                                          \
    }                                                                              \
}                                                                                  \
                                                                                   \
__device__ inline void cross3(FLOAT *out, const FLOAT *a, const FLOAT *b)          \
{                                                                                  \
    out[0] = a[1] * b[2] - a[2] * b[1];                                            \
    out[1] = a[2] * b[0] - a[0] * b[2];                                            \
    out[2] = a[0] * b[1] - a[1] * b[0];                                            \
}                                                                                  \
                                                                                   \
__device__ inline void build_local_frame(                                          \
    const FLOAT *ez_in,                                                            \
    FLOAT local_frame[3][NDIM])                                                    \
{                                                                                  \
    FLOAT ref[NDIM];                                                               \
                                                                                   \
    if (fabs((double)ez_in[2]) < 0.9) {                                            \
        ref[0] = (FLOAT)0.;                                                        \
        ref[1] = (FLOAT)0.;                                                        \
        ref[2] = (FLOAT)1.;                                                        \
    }                                                                              \
    else {                                                                         \
        ref[0] = (FLOAT)1.;                                                        \
        ref[1] = (FLOAT)0.;                                                        \
        ref[2] = (FLOAT)0.;                                                        \
    }                                                                              \
                                                                                   \
    _Pragma("unroll")                                                              \
    for (int icoord = 0; icoord < NDIM; icoord++) {                                \
        local_frame[0][icoord] = ez_in[icoord];                                    \
    }                                                                              \
                                                                                   \
    FLOAT proj = (FLOAT)0.;                                                        \
    _Pragma("unroll")                                                              \
    for (int icoord = 0; icoord < NDIM; icoord++) {                                \
        proj += ref[icoord] * local_frame[0][icoord];                              \
    }                                                                              \
                                                                                   \
    FLOAT tmp[NDIM];                                                               \
    _Pragma("unroll")                                                              \
    for (int icoord = 0; icoord < NDIM; icoord++) {                                \
        tmp[icoord] = ref[icoord] - proj * local_frame[0][icoord];                 \
    }                                                                              \
                                                                                   \
    normalize(local_frame[1], tmp);                                                \
    cross3(local_frame[2], local_frame[0], local_frame[1]);                        \
}                                                                                  \
                                                                                   \
__device__ inline LOS_TYPE get_count3_los(                                         \
    BinAttrs battrs12,                                                             \
    BinAttrs battrs13)                                                             \
{                                                                                  \
    LOS_TYPE los = LOS_FIRSTPOINT;                                                 \
                                                                                   \
    if (battrs12.ndim > 1 && battrs12.var[1] == VAR_POLE) {                        \
        los = battrs12.los[1];                                                     \
    }                                                                              \
    else if (battrs13.ndim > 1 && battrs13.var[1] == VAR_POLE) {                   \
        los = battrs13.los[1];                                                     \
    }                                                                              \
                                                                                   \
    return los;                                                                    \
}                                                                                  \
                                                                                   \
__device__ inline void build_los_frame(                                            \
    FLOAT *sposition1,                                                             \
    LOS_TYPE los,                                                                  \
    FLOAT local_frame[3][NDIM])                                                    \
{                                                                                  \
    _Pragma("unroll")                                                              \
    for (int i = 0; i < 3; i++) {                                                  \
        _Pragma("unroll")                                                          \
        for (int j = 0; j < NDIM; j++) {                                           \
            local_frame[i][j] = (FLOAT)0.;                                         \
        }                                                                          \
    }                                                                              \
                                                                                   \
    if (los == LOS_X) {                                                            \
        local_frame[0][0] = (FLOAT)1.;                                             \
        local_frame[1][1] = (FLOAT)1.;                                             \
        local_frame[2][2] = (FLOAT)1.;                                             \
    }                                                                              \
    else if (los == LOS_Y) {                                                       \
        local_frame[0][1] = (FLOAT)1.;                                             \
        local_frame[1][2] = (FLOAT)1.;                                             \
        local_frame[2][0] = (FLOAT)1.;                                             \
    }                                                                              \
    else if (los == LOS_Z) {                                                       \
        local_frame[0][2] = (FLOAT)1.;                                             \
        local_frame[1][0] = (FLOAT)1.;                                             \
        local_frame[2][1] = (FLOAT)1.;                                             \
    }                                                                              \
    else {                                                                         \
        build_local_frame(sposition1, local_frame);                                \
    }                                                                              \
}

#endif