#ifndef _CUCOUNT_COUNT3CLOSE_
#define _CUCOUNT_COUNT3CLOSE_

#include "common.h"
#include "args.h"


typedef enum {
    CLOSE_PAIR_12,
    CLOSE_PAIR_13,
    CLOSE_PAIR_23
} CLOSE_PAIR;


void count3close(
    FLOAT *counts,
    Mesh mesh1,
    Mesh mesh2,
    Mesh mesh3,
    const Count3Attrs &attrs,
    CLOSE_PAIR close_pair,
    DeviceMemoryBuffer *buffer,
    cudaStream_t stream);


#endif