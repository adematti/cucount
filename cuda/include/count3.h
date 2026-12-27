#ifndef _CUCOUNT_COUNT3_
#define _CUCOUNT_COUNT3_

#include "common.h"
#include "args.h"


void count3(
    FLOAT *counts,
    Mesh mesh1,
    Mesh mesh2,
    Mesh mesh3,
    const Count3Attrs &attrs,
    DeviceMemoryBuffer *buffer,
    cudaStream_t stream);

// The device memory (bytes) count3 takes from a buffer beyond the meshes, for
// nparticles1 particles 1 (an upper bound on the primaries).
size_t count3_scratch_size(const Count3Attrs &attrs, size_t nparticles1);


#endif