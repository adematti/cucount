#include "common.h"

#ifndef _CUCOUNT_MESH_
#define _CUCOUNT_MESH_

Mesh set_mesh(const Particles &particles, const MeshAttrs &mattrs, DeviceMemoryBuffer *buffer, cudaStream_t stream);

// Exclusive prefix sum of n entries on the device, on the given stream (cuda/src/common.cu)
void exclusive_scan_size_t_device(const size_t *input, size_t *output, size_t n, DeviceMemoryBuffer* buffer, cudaStream_t stream);

#endif