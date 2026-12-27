#ifndef _CUCOUNT_MESH_
#define _CUCOUNT_MESH_

#include "device.h"

namespace cucount {
namespace cuda {

Mesh set_mesh(const Particles &particles, const MeshAttrs &mattrs, DeviceMemoryBuffer *buffer, cudaStream_t stream);

// The device memory (bytes) set_mesh takes from a buffer for nparticles particles of layout index_value.
size_t mesh_scratch_size(const MeshAttrs &mattrs, const IndexValue &index_value, size_t nparticles);

// Exclusive prefix sum of n entries on the device, on the given stream (cuda/src/common.cu)
void exclusive_scan_size_t_device(const size_t *input, size_t *output, size_t n, DeviceMemoryBuffer* buffer, cudaStream_t stream);

// The device memory (bytes) exclusive_scan_size_t_device takes from a buffer for n entries, and gives back when it returns.
size_t exclusive_scan_scratch_size(size_t n);

}  // namespace cuda
}  // namespace cucount

#endif