#pragma once

#include "cells.h"
#include "device.h"

namespace cucount {
namespace cuda {

// Groups particles as group_particles of include/group.h, on the device, with the same result. The groups go to positions
// and values, which must have room for as many groups as particles. Returns the number of groups.
size_t group_particles(const Particles& particles, const CellAttrs& attrs, FLOAT* positions, FLOAT* values,
                       DeviceMemoryBuffer* buffer, cudaStream_t stream);

// The device memory (bytes) group_particles takes from a buffer for nparticles particles. This needs a GPU.
size_t group_scratch_size(size_t nparticles);

}  // namespace cuda
}  // namespace cucount
