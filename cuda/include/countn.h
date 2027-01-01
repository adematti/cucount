// N-point counts on the GPU, n = 3 to 6, as cpu/include/countn.h.

#pragma once

#include <vector>

#include "args.h"
#include "device.h"


namespace cucount {
namespace cuda {

struct CountNArgs {
    Mesh mesh1;
    // The meshes of the catalogues of the legs (CountNAttrs::catalogs).
    std::vector<Mesh> meshes2;
    CountNAttrs attrs;
    DeviceMemoryBuffer* buffer = nullptr;
    cudaStream_t stream = nullptr;
    // The device histogram of the layout get_countn_layout describes, which the count zeroes first.
    FLOAT* out = nullptr;
};

void countn(const CountNArgs& args);

// The device memory (bytes) countn takes from a buffer beyond the meshes, for
// nparticles1 particles 1 (an upper bound on the primaries).
size_t countn_scratch_size(const CountNAttrs &attrs, size_t nparticles1);

}  // namespace cuda
}  // namespace cucount
