#ifndef _CUCOUNT_COUNT3_
#define _CUCOUNT_COUNT3_

#include "device.h"
#include "args.h"


namespace cucount {
namespace cuda {

// What both triplet entry points need, as the CPU Count3Args. One struct for
// the two, because count3 is count3close without a (2, 3) axis: it simply
// leaves the (2, 3) members of Count3Attrs default.
struct Count3Args {
    Mesh mesh1;
    Mesh mesh2;
    Mesh mesh3;
    Count3Attrs attrs;
    // count3close only: the close pair, 12, 13 or 23, which picks the search
    // strategy. count3 ignores it.
    int close_pair = 12;
    DeviceMemoryBuffer* buffer = nullptr;
    cudaStream_t stream = nullptr;
    // The device histogram of the layout get_count3_layout describes, which the count zeroes first.
    FLOAT* out = nullptr;
};

void count3(const Count3Args& args);

// The device memory (bytes) count3 takes from a buffer beyond the meshes, for
// nparticles1 particles 1 (an upper bound on the primaries).
size_t count3_scratch_size(const Count3Attrs &attrs, size_t nparticles1);

}  // namespace cuda
}  // namespace cucount

#endif
