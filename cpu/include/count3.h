// Factorized triplet counts on the CPU: the entry point, as cuda/include/count3.h
// declares it; the vectorised fill it runs is in count3_kernel.h.
#pragma once

#include "count3_kernel.h"

namespace cucount {
namespace cpu {

// What both triplet entry points need. One struct for the two, because
// count3 is count3close without a (2, 3) axis: it simply leaves the (2, 3)
// members of Count3Attrs default.
struct Count3Args {
    Particles p1;
    Particles p2;
    Particles p3;

    Count3Attrs attrs;

    int nthreads = 1;

    // count3close only: the close pair, 12, 13 or 23, which picks the search
    // strategy (see count3close.h). count3 ignores it.
    int close_pair = 12;

    // The accumulators get_count3_layout describes. Zeroed by the caller.
    double* out = nullptr;

    // Optional [mesh_seconds, count_seconds], to separate setup from the counting.
    double* timings = nullptr;
};


void count3(const Count3Args& args);

}  // namespace cpu
}  // namespace cucount
