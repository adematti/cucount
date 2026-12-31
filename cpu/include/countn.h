// N-point counts on the CPU, n = 3 to 6: the entry point.
//
// The pair loop is that of count3 (sweep_leg, in cpu/src/count3.cpp);
// include/countn_plan.h describes what is computed from its histograms.
#pragma once

#include "count3.h"
#include "countn_plan.h"

namespace cucount {
namespace cpu {

struct CountNArgs {
    Particles particles1;
    // The catalogues of the legs (CountNAttrs::catalogs).
    std::vector<Particles> particles2;

    CountNAttrs attrs;

    int nthreads = 1;

    // The accumulators get_countn_layout describes. Zeroed by the caller.
    double* out = nullptr;

    // Optional [mesh_seconds, count_seconds], to separate setup from the counting.
    double* timings = nullptr;
};


void countn(const CountNArgs& args);

}  // namespace cpu
}  // namespace cucount
