// The CPU pair counts of a request, whichever path serves it: the one entry
// point of both CPU bindings (cpu/src/bind.cpp and cpu/src/ffi_bind.cpp).
//
// A header of its own, rather than a declaration in count2_kernel.h, because
// every SIMD translation unit includes count2_kernel.h: the driver can change without
// recompiling the kernels for every target.
#pragma once

// ScatterKind, and through it the shared attrs and per-pair math.
#include "count2_kernel.h"

namespace cucount {
namespace cpu {

// What count2 needs: the shared request bundle, plus what this backend runs
// it with. Plain descriptors holding borrowed pointers into
// buffers the caller keeps alive for the duration of the call.
struct Count2Args {
    Particles p1;
    Particles p2;
    Count2Attrs attrs;

    int nthreads = 1;

    // nweights * spattrs.size * battrs.size accumulators, channel-major, the
    // layout get_count2_layout describes. Zeroed by the caller.
    double* out = nullptr;

    // Optional [mesh_seconds, count_seconds], to separate setup from the counting.
    double* timings = nullptr;
};

// The tuning of the vectorised kernel. The scalar path ignores it.
struct Count2Tuning {
    // The two catalogues are the same particles (an autocorrelation): each
    // unordered pair is visited once, for the same counts in about half the time.
    bool symmetric = false;
    bool float32 = false;
    ScatterKind scatter = ScatterKind::Scalar;
};

// Fills args.out, zeroed by the caller, with the counts of the request: the
// Highway kernel (count2_kernel) when it covers the request (is_vectorized),
// else the generic path (count2_generic).
void count2(const Count2Args& args, const Count2Tuning& tuning = Count2Tuning());

}  // namespace cpu
}  // namespace cucount
