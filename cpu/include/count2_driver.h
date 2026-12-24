// The CPU pair counts of a request, whichever path serves it: the one entry
// point of both CPU bindings (cpu/src/bind.cpp and cpu/src/ffi_bind.cpp).
//
// A header of its own, rather than a declaration in count2.h, because every
// SIMD translation unit includes count2.h: the driver can change without
// recompiling the kernels for every target.
#pragma once

#include "count2.h"

namespace cucount {
namespace cpu {

// The tuning of the vectorised kernel. The scalar path ignores it.
struct Count2Tuning {
    // The two catalogues are the same particles (an autocorrelation): each
    // unordered pair is visited once, for the same counts in about half the time.
    bool symmetric = false;
    bool float32 = false;
    ScatterKind scatter = ScatterKind::Scalar;
};

// Fills args.out, zeroed by the caller, with the counts of the request: the
// vectorised kernel (Count2Kernel) when it covers the request (is_vectorized),
// else the scalar path (Count2), which walks the same mesh one pair at a time.
void CountPairs(const Count2Args& args, const Count2Tuning& tuning = Count2Tuning());

}  // namespace cpu
}  // namespace cucount
