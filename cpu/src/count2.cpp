// The Highway count2 kernel: the choice of its part, and the SIMD target
// queries. The kernel itself is compiled in parts, one per precision, shape
// and s binning (count2_part.cpp), which compile in parallel.
//
// Multi-ISA translation unit: foreach_target.h re-includes this file once per
// SIMD target, for KernelTarget only.

#include "count2.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/count2.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

// Reports which ISA the dispatcher actually selected.
const char* KernelTarget() { return hwy::TargetName(HWY_TARGET); }

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

#include <cstring>

namespace cucount {
namespace cpu {

HWY_EXPORT(KernelTarget);  // for querying the SIMD target

// The parts, each defined by its compilation of count2_part.cpp.
template <> void Count2KernelPart<false, 0, BIN_LIN>(const Count2KernelArgs&);
template <> void Count2KernelPart<false, 0, BIN_LOG>(const Count2KernelArgs&);
template <> void Count2KernelPart<false, 0, BIN_CUSTOM>(const Count2KernelArgs&);
template <> void Count2KernelPart<false, 1, BIN_LIN>(const Count2KernelArgs&);
template <> void Count2KernelPart<false, 1, BIN_LOG>(const Count2KernelArgs&);
template <> void Count2KernelPart<false, 1, BIN_CUSTOM>(const Count2KernelArgs&);
template <> void Count2KernelPart<false, 2, BIN_LIN>(const Count2KernelArgs&);
template <> void Count2KernelPart<false, 2, BIN_LOG>(const Count2KernelArgs&);
template <> void Count2KernelPart<false, 2, BIN_CUSTOM>(const Count2KernelArgs&);
template <> void Count2KernelPart<true, 0, BIN_LIN>(const Count2KernelArgs&);
template <> void Count2KernelPart<true, 0, BIN_LOG>(const Count2KernelArgs&);
template <> void Count2KernelPart<true, 0, BIN_CUSTOM>(const Count2KernelArgs&);
template <> void Count2KernelPart<true, 1, BIN_LIN>(const Count2KernelArgs&);
template <> void Count2KernelPart<true, 1, BIN_LOG>(const Count2KernelArgs&);
template <> void Count2KernelPart<true, 1, BIN_CUSTOM>(const Count2KernelArgs&);
template <> void Count2KernelPart<true, 2, BIN_LIN>(const Count2KernelArgs&);
template <> void Count2KernelPart<true, 2, BIN_LOG>(const Count2KernelArgs&);
template <> void Count2KernelPart<true, 2, BIN_CUSTOM>(const Count2KernelArgs&);

namespace {

template <bool Float32, int Shape>
void count2_kernel_sbin(const Count2KernelArgs& args) {
    switch (args.cfg.sbin) {
        case BIN_LIN: Count2KernelPart<Float32, Shape, BIN_LIN>(args); break;
        case BIN_LOG: Count2KernelPart<Float32, Shape, BIN_LOG>(args); break;
        case BIN_CUSTOM: Count2KernelPart<Float32, Shape, BIN_CUSTOM>(args); break;
    }
}

// (s, pole) has ndim 1, as s alone.
template <bool Float32>
void count2_kernel_shape(const Count2KernelArgs& args) {
    if (args.cfg.ndim == 2) count2_kernel_sbin<Float32, 2>(args);
    else if (args.nells) count2_kernel_sbin<Float32, 1>(args);
    else count2_kernel_sbin<Float32, 0>(args);
}

}  // namespace

void Count2Kernel(const Count2KernelArgs& args) {
    if (args.cfg.float32) count2_kernel_shape<true>(args);
    else count2_kernel_shape<false>(args);
}

const char* CurrentTarget() { return HWY_DYNAMIC_DISPATCH(KernelTarget)(); }

std::vector<const char*> AvailableTargets() {
    std::vector<const char*> names;
    const int64_t supported = hwy::SupportedTargets();
    for (int i = 0; i < 63; ++i) {
        const int64_t bit = int64_t{1} << i;
        if (supported & bit) names.push_back(hwy::TargetName(bit));
    }
    return names;
}

// Restricting the target set is how we measure SIMD-width scaling and
// check that every ISA agrees; there is no other way to reach a narrower
// target on a machine that supports a wider one.
const char* SetTarget(const char* name) {
    if (name == nullptr || name[0] == '\0') {
        hwy::SetSupportedTargetsForTest(0);
        return CurrentTarget();
    }
    for (int i = 0; i < 63; ++i) {
        const int64_t bit = int64_t{1} << i;
        if (std::strcmp(hwy::TargetName(bit), name) == 0) {
            hwy::SetSupportedTargetsForTest(bit);
            return CurrentTarget();
        }
    }
    return nullptr;
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
