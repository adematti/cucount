// One part of the Highway count2 kernel: Count2Entry (count2_kernel-inl.h) for one
// precision, one shape and one s binning, which cpu/CMakeLists.txt sets
// through CUCOUNT_COUNT2_FLOAT32 (0 or 1), CUCOUNT_COUNT2_SHAPE (0: s,
// 1: (s, pole), 2: (s, mu)) and CUCOUNT_COUNT2_SBIN (BIN_LIN, BIN_LOG or
// BIN_CUSTOM), compiling this file once per part. The kernel is instantiated
// for every combination of the other choices (line of sight, periodic box,
// scatter) and every SIMD target, thousands of functions in all: in parts,
// they compile in parallel.
//
// Multi-ISA translation unit, as count2_kernel.cpp: foreach_target.h re-includes this
// file once per SIMD target, and count2_kernel_part dispatches to the best one
// the machine supports.

#include <type_traits>

#include "count2_kernel.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/count2_kernel_part.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h

#include "hwy/highway.h"
// Per-target; the toggle guard lets it re-expand on every pass.
#include "count2_kernel-inl.h"

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {
// Internal: every part defines its own.
namespace {

void Count2Part(const Count2KernelArgs& a) {
    using Float = std::conditional_t<CUCOUNT_COUNT2_FLOAT32 != 0, float, double>;
    constexpr int kNDim = (CUCOUNT_COUNT2_SHAPE == 2) ? 2 : 1;
    constexpr bool kPoles = (CUCOUNT_COUNT2_SHAPE == 1);
    using SBin = std::conditional_t<CUCOUNT_COUNT2_SBIN == BIN_LIN, BinLinear,
                                    std::conditional_t<CUCOUNT_COUNT2_SBIN == BIN_LOG, BinLog, BinEdges>>;
    Count2Entry<Float, kNDim, kPoles, SBin>(a);
}

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace cucount {
namespace cpu {

HWY_EXPORT(Count2Part);

template <>
void count2_kernel_part<CUCOUNT_COUNT2_FLOAT32 != 0, CUCOUNT_COUNT2_SHAPE, CUCOUNT_COUNT2_SBIN>(const Count2KernelArgs& args) {
    HWY_DYNAMIC_DISPATCH(Count2Part)(args);
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
