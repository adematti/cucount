// What the CPU kernels share beyond the meshes, as cuda/src/common.cu: the
// release of a mesh, and the SIMD target the Highway kernels run on.
//
// Multi-ISA translation unit: foreach_target.h re-includes this file once per
// SIMD target, for KernelTarget only.

#include <cstdlib>
#include <cstring>

#include "cucount.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/common.cpp"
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

namespace cucount {
namespace cpu {

HWY_EXPORT(KernelTarget);  // for querying the SIMD target

void free_mesh(Mesh& mesh) {
    std::free(mesh.cumnparticles);
    std::free(mesh.positions);
    std::free(mesh.spositions);
    std::free(mesh.values);
    mesh = Mesh{};
}

const char* current_target() { return HWY_DYNAMIC_DISPATCH(KernelTarget)(); }

std::vector<const char*> available_targets() {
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
const char* set_target(const char* name) {
    if (name == nullptr || name[0] == '\0') {
        hwy::SetSupportedTargetsForTest(0);
        return current_target();
    }
    for (int i = 0; i < 63; ++i) {
        const int64_t bit = int64_t{1} << i;
        if (std::strcmp(hwy::TargetName(bit), name) == 0) {
            hwy::SetSupportedTargetsForTest(bit);
            return current_target();
        }
    }
    return nullptr;
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
