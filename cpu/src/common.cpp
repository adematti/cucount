// What the CPU kernels share beyond the meshes, as cuda/src/common.cu: the
// release of a mesh, and the SIMD target the Highway kernels run on.
//
// Multi-ISA translation unit: foreach_target.h re-includes this file once per
// SIMD target, for KernelTarget only.

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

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
    for (const int64_t target : hwy::SupportedAndGeneratedTargets()) names.push_back(hwy::TargetName(target));
    return names;
}

// Restricting the target set is how we measure SIMD-width scaling and
// check that every ISA agrees; there is no other way to reach a narrower
// target on a machine that supports a wider one.
const char* set_target(const char* name) {
    // The test mock replaces CPU detection, so it is cleared first, and only a
    // target both compiled and supported here may be pinned.
    hwy::SetSupportedTargetsForTest(0);
    if (name == nullptr || name[0] == '\0') return current_target();
    for (const int64_t target : hwy::SupportedAndGeneratedTargets()) {
        if (std::strcmp(hwy::TargetName(target), name) == 0) {
            hwy::SetSupportedTargetsForTest(target);
            return current_target();
        }
    }
    return nullptr;
}

// Held shared by the unpinned counts, and exclusively by a pin.
static std::shared_mutex target_mutex;

TargetPin::TargetPin(const char* isa) {
    if (isa == nullptr || isa[0] == '\0') {
        shared_lock = std::shared_lock<std::shared_mutex>(target_mutex);
        return;
    }
    unique_lock = std::unique_lock<std::shared_mutex>(target_mutex);
    // A failed set_target leaves the automatic choice, and the lock is released with the members
    if (set_target(isa) == nullptr) {
        std::string available;
        for (const char* name : available_targets()) available += std::string(available.empty() ? "" : ", ") + name;
        throw std::invalid_argument(std::string("CPU backend tuning: ISA '") + isa + "' unknown or unavailable; available: " + available);
    }
}

TargetPin::~TargetPin() {
    if (unique_lock.owns_lock()) set_target("");
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
