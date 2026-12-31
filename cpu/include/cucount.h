// What the CPU extensions share (cpu/src/bind.cpp, cpu/src/ffi_bind.cpp) on
// top of the kernels, as cuda/include/cucount.h: the SIMD target the Highway
// kernels run on, and its pin for one count. Unlike the CUDA one, free of pybind11 (attrs.h), as
// cpu/src/common.cpp includes it too.
#pragma once

#include <mutex>
#include <shared_mutex>
#include <vector>

#include "layout.h"
#include "validate.h"
#include "mesh.h"
#include "count2.h"
#include "count3.h"
#include "count3close.h"
#include "countn.h"

namespace cucount {
namespace cpu {

// Force Highway to a specific ISA, for the cross-target determinism check and
// the SIMD-width scaling measurement. Empty string restores the default.
// Returns the name of the target actually selected afterwards.
const char* set_target(const char* name);

const char* current_target();

std::vector<const char*> available_targets();

// Pins the Highway target named isa for its lifetime, or keeps the current
// choice if isa is empty; throws std::invalid_argument if the target is
// unknown or unavailable here. The target is process-wide, so a pin waits for
// the counts in flight to end and holds back the next ones until it ends,
// while unpinned counts run side by side. Each count of the bindings holds one
// while it runs, taken after the GIL is released: a count waiting for a pin
// must not hold what the pinned count needs to end.
class TargetPin {
public:
    explicit TargetPin(const char* isa);
    ~TargetPin();
    TargetPin(const TargetPin&) = delete;
    TargetPin& operator=(const TargetPin&) = delete;

private:
    std::shared_lock<std::shared_mutex> shared_lock;
    std::unique_lock<std::shared_mutex> unique_lock;
};

}  // namespace cpu
}  // namespace cucount
