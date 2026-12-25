// What the CPU extensions share (cpu/src/bind.cpp, cpu/src/ffi_bind.cpp) on
// top of the kernels, as cuda/include/cucount.h: the SIMD target the Highway
// kernels run on. Unlike the CUDA one, free of pybind11 (attrs.h), as
// cpu/src/common.cpp includes it too.
#pragma once

#include <vector>

#include "layout.h"
#include "validate.h"
#include "mesh.h"
#include "count2.h"
#include "count3.h"
#include "count3close.h"

namespace cucount {
namespace cpu {

// Force Highway to a specific ISA, for the cross-target determinism check and
// the SIMD-width scaling measurement. Empty string restores the default.
// Returns the name of the target actually selected afterwards.
const char* set_target(const char* name);

const char* current_target();

std::vector<const char*> available_targets();

}  // namespace cpu
}  // namespace cucount
