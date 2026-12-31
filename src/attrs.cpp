// The CUDA-free attrs extension: the Python-facing attribute classes and
// setup_logging, compiled without nvcc. This is what lets `cucount.numpy`
// import (and serve backend='cpu') on a machine or build without CUDA; the
// CUDA extensions register the same classes module_local and accept these
// instances through pybind's foreign module_local loading.
#include "attrs.h"
#include "bind_group.h"


PYBIND11_MODULE(attrs, m) {
    m.doc() = "Backend-neutral cucount attribute classes, and the grouping of particles";
    register_attrs(m);
    def_group(m, group_particles, "nthreads means CPU threads.");
}
