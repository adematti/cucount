// The CUDA-free attrs extension: the Python-facing attribute classes and
// setup_logging, compiled without nvcc. This is what lets `cucount.numpy`
// import (and serve backend='cpu') on a machine or build without CUDA; the
// CUDA extensions register the same classes module_local and accept these
// instances through pybind's foreign module_local loading.
#include "attrs.h"
#include "group.h"


// An array of shape (nrows, ncolumns) that takes over the memory of data.
py::array_t<FLOAT> to_array(std::unique_ptr<FLOAT[]> data, size_t nrows, size_t ncolumns) {
    FLOAT* pointer = data.release();
    return py::array_t<FLOAT>({nrows, ncolumns}, pointer, py::capsule(pointer, [](void* array) { delete[] static_cast<FLOAT*>(array); }));
}


PYBIND11_MODULE(attrs, m) {
    m.doc() = "Backend-neutral cucount attribute classes, and the grouping of particles";
    register_attrs(m);
    m.def("group", [](Particles_py& particles, FLOAT cellsize, bool angular, std::array<FLOAT, NDIM> boxsize, int spin, uint64_t seed, int nthreads) {
        CellAttrs attrs{angular, cellsize, {boxsize[0], boxsize[1], boxsize[2]}, spin, seed};
        // Only read, so that arrays that cannot be written, such as those of JAX, are accepted
        Particles data{};
        data.size = particles.size();
        data.index_value = particles.index_value;
        data.positions = const_cast<FLOAT*>(particles.positions.data());
        data.values = const_cast<FLOAT*>(particles.values.data());
        Groups groups;
        {
            py::gil_scoped_release release;
            groups = group_particles(data, attrs, nthreads);
        }
        return py::make_tuple(to_array(std::move(groups.positions), groups.size, NDIM), to_array(std::move(groups.values), groups.size, data.index_value.size));
    }, py::arg("particles"), py::arg("cellsize"), py::arg("angular") = false, py::arg("boxsize") = std::array<FLOAT, NDIM>{},
       py::arg("spin") = 0, py::arg("seed") = 0, py::arg("nthreads") = 1,
       "Group particles in cells of side cellsize, in degrees on the sky if angular: (positions, values), with for each group those of one of its\n"
       "particles, drawn in proportion to its weight, but the total weight and the weighted mean spin components. nthreads means CPU threads.");
}
