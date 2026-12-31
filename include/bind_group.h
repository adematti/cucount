// The Python entry point of the grouping of particles, the same in the extension
// of the attrs, which groups on the CPU, and in that of the CUDA backend.

#pragma once

#include <array>
#include <memory>
#include <string>
#include <utility>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "attrs.h"
#include "group.h"

namespace py = pybind11;


// An array of shape (nrows, ncolumns) that takes over the memory of data.
inline py::array_t<FLOAT> to_array(std::unique_ptr<FLOAT[]> data, size_t nrows, size_t ncolumns) {
    FLOAT* pointer = data.release();
    return py::array_t<FLOAT>({nrows, ncolumns}, pointer, py::capsule(pointer, [](void* array) { delete[] static_cast<FLOAT*>(array); }));
}


// Define group in a module, from group(particles, attrs, nthreads), which returns the Groups.
template <typename Group>
void def_group(py::module_& m, Group group, const std::string& doc_nthreads) {
    m.def("group", [group](const Particles_py& particles, FLOAT cellsize, bool angular, std::array<FLOAT, NDIM> boxsize, int spin, uint64_t seed, int nthreads) {
        const CellAttrs attrs{angular, cellsize, {boxsize[0], boxsize[1], boxsize[2]}, spin, seed};
        const Particles data = particles.data();
        Groups groups;
        {
            py::gil_scoped_release release;
            groups = group(data, attrs, nthreads);
        }
        return py::make_tuple(to_array(std::move(groups.positions), groups.size, NDIM), to_array(std::move(groups.values), groups.size, data.index_value.size));
    }, py::arg("particles"), py::arg("cellsize"), py::arg("angular") = false, py::arg("boxsize") = std::array<FLOAT, NDIM>{},
       py::arg("spin") = 0, py::arg("seed") = 0, py::arg("nthreads") = 1,
       ("Group particles in cells of side cellsize, in degrees on the sky if angular: (positions, values), with for each group those of one of its\n"
        "particles, drawn in proportion to its weight, but the total weight and the weighted mean spin components. " + doc_nthreads).c_str());
}
