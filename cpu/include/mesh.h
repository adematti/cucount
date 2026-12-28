// The meshes of the CPU backend, as cuda/include/mesh.h declares them.
//
// The mesh is the Mesh of include/common.h, that of the CUDA backend, built by
// set_mesh in the same cells (include/mesh_math.h) and walked over the same
// window. VectorMesh is the SoA copy the Highway kernels load whole vectors
// from. Built in cpu/src/mesh.cpp; free_mesh is in cpu/src/common.cpp, as
// free_device_mesh in cuda/src/common.cu.
//
// Plain C++, no Highway.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include <vector>

// Particles, MeshAttrs and the rest of the shared vocabulary.
#include "common.h"
#include "cmath.h"
#include "mesh_math.h"

namespace cucount {
namespace cpu {

// Cell indices, candidate windows and pair geometry, shared with the CUDA
// kernels (include/mesh_math.h).
using meshmath::cell_index;
using meshmath::mesh_ncells;
using meshmath::mesh_position;
using meshmath::mesh_sposition;
using meshmath::mesh_value;
using meshmath::CellWindow;
using meshmath::get_cell_window;
using meshmath::get_window_cell;
using meshmath::for_each_window_cell;
using meshmath::difference;
using meshmath::is_selected_pair;

// The ranges of a selection or a veto as is_selected_pair reads them, each
// variable's intersected: s^2 in [s2_min, s2_max] with with_s, cos(theta) in
// [costheta_min, costheta_max] with with_theta, bounds included. Without
// either, that variable does not constrain; active says whether the attrs
// constrain at all, and a veto active on neither vetoes every pair.
struct SelectionRanges {
    bool active = false, with_s = false, with_theta = false;
    double s2_min = 0., s2_max = INFINITY;
    double costheta_min = -INFINITY, costheta_max = INFINITY;
};

// The ranges of sattrs, whose bounds are s and cos(theta) (SelectionAttrs::data).
inline SelectionRanges get_selection_ranges(const SelectionAttrs& sattrs) {
    SelectionRanges ranges;
    ranges.active = (sattrs.ndim > 0);
    for (size_t idim = 0; idim < sattrs.ndim; idim++) {
        if (sattrs.var[idim] == VAR_S) {
            ranges.with_s = true;
            ranges.s2_min = std::max(ranges.s2_min, sattrs.smin[idim] * sattrs.smin[idim]);
            ranges.s2_max = std::min(ranges.s2_max, sattrs.smax[idim] * sattrs.smax[idim]);
        }
        else if (sattrs.var[idim] == VAR_THETA) {
            ranges.with_theta = true;
            ranges.costheta_min = std::max(ranges.costheta_min, sattrs.smin[idim]);
            ranges.costheta_max = std::min(ranges.costheta_max, sattrs.smax[idim]);
        }
    }
    return ranges;
}

// The bin a vectorised sweep gives a pair it leaves to the scalar code.
constexpr int64_t kRecheckBin = -2;

// Particles bucketed into the cells of the Mesh below and stored SoA, so the
// candidate loop can load whole vectors of x (then y, then z) without a
// gather: a working copy of the Mesh, which interleaves xyz as on CUDA, for
// the Highway kernels.
template <class Float>
struct VectorMesh {
    std::vector<Float> x, y, z, weight;
    // Unit-sphere positions, filled when a pair needs them (spin projection,
    // angular weight, theta selection or binning, first- or end-point line of
    // sight); and this catalogue's two spin components, filled only where
    // they exist.
    std::vector<Float> sx, sy, sz;
    std::vector<Float> e1, e2;
    // Filled only for PIP weighting: the realization masks, cut in words as
    // wide as Float, one column of all the particles after the other, and the
    // number of bits set of each particle; and the optional negative-weight column.
    using Word = std::conditional_t<sizeof(Float) == sizeof(uint64_t), uint64_t, uint32_t>;
    std::vector<Word> bitwise_weight;
    std::vector<std::make_signed_t<Word>> nbits;
    std::vector<Float> negative_weight;
    // Filled only with splits: the label of each particle, in the type in which
    // the kernels compute the indices of the bins.
    using Index = std::conditional_t<sizeof(Float) == sizeof(double), double, int32_t>;
    std::vector<Index> split;
    // The particles of one cell, contiguous in x/y/z/weight, with the box that
    // bounds them.
    struct Run {
        size_t begin, end;
        Float lo[3], hi[3];
    };
    std::vector<Run> runs;
    std::vector<size_t> start;  // ncells + 1 offsets into runs, one per nonempty cell
};

// Bound on the separation along one axis between two boxes, or between a
// particle and a box: no pair is closer than what this returns. With periodic
// boundaries, the bound is on the nearest images: the distance to the center
// of the box minus its half width, with a margin for rounding.
template <class Float>
inline Float min_axis_separation(const Float lo1[3], const Float hi1[3],
                                 const Float lo2[3], const Float hi2[3],
                                 bool periodic, const Float boxsize[3], int axis) {
    Float gap;
    if (periodic) {
        const Float boxsize_axis = boxsize[axis];
        Float dcenter = Float(0.5) * ((lo2[axis] + hi2[axis]) - (lo1[axis] + hi1[axis]));
        dcenter -= boxsize_axis * std::rint(dcenter / boxsize_axis);
        const Float half = Float(0.5) * ((hi1[axis] - lo1[axis]) + (hi2[axis] - lo2[axis]));
        gap = std::abs(dcenter) - half - Float(1e-6) * boxsize_axis;
    } else {
        gap = std::max(lo2[axis] - hi1[axis], lo1[axis] - hi2[axis]);
    }
    return std::max(gap, Float(0));
}

// The same bound on the squared separation, over the three axes.
template <class Float>
inline Float min_squared_separation(const Float lo1[3], const Float hi1[3],
                                  const Float lo2[3], const Float hi2[3],
                                  bool periodic, const Float boxsize[3]) {
    Float separation2 = 0;
    for (int axis = 0; axis < 3; ++axis) {
        const Float gap = min_axis_separation(lo1, hi1, lo2, hi2, periodic, boxsize, axis);
        separation2 += gap * gap;
    }
    return separation2;
}

// The VectorMesh of a catalogue, in the cells of mattrs, those of set_mesh,
// and with its rule that a particle of zero weight never enters the mesh.
// weights: this catalogue's individual weights, or null.
// spin: its interleaved (e1, e2) components, or null.
// with_spositions: fill unit-sphere positions, needed on BOTH meshes whenever either
// side of the pair count carries spin (the projection frame uses both ends).
// bitwise_weights, nbitwise: this catalogue's interleaved bitwise (PIP) columns, or null;
// negative_weights: its negative-weight column, or null.
// split: its split labels, or null.
// Instantiated for float and double.
template <class Float>
VectorMesh<Float> set_vector_mesh(const double* positions, const double* weights, size_t nparticles,
                                  const MeshAttrs& mattrs, const double* spin = nullptr,
                                  bool with_spositions = false, const double* bitwise_weights = nullptr,
                                  size_t nbitwise = 0, const double* negative_weights = nullptr,
                                  const size_t* split = nullptr, int nthreads = 1);

// The [mesh_seconds, count_seconds] of a count: the meshes are built from
// construction to meshed(), and the count from then to write().
class CountTimer {
  public:
    void meshed() { meshed_ = Clock::now(); }
    // Writes the two durations into timings, unless it is null.
    void write(double* timings) const {
        if (!timings) return;
        using Seconds = std::chrono::duration<double>;
        timings[0] = Seconds(meshed_ - start_).count();
        timings[1] = Seconds(Clock::now() - meshed_).count();
    }

  private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_ = Clock::now(), meshed_ = start_;
};

// Releases the arrays of a mesh, and leaves it empty.
void free_mesh(Mesh& mesh);

// Frees the meshes it is given when it goes out of scope, so that a count that
// throws does not leak them.
class FreeMeshesAtExit {
  public:
    explicit FreeMeshesAtExit(std::initializer_list<Mesh*> meshes) : meshes_(meshes) {}
    FreeMeshesAtExit(const FreeMeshesAtExit&) = delete;
    FreeMeshesAtExit& operator=(const FreeMeshesAtExit&) = delete;
    ~FreeMeshesAtExit() {
        for (Mesh* mesh : meshes_) free_mesh(*mesh);
    }

  private:
    std::vector<Mesh*> meshes_;
};

// A counting pass, then the fill, as set_mesh of cuda/src/mesh.cu. The cells
// and the copies are computed on nthreads threads; the places in the mesh, in
// one pass over the particles, so that a cell holds its particles in the order
// they are given, whatever nthreads. Free the mesh with free_mesh.
Mesh set_mesh(const Particles& particles, const MeshAttrs& mattrs, int nthreads = 1);

// The columns copy_mesh copies.
struct MeshColumns {
    bool positions = false, spositions = false, weight = false, spin = false, bitwise_weight = false, negative_weight = false, split = false;
};

// The SoA copy of columns of a mesh, in the same order, without runs: a
// particle has weight 1 and negative weight 0 if its catalogue has none.
VectorMesh<double> copy_mesh(const Mesh& mesh, const MeshColumns& columns, int nthreads = 1);

// The SoA copy of a mesh, in the same cells and order, one run per
// nonempty cell, for the vectorised triplet fill; with_spositions also copies
// the positions on the unit sphere. The weight of a particle is its individual
// weight minus its negative weight, those of the triplet counts.
VectorMesh<double> vector_mesh(const Mesh& mesh, bool with_spositions = false, int nthreads = 1);

}  // namespace cpu
}  // namespace cucount
