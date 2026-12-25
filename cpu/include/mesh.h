// Cell mesh construction and candidate traversal for the CPU backend.
//
// The mesh is the Mesh of include/common.h, that of the CUDA backend, built by
// set_mesh in the same cells (include/mesh_math.h) and walked over the same
// window. VectorMesh is the SoA copy the Highway kernels load whole vectors
// from.
//
// Plain C++, no Highway.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <new>
#include <vector>

// Particles, MeshAttrs and the rest of the shared vocabulary; the CUDA include
// is skipped, nothing here needs it.
#ifndef CUCOUNT_NO_CUDA
#define CUCOUNT_NO_CUDA
#endif
#include "common.h"
#include "cmath.h"
#include "mesh_math.h"

namespace cucount {
namespace cpu {

// Cell indices, candidate windows and pair geometry, shared with the CUDA
// kernels (include/mesh_math.h).
using meshmath::wrap_periodic_int;
using meshmath::cell_index;
using meshmath::mesh_ncells;
using meshmath::mesh_position;
using meshmath::mesh_sposition;
using meshmath::mesh_value;
using meshmath::get_cell_window;
using meshmath::for_each_window_cell;
using meshmath::difference;
using meshmath::is_selected_pair;

// Particles bucketed into cells and stored SoA, so the candidate loop can
// load whole vectors of x (then y, then z) without a gather: a working copy of
// the Mesh below, which interleaves xyz as on CUDA, for the Highway kernels.
template <class Float>
struct VectorMesh {
    std::vector<Float> x, y, z, w;
    // Filled only when the pair count involves spin: unit-sphere positions
    // (both meshes; the projection frame needs both endpoints) and this
    // catalogue's two spin components (only where they exist).
    std::vector<Float> sx, sy, sz;
    std::vector<Float> e1, e2;
    // Filled only for PIP weighting: nbitwise 64-bit realization masks per
    // particle, interleaved, kept as doubles (the wire format's bit patterns)
    // whatever the working precision; and the optional negative-weight column.
    std::vector<double> bw;
    std::vector<Float> nw;
    // Particles of one cell that share a jackknife split (all those of the cell
    // without splits), contiguous in x/y/z/w, with the box that bounds them.
    struct Run {
        size_t begin, end;
        size_t split;
        Float lo[3], hi[3];
    };
    std::vector<Run> runs;
    std::vector<size_t> start;  // ncells + 1 offsets into runs
    int dims[3] = {1, 1, 1};
    Float cell[3] = {0, 0, 0};
    Float origin[3] = {0, 0, 0};  // low corner of the box

    size_t ncells() const {
        return static_cast<size_t>(dims[0]) * dims[1] * dims[2];
    }
};

// Bounds on the squared separation between two boxes, or between a particle
// and a box, along the three axes: no pair is closer than what this returns.
// With periodic boundaries, the bound is on the nearest images: the distance
// to the center of the box minus its half width, with a margin for rounding.
template <class Float>
inline Float min_squared_separation(const Float lo1[3], const Float hi1[3],
                                  const Float lo2[3], const Float hi2[3],
                                  bool periodic, const Float boxsize[3]) {
    Float separation2 = 0;
    for (int axis = 0; axis < 3; ++axis) {
        Float gap;
        if (periodic) {
            const Float L = boxsize[axis];
            Float dcenter = Float(0.5) * ((lo2[axis] + hi2[axis]) - (lo1[axis] + hi1[axis]));
            dcenter -= L * std::round(dcenter / L);
            const Float half = Float(0.5) * ((hi1[axis] - lo1[axis]) + (hi2[axis] - lo2[axis]));
            gap = std::abs(dcenter) - half - Float(1e-6) * L;
        } else {
            gap = std::max(lo2[axis] - hi1[axis], lo1[axis] - hi2[axis]);
        }
        gap = std::max(gap, Float(0));
        separation2 += gap * gap;
    }
    return separation2;
}

// spin: this catalogue's interleaved (e1, e2) components, or null.
// with_spositions: fill unit-sphere positions, needed on BOTH meshes whenever either
// side of the pair count carries spin (the projection frame uses both ends).
// bitwise_weights, nbitwise: this catalogue's interleaved bitwise (PIP) columns, or null;
// negative_weights: its negative-weight column, or null.
// split: its jackknife labels, in [0, nsplits), or null.
template <class Float>
VectorMesh<Float> set_vector_mesh(const double* positions, const double* weights, size_t nparticles,
                                  const double boxsize[3], const double origin[3],
                                  const int dims[3], const double* spin = nullptr,
                                  bool with_spositions = false, const double* bitwise_weights = nullptr,
                                  size_t nbitwise = 0, const double* negative_weights = nullptr,
                                  const size_t* split = nullptr, size_t nsplits = 0,
                                  int nthreads = 1) {
    VectorMesh<Float> mesh;
    for (int axis = 0; axis < 3; ++axis) {
        mesh.dims[axis] = dims[axis];
        mesh.cell[axis] = static_cast<Float>(boxsize[axis] / mesh.dims[axis]);
        mesh.origin[axis] = static_cast<Float>(origin[axis]);
    }

    const size_t ncells = mesh.ncells();
    std::vector<size_t> cell_of(nparticles);

#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (long i = 0; i < static_cast<long>(nparticles); ++i) {
        size_t icell = 0;
        for (int axis = 0; axis < 3; ++axis) {
            const double relative = (positions[3 * i + axis] - origin[axis]) / boxsize[axis];
            int index = static_cast<int>(std::floor(relative * mesh.dims[axis]));
            icell = icell * mesh.dims[axis] + wrap_periodic_int(index, mesh.dims[axis]);
        }
        cell_of[i] = icell;
    }

    std::vector<size_t> cell_start(ncells + 1, 0);
    for (size_t i = 0; i < nparticles; ++i) ++cell_start[cell_of[i] + 1];
    for (size_t icell = 0; icell < ncells; ++icell) cell_start[icell + 1] += cell_start[icell];

    // Particles by cell, then by split, then in the input order.
    std::vector<size_t> by_split(split ? nparticles : 0), order(nparticles);
    if (split) {
        std::vector<size_t> fill(nsplits + 1, 0);
        for (size_t i = 0; i < nparticles; ++i) ++fill[split[i] + 1];
        for (size_t k = 0; k < nsplits; ++k) fill[k + 1] += fill[k];
        for (size_t i = 0; i < nparticles; ++i) by_split[fill[split[i]]++] = i;
    }
    std::vector<size_t> fill(cell_start.begin(), cell_start.end() - 1);
    for (size_t k = 0; k < nparticles; ++k) {
        const size_t i = split ? by_split[k] : k;
        order[fill[cell_of[i]]++] = i;
    }

    mesh.x.resize(nparticles);
    mesh.y.resize(nparticles);
    mesh.z.resize(nparticles);
    mesh.w.resize(nparticles);
    if (with_spositions) {
        mesh.sx.resize(nparticles);
        mesh.sy.resize(nparticles);
        mesh.sz.resize(nparticles);
    }
    if (spin) {
        mesh.e1.resize(nparticles);
        mesh.e2.resize(nparticles);
    }
    if (bitwise_weights && nbitwise) mesh.bw.resize(nparticles * nbitwise);
    if (negative_weights) mesh.nw.resize(nparticles);

#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (long offset = 0; offset < static_cast<long>(nparticles); ++offset) {
        const size_t i = order[offset];
        mesh.x[offset] = static_cast<Float>(positions[3 * i + 0]);
        mesh.y[offset] = static_cast<Float>(positions[3 * i + 1]);
        mesh.z[offset] = static_cast<Float>(positions[3 * i + 2]);
        mesh.w[offset] = static_cast<Float>(weights ? weights[i] : 1.0);
        if (with_spositions) {
            // Normalized in double before narrowing, like the CUDA mesh.
            const double px = positions[3 * i + 0], py = positions[3 * i + 1],
                         pz = positions[3 * i + 2];
            const double norm = std::sqrt(px * px + py * py + pz * pz);
            mesh.sx[offset] = static_cast<Float>(px / norm);
            mesh.sy[offset] = static_cast<Float>(py / norm);
            mesh.sz[offset] = static_cast<Float>(pz / norm);
        }
        if (spin) {
            mesh.e1[offset] = static_cast<Float>(spin[2 * i + 0]);
            mesh.e2[offset] = static_cast<Float>(spin[2 * i + 1]);
        }
        if (bitwise_weights && nbitwise) {
            // Bit patterns: copied verbatim, never narrowed.
            for (size_t ibitwise = 0; ibitwise < nbitwise; ++ibitwise)
                mesh.bw[offset * nbitwise + ibitwise] = bitwise_weights[i * nbitwise + ibitwise];
        }
        if (negative_weights) mesh.nw[offset] = static_cast<Float>(negative_weights[i]);
    }

    // Runs of one split in one cell, with their bounding boxes.
    mesh.start.assign(ncells + 1, 0);
    for (size_t icell = 0; icell < ncells; ++icell) {
        for (size_t offset = cell_start[icell]; offset < cell_start[icell + 1];) {
            typename VectorMesh<Float>::Run run;
            run.begin = offset;
            run.split = split ? split[order[offset]] : 0;
            run.lo[0] = run.hi[0] = mesh.x[offset];
            run.lo[1] = run.hi[1] = mesh.y[offset];
            run.lo[2] = run.hi[2] = mesh.z[offset];
            for (; offset < cell_start[icell + 1]; ++offset) {
                if (split && split[order[offset]] != run.split) break;
                const Float position[3] = {mesh.x[offset], mesh.y[offset], mesh.z[offset]};
                for (int axis = 0; axis < 3; ++axis) {
                    run.lo[axis] = std::min(run.lo[axis], position[axis]);
                    run.hi[axis] = std::max(run.hi[axis], position[axis]);
                }
            }
            run.end = offset;
            mesh.runs.push_back(run);
        }
        mesh.start[icell + 1] = mesh.runs.size();
    }
    return mesh;
}


// ---------------------------------------------------------------------------
// The mesh
// ---------------------------------------------------------------------------
//
// Built like the Mesh of cuda/src/mesh.cu: the same cells and the same rule
// that a particle carrying a zero individual weight never enters the mesh, so
// that the pair and triplet counts form exactly the candidate sets the CUDA
// kernels do. Its arrays come from malloc, and free_mesh releases them.

// An array of count values of type T from malloc, null when count is zero.
template <class T>
inline T* mesh_malloc(size_t count) {
    if (count == 0) return nullptr;
    T* array = static_cast<T*>(std::malloc(count * sizeof(T)));
    if (!array) throw std::bad_alloc();
    return array;
}

inline void free_mesh(Mesh& mesh) {
    std::free(mesh.cumnparticles);
    std::free(mesh.positions);
    std::free(mesh.spositions);
    std::free(mesh.values);
    mesh = Mesh{};
}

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
inline Mesh set_mesh(const Particles& particles, const MeshAttrs& mattrs, int nthreads = 1) {
    Mesh mesh{};
    try {
        mesh.index_value = particles.index_value;
        mesh.size = mesh_ncells(mattrs);
        mesh.cumnparticles = mesh_malloc<size_t>(mesh.size + 1);
        std::fill(mesh.cumnparticles, mesh.cumnparticles + mesh.size + 1, size_t(0));
        const size_t nvalues = particles.index_value.size;
        const long nparticles = static_cast<long>(particles.size);
        // A particle of zero individual weight never enters the mesh: its cell is mesh.size.
        std::vector<size_t> index(particles.size);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
        for (long iparticle = 0; iparticle < nparticles; iparticle++) {
            const bool keep = !(nvalues && particles.index_value.size_individual_weight &&
                                particles.values[iparticle * nvalues + particles.index_value.start_individual_weight] == 0.);
            index[iparticle] = keep ? cell_index(mattrs, &particles.positions[NDIM * iparticle]) : mesh.size;
        }
        for (long iparticle = 0; iparticle < nparticles; iparticle++) {
            if (index[iparticle] == mesh.size) continue;
            ++mesh.cumnparticles[index[iparticle] + 1];
            ++mesh.total_nparticles;
        }
        for (size_t icell = 0; icell < mesh.size; icell++) mesh.cumnparticles[icell + 1] += mesh.cumnparticles[icell];

        // Each particle's place, the next one of its cell, in the order given.
        std::vector<size_t> fill(mesh.cumnparticles, mesh.cumnparticles + mesh.size), offsets(particles.size);
        for (long iparticle = 0; iparticle < nparticles; iparticle++) {
            if (index[iparticle] != mesh.size) offsets[iparticle] = fill[index[iparticle]]++;
        }

        mesh.positions = mesh_malloc<double>(NDIM * mesh.total_nparticles);
        mesh.spositions = mesh_malloc<double>(NDIM * mesh.total_nparticles);
        mesh.values = mesh_malloc<double>(nvalues * mesh.total_nparticles);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
        for (long iparticle = 0; iparticle < nparticles; iparticle++) {
            if (index[iparticle] == mesh.size) continue;
            const size_t offset = offsets[iparticle];
            const double* position = &particles.positions[NDIM * iparticle];
            const double norm = std::sqrt(pairmath::dot3(position, position));
            for (size_t axis = 0; axis < NDIM; axis++) {
                mesh.positions[3 * offset + axis] = position[axis];
                mesh.spositions[3 * offset + axis] = position[axis] / norm;
            }
            for (size_t ivalue = 0; ivalue < nvalues; ivalue++)
                mesh.values[nvalues * offset + ivalue] = particles.values[nvalues * iparticle + ivalue];
        }
    }
    catch (...) {
        free_mesh(mesh);
        throw;
    }
    return mesh;
}

// The SoA copy of a mesh, in the same cells and order, one run per
// nonempty cell, for the vectorised triplet fill; with_spositions also copies
// the positions on the unit sphere. The weight of a particle is its individual
// weight minus its negative weight, those of the triplet counts.
inline VectorMesh<double> vector_mesh(const Mesh& mesh, bool with_spositions = false, int nthreads = 1) {
    VectorMesh<double> vector;
    vector.x.resize(mesh.total_nparticles);
    vector.y.resize(mesh.total_nparticles);
    vector.z.resize(mesh.total_nparticles);
    vector.w.resize(mesh.total_nparticles);
    if (with_spositions) {
        vector.sx.resize(mesh.total_nparticles);
        vector.sy.resize(mesh.total_nparticles);
        vector.sz.resize(mesh.total_nparticles);
    }
    const long total = static_cast<long>(mesh.total_nparticles);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (long i = 0; i < total; i++) {
        const double* position = mesh_position(mesh, i);
        const double* value = mesh_value(mesh, i);
        vector.x[i] = position[0];
        vector.y[i] = position[1];
        vector.z[i] = position[2];
        if (with_spositions) {
            const double* sposition = mesh_sposition(mesh, i);
            vector.sx[i] = sposition[0];
            vector.sy[i] = sposition[1];
            vector.sz[i] = sposition[2];
        }
        double weight = 1.;
        if (mesh.index_value.size_individual_weight) weight *= value[mesh.index_value.start_individual_weight];
        if (mesh.index_value.size_negative_weight) weight -= value[mesh.index_value.start_negative_weight];
        vector.w[i] = weight;
    }
    // The runs, numbered first, then bounded cell by cell.
    const size_t ncells = mesh.size;
    vector.start.assign(ncells + 1, 0);
    for (size_t icell = 0; icell < ncells; icell++)
        vector.start[icell + 1] = vector.start[icell] + (mesh.cumnparticles[icell] < mesh.cumnparticles[icell + 1]);
    vector.runs.resize(vector.start[ncells]);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 256)
#endif
    for (long icell = 0; icell < static_cast<long>(ncells); icell++) {
        if (vector.start[icell] == vector.start[icell + 1]) continue;
        VectorMesh<double>::Run& run = vector.runs[vector.start[icell]];
        run.begin = mesh.cumnparticles[icell];
        run.end = mesh.cumnparticles[icell + 1];
        run.split = 0;
        for (int axis = 0; axis < 3; axis++) run.lo[axis] = run.hi[axis] = mesh_position(mesh, run.begin)[axis];
        for (size_t i = run.begin; i < run.end; i++) {
            for (int axis = 0; axis < 3; axis++) {
                run.lo[axis] = std::min(run.lo[axis], mesh_position(mesh, i)[axis]);
                run.hi[axis] = std::max(run.hi[axis], mesh_position(mesh, i)[axis]);
            }
        }
    }
    return vector;
}

// ---------------------------------------------------------------------------
// Candidate windows
// ---------------------------------------------------------------------------

// Call `op(icell)` for each cell the candidate window around a primary
// reaches, in the order of the cell walk (include/mesh_math.h), the CUDA
// kernels' too.
template <class Op>
inline void for_each_candidate_cell(const MeshAttrs& mattrs, const double* position1,
                                    const double* sposition1, Op&& op) {
    for_each_window_cell(mattrs, get_cell_window(mattrs, position1, sposition1), op);
}

// Call `op(begin, end)` for the particles of `mesh` in the cells the candidate
// window reaches, where [begin, end) indexes the cell-ordered mesh. Cells
// whose particles follow each other in memory are merged into one range, so
// the vectorised sweeps load whole vectors across cell boundaries; the
// particles are visited in the order, and with the multiplicity, of the cell
// walk itself.
template <class Op>
inline void for_each_candidate_range(const MeshAttrs& mattrs, const Mesh& mesh,
                                     const double* position1, const double* sposition1,
                                     Op&& op) {
    size_t begin = 0, end = 0;
    for_each_candidate_cell(mattrs, position1, sposition1, [&](size_t icell) {
        if (mesh.cumnparticles[icell] == mesh.cumnparticles[icell + 1]) return;
        if (mesh.cumnparticles[icell] != end) {
            if (end > begin) op(begin, end);
            begin = mesh.cumnparticles[icell];
        }
        end = mesh.cumnparticles[icell + 1];
    });
    if (end > begin) op(begin, end);
}

// Call `op(j)` for every particle of `mesh` in a cell the candidate window
// reaches, in the order of for_each_candidate_range.
template <class Op>
inline void for_each_candidate(const MeshAttrs& mattrs, const Mesh& mesh,
                               const double* position1, const double* sposition1,
                               Op&& op) {
    for_each_candidate_range(mattrs, mesh, position1, sposition1, [&](size_t begin, size_t end) {
        for (size_t j = begin; j < end; j++) op(j);
    });
}

}  // namespace cpu
}  // namespace cucount
