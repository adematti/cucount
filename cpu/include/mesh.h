// Cell mesh construction and candidate traversal for the CPU backend.
//
// Two meshes, because the two paths want opposite layouts: VectorMesh is SoA
// for the Highway kernel, ScalarMesh interleaved like the CUDA Mesh for the
// scalar paths. Both bucket the same particles into the same cells, and
// for_each_candidate sweeps the window MeshAttrs describes.
//
// Plain C++, no Highway.
#pragma once

#include <algorithm>
#include <cmath>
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
using meshmath::set_cartesian_bounds;
using meshmath::set_angular_bounds;
using meshmath::difference;
using meshmath::is_selected_pair;

// Particles bucketed into cells and stored SoA, so the candidate loop can
// load whole vectors of x (then y, then z) without a gather. This is the one
// deliberate layout divergence from the CUDA Mesh, which interleaves xyz;
// the scalar paths keep that interleaved layout, in ScalarMesh below,
// so the shared per-pair math reads either backend's mesh unchanged.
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
// The scalar paths' mesh
// ---------------------------------------------------------------------------
//
// Built like the CUDA Mesh of cuda/src/mesh.cu: the same cell index and
// candidate window (include/mesh_math.h), and the same rule that a particle
// carrying a zero individual weight never enters the mesh. The pair and
// triplet counts then form exactly the candidate sets the CUDA kernels do.
//
// Interleaved like the CUDA Mesh, so the shared per-pair math reads it
// unchanged -- unlike the SoA VectorMesh above, which the Highway kernel
// needs in order to load whole vectors of one coordinate at a time.

// Cell-ordered copies of the particle columns, with the fields of the CUDA
// Mesh (interleaved xyz, packed values), so the same per-pair code reads both.
// cumnparticles has one entry more than on CUDA, where the count of each cell
// is a column of its own: the particles of cell icell are cumnparticles[icell]
// to cumnparticles[icell + 1].
struct ScalarMesh {
    size_t size = 0;                    // cells
    size_t total_nparticles = 0;
    std::vector<size_t> cumnparticles;  // size + 1 offsets
    std::vector<double> spositions;     // 3 per particle, on the unit sphere
    std::vector<double> positions;      // 3 per particle
    std::vector<double> values;         // index_value.size per particle
    IndexValue index_value = {};

    const double* position(size_t iparticle) const { return &positions[3 * iparticle]; }
    const double* sposition(size_t iparticle) const { return &spositions[3 * iparticle]; }
    const double* value(size_t iparticle) const { return index_value.size ? &values[index_value.size * iparticle] : nullptr; }
};

inline size_t mesh_ncells(const MeshAttrs& mattrs) {
    size_t ncells = 1;
    const size_t naxis = (mattrs.type == MESH_ANGULAR) ? 2 : NDIM;
    for (size_t axis = 0; axis < naxis; axis++) ncells *= mattrs.meshsize[axis];
    return ncells;
}

// A counting pass, then the fill, as set_mesh of cuda/src/mesh.cu. The cells
// and the copies are computed on nthreads threads; the places in the mesh, in
// one pass over the particles, so that a cell holds its particles in the order
// they are given, whatever nthreads.
inline ScalarMesh set_mesh(const Particles& particles, const MeshAttrs& mattrs, int nthreads = 1) {
    ScalarMesh mesh;
    mesh.index_value = particles.index_value;
    mesh.size = mesh_ncells(mattrs);
    mesh.cumnparticles.assign(mesh.size + 1, 0);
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
    std::vector<size_t> fill(mesh.cumnparticles.begin(), mesh.cumnparticles.end() - 1), offsets(particles.size);
    for (long iparticle = 0; iparticle < nparticles; iparticle++) {
        if (index[iparticle] != mesh.size) offsets[iparticle] = fill[index[iparticle]]++;
    }

    mesh.positions.resize(3 * mesh.total_nparticles);
    mesh.spositions.resize(3 * mesh.total_nparticles);
    mesh.values.resize(nvalues * mesh.total_nparticles);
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
    return mesh;
}

// The SoA copy of a scalar mesh, in the same cells and order, one run per
// nonempty cell, for the vectorised triplet fill; with_spositions also copies
// the positions on the unit sphere. The weight of a particle is its individual
// weight minus its negative weight, those of the triplet counts.
inline VectorMesh<double> vector_mesh(const ScalarMesh& mesh, bool with_spositions = false, int nthreads = 1) {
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
        const double* position = mesh.position(i);
        const double* value = mesh.value(i);
        vector.x[i] = position[0];
        vector.y[i] = position[1];
        vector.z[i] = position[2];
        if (with_spositions) {
            const double* sposition = mesh.sposition(i);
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
        for (int axis = 0; axis < 3; axis++) run.lo[axis] = run.hi[axis] = mesh.position(run.begin)[axis];
        for (size_t i = run.begin; i < run.end; i++) {
            for (int axis = 0; axis < 3; axis++) {
                run.lo[axis] = std::min(run.lo[axis], mesh.position(i)[axis]);
                run.hi[axis] = std::max(run.hi[axis], mesh.position(i)[axis]);
            }
        }
    }
    return vector;
}

// ---------------------------------------------------------------------------
// Candidate windows
// ---------------------------------------------------------------------------

// Call `op(icell)` for each cell the candidate window around a primary
// reaches, in the order of the cell walk and with its multiplicity. One walk
// for both mesh kinds: the angular mesh is the cartesian one with a single
// (cos theta, phi) plane, so its third axis collapses to the degenerate range
// [0, 0].
template <class Op>
inline void for_each_candidate_cell(const MeshAttrs& mattrs, const double* position1,
                                    const double* sposition1, Op&& op) {
    const bool angular = (mattrs.type == MESH_ANGULAR);

    int bounds[2 * NDIM] = {0};
    if (angular) set_angular_bounds(sposition1, mattrs, bounds);
    else set_cartesian_bounds(position1, mattrs, bounds);

    const int nphi = angular ? static_cast<int>(mattrs.meshsize[1]) : 1;
    const int i2lo = angular ? 0 : bounds[4];
    const int i2hi = angular ? 0 : bounds[5];

    for (int i0 = bounds[0]; i0 <= bounds[1]; i0++) {
        const size_t n0 = angular
            ? static_cast<size_t>(i0) * nphi
            : static_cast<size_t>(wrap_periodic_int(i0, static_cast<int>(mattrs.meshsize[0]))) *
                  mattrs.meshsize[1] * mattrs.meshsize[2];

        for (int i1 = bounds[2]; i1 <= bounds[3]; i1++) {
            const size_t n1 = angular
                ? static_cast<size_t>(wrap_periodic_int(i1, nphi))
                : static_cast<size_t>(wrap_periodic_int(i1, static_cast<int>(mattrs.meshsize[1]))) *
                      mattrs.meshsize[2];

            for (int i2 = i2lo; i2 <= i2hi; i2++) {
                const size_t n2 = angular
                    ? 0
                    : static_cast<size_t>(wrap_periodic_int(i2, static_cast<int>(mattrs.meshsize[2])));
                op(n0 + n1 + n2);
            }
        }
    }
}

// Call `op(begin, end)` for the particles of `mesh` in the cells the candidate
// window reaches, where [begin, end) indexes the cell-ordered mesh. Cells
// whose particles follow each other in memory are merged into one range, so
// the vectorised sweeps load whole vectors across cell boundaries; the
// particles are visited in the order, and with the multiplicity, of the cell
// walk itself.
template <class Op>
inline void for_each_candidate_range(const MeshAttrs& mattrs, const ScalarMesh& mesh,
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
inline void for_each_candidate(const MeshAttrs& mattrs, const ScalarMesh& mesh,
                               const double* position1, const double* sposition1,
                               Op&& op) {
    for_each_candidate_range(mattrs, mesh, position1, sposition1, [&](size_t begin, size_t end) {
        for (size_t j = begin; j < end; j++) op(j);
    });
}

}  // namespace cpu
}  // namespace cucount
