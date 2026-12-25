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

#include "count2.h"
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

// Bounds on the squared separation between two boxes, or between a particle
// and a box, along the three axes: no pair is closer than what this returns.
// With periodic boundaries, the bound is on the nearest images: the distance
// to the center of the box minus its half width, with a margin for rounding.
template <class Float>
inline Float MinSquaredSeparation(const Float lo1[3], const Float hi1[3],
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
// with_spos: fill unit-sphere positions, needed on BOTH meshes whenever either
// side of the pair count carries spin (the projection frame uses both ends).
// bw/nbit: this catalogue's interleaved bitwise (PIP) columns, or null;
// nw: its negative-weight column, or null.
// split: its jackknife labels, in [0, nsplits), or null.
template <class Float>
VectorMesh<Float> build_mesh(const double* pos, const double* w, size_t n,
                             const double boxsize[3], const double origin[3],
                             const int dims[3], const double* spin = nullptr,
                             bool with_spos = false, const double* bw = nullptr,
                             size_t nbit = 0, const double* nw = nullptr,
                             const size_t* split = nullptr, size_t nsplits = 0,
                             int nthreads = 1) {
    VectorMesh<Float> m;
    for (int a = 0; a < 3; ++a) {
        m.dims[a] = dims[a];
        m.cell[a] = static_cast<Float>(boxsize[a] / m.dims[a]);
        m.origin[a] = static_cast<Float>(origin[a]);
    }

    const size_t nc = m.ncells();
    std::vector<size_t> cell_of(n);

#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (long i = 0; i < static_cast<long>(n); ++i) {
        size_t idx = 0;
        for (int a = 0; a < 3; ++a) {
            const double rel = (pos[3 * i + a] - origin[a]) / boxsize[a];
            int ia = static_cast<int>(std::floor(rel * m.dims[a]));
            idx = idx * m.dims[a] + wrap_periodic_int(ia, m.dims[a]);
        }
        cell_of[i] = idx;
    }

    std::vector<size_t> cell_start(nc + 1, 0);
    for (size_t i = 0; i < n; ++i) ++cell_start[cell_of[i] + 1];
    for (size_t c = 0; c < nc; ++c) cell_start[c + 1] += cell_start[c];

    // Particles by cell, then by split, then in the input order.
    std::vector<size_t> by_split(split ? n : 0), order(n);
    if (split) {
        std::vector<size_t> fill(nsplits + 1, 0);
        for (size_t i = 0; i < n; ++i) ++fill[split[i] + 1];
        for (size_t k = 0; k < nsplits; ++k) fill[k + 1] += fill[k];
        for (size_t i = 0; i < n; ++i) by_split[fill[split[i]]++] = i;
    }
    std::vector<size_t> fill(cell_start.begin(), cell_start.end() - 1);
    for (size_t k = 0; k < n; ++k) {
        const size_t i = split ? by_split[k] : k;
        order[fill[cell_of[i]]++] = i;
    }

    m.x.resize(n);
    m.y.resize(n);
    m.z.resize(n);
    m.w.resize(n);
    if (with_spos) {
        m.sx.resize(n);
        m.sy.resize(n);
        m.sz.resize(n);
    }
    if (spin) {
        m.e1.resize(n);
        m.e2.resize(n);
    }
    if (bw && nbit) m.bw.resize(n * nbit);
    if (nw) m.nw.resize(n);

#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (long o = 0; o < static_cast<long>(n); ++o) {
        const size_t i = order[o];
        m.x[o] = static_cast<Float>(pos[3 * i + 0]);
        m.y[o] = static_cast<Float>(pos[3 * i + 1]);
        m.z[o] = static_cast<Float>(pos[3 * i + 2]);
        m.w[o] = static_cast<Float>(w ? w[i] : 1.0);
        if (with_spos) {
            // Normalized in double before narrowing, like the CUDA mesh.
            const double px = pos[3 * i + 0], py = pos[3 * i + 1],
                         pz = pos[3 * i + 2];
            const double r = std::sqrt(px * px + py * py + pz * pz);
            m.sx[o] = static_cast<Float>(px / r);
            m.sy[o] = static_cast<Float>(py / r);
            m.sz[o] = static_cast<Float>(pz / r);
        }
        if (spin) {
            m.e1[o] = static_cast<Float>(spin[2 * i + 0]);
            m.e2[o] = static_cast<Float>(spin[2 * i + 1]);
        }
        if (bw && nbit) {
            // Bit patterns: copied verbatim, never narrowed.
            for (size_t ib = 0; ib < nbit; ++ib)
                m.bw[o * nbit + ib] = bw[i * nbit + ib];
        }
        if (nw) m.nw[o] = static_cast<Float>(nw[i]);
    }

    // Runs of one split in one cell, with their bounding boxes.
    m.start.assign(nc + 1, 0);
    for (size_t c = 0; c < nc; ++c) {
        for (size_t o = cell_start[c]; o < cell_start[c + 1];) {
            typename VectorMesh<Float>::Run run;
            run.begin = o;
            run.split = split ? split[order[o]] : 0;
            run.lo[0] = run.hi[0] = m.x[o];
            run.lo[1] = run.hi[1] = m.y[o];
            run.lo[2] = run.hi[2] = m.z[o];
            for (; o < cell_start[c + 1]; ++o) {
                if (split && split[order[o]] != run.split) break;
                const Float position[3] = {m.x[o], m.y[o], m.z[o]};
                for (int a = 0; a < 3; ++a) {
                    run.lo[a] = std::min(run.lo[a], position[a]);
                    run.hi[a] = std::max(run.hi[a], position[a]);
                }
            }
            run.end = o;
            m.runs.push_back(run);
        }
        m.start[c + 1] = m.runs.size();
    }
    return m;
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

// Cell-ordered copies of the particle columns, laid out like the CUDA Mesh
// (interleaved xyz, packed values) so the same per-pair code reads both.
struct ScalarMesh {
    std::vector<double> positions;   // 3 per particle
    std::vector<double> spositions;  // 3 per particle, on the unit sphere
    std::vector<double> values;      // vsize per particle
    std::vector<size_t> start;       // ncells + 1 offsets
    size_t vsize = 0;
    size_t total = 0;
    IndexValue iv = {};

    const double* position(size_t i) const { return &positions[3 * i]; }
    const double* sposition(size_t i) const { return &spositions[3 * i]; }
    const double* value(size_t i) const { return vsize ? &values[vsize * i] : nullptr; }
};

inline size_t mesh_ncells(const MeshAttrs& mattrs) {
    size_t n = 1;
    const size_t naxis = (mattrs.type == MESH_ANGULAR) ? 2 : NDIM;
    for (size_t axis = 0; axis < naxis; axis++) n *= mattrs.meshsize[axis];
    return n;
}

// Counting pass then fill, mirroring set_mesh.
inline ScalarMesh build_mesh(const Particles& p, const MeshAttrs& mattrs) {
    ScalarMesh m;
    m.iv = p.index_value;
    m.vsize = p.index_value.size;

    const size_t nc = mesh_ncells(mattrs);
    m.start.assign(nc + 1, 0);

    const size_t n = p.size;
    std::vector<size_t> cell_of(n);
    std::vector<char> keep(n, 1);
    std::vector<double> spos(3 * n);

    for (size_t i = 0; i < n; i++) {
        if (m.vsize && p.index_value.size_individual_weight &&
            p.values[i * m.vsize + p.index_value.start_individual_weight] == 0.) {
            keep[i] = 0;
            continue;
        }
        const double* position = &p.positions[NDIM * i];
        const double r = std::sqrt(pairmath::dot3(position, position));
        for (size_t axis = 0; axis < NDIM; axis++) spos[3 * i + axis] = position[axis] / r;
        const size_t c = cell_index(mattrs, position);
        cell_of[i] = c;
        ++m.start[c + 1];
        ++m.total;
    }

    for (size_t c = 0; c < nc; c++) m.start[c + 1] += m.start[c];

    m.positions.resize(3 * m.total);
    m.spositions.resize(3 * m.total);
    m.values.resize(m.vsize * m.total);

    std::vector<size_t> fill(m.start.begin(), m.start.end() - 1);
    for (size_t i = 0; i < n; i++) {
        if (!keep[i]) continue;
        const size_t o = fill[cell_of[i]]++;
        for (size_t axis = 0; axis < NDIM; axis++) {
            m.positions[3 * o + axis] = p.positions[NDIM * i + axis];
            m.spositions[3 * o + axis] = spos[3 * i + axis];
        }
        for (size_t iv = 0; iv < m.vsize; iv++)
            m.values[m.vsize * o + iv] = p.values[m.vsize * i + iv];
    }
    return m;
}

// The SoA copy of a scalar mesh, in the same cells and order, one run per
// nonempty cell, for the vectorised triplet fill; with_spositions also copies
// the positions on the unit sphere. The weight of a particle is its individual
// weight minus its negative weight, those of the triplet counts.
inline VectorMesh<double> vector_mesh(const ScalarMesh& mesh, bool with_spositions = false, int nthreads = 1) {
    VectorMesh<double> vector;
    vector.x.resize(mesh.total);
    vector.y.resize(mesh.total);
    vector.z.resize(mesh.total);
    vector.w.resize(mesh.total);
    if (with_spositions) {
        vector.sx.resize(mesh.total);
        vector.sy.resize(mesh.total);
        vector.sz.resize(mesh.total);
    }
    const long total = static_cast<long>(mesh.total);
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
        if (mesh.iv.size_individual_weight) weight *= value[mesh.iv.start_individual_weight];
        if (mesh.iv.size_negative_weight) weight -= value[mesh.iv.start_negative_weight];
        vector.w[i] = weight;
    }
    // The runs, numbered first, then bounded cell by cell.
    const size_t ncells = mesh.start.size() - 1;
    vector.start.assign(ncells + 1, 0);
    for (size_t icell = 0; icell < ncells; icell++)
        vector.start[icell + 1] = vector.start[icell] + (mesh.start[icell] < mesh.start[icell + 1]);
    vector.runs.resize(vector.start[ncells]);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 256)
#endif
    for (long icell = 0; icell < static_cast<long>(ncells); icell++) {
        if (vector.start[icell] == vector.start[icell + 1]) continue;
        VectorMesh<double>::Run& run = vector.runs[vector.start[icell]];
        run.begin = mesh.start[icell];
        run.end = mesh.start[icell + 1];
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
        if (mesh.start[icell] == mesh.start[icell + 1]) return;
        if (mesh.start[icell] != end) {
            if (end > begin) op(begin, end);
            begin = mesh.start[icell];
        }
        end = mesh.start[icell + 1];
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
