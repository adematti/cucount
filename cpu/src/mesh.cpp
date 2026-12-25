// The meshes of the CPU backend: see cpu/include/mesh.h, as cuda/src/mesh.cu.
//
// Built like the Mesh of cuda/src/mesh.cu: the same cells and the same rule
// that a particle carrying a zero individual weight never enters the mesh, so
// that the pair and triplet counts form exactly the candidate sets the CUDA
// kernels do. Its arrays come from malloc, and free_mesh releases them.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <new>
#include <vector>

#include "mesh.h"

namespace cucount {
namespace cpu {

namespace {

// An array of count values of type T from malloc, null when count is zero.
template <class T>
T* mesh_malloc(size_t count) {
    if (count == 0) return nullptr;
    T* array = static_cast<T*>(std::malloc(count * sizeof(T)));
    if (!array) throw std::bad_alloc();
    return array;
}

}  // namespace

template <class Float>
VectorMesh<Float> set_vector_mesh(const double* positions, const double* weights, size_t nparticles,
                                  const MeshAttrs& mattrs, const double* spin, bool with_spositions,
                                  const double* bitwise_weights, size_t nbitwise, const double* negative_weights,
                                  const size_t* split, size_t nsplits, int nthreads) {
    VectorMesh<Float> mesh;
    const size_t ncells = mesh_ncells(mattrs);
    // A particle of zero weight is in cell ncells, out of the mesh.
    std::vector<size_t> cell_of(nparticles);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (long i = 0; i < static_cast<long>(nparticles); ++i)
        cell_of[i] = (weights && weights[i] == 0.) ? ncells : cell_index(mattrs, &positions[3 * i]);

    std::vector<size_t> cell_start(ncells + 1, 0);
    for (size_t i = 0; i < nparticles; ++i)
        if (cell_of[i] < ncells) ++cell_start[cell_of[i] + 1];
    for (size_t icell = 0; icell < ncells; ++icell) cell_start[icell + 1] += cell_start[icell];
    const size_t total_nparticles = cell_start[ncells];

    // Particles by cell, then by split, then in the input order.
    std::vector<size_t> by_split(split ? nparticles : 0), order(total_nparticles);
    if (split) {
        std::vector<size_t> fill(nsplits + 1, 0);
        for (size_t i = 0; i < nparticles; ++i) ++fill[split[i] + 1];
        for (size_t k = 0; k < nsplits; ++k) fill[k + 1] += fill[k];
        for (size_t i = 0; i < nparticles; ++i) by_split[fill[split[i]]++] = i;
    }
    std::vector<size_t> fill(cell_start.begin(), cell_start.end() - 1);
    for (size_t k = 0; k < nparticles; ++k) {
        const size_t i = split ? by_split[k] : k;
        if (cell_of[i] < ncells) order[fill[cell_of[i]]++] = i;
    }

    mesh.x.resize(total_nparticles);
    mesh.y.resize(total_nparticles);
    mesh.z.resize(total_nparticles);
    mesh.w.resize(total_nparticles);
    if (with_spositions) {
        mesh.sx.resize(total_nparticles);
        mesh.sy.resize(total_nparticles);
        mesh.sz.resize(total_nparticles);
    }
    if (spin) {
        mesh.e1.resize(total_nparticles);
        mesh.e2.resize(total_nparticles);
    }
    if (bitwise_weights && nbitwise) mesh.bw.resize(total_nparticles * nbitwise);
    if (negative_weights) mesh.nw.resize(total_nparticles);

#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (long offset = 0; offset < static_cast<long>(total_nparticles); ++offset) {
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

template VectorMesh<float> set_vector_mesh<float>(const double*, const double*, size_t, const MeshAttrs&, const double*, bool,
                                                  const double*, size_t, const double*, const size_t*, size_t, int);
template VectorMesh<double> set_vector_mesh<double>(const double*, const double*, size_t, const MeshAttrs&, const double*, bool,
                                                    const double*, size_t, const double*, const size_t*, size_t, int);

Mesh set_mesh(const Particles& particles, const MeshAttrs& mattrs, int nthreads) {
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

VectorMesh<double> vector_mesh(const Mesh& mesh, bool with_spositions, int nthreads) {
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
        vector.w[i] = pairmath::get_particle_weight(value, mesh.index_value);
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

}  // namespace cpu
}  // namespace cucount
