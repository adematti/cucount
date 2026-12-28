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
#include "weight2.h"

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

// The particles in cell order: the cumulative counts of the particles by cell
// into cell_start (ncells + 1 entries), and the particles themselves,
// returned. cell_of gives each particle's cell, ncells or more for none;
// within a cell, the particles keep the input order.
std::vector<size_t> sort_by_cell(const size_t* cell_of, size_t nparticles, size_t ncells, size_t* cell_start) {
    std::fill(cell_start, cell_start + ncells + 1, size_t(0));
    for (size_t i = 0; i < nparticles; ++i)
        if (cell_of[i] < ncells) ++cell_start[cell_of[i] + 1];
    for (size_t icell = 0; icell < ncells; ++icell) cell_start[icell + 1] += cell_start[icell];
    std::vector<size_t> fill(cell_start, cell_start + ncells), order(cell_start[ncells]);
    for (size_t i = 0; i < nparticles; ++i)
        if (cell_of[i] < ncells) order[fill[cell_of[i]]++] = i;
    return order;
}

// The box that bounds the positions of the particles of run, in mesh.
template <class Float>
void set_run_box(const VectorMesh<Float>& mesh, typename VectorMesh<Float>::Run& run) {
    run.lo[0] = run.hi[0] = mesh.x[run.begin];
    run.lo[1] = run.hi[1] = mesh.y[run.begin];
    run.lo[2] = run.hi[2] = mesh.z[run.begin];
    for (size_t i = run.begin; i < run.end; ++i) {
        const Float position[3] = {mesh.x[i], mesh.y[i], mesh.z[i]};
        for (int axis = 0; axis < 3; ++axis) {
            run.lo[axis] = std::min(run.lo[axis], position[axis]);
            run.hi[axis] = std::max(run.hi[axis], position[axis]);
        }
    }
}

}  // namespace

template <class Float>
VectorMesh<Float> set_vector_mesh(const double* positions, const double* weights, size_t nparticles,
                                  const MeshAttrs& mattrs, const double* spin, bool with_spositions,
                                  const double* bitwise_weights, size_t nbitwise, const double* negative_weights,
                                  const size_t* split, int nthreads) {
    VectorMesh<Float> mesh;
    const size_t ncells = mesh_ncells(mattrs);
    // A particle of zero weight is in cell ncells, out of the mesh.
    std::vector<size_t> cell_of(nparticles);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (long i = 0; i < static_cast<long>(nparticles); ++i)
        cell_of[i] = (weights && weights[i] == 0.) ? ncells : cell_index(mattrs, &positions[3 * i]);

    std::vector<size_t> cell_start(ncells + 1);
    const std::vector<size_t> order = sort_by_cell(cell_of.data(), nparticles, ncells, cell_start.data());
    const size_t total_nparticles = cell_start[ncells];

    mesh.x.resize(total_nparticles);
    mesh.y.resize(total_nparticles);
    mesh.z.resize(total_nparticles);
    mesh.weight.resize(total_nparticles);
    if (with_spositions) {
        mesh.sx.resize(total_nparticles);
        mesh.sy.resize(total_nparticles);
        mesh.sz.resize(total_nparticles);
    }
    if (spin) {
        mesh.e1.resize(total_nparticles);
        mesh.e2.resize(total_nparticles);
    }
    using Word = typename VectorMesh<Float>::Word;
    constexpr size_t nwords = sizeof(uint64_t) / sizeof(Word);
    if (bitwise_weights && nbitwise) {
        mesh.bitwise_weight.resize(total_nparticles * nbitwise * nwords);
        mesh.nbits.resize(total_nparticles);
    }
    if (negative_weights) mesh.negative_weight.resize(total_nparticles);
    if (split) mesh.split.resize(total_nparticles);

#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (long offset = 0; offset < static_cast<long>(total_nparticles); ++offset) {
        const size_t i = order[offset];
        mesh.x[offset] = static_cast<Float>(positions[3 * i + 0]);
        mesh.y[offset] = static_cast<Float>(positions[3 * i + 1]);
        mesh.z[offset] = static_cast<Float>(positions[3 * i + 2]);
        mesh.weight[offset] = static_cast<Float>(weights ? weights[i] : 1.0);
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
            // Bit patterns: cut in words, never converted.
            for (size_t ibitwise = 0; ibitwise < nbitwise; ++ibitwise) {
                const uint64_t bits = static_cast<uint64_t>(pairmath::get_packed_long(&bitwise_weights[i * nbitwise + ibitwise]));
                for (size_t iword = 0; iword < nwords; ++iword)
                    mesh.bitwise_weight[(ibitwise * nwords + iword) * total_nparticles + offset] = static_cast<Word>(bits >> (iword * 8 * sizeof(Word)));
                mesh.nbits[offset] += CUCOUNT_POPCOUNT(bits);
            }
        }
        if (negative_weights) mesh.negative_weight[offset] = static_cast<Float>(negative_weights[i]);
        if (split) mesh.split[offset] = static_cast<typename VectorMesh<Float>::Index>(split[i]);
    }

    // The nonempty cells, with their bounding boxes.
    mesh.start.assign(ncells + 1, 0);
    for (size_t icell = 0; icell < ncells; ++icell) {
        if (cell_start[icell] < cell_start[icell + 1]) {
            typename VectorMesh<Float>::Run run;
            run.begin = cell_start[icell];
            run.end = cell_start[icell + 1];
            set_run_box(mesh, run);
            mesh.runs.push_back(run);
        }
        mesh.start[icell + 1] = mesh.runs.size();
    }
    return mesh;
}

template VectorMesh<float> set_vector_mesh<float>(const double*, const double*, size_t, const MeshAttrs&, const double*, bool,
                                                  const double*, size_t, const double*, const size_t*, int);
template VectorMesh<double> set_vector_mesh<double>(const double*, const double*, size_t, const MeshAttrs&, const double*, bool,
                                                    const double*, size_t, const double*, const size_t*, int);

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

        // Each particle's place, the next one of its cell, in the order given:
        // written in input order, unlike the list of sort_by_cell, so that the
        // copy below reads the catalogue in order (0.5 s faster for three
        // catalogues of 7e6 particles).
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

VectorMesh<double> copy_mesh(const Mesh& mesh, const MeshColumns& columns, int nthreads) {
    VectorMesh<double> soa;
    const IndexValue& index_value = mesh.index_value;
    const size_t nparticles = mesh.total_nparticles;
    const size_t nbitwise = columns.bitwise_weight ? index_value.size_bitwise_weight : 0;
    if (columns.positions) for (auto* column : {&soa.x, &soa.y, &soa.z}) column->resize(nparticles);
    if (columns.spositions) for (auto* column : {&soa.sx, &soa.sy, &soa.sz}) column->resize(nparticles);
    if (columns.weight) soa.weight.resize(nparticles);
    if (columns.spin) for (auto* column : {&soa.e1, &soa.e2}) column->resize(nparticles);
    if (nbitwise) {
        soa.bitwise_weight.resize(nbitwise * nparticles);
        soa.nbits.resize(nparticles);
    }
    if (columns.negative_weight) soa.negative_weight.resize(nparticles);
    if (columns.split) soa.split.resize(nparticles);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (long iparticle = 0; iparticle < static_cast<long>(nparticles); iparticle++) {
        const size_t i = static_cast<size_t>(iparticle);
        const double* value = mesh_value(mesh, i);
        if (columns.positions) {
            const double* position = mesh_position(mesh, i);
            soa.x[i] = position[0];
            soa.y[i] = position[1];
            soa.z[i] = position[2];
        }
        if (columns.spositions) {
            const double* sposition = mesh_sposition(mesh, i);
            soa.sx[i] = sposition[0];
            soa.sy[i] = sposition[1];
            soa.sz[i] = sposition[2];
        }
        if (columns.weight) soa.weight[i] = index_value.size_individual_weight ? value[index_value.start_individual_weight] : 1.;
        if (columns.spin) {
            soa.e1[i] = value[index_value.start_spin];
            soa.e2[i] = value[index_value.start_spin + 1];
        }
        for (size_t ibitwise = 0; ibitwise < nbitwise; ibitwise++) {
            const uint64_t bits = static_cast<uint64_t>(pairmath::get_packed_long(&value[index_value.start_bitwise_weight + ibitwise]));
            soa.bitwise_weight[ibitwise * nparticles + i] = bits;
            soa.nbits[i] += CUCOUNT_POPCOUNT(bits);
        }
        if (columns.negative_weight) soa.negative_weight[i] = index_value.size_negative_weight ? value[index_value.start_negative_weight] : 0.;
        if (columns.split) soa.split[i] = static_cast<double>(pairmath::get_split_label(value, index_value));
    }
    return soa;
}

VectorMesh<double> vector_mesh(const Mesh& mesh, bool with_spositions, int nthreads) {
    MeshColumns columns;
    columns.positions = true;
    columns.spositions = with_spositions;
    VectorMesh<double> soa = copy_mesh(mesh, columns, nthreads);
    soa.weight.resize(mesh.total_nparticles);
    const long total = static_cast<long>(mesh.total_nparticles);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
    for (long i = 0; i < total; i++) soa.weight[i] = pairmath::get_particle_weight(mesh_value(mesh, i), mesh.index_value);
    // The runs, numbered first, then bounded cell by cell.
    const size_t ncells = mesh.size;
    soa.start.assign(ncells + 1, 0);
    for (size_t icell = 0; icell < ncells; icell++)
        soa.start[icell + 1] = soa.start[icell] + (mesh.cumnparticles[icell] < mesh.cumnparticles[icell + 1]);
    soa.runs.resize(soa.start[ncells]);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 256)
#endif
    for (long icell = 0; icell < static_cast<long>(ncells); icell++) {
        if (soa.start[icell] == soa.start[icell + 1]) continue;
        VectorMesh<double>::Run& run = soa.runs[soa.start[icell]];
        run.begin = mesh.cumnparticles[icell];
        run.end = mesh.cumnparticles[icell + 1];
        set_run_box(soa, run);
    }
    return soa;
}

}  // namespace cpu
}  // namespace cucount
