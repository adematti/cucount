#include "mesh.h"
#include "mesh_math.h"

namespace cucount {
namespace cuda {


// Counts the particles of nonzero individual weight in each cell, and records
// the cell of each in particle_cell.
__global__ void count_particles_kernel(const MeshAttrs mattrs, const Particles particles, size_t *particle_cell, size_t *counts) {

    size_t tid = threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    size_t gid = tid + blockIdx.x * blockDim.x;
    IndexValue index_value = particles.index_value;

    for (size_t i = gid; i < particles.size; i += stride) {
        if ((index_value.size_individual_weight) && (particles.values[i * index_value.size + index_value.start_individual_weight] == 0.)) continue;
        const FLOAT *position = &(particles.positions[NDIM * i]);
        particle_cell[i] = cucount::meshmath::cell_index(mattrs, position);
        atomic_add_size(&counts[particle_cell[i]], 1);
    }
}


// Each particle to the next free place of its cell, counts (zeroed) counting
// the places taken; the order within a cell is that of the atomics.
__global__ void fill_particles_kernel(const Particles particles, const size_t *particle_cell, size_t *counts, Mesh mesh) {

    size_t tid = threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    size_t gid = tid + blockIdx.x * blockDim.x;
    IndexValue index_value = particles.index_value;

    for (size_t i = gid; i < particles.size; i += stride) {
        if ((index_value.size_individual_weight) && (particles.values[i * index_value.size + index_value.start_individual_weight] == 0.)) continue;  // skip particles with zero weight; they count for nothing
        const FLOAT* position = &(particles.positions[NDIM * i]);
        const FLOAT *value = &(particles.values[index_value.size * i]);
        FLOAT sposition[NDIM];
        FLOAT r = sqrt(cucount::pairmath::dot3(position, position));
        for (size_t axis = 0; axis < NDIM; axis++) sposition[axis] = position[axis] / r;

        const size_t icell = particle_cell[i];
        const size_t local_index = atomic_add_size(&counts[icell], 1);
        const size_t offset = mesh.cumnparticles[icell] + local_index;

        for (size_t axis = 0; axis < NDIM; axis++) {
            mesh.positions[NDIM * offset + axis] = position[axis];
            mesh.spositions[NDIM * offset + axis] = sposition[axis];
        }
        for (size_t ivalue = 0; ivalue < index_value.size; ivalue++) {
            mesh.values[index_value.size * offset + ivalue] = value[ivalue];
        }
    }
}


// A counting pass, a scan of the counts, then the fill, as set_mesh of
// cpu/include/mesh.h. The counts have one entry more than the cells, always
// zero, so that the scan ends with the total. An empty catalogue gives a mesh
// of empty cells.
Mesh set_mesh(const Particles &particles, const MeshAttrs &mattrs, DeviceMemoryBuffer *buffer, cudaStream_t stream) {

    int nblocks, nthreads_per_block;
    configure_kernel_launch(count_particles_kernel, nblocks, nthreads_per_block, buffer);

    Mesh mesh = {};
    mesh.index_value = particles.index_value;
    mesh.size = cucount::meshmath::mesh_ncells(mattrs);
    size_t *particle_cell = static_cast<size_t *>(my_device_malloc(particles.size * sizeof(size_t), buffer));
    size_t *counts = static_cast<size_t *>(my_device_malloc((mesh.size + 1) * sizeof(size_t), buffer));
    CUDA_CHECK(cudaMemsetAsync(counts, 0, (mesh.size + 1) * sizeof(size_t), stream));
    mesh.cumnparticles = static_cast<size_t *>(my_device_malloc((mesh.size + 1) * sizeof(size_t), buffer));
    mesh.positions = static_cast<FLOAT *>(my_device_malloc(NDIM * particles.size * sizeof(FLOAT), buffer));
    mesh.spositions = static_cast<FLOAT *>(my_device_malloc(NDIM * particles.size * sizeof(FLOAT), buffer));
    mesh.values = static_cast<FLOAT *>(my_device_malloc(particles.index_value.size * particles.size * sizeof(FLOAT), buffer));
    count_particles_kernel<<<nblocks, nthreads_per_block, 0, stream>>>(mattrs, particles, particle_cell, counts);
    exclusive_scan_size_t_device(counts, mesh.cumnparticles, mesh.size + 1, buffer, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(&(mesh.total_nparticles), mesh.cumnparticles + mesh.size, sizeof(size_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemsetAsync(counts, 0, mesh.size * sizeof(size_t), stream));
    fill_particles_kernel<<<nblocks, nthreads_per_block, 0, stream>>>(particles, particle_cell, counts, mesh);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    my_device_free(counts, buffer);
    my_device_free(particle_cell, buffer);
    log_message(LOG_LEVEL_DEBUG, "Mesh variables successfully set.\n");
    return mesh;
}


size_t mesh_scratch_size(const MeshAttrs &mattrs, const IndexValue &index_value, size_t nparticles)
{
    const size_t ncells = cucount::meshmath::mesh_ncells(mattrs);
    // The cell of each particle, the counts of the cells and their cumulative sums, the memory of their scan (given back,
    // but counted as kept), then the positions, the positions on the sphere and the values of the particles
    return nparticles * sizeof(size_t) + 2 * (ncells + 1) * sizeof(size_t) + exclusive_scan_scratch_size(ncells + 1)
           + (2 * NDIM + index_value.size) * nparticles * sizeof(FLOAT);
}

}  // namespace cuda
}  // namespace cucount
