#include <algorithm>
#include <stdexcept>
#include <stdlib.h>
#include <string>

#include "device.h"

namespace cucount {
namespace cuda {


DeviceMemoryBuffer::~DeviceMemoryBuffer() {
    // A destructor must not throw, so a failure to free is ignored
    for (void* allocation : allocations) cudaFree(allocation);
}

// Returns nbytes of device memory: the next slice of buffer if it has a size,
// else a cudaMalloc allocation that buffer keeps until it is freed.
void* my_device_malloc(size_t nbytes, DeviceMemoryBuffer* buffer) {
    if (buffer->size > 0) {
        if (buffer->offset + nbytes > buffer->size)
            throw std::runtime_error("DeviceMemoryBuffer: no space for " + std::to_string(nbytes) + " bytes, "
                                     + std::to_string(buffer->size - buffer->offset) + " left");
        char* slice = static_cast<char *>(buffer->ptr) + buffer->offset;
        buffer->offset += nbytes;
        return slice;
    }
    void* allocation = nullptr;
    CUDA_CHECK(cudaMalloc(&allocation, nbytes));
    buffer->allocations.push_back(allocation);
    return allocation;
}

// Frees an allocation that my_device_malloc took from cudaMalloc; the slices
// of a buffer with a size stay with the buffer.
void my_device_free(void* ptr, DeviceMemoryBuffer* buffer) {
    if (buffer->size > 0) return;
    const auto allocation = std::find(buffer->allocations.begin(), buffer->allocations.end(), ptr);
    if (allocation != buffer->allocations.end()) buffer->allocations.erase(allocation);
    CUDA_CHECK(cudaFree(ptr));
}


// A copy of particles whose positions and values are in device memory, taken from buffer.
Particles copy_particles_to_device(const Particles &particles, DeviceMemoryBuffer *buffer) {
    Particles device_particles = particles;
    const size_t positions_nbytes = NDIM * particles.size * sizeof(FLOAT);
    const size_t values_nbytes = particles.index_value.size * particles.size * sizeof(FLOAT);
    device_particles.positions = static_cast<FLOAT *>(my_device_malloc(positions_nbytes, buffer));
    CUDA_CHECK(cudaMemcpy(device_particles.positions, particles.positions, positions_nbytes, cudaMemcpyHostToDevice));
    device_particles.values = static_cast<FLOAT *>(my_device_malloc(values_nbytes, buffer));
    CUDA_CHECK(cudaMemcpy(device_particles.values, particles.values, values_nbytes, cudaMemcpyHostToDevice));
    return device_particles;
}


void free_device_particles(Particles *particles, DeviceMemoryBuffer *buffer) {
    my_device_free(particles->positions, buffer);
    my_device_free(particles->values, buffer);
}


void copy_bin_attrs_to_device(BinAttrs *device_battrs, const BinAttrs *host_battrs, DeviceMemoryBuffer *buffer)
{
    *device_battrs = *host_battrs;

    for (size_t idim = 0; idim < MAX_NBIN; idim++) {
        device_battrs->array[idim] = nullptr;
    }

    for (size_t idim = 0; idim < host_battrs->ndim; idim++) {
        if (host_battrs->asize[idim] > 0) {
            FLOAT *device_array = static_cast<FLOAT *>(my_device_malloc(
                host_battrs->asize[idim] * sizeof(FLOAT), buffer));

            CUDA_CHECK(cudaMemcpy(
                device_array,
                host_battrs->array[idim],
                host_battrs->asize[idim] * sizeof(FLOAT),
                cudaMemcpyHostToDevice));

            device_battrs->array[idim] = device_array;
        }
    }
}

void free_device_bin_attrs(BinAttrs *device_battrs, DeviceMemoryBuffer *buffer)
{
    for (size_t idim = 0; idim < device_battrs->ndim; idim++) {
        if (device_battrs->array[idim]) my_device_free(device_battrs->array[idim], buffer);
    }
}


void copy_weight_attrs_to_device(
    WeightAttrs *device_attrs,
    const WeightAttrs *host_attrs,
    DeviceMemoryBuffer *buffer)
{
    *device_attrs = *host_attrs;

    // -----------------
    // BitwiseWeight
    // -----------------
    device_attrs->bitwise.p_correction_nbits = nullptr;

    if (host_attrs->bitwise.p_nbits > 0 &&
        host_attrs->bitwise.p_correction_nbits) {
        const size_t size =
            host_attrs->bitwise.p_nbits * host_attrs->bitwise.p_nbits;

        FLOAT *device_p_correction_nbits = static_cast<FLOAT *>(my_device_malloc(
            size * sizeof(FLOAT), buffer));

        CUDA_CHECK(cudaMemcpy(
            device_p_correction_nbits,
            host_attrs->bitwise.p_correction_nbits,
            size * sizeof(FLOAT),
            cudaMemcpyHostToDevice));

        device_attrs->bitwise.p_correction_nbits = device_p_correction_nbits;
    }

    // -----------------
    // AngularWeight
    // -----------------
    for (size_t idim = 0; idim < MAX_NBIN; idim++) {
        device_attrs->angular.sep[idim] = nullptr;
    }

    device_attrs->angular.weight = nullptr;

    if (host_attrs->angular.ndim == 0) return;

    for (size_t idim = 0; idim < host_attrs->angular.ndim; idim++) {
        const size_t nsep =
            host_attrs->angular.sep_is_edges[idim]
                ? host_attrs->angular.shape[idim] + 1
                : host_attrs->angular.shape[idim];

        if (host_attrs->angular.sep[idim]) {
            FLOAT *device_sep = static_cast<FLOAT *>(my_device_malloc(
                nsep * sizeof(FLOAT), buffer));

            CUDA_CHECK(cudaMemcpy(
                device_sep,
                host_attrs->angular.sep[idim],
                nsep * sizeof(FLOAT),
                cudaMemcpyHostToDevice));

            device_attrs->angular.sep[idim] = device_sep;
        }
    }

    if (host_attrs->angular.size > 0 &&
        host_attrs->angular.weight) {
        FLOAT *device_weight = static_cast<FLOAT *>(my_device_malloc(
            host_attrs->angular.size * sizeof(FLOAT), buffer));

        CUDA_CHECK(cudaMemcpy(
            device_weight,
            host_attrs->angular.weight,
            host_attrs->angular.size * sizeof(FLOAT),
            cudaMemcpyHostToDevice));

        device_attrs->angular.weight = device_weight;
    }
}

void free_device_weight_attrs(WeightAttrs *device_attrs, DeviceMemoryBuffer *buffer)
{
    for (size_t idim = 0; idim < device_attrs->angular.ndim; idim++) {
        if (device_attrs->angular.sep[idim]) my_device_free(device_attrs->angular.sep[idim], buffer);
    }
    if (device_attrs->angular.weight) my_device_free(device_attrs->angular.weight, buffer);
    if (device_attrs->bitwise.p_correction_nbits) my_device_free(device_attrs->bitwise.p_correction_nbits, buffer);
}


size_t bin_attrs_scratch_size(const BinAttrs &battrs)
{
    size_t nbytes = 0;
    for (size_t idim = 0; idim < battrs.ndim; idim++) nbytes += battrs.asize[idim] * sizeof(FLOAT);
    return nbytes;
}


size_t weight_attrs_scratch_size(const WeightAttrs &wattrs)
{
    size_t nbytes = 0;
    if (wattrs.bitwise.p_nbits > 0 && wattrs.bitwise.p_correction_nbits)
        nbytes += wattrs.bitwise.p_nbits * wattrs.bitwise.p_nbits * sizeof(FLOAT);
    if (wattrs.angular.ndim == 0) return nbytes;
    for (size_t idim = 0; idim < wattrs.angular.ndim; idim++) {
        const size_t nsep = wattrs.angular.sep_is_edges[idim] ? wattrs.angular.shape[idim] + 1 : wattrs.angular.shape[idim];
        if (wattrs.angular.sep[idim]) nbytes += nsep * sizeof(FLOAT);
    }
    if (wattrs.angular.size > 0 && wattrs.angular.weight) nbytes += wattrs.angular.size * sizeof(FLOAT);
    return nbytes;
}


constexpr int SCAN_BLOCK_SIZE = 512;  // threads per block, each block scanning 2 * SCAN_BLOCK_SIZE elements


// The exclusive scan of each block of 2 * SCAN_BLOCK_SIZE elements of input,
// with the total of each block in block_sums when given.
__global__ void scan_block_kernel(const size_t *input, size_t *output, size_t *block_sums, size_t n) {

    __shared__ size_t shared_data[2 * SCAN_BLOCK_SIZE];

    size_t tid = threadIdx.x;
    size_t start = blockIdx.x * (2 * SCAN_BLOCK_SIZE);

    size_t i1 = start + tid;
    size_t i2 = start + SCAN_BLOCK_SIZE + tid;

    shared_data[tid] = (i1 < n) ? input[i1] : 0;
    shared_data[SCAN_BLOCK_SIZE + tid] = (i2 < n) ? input[i2] : 0;

    __syncthreads();

    // The up-sweep builds partial sums in place.
    for (size_t stride = 1; stride <= SCAN_BLOCK_SIZE; stride <<= 1) {
        __syncthreads();
        size_t iright = (tid + 1) * (stride << 1) - 1;
        if (iright < 2 * SCAN_BLOCK_SIZE) {
            shared_data[iright] += shared_data[iright - stride];
        }
    }

    // The root holds the block total, which is saved before it is cleared for the exclusive scan.
    if (tid == 0) {
        if (block_sums) block_sums[blockIdx.x] = shared_data[2 * SCAN_BLOCK_SIZE - 1];
        shared_data[2 * SCAN_BLOCK_SIZE - 1] = 0;
    }

    // The down-sweep distributes the partial sums.
    for (size_t stride = SCAN_BLOCK_SIZE; stride >= 1; stride >>= 1) {
        __syncthreads();
        size_t iright = (tid + 1) * (stride << 1) - 1;
        if (iright < 2 * SCAN_BLOCK_SIZE) {
            size_t left = shared_data[iright - stride];
            shared_data[iright - stride] = shared_data[iright];
            shared_data[iright] += left;
        }
    }
    __syncthreads();

    if (i1 < n) output[i1] = shared_data[tid];
    if (i2 < n) output[i2] = shared_data[SCAN_BLOCK_SIZE + tid];
}

// Adds to each block of output the scanned total of the blocks before it.
__global__ void add_block_sums_kernel(size_t *output, const size_t *block_sums, size_t n) {
    size_t tid = threadIdx.x;
    size_t start = blockIdx.x * (2 * SCAN_BLOCK_SIZE);

    size_t offset = block_sums[blockIdx.x];

    size_t i1 = start + tid;
    size_t i2 = start + SCAN_BLOCK_SIZE + tid;

    if (i1 < n) output[i1] += offset;
    if (i2 < n) output[i2] += offset;
}


void exclusive_scan_size_t_device(const size_t *input, size_t *output, size_t n, DeviceMemoryBuffer* buffer, cudaStream_t stream) {
    if (n == 0) return;

    const size_t items_per_block = 2 * SCAN_BLOCK_SIZE;
    size_t nblocks = (n + items_per_block - 1) / items_per_block;

    size_t *block_sums = nullptr;
    size_t *block_sums_scanned = nullptr;

    if (nblocks > 1) {
        block_sums = static_cast<size_t *>(my_device_malloc(nblocks * sizeof(size_t), buffer));
    }

    // The first pass scans each block.
    scan_block_kernel<<<nblocks, SCAN_BLOCK_SIZE, 0, stream>>>(input, output, block_sums, n);

    if (nblocks > 1) {
        // The block totals are scanned recursively, then added to their blocks.
        block_sums_scanned = static_cast<size_t *>(my_device_malloc(nblocks * sizeof(size_t), buffer));
        exclusive_scan_size_t_device(block_sums, block_sums_scanned, nblocks, buffer, stream);
        add_block_sums_kernel<<<nblocks, SCAN_BLOCK_SIZE, 0, stream>>>(output, block_sums_scanned, n);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        my_device_free(block_sums, buffer);
        my_device_free(block_sums_scanned, buffer);
        if (buffer->size > 0) buffer->offset -= 2 * nblocks * sizeof(size_t);
    }
}


size_t exclusive_scan_scratch_size(size_t n)
{
    const size_t nblocks = (n + 2 * SCAN_BLOCK_SIZE - 1) / (2 * SCAN_BLOCK_SIZE);
    if (nblocks <= 1) return 0;
    // The totals of the blocks and their scan, then the scan of the totals
    return 2 * nblocks * sizeof(size_t) + exclusive_scan_scratch_size(nblocks);
}

}  // namespace cuda
}  // namespace cucount
