// What the CUDA sources share beyond include/common.h: the check of the CUDA
// calls, the launch configuration of the kernels, and the device memory of a
// count, with the copies of the particles and attrs to it (cuda/src/common.cu).
// include/common.h holds the types both backends share.

#ifndef _CUCOUNT_DEVICE_
#define _CUCOUNT_DEVICE_

#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common.h"

#define MAX(a, b) (((a) > (b)) ? (a) : (b))
#define MIN(a, b) (((a) < (b)) ? (a) : (b))


#define atomicAddSizet(address, val)                            \
    (sizeof(size_t) == 4 ?                                      \
        atomicAdd((unsigned int*)(address), (unsigned int)(val)) \
      : atomicAdd((unsigned long long*)(address), (unsigned long long)(val)))


// Throws std::runtime_error for a CUDA call that fails, so that the count
// raises in Python, or returns an FFI error, instead of ending the process.
// The error is cleared first, so that the next CUDA call does not see it.
#define CUDA_CHECK(call)                                                                        \
    do {                                                                                        \
        cudaError_t err = call;                                                                 \
        if (err != cudaSuccess) {                                                               \
            cudaGetLastError();                                                                 \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +           \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(err)); \
        }                                                                                       \
    } while (0)

#define CONFIGURE_KERNEL_LAUNCH(kernel, nblocks_var, nthreads_var, buffer) \
    do { \
        cudaOccupancyMaxPotentialBlockSize(&(nblocks_var), &(nthreads_var), kernel, 0, 0); \
        if (buffer->nblocks) {nblocks_var = MIN(buffer->nblocks, nblocks_var); nthreads_var = MIN(buffer->nthreads_per_block, nthreads_var);}; \
        log_message(LOG_LEVEL_DEBUG, "Configured kernel with %d blocks and %d threads per block.\n", (nblocks_var), (nthreads_var)); \
    } while (0)


namespace cucount {
namespace cuda {

// Where the device memory of a count comes from. A buffer with a size (the
// JAX FFI handlers, whose scratch buffer XLA owns, sized by the
// *_scratch_size functions) hands out consecutive slices of it and takes none
// back. A buffer without one (the numpy bindings) takes each allocation from
// cudaMalloc, and frees those still held when it goes out of scope, as when a
// count throws.
struct DeviceMemoryBuffer {
    void* ptr = nullptr;
    size_t size = 0;
    size_t offset = 0;
    // The largest kernel launch, 0 for no limit.
    size_t nblocks = 0;
    size_t nthreads_per_block = 0;
    // Without a size: the cudaMalloc allocations not freed yet.
    std::vector<void*> allocations;

    DeviceMemoryBuffer() = default;
    DeviceMemoryBuffer(void* ptr, size_t size, size_t nblocks, size_t nthreads_per_block)
        : ptr(ptr), size(size), nblocks(nblocks), nthreads_per_block(nthreads_per_block) {}
    DeviceMemoryBuffer(const DeviceMemoryBuffer&) = delete;
    DeviceMemoryBuffer& operator=(const DeviceMemoryBuffer&) = delete;
    ~DeviceMemoryBuffer();
};


void* my_device_malloc(size_t nbytes, DeviceMemoryBuffer* buffer);

void my_device_free(void* ptr, DeviceMemoryBuffer* buffer);

Particles copy_particles_to_device(const Particles &particles, DeviceMemoryBuffer *buffer);

void free_device_particles(Particles *particles, DeviceMemoryBuffer *buffer);

void copy_bin_attrs_to_device(BinAttrs *device_battrs, const BinAttrs *host_battrs, DeviceMemoryBuffer *buffer);

void free_device_bin_attrs(BinAttrs *device_battrs, DeviceMemoryBuffer *buffer);

void copy_weight_attrs_to_device(WeightAttrs *device_attrs, const WeightAttrs *host_attrs, DeviceMemoryBuffer *buffer);

void free_device_weight_attrs(WeightAttrs *device_attrs, DeviceMemoryBuffer *buffer);

// The device memory (bytes) copy_bin_attrs_to_device and copy_weight_attrs_to_device take from a buffer.
size_t bin_attrs_scratch_size(const BinAttrs &battrs);

size_t weight_attrs_scratch_size(const WeightAttrs &wattrs);

}  // namespace cuda
}  // namespace cucount

#endif
