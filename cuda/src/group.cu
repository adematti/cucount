#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include "group_cuda.h"

namespace cucount {
namespace cuda {

using namespace cucount::cells;

namespace {

// The index of a particle: more of them would not fit in the memory of a GPU
using Index = uint32_t;


// The extent of a particle, that of no particle if its weight is zero.
struct GetExtent {
    Particles particles;
    Extent empty;
    __host__ __device__ Extent operator()(Index index) const {
        return get_weight(particles, index) != 0 ? get_extent(particles, index) : empty;
    }
};

struct MergeExtents {
    __host__ __device__ Extent operator()(const Extent& extent1, const Extent& extent2) const { return merge_extents(extent1, extent2); }
};

struct HasWeight {
    Particles particles;
    __host__ __device__ bool operator()(Index index) const { return get_weight(particles, index) != 0; }
};

// Whether an entry of the sorted keys is the first one of its group.
struct StartsGroup {
    const uint64_t* keys;
    __host__ __device__ bool operator()(Index ientry) const { return ientry == 0 || keys[ientry] != keys[ientry - 1]; }
};


// The steps that cub runs. With a null storage, each one only sets nbytes, the temporary memory it takes.

cudaError_t reduce_extent(void* storage, size_t& nbytes, const Particles& particles, Extent* extent, cudaStream_t stream) {
    const Extent empty = get_empty_extent();
    const auto extents = thrust::make_transform_iterator(thrust::counting_iterator<Index>(0), GetExtent{particles, empty});
    return cub::DeviceReduce::Reduce(storage, nbytes, extents, extent, particles.size, MergeExtents{}, empty, stream);
}

// The integers up to size for which the predicate is true, in order.
template <typename Predicate>
cudaError_t select(void* storage, size_t& nbytes, size_t size, Predicate predicate, Index* selected, int64_t* nselected, cudaStream_t stream) {
    return cub::DeviceSelect::If(storage, nbytes, thrust::counting_iterator<Index>(0), selected, nselected, size, predicate, stream);
}

// This sort is stable: the particles of the same key remain in order.
cudaError_t sort_keys(void* storage, size_t& nbytes, size_t size, cub::DoubleBuffer<uint64_t>& keys, cub::DoubleBuffer<Index>& indices, cudaStream_t stream) {
    return cub::DeviceRadixSort::SortPairs(storage, nbytes, keys, indices, size, 0, 64, stream);
}

// The temporary memory of the step that takes the most of it.
size_t get_storage_size(size_t nparticles) {
    Particles particles{};
    particles.size = nparticles;
    cub::DoubleBuffer<uint64_t> keys;
    cub::DoubleBuffer<Index> indices;
    size_t nbytes[4] = {0, 0, 0, 0};
    CUDA_CHECK(reduce_extent(nullptr, nbytes[0], particles, nullptr, nullptr));
    CUDA_CHECK(select(nullptr, nbytes[1], nparticles, HasWeight{particles}, nullptr, nullptr, nullptr));
    CUDA_CHECK(sort_keys(nullptr, nbytes[2], nparticles, keys, indices, nullptr));
    CUDA_CHECK(select(nullptr, nbytes[3], nparticles, StartsGroup{nullptr}, nullptr, nullptr, nullptr));
    return *std::max_element(nbytes, nbytes + 4);
}


__global__ void set_keys_kernel(const Particles particles, const Cells cells, const Index* indices, uint64_t* keys, size_t nentries) {
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t ientry = threadIdx.x + blockIdx.x * blockDim.x; ientry < nentries; ientry += stride)
        keys[ientry] = get_key(particles, indices[ientry], cells);
}


// The groups, each of the entries from its start to that of the next one.
__global__ void set_groups_kernel(const Particles particles, const Cells cells, const uint64_t* keys, const Index* indices, size_t nentries,
                                  const Index* starts, size_t ngroups, FLOAT* positions, FLOAT* values) {
    const size_t stride = gridDim.x * blockDim.x;
    for (size_t igroup = threadIdx.x + blockIdx.x * blockDim.x; igroup < ngroups; igroup += stride) {
        const size_t start = starts[igroup], stop = igroup + 1 < ngroups ? starts[igroup + 1] : nentries;
        set_group(particles, indices + start, stop - start, keys[start], cells, positions + igroup * NDIM, values + igroup * particles.index_value.size);
    }
}


// The value at a device pointer, once the work of the stream is done.
template <typename Value>
Value read_from_device(const Value* pointer, cudaStream_t stream) {
    Value value;
    CUDA_CHECK(cudaMemcpyAsync(&value, pointer, sizeof(Value), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return value;
}

}  // namespace


size_t group_particles(const Particles& particles, const CellAttrs& attrs, FLOAT* positions, FLOAT* values,
                       DeviceMemoryBuffer* buffer, cudaStream_t stream) {
    validate_cells(attrs, particles.index_value);
    const size_t nparticles = particles.size;
    if (nparticles > std::numeric_limits<Index>::max()) throw std::invalid_argument("too many particles to group them on a GPU: use the CPU backend");
    if (nparticles == 0) return 0;

    // From the largest alignment to the smallest, as a buffer with a size does not align its slices; cub aligns its storage itself
    Extent* extent = static_cast<Extent *>(my_device_malloc(sizeof(Extent), buffer));
    int64_t* nselected = static_cast<int64_t *>(my_device_malloc(sizeof(int64_t), buffer));
    cub::DoubleBuffer<uint64_t> keys(static_cast<uint64_t *>(my_device_malloc(nparticles * sizeof(uint64_t), buffer)),
                                     static_cast<uint64_t *>(my_device_malloc(nparticles * sizeof(uint64_t), buffer)));
    cub::DoubleBuffer<Index> indices(static_cast<Index *>(my_device_malloc(nparticles * sizeof(Index), buffer)),
                                     static_cast<Index *>(my_device_malloc(nparticles * sizeof(Index), buffer)));
    size_t nbytes = get_storage_size(nparticles);
    void* storage = my_device_malloc(nbytes, buffer);

    CUDA_CHECK(reduce_extent(storage, nbytes, particles, extent, stream));
    const Cells cells = get_cells(attrs, read_from_device(extent, stream));

    // The particles of nonzero weight, sorted by key
    CUDA_CHECK(select(storage, nbytes, nparticles, HasWeight{particles}, indices.Current(), nselected, stream));
    const size_t nentries = read_from_device(nselected, stream);
    int nblocks, nthreads_per_block;
    configure_kernel_launch(set_keys_kernel, nblocks, nthreads_per_block, buffer);
    set_keys_kernel<<<nblocks, nthreads_per_block, 0, stream>>>(particles, cells, indices.Current(), keys.Current(), nentries);
    CUDA_CHECK(sort_keys(storage, nbytes, nentries, keys, indices, stream));

    // The groups are the runs of the same key; the memory of the sort is free again for their starts
    Index* starts = indices.Alternate();
    CUDA_CHECK(select(storage, nbytes, nentries, StartsGroup{keys.Current()}, starts, nselected, stream));
    const size_t ngroups = read_from_device(nselected, stream);
    configure_kernel_launch(set_groups_kernel, nblocks, nthreads_per_block, buffer);
    set_groups_kernel<<<nblocks, nthreads_per_block, 0, stream>>>(particles, cells, keys.Current(), indices.Current(), nentries, starts, ngroups, positions, values);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    my_device_free(extent, buffer);
    my_device_free(nselected, buffer);
    my_device_free(keys.Current(), buffer);
    my_device_free(keys.Alternate(), buffer);
    my_device_free(indices.Current(), buffer);
    my_device_free(indices.Alternate(), buffer);
    my_device_free(storage, buffer);
    log_message(LOG_LEVEL_DEBUG, "Grouped %zu particles into %zu groups.\n", nentries, ngroups);
    return ngroups;
}


size_t group_scratch_size(size_t nparticles) {
    return sizeof(Extent) + sizeof(int64_t) + 2 * nparticles * (sizeof(uint64_t) + sizeof(Index)) + get_storage_size(nparticles);
}

}  // namespace cuda
}  // namespace cucount
