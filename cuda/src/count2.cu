#include <math.h>
#include <stdio.h>
#include <cuda.h>
#include <sm_20_atomic_functions.h>
#include "common.h"
#include "count2.h"
// The pair weighting and accumulation, shared with the CPU backend.
#include "weight2.h"

using cucount::pairmath::get_bessel;


static __device__ __constant__ SplitAttrs device_spattrs;
static __device__ __constant__ Count2PoleLayout device_layout;


// ============================================================================
// Accumulation
// ============================================================================

// The atomic add of a pair into a histogram, that of the block or of all.
struct AtomicAdd {
    FLOAT *counts;

    __device__ inline void operator()(size_t index, FLOAT value) const {
        atomicAdd(&(counts[index]), value);
    }
};


// The spherical Bessel functions of k s, k along the k axis of battrs.
struct Bessel {
    const BinAttrs &battrs;
    size_t ik_dim;
    int ell = 0;
    FLOAT s = 0.;

    __device__ inline void set(int ell_, FLOAT s_) {
        ell = ell_;
        s = s_;
    }

    __device__ inline FLOAT operator()(size_t ik) const {
        const FLOAT k = (battrs.asize[ik_dim] > 0) ? battrs.array[ik_dim][ik] : ik * battrs.step[ik_dim] + battrs.min[ik_dim];
        return get_bessel(ell, k * s);
    }
};


// ============================================================================
// Pair counting op
// ============================================================================

struct Count2Op {
    FLOAT *local_counts;

    FLOAT *position1;
    FLOAT *sposition1;
    FLOAT *value1;

    IndexValue index_value1;
    IndexValue index_value2;

    BinAttrs battrs;
    WeightAttrs wattrs;
    SelectionAttrs sattrs;
    MeshAttrs mattrs;

    __device__ inline void operator()(
        size_t jj,
        FLOAT *position2,
        FLOAT *sposition2,
        FLOAT *value2)
    {
        (void)jj;

        if (!is_selected_pair(
                sposition1,
                sposition2,
                position1,
                position2,
                sattrs,
                mattrs)) {
            return;
        }

        Bessel bessel{battrs, device_layout.nbinned};
        cucount::pairmath::add_weight2(
            AtomicAdd{local_counts},
            bessel,
            sposition1,
            sposition2,
            position1,
            position2,
            value1,
            value2,
            index_value1,
            index_value2,
            battrs,
            wattrs,
            mattrs,
            device_spattrs,
            device_layout);
    }
};


// ============================================================================
// Kernels
// ============================================================================


// The block adds to its histogram in block_counts if block_histograms, else to
// the histogram of all blocks, counts.
__global__ void count2_kernel(
    FLOAT *counts,
    FLOAT *block_counts,
    bool block_histograms,
    size_t csize,
    Mesh mesh1,
    Mesh mesh2,
    MeshAttrs mattrs,
    SelectionAttrs sattrs,
    BinAttrs battrs,
    WeightAttrs wattrs)
{
    size_t tid = threadIdx.x;

    FLOAT *local_counts = block_histograms ? &block_counts[blockIdx.x * csize] : counts;

    if (block_histograms) {
        for (size_t i = tid; i < csize; i += blockDim.x) {
            local_counts[i] = 0;
        }
        __syncthreads();
    }

    size_t stride = gridDim.x * blockDim.x;
    size_t gid = tid + blockIdx.x * blockDim.x;

    for (size_t ii = gid; ii < mesh1.total_nparticles; ii += stride) {
        FLOAT *position1  = &(mesh1.positions[NDIM * ii]);
        FLOAT *sposition1 = &(mesh1.spositions[NDIM * ii]);
        FLOAT *value1     = &(mesh1.values[mesh1.index_value.size * ii]);

        Count2Op op{
            local_counts,
            position1,
            sposition1,
            value1,
            mesh1.index_value,
            mesh2.index_value,
            battrs,
            wattrs,
            sattrs,
            mattrs
        };

        for_each_candidate(
            position1,
            sposition1,
            mesh2,
            mattrs,
            op);
    }
}


__global__ void reduce_add_kernel(
    const FLOAT *block_counts,
    size_t nblocks,
    FLOAT *counts,
    size_t csize)
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;

    for (; i < csize; i += stride) {
        FLOAT sum = (FLOAT)0.;
        for (size_t iblock = 0; iblock < nblocks; iblock++) {
            sum += block_counts[iblock * csize + i];
        }
        counts[i] += sum;
    }
}


// ============================================================================
// Host entry point
// ============================================================================

void count2(
    FLOAT *counts,
    const Mesh *list_mesh,
    const Count2Attrs &attrs,
    DeviceMemoryBuffer *buffer,
    cudaStream_t stream)
{
    // Unpacked here so the body below reads as it always has: the bundle is
    // the API, these are its members.
    const MeshAttrs mattrs = attrs.mattrs;
    const SelectionAttrs sattrs = attrs.sattrs;
    BinAttrs battrs = attrs.battrs;
    WeightAttrs wattrs = attrs.wattrs;
    SplitAttrs spattrs = attrs.spattrs;

    int nblocks, nthreads_per_block;

    CONFIGURE_KERNEL_LAUNCH(
        count2_kernel,
        nblocks,
        nthreads_per_block,
        buffer);

    cudaEvent_t start, stop;
    float elapsed_time;

    Count2PoleLayout layout = make_count2_pole_layout(
        list_mesh[0].index_value,
        list_mesh[1].index_value,
        battrs,
        spattrs);

    const size_t csize = layout.csize;

    CUDA_CHECK(cudaMemset(counts, 0, csize * sizeof(FLOAT)));

    CUDA_CHECK(cudaMemcpyToSymbol(
        device_spattrs,
        &spattrs,
        sizeof(SplitAttrs)));

    CUDA_CHECK(cudaMemcpyToSymbol(
        device_layout,
        &layout,
        sizeof(Count2PoleLayout)));

    BinAttrs device_battrs;
    copy_bin_attrs_to_device(&device_battrs, &battrs, buffer);

    WeightAttrs device_wattrs = wattrs;
    copy_weight_attrs_to_device(&device_wattrs, &wattrs, buffer);

    // A histogram per block, reduced afterwards, while they all fit in the L2
    // cache, where the atomics are resolved; beyond, the blocks add to the
    // counts directly, rather than to histograms in memory.
    const bool block_histograms = nblocks * csize * sizeof(FLOAT) <= ((size_t)8 << 20);
    FLOAT *block_counts = block_histograms ? (FLOAT *)my_device_malloc(nblocks * csize * sizeof(FLOAT), buffer) : NULL;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));

    CUDA_CHECK(cudaDeviceSynchronize());

    count2_kernel<<<
        nblocks,
        nthreads_per_block,
        0,
        stream>>>(
            counts,
            block_counts,
            block_histograms,
            csize,
            list_mesh[0],
            list_mesh[1],
            mattrs,
            sattrs,
            device_battrs,
            device_wattrs);

    CUDA_CHECK(cudaDeviceSynchronize());

    if (block_histograms) {
        reduce_add_kernel<<<nblocks, nthreads_per_block, 0, stream>>>(
            block_counts,
            nblocks,
            counts,
            csize);

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_time, start, stop));

    log_message(LOG_LEVEL_DEBUG, "Time elapsed: %3.1f ms.\n", elapsed_time);

    if (block_histograms) my_device_free(block_counts, buffer);

    free_device_bin_attrs(&device_battrs, buffer);
    free_device_weight_attrs(&device_wattrs, buffer);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}