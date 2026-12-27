#include "count2.h"
// The pair weighting and accumulation, shared with the CPU backend.
#include "weight2.h"

namespace cucount {
namespace cuda {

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

    const FLOAT *position1;
    const FLOAT *sposition1;
    const FLOAT *value1;

    IndexValue index_value1;
    IndexValue index_value2;

    BinAttrs battrs;
    WeightAttrs wattrs;
    SelectionAttrs sattrs;
    MeshAttrs mattrs;

    __device__ inline void operator()(
        size_t /* iparticle2 */,
        const FLOAT *position2,
        const FLOAT *sposition2,
        const FLOAT *value2)
    {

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

    for (size_t i1 = gid; i1 < mesh1.total_nparticles; i1 += stride) {
        const FLOAT *position1  = mesh_position(mesh1, i1);
        const FLOAT *sposition1 = mesh_sposition(mesh1, i1);
        const FLOAT *value1     = mesh_value(mesh1, i1);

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

// The largest histograms per block count2 keeps, those that fit in the L2 cache.
static const size_t BLOCK_HISTOGRAMS_MAX_BYTES = (size_t)8 << 20;

void count2(const Count2Args& args)
{
    int nblocks, nthreads_per_block;

    CONFIGURE_KERNEL_LAUNCH(
        count2_kernel,
        nblocks,
        nthreads_per_block,
        args.buffer);

    Count2PoleLayout layout = make_count2_pole_layout(
        args.mesh1.index_value,
        args.mesh2.index_value,
        args.attrs.battrs,
        args.attrs.spattrs);

    const size_t csize = layout.csize;

    CUDA_CHECK(cudaMemsetAsync(args.out, 0, csize * sizeof(FLOAT), args.stream));

    CUDA_CHECK(cudaMemcpyToSymbol(
        device_spattrs,
        &args.attrs.spattrs,
        sizeof(SplitAttrs)));

    CUDA_CHECK(cudaMemcpyToSymbol(
        device_layout,
        &layout,
        sizeof(Count2PoleLayout)));

    BinAttrs device_battrs;
    copy_bin_attrs_to_device(&device_battrs, &args.attrs.battrs, args.buffer);

    WeightAttrs device_wattrs;
    copy_weight_attrs_to_device(&device_wattrs, &args.attrs.wattrs, args.buffer);

    // A histogram per block, reduced afterwards, while they all fit in the L2
    // cache, where the atomics are resolved; beyond, the blocks add to the
    // args.out directly, rather than to histograms in memory.
    const bool block_histograms = nblocks * csize * sizeof(FLOAT) <= BLOCK_HISTOGRAMS_MAX_BYTES;
    FLOAT *block_counts = block_histograms ? (FLOAT *)my_device_malloc(nblocks * csize * sizeof(FLOAT), args.buffer) : NULL;

    CUDA_CHECK(cudaDeviceSynchronize());

    count2_kernel<<<
        nblocks,
        nthreads_per_block,
        0,
        args.stream>>>(
            args.out,
            block_counts,
            block_histograms,
            csize,
            args.mesh1,
            args.mesh2,
            args.attrs.mattrs,
            args.attrs.sattrs,
            device_battrs,
            device_wattrs);

    CUDA_CHECK(cudaDeviceSynchronize());

    if (block_histograms) {
        reduce_add_kernel<<<nblocks, nthreads_per_block, 0, args.stream>>>(
            block_counts,
            nblocks,
            args.out,
            csize);

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    if (block_histograms) my_device_free(block_counts, args.buffer);

    free_device_bin_attrs(&device_battrs, args.buffer);
    free_device_weight_attrs(&device_wattrs, args.buffer);
}


size_t count2_scratch_size(const Count2Attrs &attrs, const IndexValue &index_value1, const IndexValue &index_value2,
                           size_t nblocks)
{
    const size_t csize = make_count2_pole_layout(index_value1, index_value2, attrs.battrs, attrs.spattrs).csize;
    // The histograms per block, whatever number of blocks up to nblocks the launch settles on
    return bin_attrs_scratch_size(attrs.battrs) + weight_attrs_scratch_size(attrs.wattrs)
           + MIN(nblocks * csize * sizeof(FLOAT), BLOCK_HISTOGRAMS_MAX_BYTES);
}

}  // namespace cuda
}  // namespace cucount
