#include "count2.h"
#include "cmath.h"
#include "count3.h"
#include "count3_batch.h"
#include "gemm.h"
#include "sweep.h"
#include "weight2.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace cucount {
namespace cuda {

/*
 * count3.cu
 *
 * Triplet counts around each primary D1, as matrix products over batches of
 * primaries (include/count3_batch.h, shared with the CPU backend):
 *   - the primaries of nonzero weight are listed, in mesh order;
 *   - phase 1 fills the histograms of a batch of them, one block per primary,
 *     its threads sharing the secondaries within reach;
 *   - phase 2 multiplies the histograms of the batch into the products of the
 *     plan (cuda/src/gemm.cu);
 *   - the products are contracted into the counts on the host, once, at the end.
 *
 * With splits, the secondaries of each label have bins of their own in the
 * histograms, and the primaries are listed label by label: a batch holds those
 * of one label, whose products are contracted before the next.
 */


using cucount::pairmath::get_count3_los;
using cucount::pairmath::build_los_frame;


static __device__ __constant__ Count3Batch device_batch;
static __device__ __constant__ Count3Columns device_columns[2];
static __device__ __constant__ Count3PbarRecursion device_pbar;


// Threads of the kernel listing the primaries (one chunk of the mesh each).
constexpr int COUNT3_SELECT_THREADS = 256;


// ============================================================================
// Primaries of nonzero weight, in mesh order
// ============================================================================

__global__ void count3_count_primaries_kernel(Mesh mesh1, unsigned int *chunk_counts)
{
    const size_t i1 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int selected = (i1 < mesh1.total_nparticles)
        && (cucount::pairmath::get_particle_weight(mesh_value(mesh1, i1), mesh1.index_value) != static_cast<FLOAT>(0.));
    const int count = __syncthreads_count(selected);
    if (threadIdx.x == 0) chunk_counts[blockIdx.x] = static_cast<unsigned int>(count);
}


// The primaries, and their split labels unless labels is null.
__global__ void count3_list_primaries_kernel(Mesh mesh1, const unsigned int *chunk_offsets, unsigned int *primaries, unsigned int *labels)
{
    __shared__ unsigned int warp_counts[COUNT3_SELECT_THREADS / 32];
    const size_t i1 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool selected = (i1 < mesh1.total_nparticles)
        && (cucount::pairmath::get_particle_weight(mesh_value(mesh1, i1), mesh1.index_value) != static_cast<FLOAT>(0.));
    const unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned int ballot = __ballot_sync(0xffffffff, selected);
    if (lane == 0) warp_counts[warp] = __popc(ballot);
    __syncthreads();
    unsigned int offset = chunk_offsets[blockIdx.x];
    for (unsigned int iwarp = 0; iwarp < warp; iwarp++) offset += warp_counts[iwarp];
    if (!selected) return;
    offset += __popc(ballot & ((1u << lane) - 1u));
    primaries[offset] = static_cast<unsigned int>(i1);
    if (labels) labels[offset] = static_cast<unsigned int>(cucount::pairmath::get_split_label(mesh_value(mesh1, i1), mesh1.index_value));
}


// ============================================================================
// Phase 1: histograms, one block per primary
// ============================================================================

// The primaries' mesh, and the legs (1, 2) and (1, 3).
struct Count3Legs {
    Mesh mesh1;
    Count3Leg leg12, leg13;
};


// The histogram rows of primaries[start + blockIdx.x]: leg (1, 2), weighted by
// the primary, added to its (zeroed) row of hist2, leg (1, 3) to its row of
// hist3, one leg after the other; with the same legs, the row of hist3 times
// the primary's weight is that of hist2. The rows are in global memory, not
// shared memory: on sm_80 an FP64 atomicAdd to shared memory is a
// compare-and-swap loop, one to global memory a reduction that L2 carries out.
__global__ void __launch_bounds__(COUNT3_HISTOGRAM_THREADS, COUNT3_HISTOGRAM_MIN_BLOCKS) count3_histogram_kernel(
    const unsigned int *primaries,
    size_t start,
    FLOAT *hist2,
    FLOAT *hist3,
    Count3Legs legs)
{
    __shared__ Count3SweepMemory memory;

    const size_t row = blockIdx.x;
    const size_t i1 = primaries[start + row];
    const FLOAT *position1 = mesh_position(legs.mesh1, i1);
    const FLOAT *sposition1 = mesh_sposition(legs.mesh1, i1);
    const FLOAT weight1 = cucount::pairmath::get_particle_weight(mesh_value(legs.mesh1, i1), legs.mesh1.index_value);

    FLOAT local_frame[3][NDIM];
    build_los_frame(sposition1, get_count3_los(legs.leg12.battrs, legs.leg13.battrs), local_frame);

    FLOAT *row2 = hist2 + row * device_batch.ncols[0], *row3 = hist3 + row * device_batch.ncols[1];
    if (!device_batch.same_legs)
        sweep_leg(legs.leg12, device_columns[0], device_pbar, true, position1, sposition1, local_frame, weight1, row2, memory);
    sweep_leg(legs.leg13, device_columns[1], device_pbar, true, position1, sposition1, local_frame, static_cast<FLOAT>(1.), row3, memory);
    if (device_batch.same_legs) {
        __syncthreads();
        for (size_t icol = threadIdx.x; icol < device_batch.ncols[1]; icol += blockDim.x) row2[icol] = weight1 * row3[icol];
    }
}


// ============================================================================
// Host
// ============================================================================

static size_t round_up_even(size_t count) { return count + (count % 2); }


// The columns of leg ileg, 0 for (1, 2), 1 for (1, 3).
static Count3Columns make_count3_columns(const Count3PoleLayout &layout, const Count3Batch &batch, int ileg)
{
    Count3Columns columns;
    columns.with_poles = layout.nprojs > 0;
    columns.norders = batch.norders;
    columns.ellmax = static_cast<int>(ileg ? layout.ellmax2 : layout.ellmax1);
    columns.nsplits = batch.nsplits;
    std::copy_n(&batch.column[ileg][0][0][0], MMAX_SIZE * MMAX_SIZE * 2, &columns.column[0][0][0]);
    std::copy_n(batch.bin_stride[ileg], MMAX_SIZE, columns.bin_stride);
    return columns;
}


static Gemm make_count3_gemm(const Count3Plan &plan)
{
    std::vector<GemmProduct> products;
    for (const Count3Product &product : plan.products)
        products.push_back({{product.a_offset, product.rows}, {product.b_offset, product.cols}, 1, product.c_offset, product.symmetric});
    return make_gemm(products);
}


size_t primaries_scratch_size(size_t nparticles1, bool with_labels)
{
    const size_t nchunks = (nparticles1 + COUNT3_SELECT_THREADS - 1) / COUNT3_SELECT_THREADS;
    return (round_up_even(nchunks) + (with_labels ? 2 : 1) * round_up_even(nparticles1)) * sizeof(unsigned int);
}


Primaries list_primaries(const Mesh &mesh1, bool with_labels, DeviceMemoryBuffer *buffer, cudaStream_t stream)
{
    // Counted per chunk, the offsets of the chunks summed on the host, then listed
    const size_t nparticles1 = mesh1.total_nparticles, nchunks = (nparticles1 + COUNT3_SELECT_THREADS - 1) / COUNT3_SELECT_THREADS;
    if (nparticles1 > 0xffffffffu) throw std::invalid_argument("more than 2^32 - 1 particles 1 on a device");
    Primaries primaries;
    primaries.chunk_counts = static_cast<unsigned int *>(my_device_malloc(round_up_even(nchunks) * sizeof(unsigned int), buffer));
    primaries.indices = static_cast<unsigned int *>(my_device_malloc(round_up_even(nparticles1) * sizeof(unsigned int), buffer));
    if (with_labels) primaries.labels = static_cast<unsigned int *>(my_device_malloc(round_up_even(nparticles1) * sizeof(unsigned int), buffer));

    count3_count_primaries_kernel<<<static_cast<unsigned int>(nchunks), COUNT3_SELECT_THREADS, 0, stream>>>(mesh1, primaries.chunk_counts);
    CUDA_CHECK(cudaGetLastError());
    std::vector<unsigned int> chunk_offsets(nchunks);
    CUDA_CHECK(cudaMemcpyAsync(chunk_offsets.data(), primaries.chunk_counts, nchunks * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (unsigned int &offset : chunk_offsets) {
        const unsigned int count = offset;
        offset = static_cast<unsigned int>(primaries.size);
        primaries.size += count;
    }
    CUDA_CHECK(cudaMemcpyAsync(primaries.chunk_counts, chunk_offsets.data(), nchunks * sizeof(unsigned int), cudaMemcpyHostToDevice, stream));
    count3_list_primaries_kernel<<<static_cast<unsigned int>(nchunks), COUNT3_SELECT_THREADS, 0, stream>>>(mesh1, primaries.chunk_counts, primaries.indices, primaries.labels);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return primaries;
}


void free_primaries(Primaries *primaries, DeviceMemoryBuffer *buffer)
{
    if (primaries->labels) my_device_free(primaries->labels, buffer);
    my_device_free(primaries->indices, buffer);
    my_device_free(primaries->chunk_counts, buffer);
}


size_t count3_scratch_size(const Count3Attrs &attrs, size_t nparticles1)
{
    const BinAttrs battrs23 = {};
    const Count3PoleLayout layout = make_count3_pole_layout(attrs.battrs12, attrs.battrs13, battrs23, attrs.ells);
    const Count3Batch batch = make_count3_batch(layout, attrs.battrs12, attrs.battrs13, count3_same_legs(attrs), get_count3_nsplits(attrs));
    if (batch.norders == 0 || nparticles1 == 0) return 0;
    const Count3Plan plan = make_count3_plan(batch, layout);
    const size_t nrows = count3_batch_rows(batch, nparticles1);
    // The edges of the legs and the primaries, then the histograms of a batch of them and their products
    size_t nbytes = bin_attrs_scratch_size(attrs.battrs12) + bin_attrs_scratch_size(attrs.battrs13);
    nbytes += primaries_scratch_size(nparticles1, attrs.spattrs.mode == SPLIT_MATRIX) + gemm_scratch_size(make_count3_gemm(plan));
    nbytes += nrows * (batch.ncols[0] + batch.ncols[1]) * sizeof(FLOAT) + plan.size * sizeof(FLOAT);
    return nbytes;
}


void count3(const Count3Args& args)
{
    const BinAttrs battrs23 = {};

    const Count3PoleLayout layout = make_count3_pole_layout(args.attrs.battrs12, args.attrs.battrs13, battrs23, args.attrs.ells);
    const bool with_splits = args.attrs.spattrs.mode == SPLIT_MATRIX;
    const size_t nsplits = get_count3_nsplits(args.attrs);
    const Count3Batch batch = make_count3_batch(layout, args.attrs.battrs12, args.attrs.battrs13, count3_same_legs(args.attrs), nsplits);
    const Count3Plan plan = make_count3_plan(batch, layout);
    // The counts of one label of the primaries, and all of them.
    const size_t split_size = nsplits * nsplits * layout.csize, csize = nsplits * split_size;
    const size_t nparticles1 = args.mesh1.total_nparticles;

    CUDA_CHECK(cudaMemsetAsync(args.out, 0, csize * sizeof(FLOAT), args.stream));
    if (batch.norders == 0 || nparticles1 == 0) return;

    Count3Legs legs;
    legs.mesh1 = args.mesh1;
    legs.leg12 = {args.mesh2, args.attrs.mattrs2, args.attrs.sattrs12, args.attrs.veto12, args.attrs.battrs12};
    legs.leg13 = {args.mesh3, args.attrs.mattrs3, args.attrs.sattrs13, args.attrs.veto13, args.attrs.battrs13};
    copy_bin_attrs_to_device(&legs.leg12.battrs, &args.attrs.battrs12, args.buffer);
    copy_bin_attrs_to_device(&legs.leg13.battrs, &args.attrs.battrs13, args.buffer);

    const Count3Columns columns[2] = {make_count3_columns(layout, batch, 0), make_count3_columns(layout, batch, 1)};
    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_columns, columns, sizeof(columns), 0, cudaMemcpyHostToDevice, args.stream));
    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_batch, &batch, sizeof(Count3Batch), 0, cudaMemcpyHostToDevice, args.stream));
    const Count3PbarRecursion pbar_recursion = make_count3_pbar_recursion();
    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_pbar, &pbar_recursion, sizeof(Count3PbarRecursion), 0, cudaMemcpyHostToDevice, args.stream));

    Primaries primaries = list_primaries(args.mesh1, with_splits, args.buffer, args.stream);
    const size_t nprimaries = primaries.size;

    // With splits, the primaries are sorted by label on the host, those of
    // label isplit from split_start[isplit], each label in mesh order.
    std::vector<size_t> split_start = {0, nprimaries};
    if (with_splits && nprimaries > 0) {
        std::vector<unsigned int> primaries_host(nprimaries), labels_host(nprimaries), sorted_primaries(nprimaries);
        CUDA_CHECK(cudaMemcpyAsync(primaries_host.data(), primaries.indices, nprimaries * sizeof(unsigned int), cudaMemcpyDeviceToHost, args.stream));
        CUDA_CHECK(cudaMemcpyAsync(labels_host.data(), primaries.labels, nprimaries * sizeof(unsigned int), cudaMemcpyDeviceToHost, args.stream));
        CUDA_CHECK(cudaStreamSynchronize(args.stream));
        split_start.assign(nsplits + 1, 0);
        for (const unsigned int label : labels_host) split_start[label + 1]++;
        for (size_t isplit = 0; isplit < nsplits; isplit++) split_start[isplit + 1] += split_start[isplit];
        std::vector<size_t> next(split_start.begin(), split_start.end() - 1);
        for (size_t iprimary = 0; iprimary < nprimaries; iprimary++) sorted_primaries[next[labels_host[iprimary]]++] = primaries_host[iprimary];
        CUDA_CHECK(cudaMemcpyAsync(primaries.indices, sorted_primaries.data(), nprimaries * sizeof(unsigned int), cudaMemcpyHostToDevice, args.stream));
        CUDA_CHECK(cudaStreamSynchronize(args.stream));
    }

    if (nprimaries > 0) {
        const size_t nrows = count3_batch_rows(batch, nprimaries);
        const size_t ncols2 = batch.ncols[0], ncols3 = batch.ncols[1];
        Gemm gemm = make_count3_gemm(plan);

        set_gemm(&gemm, args.buffer, args.stream);
        FLOAT *hist2 = static_cast<FLOAT *>(my_device_malloc(nrows * ncols2 * sizeof(FLOAT), args.buffer));
        FLOAT *hist3 = static_cast<FLOAT *>(my_device_malloc(nrows * ncols3 * sizeof(FLOAT), args.buffer));
        FLOAT *products = static_cast<FLOAT *>(my_device_malloc(plan.size * sizeof(FLOAT), args.buffer));
        std::vector<FLOAT> products_host(plan.size), counts_host(csize, static_cast<FLOAT>(0.));

        for (size_t isplit = 0; isplit + 1 < split_start.size(); isplit++) {
            const size_t split_end = split_start[isplit + 1];
            if (split_start[isplit] == split_end) continue;
            CUDA_CHECK(cudaMemsetAsync(products, 0, plan.size * sizeof(FLOAT), args.stream));

            for (size_t start = split_start[isplit]; start < split_end; start += nrows) {
                const size_t nbatch = std::min(nrows, split_end - start);

                if (!batch.same_legs) CUDA_CHECK(cudaMemsetAsync(hist2, 0, nbatch * ncols2 * sizeof(FLOAT), args.stream));
                CUDA_CHECK(cudaMemsetAsync(hist3, 0, nbatch * ncols3 * sizeof(FLOAT), args.stream));
                count3_histogram_kernel<<<static_cast<unsigned int>(nbatch), COUNT3_HISTOGRAM_THREADS, 0, args.stream>>>(primaries.indices, start, hist2, hist3, legs);
                CUDA_CHECK(cudaGetLastError());

                add_gemm(gemm, hist2, ncols2, hist3, ncols3, nbatch, products, args.stream);
            }

            // The contraction over m, on the host.
            CUDA_CHECK(cudaMemcpyAsync(products_host.data(), products, plan.size * sizeof(FLOAT), cudaMemcpyDeviceToHost, args.stream));
            CUDA_CHECK(cudaStreamSynchronize(args.stream));
            count3_contract(batch, layout, plan, products_host.data(), counts_host.data() + isplit * split_size);
        }
        CUDA_CHECK(cudaMemcpyAsync(args.out, counts_host.data(), csize * sizeof(FLOAT), cudaMemcpyHostToDevice, args.stream));
        CUDA_CHECK(cudaStreamSynchronize(args.stream));

        my_device_free(products, args.buffer);
        my_device_free(hist3, args.buffer);
        my_device_free(hist2, args.buffer);
        free_gemm(&gemm, args.buffer);
    }
    CUDA_CHECK(cudaStreamSynchronize(args.stream));

    free_primaries(&primaries, args.buffer);
    free_device_bin_attrs(&legs.leg12.battrs, args.buffer);
    free_device_bin_attrs(&legs.leg13.battrs, args.buffer);
}

}  // namespace cuda
}  // namespace cucount
