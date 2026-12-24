#include "common.h"
#include "count2.h"
#include "cmath.h"
#include "count3close.h"
#include "count3.h"
#include "count3_batch.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

/*
 * count3.cu
 *
 * Triplet counts around each primary D1, as matrix products over batches of
 * primaries (include/count3_batch.h, shared with the CPU backend):
 *   - the primaries of nonzero weight are listed, in mesh order;
 *   - phase 1 fills the histograms of a batch of them, one block per primary,
 *     its threads sharing the secondaries within reach;
 *   - phase 2 multiplies the histograms of the batch into the products of the
 *     plan (a tiled FP64 matrix product, split along the batch when the
 *     products have few tiles);
 *   - the products are contracted into the counts on the host, once, at the end.
 */


using cucount::pairmath::search_bin_index;
using cucount::pairmath::get_sep_bin_index;
using cucount::pairmath::get_interp_sep_index;
using cucount::pairmath::lookup_angular_weight;
DEFINE_COMPUTE_UTILS
DEFINE_BUILD_LOS_FRAME

DEFINE_FOR_EACH_CANDIDATE_ANGULAR
DEFINE_FOR_EACH_CANDIDATE_CARTESIAN


static __device__ __constant__ Count3PoleLayout device_layout;
static __device__ __constant__ Count3Batch device_batch;
static __device__ __constant__ Count3PbarRecursion device_pbar;


// Threads of the kernel listing the primaries (one chunk of the mesh each).
#define COUNT3_SELECT_THREADS 256
// Threads of the phase 1 kernel, one block per primary; also the cells of a
// chunk of the sweep, whose particles the threads share.
#define COUNT3_HISTOGRAM_THREADS 512
// Phase 2: tiles of GEMM_TILE x GEMM_TILE products, GEMM_DEPTH primaries of
// the batch at a time, 256 threads with 4 x 4 products each; the batch is split
// until there are at least GEMM_MIN_BLOCKS blocks, each part GEMM_MIN_PART deep.
#define COUNT3_GEMM_TILE 64
#define COUNT3_GEMM_DEPTH 16
#define COUNT3_GEMM_THREADS 256
#define COUNT3_GEMM_MIN_BLOCKS 512
#define COUNT3_GEMM_MIN_PART 256


__device__ inline FLOAT get_primary_weight(const Mesh &mesh1, size_t i1)
{
    const FLOAT *value1 = &(mesh1.values[mesh1.index_value.size * i1]);
    FLOAT w1 = (FLOAT)1.;
    if (mesh1.index_value.size_individual_weight) w1 *= value1[mesh1.index_value.start_individual_weight];
    if (mesh1.index_value.size_negative_weight) w1 -= value1[mesh1.index_value.start_negative_weight];
    return w1;
}


// ============================================================================
// Primaries of nonzero weight, in mesh order
// ============================================================================

__global__ void count3_count_primaries_kernel(Mesh mesh1, unsigned int *chunk_counts)
{
    const size_t i1 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int selected = (i1 < mesh1.total_nparticles) && (get_primary_weight(mesh1, i1) != (FLOAT)0.);
    const int count = __syncthreads_count(selected);
    if (threadIdx.x == 0) chunk_counts[blockIdx.x] = (unsigned int)count;
}


__global__ void count3_list_primaries_kernel(Mesh mesh1, const unsigned int *chunk_offsets, unsigned int *primaries)
{
    __shared__ unsigned int warp_counts[COUNT3_SELECT_THREADS / 32];
    const size_t i1 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const bool selected = (i1 < mesh1.total_nparticles) && (get_primary_weight(mesh1, i1) != (FLOAT)0.);
    const unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned int ballot = __ballot_sync(0xffffffff, selected);
    if (lane == 0) warp_counts[warp] = __popc(ballot);
    __syncthreads();
    unsigned int offset = chunk_offsets[blockIdx.x];
    for (unsigned int iwarp = 0; iwarp < warp; iwarp++) offset += warp_counts[iwarp];
    if (selected) primaries[offset + __popc(ballot & ((1u << lane) - 1u))] = (unsigned int)i1;
}


// ============================================================================
// Phase 1: histograms, one block per primary
// ============================================================================

struct Count3Legs {
    Mesh mesh1, mesh2, mesh3;
    MeshAttrs mattrs2, mattrs3;
    SelectionAttrs sattrs12, sattrs13, veto12, veto13;
    BinAttrs battrs12, battrs13;
};


// Exclusive scan of one value per thread of the block (blockDim.x a multiple
// of 32, at most 1024), and the total; warp_sums holds 33 values.
__device__ inline unsigned long long block_exclusive_scan(unsigned long long value, unsigned long long *warp_sums, unsigned long long *total)
{
    const unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nwarps = blockDim.x / 32;
    unsigned long long inclusive = value;
    for (unsigned int delta = 1; delta < 32; delta *= 2) {
        const unsigned long long other = __shfl_up_sync(0xffffffff, inclusive, delta);
        if (lane >= delta) inclusive += other;
    }
    if (lane == 31) warp_sums[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        const unsigned long long warp_sum = (lane < nwarps) ? warp_sums[lane] : 0ull;
        unsigned long long warp_inclusive = warp_sum;
        for (unsigned int delta = 1; delta < 32; delta *= 2) {
            const unsigned long long other = __shfl_up_sync(0xffffffff, warp_inclusive, delta);
            if (lane >= delta) warp_inclusive += other;
        }
        if (lane < nwarps) warp_sums[lane] = warp_inclusive - warp_sum;
        if (lane == 31) warp_sums[32] = warp_inclusive;
    }
    __syncthreads();
    const unsigned long long result = warp_sums[warp] + inclusive - value;
    *total = warp_sums[32];
    __syncthreads();
    return result;
}


// Adds one secondary to a primary's histogram row (leg 0 for (1, 2), 1 for
// (1, 3)): its weight, times weight1, in its separation bin, or with
// multipoles its projections onto the harmonics of the primary's local frame,
// order by order, in the columns of count3_batch.h.
__device__ inline void add_pair_weight(
    FLOAT *row,
    FLOAT weight1,
    int leg,
    const FLOAT local_frame[3][NDIM],
    FLOAT *sposition1,
    FLOAT *sposition2,
    FLOAT *position1,
    FLOAT *position2,
    const FLOAT *value2,
    const IndexValue &index_value2,
    const BinAttrs &battrs,
    const MeshAttrs &mattrs)
{
    if (battrs.ndim == 0) return;

    FLOAT diff[NDIM];
    FLOAT r = (FLOAT)0.;
    FLOAT value;

    const VAR_TYPE var = battrs.var[0];

    if (var == VAR_S || var == VAR_POLE) {
        difference(diff, position2, position1, mattrs);
        const FLOAT r2 = dot(diff, diff);
        // Most candidates of the cells within reach are out of the bins: those
        // that no rounding can bring into them are left before the square root.
        const FLOAT smin = battrs.array[0][0], smax = battrs.array[0][battrs.shape[0]];
        if (r2 > smax * smax * (FLOAT)(1. + 1e-12) || r2 < smin * smin * (FLOAT)(1. - 1e-12)) return;
        r = sqrt(r2);
        value = r;
    }
    else if (var == VAR_THETA) {
        value = acos(clamp1(dot(sposition1, sposition2))) / DTORAD;
    }
    else {
        return;
    }

    const int ibin = get_bin_index(&battrs, 0, value);
    if (ibin < 0) return;

    FLOAT weight = (FLOAT)1.;
    if (index_value2.size_individual_weight) weight *= value2[index_value2.start_individual_weight];
    if (index_value2.size_negative_weight) weight -= value2[index_value2.start_negative_weight];
    if (weight == (FLOAT)0.) return;
    weight *= weight1;

    if (device_layout.nprojs == 0) {
        atomicAdd(&row[ibin], weight);
        return;
    }

    FLOAT rhat[NDIM];
    #pragma unroll
    for (int icoord = 0; icoord < NDIM; icoord++) {
        rhat[icoord] = (r == (FLOAT)0.) ? local_frame[0][icoord] : diff[icoord] / r;
    }

    FLOAT mu = (FLOAT)0., x = (FLOAT)0., y = (FLOAT)0.;
    #pragma unroll
    for (int icoord = 0; icoord < NDIM; icoord++) {
        mu += rhat[icoord] * local_frame[0][icoord];
        x += rhat[icoord] * local_frame[1][icoord];
        y += rhat[icoord] * local_frame[2][icoord];
    }
    mu = clamp1(mu);

    const FLOAT rho = sqrt(MAX((FLOAT)0., x * x + y * y));
    FLOAT cphi = (FLOAT)1., sphi = (FLOAT)0.;
    if (rho > (FLOAT)1e-12) {
        cphi = x / rho;
        sphi = y / rho;
    }

    // Order by order, Pbar_ell^m(mu) by its recursion in ell and cos(m phi),
    // sin(m phi) by angle addition: unrolled, every index is a constant and
    // nothing leaves the registers (arrays indexed at run time would).
    const int ellmax = leg ? device_layout.ellmax2 : device_layout.ellmax1;
    const int mmax = device_batch.norders - 1;
    const FLOAT sin_theta = sqrt(MAX((FLOAT)0., (FLOAT)1. - mu * mu));
    FLOAT cos_m = (FLOAT)1., sin_m = (FLOAT)0., pbar_mm = (FLOAT)1.;
    #pragma unroll
    for (int m = 0; m < MMAX_SIZE; m++) {
        if (m > mmax) break;
        if (m > 0) {
            const FLOAT cos_next = cos_m * cphi - sin_m * sphi;
            sin_m = sin_m * cphi + cos_m * sphi;
            cos_m = cos_next;
            pbar_mm *= device_pbar.diagonal[m] * sin_theta;
        }
        FLOAT *bin_row = row + (size_t)ibin * device_batch.bin_stride[leg][m];
        FLOAT pbar_previous = (FLOAT)0., pbar = pbar_mm;
        #pragma unroll
        for (int ell = m; ell < MMAX_SIZE; ell++) {
            if (ell > ellmax) break;
            if (ell == m + 1) {
                pbar_previous = pbar;
                pbar = device_pbar.first[m] * mu * pbar;
            }
            else if (ell > m + 1) {
                const FLOAT pbar_next = device_pbar.up[ell][m][0] * mu * pbar - device_pbar.up[ell][m][1] * pbar_previous;
                pbar_previous = pbar;
                pbar = pbar_next;
            }
            const int icos = device_batch.column[leg][ell][m][0];
            if (icos < 0) continue;
            const FLOAT amplitude = weight * pbar;
            atomicAdd(&bin_row[icos], amplitude * cos_m);
            if (m > 0) atomicAdd(&bin_row[device_batch.column[leg][ell][m][1]], amplitude * sin_m);
        }
    }
}


// One leg of a primary, by the whole block: the cells within reach, as
// for_each_candidate sweeps them, a chunk of blockDim.x at a time, their
// particles flattened and shared between the threads.
template <MESH_TYPE MESH_TYPE_TARGET>
__device__ inline void sweep_leg(
    FLOAT *row,
    FLOAT weight1,
    int leg,
    const FLOAT local_frame[3][NDIM],
    FLOAT *position1,
    FLOAT *sposition1,
    const Mesh &mesh,
    const MeshAttrs &mattrs,
    const SelectionAttrs &sattrs,
    const SelectionAttrs &veto,
    const BinAttrs &battrs,
    unsigned long long *cell_start,
    unsigned long long *cell_first,
    unsigned long long *warp_sums)
{
    int bounds[2 * NDIM];
    int extent[NDIM] = {1, 1, 1};
    if constexpr (MESH_TYPE_TARGET == MESH_ANGULAR) {
        set_angular_bounds(sposition1, mattrs, bounds);
        extent[0] = MAX(bounds[1] - bounds[0] + 1, 0);
        extent[1] = MAX(bounds[3] - bounds[2] + 1, 0);
    }
    else {
        set_cartesian_bounds(position1, mattrs, bounds);
        for (int axis = 0; axis < NDIM; axis++) extent[axis] = MAX(bounds[2 * axis + 1] - bounds[2 * axis] + 1, 0);
    }
    const size_t ncells = (size_t)extent[0] * (size_t)extent[1] * (size_t)extent[2];

    for (size_t cell0 = 0; cell0 < ncells; cell0 += blockDim.x) {
        const size_t icell_local = cell0 + threadIdx.x;
        unsigned long long np = 0ull, cum = 0ull;
        if (icell_local < ncells) {
            size_t icell;
            if constexpr (MESH_TYPE_TARGET == MESH_ANGULAR) {
                const int icth = bounds[0] + (int)(icell_local / (size_t)extent[1]);
                const int iphi = bounds[2] + (int)(icell_local % (size_t)extent[1]);
                icell = (size_t)wrap_periodic_int(iphi, (int)mattrs.meshsize[1]) + (size_t)icth * mattrs.meshsize[1];
            }
            else {
                const size_t extent_yz = (size_t)extent[1] * (size_t)extent[2];
                const int ix = bounds[0] + (int)(icell_local / extent_yz);
                const int iy = bounds[2] + (int)((icell_local % extent_yz) / (size_t)extent[2]);
                const int iz = bounds[4] + (int)(icell_local % (size_t)extent[2]);
                icell = ((size_t)wrap_periodic_int(ix, (int)mattrs.meshsize[0]) * mattrs.meshsize[1]
                         + (size_t)wrap_periodic_int(iy, (int)mattrs.meshsize[1])) * mattrs.meshsize[2]
                        + (size_t)wrap_periodic_int(iz, (int)mattrs.meshsize[2]);
            }
            np = mesh.nparticles[icell];
            cum = mesh.cumnparticles[icell];
        }
        unsigned long long total;
        const unsigned long long start = block_exclusive_scan(np, warp_sums, &total);
        cell_start[threadIdx.x] = start;
        cell_first[threadIdx.x] = cum;
        __syncthreads();

        const int nchunk = (int)MIN((size_t)blockDim.x, ncells - cell0);
        for (unsigned long long iflat = threadIdx.x; iflat < total; iflat += blockDim.x) {
            // The cell of this particle: the last whose start is <= iflat.
            int lo = 0, hi = nchunk;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                if (cell_start[mid] <= iflat) lo = mid;
                else hi = mid;
            }
            const size_t index = (size_t)(cell_first[lo] + (iflat - cell_start[lo]));
            FLOAT *position = &(mesh.positions[NDIM * index]);
            FLOAT *sposition = &(mesh.spositions[NDIM * index]);
            const FLOAT *value = &(mesh.values[mesh.index_value.size * index]);

            if (!is_selected_pair(sposition1, sposition, position1, position, sattrs, mattrs)) continue;
            if (veto.ndim && is_selected_pair(sposition1, sposition, position1, position, veto, mattrs)) continue;

            add_pair_weight(row, weight1, leg, local_frame, sposition1, sposition, position1, position,
                            value, mesh.index_value, battrs, mattrs);
        }
        __syncthreads();
    }
}


// The histogram rows of primaries[start + blockIdx.x]: leg (1, 2), weighted by
// the primary, added to its (zeroed) row of hist2, leg (1, 3) to its row of
// hist3, one leg after the other; with the same legs, the row of hist3 times
// the primary's weight is that of hist2. The rows are in global memory, not
// shared memory: on sm_80 an FP64 atomicAdd to shared memory is a
// compare-and-swap loop, one to global memory a reduction that L2 carries out.
template <MESH_TYPE MESH_TYPE_2, MESH_TYPE MESH_TYPE_3>
__global__ void __launch_bounds__(COUNT3_HISTOGRAM_THREADS) count3_histogram_kernel(
    const unsigned int *primaries,
    size_t start,
    FLOAT *hist2,
    FLOAT *hist3,
    Count3Legs legs)
{
    __shared__ unsigned long long cell_start[COUNT3_HISTOGRAM_THREADS];
    __shared__ unsigned long long cell_first[COUNT3_HISTOGRAM_THREADS];
    __shared__ unsigned long long warp_sums[33];

    const size_t row = blockIdx.x;
    const size_t i1 = primaries[start + row];
    FLOAT *position1 = &(legs.mesh1.positions[NDIM * i1]);
    FLOAT *sposition1 = &(legs.mesh1.spositions[NDIM * i1]);
    const FLOAT w1 = get_primary_weight(legs.mesh1, i1);

    FLOAT local_frame[3][NDIM];
    build_los_frame(sposition1, get_count3_los(legs.battrs12, legs.battrs13), local_frame);

    FLOAT *row2 = hist2 + row * device_batch.ncols[0], *row3 = hist3 + row * device_batch.ncols[1];
    if (!device_batch.same_legs)
        sweep_leg<MESH_TYPE_2>(row2, w1, 0, local_frame, position1, sposition1, legs.mesh2, legs.mattrs2,
                               legs.sattrs12, legs.veto12, legs.battrs12, cell_start, cell_first, warp_sums);
    sweep_leg<MESH_TYPE_3>(row3, (FLOAT)1., 1, local_frame, position1, sposition1, legs.mesh3, legs.mattrs3,
                           legs.sattrs13, legs.veto13, legs.battrs13, cell_start, cell_first, warp_sums);
    if (device_batch.same_legs) {
        __syncthreads();
        for (size_t icol = threadIdx.x; icol < device_batch.ncols[1]; icol += blockDim.x) row2[icol] = w1 * row3[icol];
    }
}


// ============================================================================
// Phase 2: the products of the plan (count3_batch.h)
// ============================================================================

// A product of the plan as the kernel reads it, from device memory: its tiles
// are those of the grid from tiles_begin on, tile_cols of them per row of tiles.
struct Count3GemmProblem {
    size_t a_offset, b_offset, c_offset, rows, cols;
    size_t tiles_begin, tile_cols;
    bool symmetric;
};


// The problems of the products of the plan, and their tiles in all.
static std::vector<Count3GemmProblem> make_count3_gemm_problems(const Count3Plan &plan, size_t *ntiles)
{
    std::vector<Count3GemmProblem> problems;
    *ntiles = 0;
    for (const Count3Product &product : plan.products) {
        Count3GemmProblem problem;
        problem.a_offset = product.a_offset;
        problem.b_offset = product.b_offset;
        problem.c_offset = product.c_offset;
        problem.rows = product.rows;
        problem.cols = product.cols;
        problem.tiles_begin = *ntiles;
        problem.tile_cols = (product.cols + COUNT3_GEMM_TILE - 1) / COUNT3_GEMM_TILE;
        problem.symmetric = product.symmetric;
        *ntiles += (product.rows + COUNT3_GEMM_TILE - 1) / COUNT3_GEMM_TILE * problem.tile_cols;
        problems.push_back(problem);
    }
    return problems;
}


// Parts of a batch of depth primaries in the products: enough for
// COUNT3_GEMM_MIN_BLOCKS blocks, each at least COUNT3_GEMM_MIN_PART deep.
static size_t count3_gemm_nparts(size_t ntiles, size_t depth)
{
    if (ntiles == 0) return 1;
    size_t nparts = (COUNT3_GEMM_MIN_BLOCKS + ntiles - 1) / ntiles;
    nparts = std::min(nparts, std::max<size_t>(depth / COUNT3_GEMM_MIN_PART, 1));
    return std::max<size_t>(nparts, 1);
}


// Block (tile, part): the products of its tile over primaries [depth_begin, depth_end)
// of the batch, added to out (accumulate) or written to the part's own copy.
// The tiles below the diagonal of a symmetric product are left out
// (count3_contract copies the entries across the diagonal).
__global__ void __launch_bounds__(COUNT3_GEMM_THREADS) count3_gemm_kernel(
    const Count3GemmProblem *problems,
    int nproblems,
    const FLOAT *hist2,
    size_t ncols2,
    const FLOAT *hist3,
    size_t ncols3,
    size_t depth,
    size_t depth_part,
    FLOAT *out,
    size_t part_stride,
    bool accumulate)
{
    __shared__ FLOAT a_tile[COUNT3_GEMM_DEPTH][COUNT3_GEMM_TILE];
    __shared__ FLOAT b_tile[COUNT3_GEMM_DEPTH][COUNT3_GEMM_TILE];

    // The problem of this tile: the last whose tiles begin at or before it.
    int lo = 0, hi = nproblems;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (problems[mid].tiles_begin <= (size_t)blockIdx.x) lo = mid;
        else hi = mid;
    }
    const Count3GemmProblem &problem = problems[lo];
    const size_t tile = (size_t)blockIdx.x - problem.tiles_begin;
    const size_t tile_row = tile / problem.tile_cols, tile_col = tile % problem.tile_cols;
    if (problem.symmetric && tile_row > tile_col) return;
    const size_t rows = problem.rows, cols = problem.cols;
    const size_t row0 = tile_row * COUNT3_GEMM_TILE, col0 = tile_col * COUNT3_GEMM_TILE;
    const FLOAT *matrix_a = hist2 + problem.a_offset;
    const FLOAT *matrix_b = hist3 + problem.b_offset;
    const size_t depth_begin = (size_t)blockIdx.y * depth_part;
    const size_t depth_end = MIN(depth, depth_begin + depth_part);

    // Each thread accumulates the products of rows thread_row + 16 i and
    // columns thread_col + 16 j of the tile, i, j = 0, ..., 3.
    const int thread_col = threadIdx.x % 16, thread_row = threadIdx.x / 16;
    FLOAT sums[4][4];
    #pragma unroll
    for (int irow = 0; irow < 4; irow++) {
        #pragma unroll
        for (int icol = 0; icol < 4; icol++) sums[irow][icol] = (FLOAT)0.;
    }

    for (size_t depth0 = depth_begin; depth0 < depth_end; depth0 += COUNT3_GEMM_DEPTH) {
        // Load COUNT3_GEMM_DEPTH primaries of both tiles, zero past the edges.
        for (int iload = threadIdx.x; iload < COUNT3_GEMM_DEPTH * COUNT3_GEMM_TILE; iload += COUNT3_GEMM_THREADS) {
            const int idepth = iload / COUNT3_GEMM_TILE, itile = iload % COUNT3_GEMM_TILE;
            const size_t iprimary = depth0 + idepth;
            a_tile[idepth][itile] = (iprimary < depth_end && row0 + itile < rows) ? matrix_a[iprimary * ncols2 + row0 + itile] : (FLOAT)0.;
            b_tile[idepth][itile] = (iprimary < depth_end && col0 + itile < cols) ? matrix_b[iprimary * ncols3 + col0 + itile] : (FLOAT)0.;
        }
        __syncthreads();
        #pragma unroll
        for (int idepth = 0; idepth < COUNT3_GEMM_DEPTH; idepth++) {
            FLOAT a_values[4], b_values[4];
            #pragma unroll
            for (int irow = 0; irow < 4; irow++) a_values[irow] = a_tile[idepth][thread_row + 16 * irow];
            #pragma unroll
            for (int icol = 0; icol < 4; icol++) b_values[icol] = b_tile[idepth][thread_col + 16 * icol];
            #pragma unroll
            for (int irow = 0; irow < 4; irow++) {
                #pragma unroll
                for (int icol = 0; icol < 4; icol++) sums[irow][icol] = fma(a_values[irow], b_values[icol], sums[irow][icol]);
            }
        }
        __syncthreads();
    }

    FLOAT *products = out + (size_t)blockIdx.y * part_stride + problem.c_offset;
    #pragma unroll
    for (int irow = 0; irow < 4; irow++) {
        const size_t row = row0 + thread_row + 16 * irow;
        if (row >= rows) continue;
        #pragma unroll
        for (int icol = 0; icol < 4; icol++) {
            const size_t col = col0 + thread_col + 16 * icol;
            if (col >= cols) continue;
            const size_t index = row * cols + col;
            products[index] = accumulate ? products[index] + sums[irow][icol] : sums[irow][icol];
        }
    }
}


// products += the parts, in order.
__global__ void count3_add_parts_kernel(FLOAT *products, const FLOAT *parts, size_t size, size_t nparts)
{
    for (size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x; index < size; index += (size_t)gridDim.x * blockDim.x) {
        FLOAT sum = products[index];
        for (size_t ipart = 0; ipart < nparts; ipart++) sum += parts[ipart * size + index];
        products[index] = sum;
    }
}


// ============================================================================
// Host
// ============================================================================

static size_t round_up_even(size_t count) { return count + (count % 2); }


size_t count3_scratch_size(const Count3Attrs &attrs, size_t nparticles1)
{
    BinAttrs battrs23;
    memset(&battrs23, 0, sizeof(BinAttrs));
    const Count3PoleLayout layout = make_count3_pole_layout(attrs.battrs12, attrs.battrs13, battrs23, attrs.ells);
    const Count3Batch batch = make_count3_batch(layout, attrs.battrs12, attrs.battrs13, count3_same_legs(attrs));
    if (batch.norders == 0 || nparticles1 == 0) return 0;
    const Count3Plan plan = make_count3_plan(batch, layout);
    const size_t nchunks = (nparticles1 + COUNT3_SELECT_THREADS - 1) / COUNT3_SELECT_THREADS;
    const size_t nrows = count3_batch_rows(batch, nparticles1);
    size_t ntiles;
    const std::vector<Count3GemmProblem> problems = make_count3_gemm_problems(plan, &ntiles);
    const size_t nparts = count3_gemm_nparts(ntiles, nrows);
    size_t nbytes = round_up_even(nchunks) * sizeof(unsigned int) + round_up_even(nparticles1) * sizeof(unsigned int);
    nbytes += problems.size() * sizeof(Count3GemmProblem);
    nbytes += nrows * (batch.ncols[0] + batch.ncols[1]) * sizeof(FLOAT);
    nbytes += plan.size * sizeof(FLOAT) * (1 + (nparts > 1 ? nparts : 0));
    return nbytes;
}


template <MESH_TYPE MESH_TYPE_2, MESH_TYPE MESH_TYPE_3>
static void launch_count3_histograms(
    const unsigned int *primaries, size_t start, size_t nbatch, FLOAT *hist2, FLOAT *hist3,
    const Count3Legs &legs, const Count3Batch &batch, cudaStream_t stream)
{
    if (!batch.same_legs) CUDA_CHECK(cudaMemsetAsync(hist2, 0, nbatch * batch.ncols[0] * sizeof(FLOAT), stream));
    CUDA_CHECK(cudaMemsetAsync(hist3, 0, nbatch * batch.ncols[1] * sizeof(FLOAT), stream));
    count3_histogram_kernel<MESH_TYPE_2, MESH_TYPE_3>
        <<<(unsigned int)nbatch, COUNT3_HISTOGRAM_THREADS, 0, stream>>>(primaries, start, hist2, hist3, legs);
}


void count3(
    FLOAT *counts,
    Mesh mesh1,
    Mesh mesh2,
    Mesh mesh3,
    const Count3Attrs &attrs,
    DeviceMemoryBuffer *buffer,
    cudaStream_t stream)
{
    BinAttrs battrs23;
    memset(&battrs23, 0, sizeof(BinAttrs));

    const Count3PoleLayout layout = make_count3_pole_layout(attrs.battrs12, attrs.battrs13, battrs23, attrs.ells);
    const Count3Batch batch = make_count3_batch(layout, attrs.battrs12, attrs.battrs13, count3_same_legs(attrs));
    const Count3Plan plan = make_count3_plan(batch, layout);
    const size_t csize = layout.csize;
    const size_t nparticles1 = mesh1.total_nparticles;

    CUDA_CHECK(cudaMemsetAsync(counts, 0, csize * sizeof(FLOAT), stream));
    if (batch.norders == 0 || nparticles1 == 0) return;
    if (nparticles1 > (size_t)0xffffffffu) {
        log_message(LOG_LEVEL_ERROR, "count3: more than 2^32 - 1 particles 1 on a device.\n");
        exit(EXIT_FAILURE);
    }

    Count3Legs legs;
    legs.mesh1 = mesh1;
    legs.mesh2 = mesh2;
    legs.mesh3 = mesh3;
    legs.mattrs2 = attrs.mattrs2;
    legs.mattrs3 = attrs.mattrs3;
    legs.sattrs12 = attrs.sattrs12;
    legs.sattrs13 = attrs.sattrs13;
    legs.veto12 = attrs.veto12;
    legs.veto13 = attrs.veto13;
    legs.battrs12 = attrs.battrs12;
    legs.battrs13 = attrs.battrs13;
    copy_bin_attrs_to_device(&legs.battrs12, &attrs.battrs12, buffer);
    copy_bin_attrs_to_device(&legs.battrs13, &attrs.battrs13, buffer);

    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_layout, &layout, sizeof(Count3PoleLayout), 0, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_batch, &batch, sizeof(Count3Batch), 0, cudaMemcpyHostToDevice, stream));
    const Count3PbarRecursion pbar_recursion = make_count3_pbar_recursion();
    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_pbar, &pbar_recursion, sizeof(Count3PbarRecursion), 0, cudaMemcpyHostToDevice, stream));

    // The primaries of nonzero weight, in mesh order: counted per chunk, the
    // offsets of the chunks summed on the host, then listed.
    const size_t nchunks = (nparticles1 + COUNT3_SELECT_THREADS - 1) / COUNT3_SELECT_THREADS;
    unsigned int *chunk_counts = (unsigned int *)my_device_malloc(round_up_even(nchunks) * sizeof(unsigned int), buffer);
    unsigned int *primaries = (unsigned int *)my_device_malloc(round_up_even(nparticles1) * sizeof(unsigned int), buffer);

    count3_count_primaries_kernel<<<(unsigned int)nchunks, COUNT3_SELECT_THREADS, 0, stream>>>(mesh1, chunk_counts);
    CUDA_CHECK(cudaGetLastError());
    std::vector<unsigned int> chunk_offsets(nchunks);
    CUDA_CHECK(cudaMemcpyAsync(chunk_offsets.data(), chunk_counts, nchunks * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    size_t nprimaries = 0;
    for (size_t ichunk = 0; ichunk < nchunks; ichunk++) {
        const unsigned int count = chunk_offsets[ichunk];
        chunk_offsets[ichunk] = (unsigned int)nprimaries;
        nprimaries += count;
    }
    CUDA_CHECK(cudaMemcpyAsync(chunk_counts, chunk_offsets.data(), nchunks * sizeof(unsigned int), cudaMemcpyHostToDevice, stream));
    count3_list_primaries_kernel<<<(unsigned int)nchunks, COUNT3_SELECT_THREADS, 0, stream>>>(mesh1, chunk_counts, primaries);
    CUDA_CHECK(cudaGetLastError());

    if (nprimaries > 0) {
        const size_t nrows = count3_batch_rows(batch, nprimaries);
        const size_t ncols2 = batch.ncols[0], ncols3 = batch.ncols[1];
        size_t ntiles;
        const std::vector<Count3GemmProblem> problems_host = make_count3_gemm_problems(plan, &ntiles);
        const int nproblems = (int)problems_host.size();
        const size_t nparts_max = count3_gemm_nparts(ntiles, nrows);

        Count3GemmProblem *problems = (Count3GemmProblem *)my_device_malloc(problems_host.size() * sizeof(Count3GemmProblem), buffer);
        CUDA_CHECK(cudaMemcpyAsync(problems, problems_host.data(), problems_host.size() * sizeof(Count3GemmProblem), cudaMemcpyHostToDevice, stream));
        FLOAT *hist2 = (FLOAT *)my_device_malloc(nrows * ncols2 * sizeof(FLOAT), buffer);
        FLOAT *hist3 = (FLOAT *)my_device_malloc(nrows * ncols3 * sizeof(FLOAT), buffer);
        FLOAT *products = (FLOAT *)my_device_malloc(plan.size * sizeof(FLOAT), buffer);
        FLOAT *parts = (nparts_max > 1) ? (FLOAT *)my_device_malloc(nparts_max * plan.size * sizeof(FLOAT), buffer) : NULL;
        CUDA_CHECK(cudaMemsetAsync(products, 0, plan.size * sizeof(FLOAT), stream));
        // The tiles below the diagonal of the symmetric products are never written: zero, they add nothing.
        if (parts) CUDA_CHECK(cudaMemsetAsync(parts, 0, nparts_max * plan.size * sizeof(FLOAT), stream));

        for (size_t start = 0; start < nprimaries; start += nrows) {
            const size_t nbatch = MIN(nrows, nprimaries - start);

            if (attrs.mattrs2.type == MESH_ANGULAR && attrs.mattrs3.type == MESH_ANGULAR)
                launch_count3_histograms<MESH_ANGULAR, MESH_ANGULAR>(primaries, start, nbatch, hist2, hist3, legs, batch, stream);
            else if (attrs.mattrs2.type == MESH_ANGULAR && attrs.mattrs3.type == MESH_CARTESIAN)
                launch_count3_histograms<MESH_ANGULAR, MESH_CARTESIAN>(primaries, start, nbatch, hist2, hist3, legs, batch, stream);
            else if (attrs.mattrs2.type == MESH_CARTESIAN && attrs.mattrs3.type == MESH_ANGULAR)
                launch_count3_histograms<MESH_CARTESIAN, MESH_ANGULAR>(primaries, start, nbatch, hist2, hist3, legs, batch, stream);
            else if (attrs.mattrs2.type == MESH_CARTESIAN && attrs.mattrs3.type == MESH_CARTESIAN)
                launch_count3_histograms<MESH_CARTESIAN, MESH_CARTESIAN>(primaries, start, nbatch, hist2, hist3, legs, batch, stream);
            else {
                log_message(LOG_LEVEL_ERROR, "count3: unsupported mesh type.\n");
                exit(EXIT_FAILURE);
            }
            CUDA_CHECK(cudaGetLastError());

            size_t nparts = count3_gemm_nparts(ntiles, nbatch);
            size_t depth_part = (nbatch + nparts - 1) / nparts;
            depth_part = (depth_part + COUNT3_GEMM_DEPTH - 1) / COUNT3_GEMM_DEPTH * COUNT3_GEMM_DEPTH;
            nparts = (nbatch + depth_part - 1) / depth_part;
            const dim3 grid((unsigned int)ntiles, (unsigned int)nparts);
            if (nparts == 1) {
                count3_gemm_kernel<<<grid, COUNT3_GEMM_THREADS, 0, stream>>>(
                    problems, nproblems, hist2, ncols2, hist3, ncols3, nbatch, depth_part, products, 0, true);
            }
            else {
                count3_gemm_kernel<<<grid, COUNT3_GEMM_THREADS, 0, stream>>>(
                    problems, nproblems, hist2, ncols2, hist3, ncols3, nbatch, depth_part, parts, plan.size, false);
                const unsigned int nblocks_add = (unsigned int)MIN((plan.size + 255) / 256, (size_t)4096);
                count3_add_parts_kernel<<<nblocks_add, 256, 0, stream>>>(products, parts, plan.size, nparts);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // The contraction over m, on the host.
        std::vector<FLOAT> products_host(plan.size), counts_host(csize, (FLOAT)0.);
        CUDA_CHECK(cudaMemcpyAsync(products_host.data(), products, plan.size * sizeof(FLOAT), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        count3_contract(batch, layout, plan, products_host.data(), counts_host.data());
        CUDA_CHECK(cudaMemcpyAsync(counts, counts_host.data(), csize * sizeof(FLOAT), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        if (parts) my_device_free(parts, buffer);
        my_device_free(products, buffer);
        my_device_free(hist3, buffer);
        my_device_free(hist2, buffer);
        my_device_free(problems, buffer);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    my_device_free(primaries, buffer);
    my_device_free(chunk_counts, buffer);
    free_device_bin_attrs(&legs.battrs12, buffer);
    free_device_bin_attrs(&legs.battrs13, buffer);
}
