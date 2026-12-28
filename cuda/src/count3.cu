#include "count2.h"
#include "cmath.h"
#include "count3.h"
#include "count3_batch.h"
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
 *     plan (a tiled FP64 matrix product, split along the batch when the
 *     products have few tiles);
 *   - the products are contracted into the counts on the host, once, at the end.
 *
 * With splits, the secondaries of each label have bins of their own in the
 * histograms, and the primaries are listed label by label: a batch holds those
 * of one label, whose products are contracted before the next.
 */


using cucount::pairmath::dot3;
using cucount::pairmath::clamp_unit;
using cucount::pairmath::get_count3_los;
using cucount::pairmath::build_los_frame;


static __device__ __constant__ Count3PoleLayout device_layout;
static __device__ __constant__ Count3Batch device_batch;
static __device__ __constant__ Count3PbarRecursion device_pbar;


// Threads of the kernel listing the primaries (one chunk of the mesh each).
constexpr int COUNT3_SELECT_THREADS = 256;
// Threads of the phase 1 kernel, one block per primary; also the cells of a
// chunk of the sweep, whose particles the threads share.
constexpr int COUNT3_HISTOGRAM_THREADS = 512;
// Registers for COUNT3_HISTOGRAM_MIN_BLOCKS blocks of the phase 1 kernel per
// multiprocessor: 64 per thread, so that 32 warps run on each multiprocessor
// (left free, the compiler takes 115 and runs 16).
constexpr int COUNT3_HISTOGRAM_MIN_BLOCKS = 2;
// Phase 2 computes the products in tiles of COUNT3_GEMM_TILE x COUNT3_GEMM_TILE,
// COUNT3_GEMM_DEPTH primaries of the batch at a time, with COUNT3_GEMM_THREADS
// threads of 4 x 4 products each; it splits the batch until there are at least
// COUNT3_GEMM_MIN_BLOCKS blocks, each part at least COUNT3_GEMM_MIN_PART deep.
constexpr int COUNT3_GEMM_TILE = 64;
constexpr int COUNT3_GEMM_DEPTH = 16;
constexpr int COUNT3_GEMM_THREADS = 256;
constexpr int COUNT3_GEMM_MIN_BLOCKS = 512;
constexpr int COUNT3_GEMM_MIN_PART = 256;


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

// One leg of the triplet counts as the histograms sweep it, as the CPU
// Count3Leg: the mesh of its secondaries, its selection and veto, and its
// binning.
struct Count3Leg {
    Mesh mesh;
    MeshAttrs mattrs;
    SelectionAttrs sattrs, veto;
    BinAttrs battrs;
};

// The primaries' mesh, and the legs (1, 2) and (1, 3).
struct Count3Legs {
    Mesh mesh1;
    Count3Leg leg12, leg13;
};


// Adds the secondaries of leg ileg (0 for (1, 2), 1 for (1, 3); a literal, so
// that the columns are constants) to a primary's histogram row, as sweep_leg
// in cpu/src/count3.cpp, by the whole block: the cells within reach, in the
// order of for_each_window_cell, a chunk of blockDim.x at a time, their
// particles flattened and shared between the threads (warp_sums holds 33
// values for the scan of their numbers). Each secondary adds its weight, times
// weight1, in its separation bin, or with multipoles its projections onto the
// harmonics of the primary's local frame, order by order, in the columns of
// count3_batch.h, where with splits the bins of its label are.
__device__ inline void sweep_leg(
    const Count3Leg &leg,
    int ileg,
    const FLOAT *position1,
    const FLOAT *sposition1,
    const FLOAT local_frame[3][NDIM],
    FLOAT weight1,
    FLOAT *row,
    unsigned long long *cell_start,
    unsigned long long *cell_first,
    unsigned long long *warp_sums)
{
    const Mesh &mesh = leg.mesh;
    const MeshAttrs &mattrs = leg.mattrs;
    const BinAttrs &battrs = leg.battrs;
    if (battrs.ndim == 0) return;
    const VAR_TYPE var = battrs.var[0];
    const int ellmax = ileg ? device_layout.ellmax2 : device_layout.ellmax1;
    const int mmax = device_batch.norders - 1;
    const CellWindow window = get_cell_window(mattrs, position1, sposition1);
    const size_t ncells = static_cast<size_t>(window.ncells);
    const unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nwarps = blockDim.x / 32;

    for (size_t cell0 = 0; cell0 < ncells; cell0 += blockDim.x) {
        const size_t icell_local = cell0 + threadIdx.x;
        unsigned long long cell_nparticles = 0ull, cell_first_particle = 0ull;
        if (icell_local < ncells) {
            const size_t icell = get_window_cell(mattrs, window, static_cast<int>(icell_local));
            cell_first_particle = mesh.cumnparticles[icell];
            cell_nparticles = mesh.cumnparticles[icell + 1] - cell_first_particle;
        }
        // The exclusive scan of the numbers of particles of the chunk's cells,
        // within each warp, then over the warps, and their total.
        unsigned long long inclusive = cell_nparticles;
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
        cell_start[threadIdx.x] = warp_sums[warp] + inclusive - cell_nparticles;
        const unsigned long long total = warp_sums[32];
        cell_first[threadIdx.x] = cell_first_particle;
        __syncthreads();

        const int nchunk = static_cast<int>(min(static_cast<size_t>(blockDim.x), ncells - cell0));
        for (unsigned long long iflat = threadIdx.x; iflat < total; iflat += blockDim.x) {
            // The cell of this particle: the last whose start is <= iflat.
            int lo = 0, hi = nchunk;
            while (hi - lo > 1) {
                const int mid = (lo + hi) / 2;
                if (cell_start[mid] <= iflat) lo = mid;
                else hi = mid;
            }
            const size_t index = static_cast<size_t>(cell_first[lo] + (iflat - cell_start[lo]));
            const FLOAT *position2 = mesh_position(mesh, index);
            const FLOAT *sposition2 = mesh_sposition(mesh, index);
            const FLOAT *value2 = mesh_value(mesh, index);

            if (!is_selected_pair(sposition1, sposition2, position1, position2, leg.sattrs, mattrs)) continue;
            if (leg.veto.ndim && is_selected_pair(sposition1, sposition2, position1, position2, leg.veto, mattrs)) continue;

            FLOAT diff[NDIM];
            FLOAT r = static_cast<FLOAT>(0.);
            FLOAT value;

            if (var == VAR_S || var == VAR_POLE) {
                difference(diff, position2, position1, mattrs);
                const FLOAT r2 = dot3(diff, diff);
                // Most candidates of the cells within reach are out of the bins: those
                // that no rounding can bring into them are left before the square root.
                const FLOAT smin = battrs.array[0][0], smax = battrs.array[0][battrs.shape[0]];
                if (r2 > smax * smax * static_cast<FLOAT>(1. + 1e-12) || r2 < smin * smin * static_cast<FLOAT>(1. - 1e-12)) continue;
                r = sqrt(r2);
                value = r;
            }
            else if (var == VAR_THETA) {
                value = acos(clamp_unit(dot3(sposition1, sposition2))) / DTORAD;
            }
            else {
                continue;
            }

            int ibin = cucount::pairmath::get_sep_bin_index(value, battrs.array[0], static_cast<int>(battrs.shape[0]), battrs.bin[0], true);
            if (ibin < 0) continue;

            FLOAT weight = cucount::pairmath::get_particle_weight(value2, mesh.index_value);
            if (weight == static_cast<FLOAT>(0.)) continue;
            weight *= weight1;
            if (device_batch.nsplits > 1) ibin += static_cast<int>(cucount::pairmath::get_split_label(value2, mesh.index_value)) * static_cast<int>(battrs.shape[0]);

            if (device_layout.nprojs == 0) {
                atomicAdd(&row[ibin], weight);
                continue;
            }

            FLOAT rhat[NDIM];
            #pragma unroll
            for (int icoord = 0; icoord < NDIM; icoord++) {
                rhat[icoord] = (r == static_cast<FLOAT>(0.)) ? local_frame[0][icoord] : diff[icoord] / r;
            }

            FLOAT mu = static_cast<FLOAT>(0.), x = static_cast<FLOAT>(0.), y = static_cast<FLOAT>(0.);
            #pragma unroll
            for (int icoord = 0; icoord < NDIM; icoord++) {
                mu += rhat[icoord] * local_frame[0][icoord];
                x += rhat[icoord] * local_frame[1][icoord];
                y += rhat[icoord] * local_frame[2][icoord];
            }
            mu = clamp_unit(mu);

            const FLOAT rho = sqrt(fmax(static_cast<FLOAT>(0.), x * x + y * y));
            FLOAT cphi = static_cast<FLOAT>(1.), sphi = static_cast<FLOAT>(0.);
            if (rho > static_cast<FLOAT>(1e-12)) {
                cphi = x / rho;
                sphi = y / rho;
            }

            // Order by order, Pbar_ell^m(mu) by its recursion in ell and cos(m phi),
            // sin(m phi) by angle addition: unrolled, every index is a constant and
            // nothing leaves the registers (arrays indexed at run time would).
            const FLOAT sin_theta = sqrt(fmax(static_cast<FLOAT>(0.), static_cast<FLOAT>(1.) - mu * mu));
            FLOAT cos_m = static_cast<FLOAT>(1.), sin_m = static_cast<FLOAT>(0.), pbar_mm = static_cast<FLOAT>(1.);
            #pragma unroll
            for (int m = 0; m < MMAX_SIZE; m++) {
                if (m > mmax) break;
                if (m > 0) {
                    const FLOAT cos_next = cos_m * cphi - sin_m * sphi;
                    sin_m = sin_m * cphi + cos_m * sphi;
                    cos_m = cos_next;
                    pbar_mm *= device_pbar.diagonal[m] * sin_theta;
                }
                FLOAT *bin_row = row + static_cast<size_t>(ibin) * device_batch.bin_stride[ileg][m];
                FLOAT pbar_previous = static_cast<FLOAT>(0.), pbar = pbar_mm;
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
                    const int icos = device_batch.column[ileg][ell][m][0];
                    if (icos < 0) continue;
                    const FLOAT amplitude = weight * pbar;
                    atomicAdd(&bin_row[icos], amplitude * cos_m);
                    if (m > 0) atomicAdd(&bin_row[device_batch.column[ileg][ell][m][1]], amplitude * sin_m);
                }
            }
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
__global__ void __launch_bounds__(COUNT3_HISTOGRAM_THREADS, COUNT3_HISTOGRAM_MIN_BLOCKS) count3_histogram_kernel(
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
    const FLOAT *position1 = mesh_position(legs.mesh1, i1);
    const FLOAT *sposition1 = mesh_sposition(legs.mesh1, i1);
    const FLOAT weight1 = cucount::pairmath::get_particle_weight(mesh_value(legs.mesh1, i1), legs.mesh1.index_value);

    FLOAT local_frame[3][NDIM];
    build_los_frame(sposition1, get_count3_los(legs.leg12.battrs, legs.leg13.battrs), local_frame);

    FLOAT *row2 = hist2 + row * device_batch.ncols[0], *row3 = hist3 + row * device_batch.ncols[1];
    if (!device_batch.same_legs)
        sweep_leg(legs.leg12, 0, position1, sposition1, local_frame, weight1, row2, cell_start, cell_first, warp_sums);
    sweep_leg(legs.leg13, 1, position1, sposition1, local_frame, static_cast<FLOAT>(1.), row3, cell_start, cell_first, warp_sums);
    if (device_batch.same_legs) {
        __syncthreads();
        for (size_t icol = threadIdx.x; icol < device_batch.ncols[1]; icol += blockDim.x) row2[icol] = weight1 * row3[icol];
    }
}


// ============================================================================
// Phase 2: the products of the plan (count3_batch.h)
// ============================================================================

// A product of the plan as the kernel reads it, from device memory: its tiles
// are those of the grid from tiles_begin on, tile_cols of them per row of tiles.
struct Count3GemmProblem : Count3Product {
    size_t tiles_begin = 0, tile_cols = 0;
};


// The problems of the products of the plan, and their tiles in all.
static std::vector<Count3GemmProblem> make_count3_gemm_problems(const Count3Plan &plan, size_t *ntiles)
{
    std::vector<Count3GemmProblem> problems;
    *ntiles = 0;
    for (const Count3Product &product : plan.products) {
        Count3GemmProblem problem;
        static_cast<Count3Product &>(problem) = product;
        problem.tiles_begin = *ntiles;
        problem.tile_cols = (product.cols + COUNT3_GEMM_TILE - 1) / COUNT3_GEMM_TILE;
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
    return std::min(nparts, std::max<size_t>(depth / COUNT3_GEMM_MIN_PART, 1));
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
        if (problems[mid].tiles_begin <= static_cast<size_t>(blockIdx.x)) lo = mid;
        else hi = mid;
    }
    const Count3GemmProblem &problem = problems[lo];
    const size_t tile = static_cast<size_t>(blockIdx.x) - problem.tiles_begin;
    const size_t tile_row = tile / problem.tile_cols, tile_col = tile % problem.tile_cols;
    if (problem.symmetric && tile_row > tile_col) return;
    const size_t rows = problem.rows, cols = problem.cols;
    const size_t row0 = tile_row * COUNT3_GEMM_TILE, col0 = tile_col * COUNT3_GEMM_TILE;
    const FLOAT *matrix_a = hist2 + problem.a_offset;
    const FLOAT *matrix_b = hist3 + problem.b_offset;
    const size_t depth_begin = static_cast<size_t>(blockIdx.y) * depth_part;
    const size_t depth_end = min(depth, depth_begin + depth_part);

    // Each thread accumulates the products of rows thread_row + 16 i and
    // columns thread_col + 16 j of the tile, i, j = 0, ..., 3.
    const int thread_col = threadIdx.x % 16, thread_row = threadIdx.x / 16;
    FLOAT sums[4][4];
    #pragma unroll
    for (int irow = 0; irow < 4; irow++) {
        #pragma unroll
        for (int icol = 0; icol < 4; icol++) sums[irow][icol] = static_cast<FLOAT>(0.);
    }

    for (size_t depth0 = depth_begin; depth0 < depth_end; depth0 += COUNT3_GEMM_DEPTH) {
        // Load COUNT3_GEMM_DEPTH primaries of both tiles, zero past the edges.
        for (int iload = threadIdx.x; iload < COUNT3_GEMM_DEPTH * COUNT3_GEMM_TILE; iload += COUNT3_GEMM_THREADS) {
            const int idepth = iload / COUNT3_GEMM_TILE, itile = iload % COUNT3_GEMM_TILE;
            const size_t iprimary = depth0 + idepth;
            a_tile[idepth][itile] = (iprimary < depth_end && row0 + itile < rows) ? matrix_a[iprimary * ncols2 + row0 + itile] : static_cast<FLOAT>(0.);
            b_tile[idepth][itile] = (iprimary < depth_end && col0 + itile < cols) ? matrix_b[iprimary * ncols3 + col0 + itile] : static_cast<FLOAT>(0.);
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

    FLOAT *products = out + static_cast<size_t>(blockIdx.y) * part_stride + problem.c_offset;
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
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < size; index += static_cast<size_t>(gridDim.x) * blockDim.x) {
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
    const BinAttrs battrs23 = {};
    const Count3PoleLayout layout = make_count3_pole_layout(attrs.battrs12, attrs.battrs13, battrs23, attrs.ells);
    const Count3Batch batch = make_count3_batch(layout, attrs.battrs12, attrs.battrs13, count3_same_legs(attrs), get_count3_nsplits(attrs));
    if (batch.norders == 0 || nparticles1 == 0) return 0;
    const Count3Plan plan = make_count3_plan(batch, layout);
    const size_t nchunks = (nparticles1 + COUNT3_SELECT_THREADS - 1) / COUNT3_SELECT_THREADS;
    const size_t nrows = count3_batch_rows(batch, nparticles1);
    size_t ntiles;
    const std::vector<Count3GemmProblem> problems = make_count3_gemm_problems(plan, &ntiles);
    const size_t nparts = count3_gemm_nparts(ntiles, nrows);
    // The edges of the legs, the counts of the chunks and the list of primaries, with splits their labels, then the GEMM
    // problems, the histograms of a batch of primaries and their products
    const size_t nlists = (attrs.spattrs.mode == SPLIT_MATRIX) ? 2 : 1;
    size_t nbytes = bin_attrs_scratch_size(attrs.battrs12) + bin_attrs_scratch_size(attrs.battrs13);
    nbytes += round_up_even(nchunks) * sizeof(unsigned int) + nlists * round_up_even(nparticles1) * sizeof(unsigned int);
    nbytes += problems.size() * sizeof(Count3GemmProblem);
    nbytes += nrows * (batch.ncols[0] + batch.ncols[1]) * sizeof(FLOAT);
    nbytes += plan.size * sizeof(FLOAT) * (1 + (nparts > 1 ? nparts : 0));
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
    if (nparticles1 > 0xffffffffu) throw std::invalid_argument("count3: more than 2^32 - 1 particles 1 on a device");

    Count3Legs legs;
    legs.mesh1 = args.mesh1;
    legs.leg12 = {args.mesh2, args.attrs.mattrs2, args.attrs.sattrs12, args.attrs.veto12, args.attrs.battrs12};
    legs.leg13 = {args.mesh3, args.attrs.mattrs3, args.attrs.sattrs13, args.attrs.veto13, args.attrs.battrs13};
    copy_bin_attrs_to_device(&legs.leg12.battrs, &args.attrs.battrs12, args.buffer);
    copy_bin_attrs_to_device(&legs.leg13.battrs, &args.attrs.battrs13, args.buffer);

    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_layout, &layout, sizeof(Count3PoleLayout), 0, cudaMemcpyHostToDevice, args.stream));
    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_batch, &batch, sizeof(Count3Batch), 0, cudaMemcpyHostToDevice, args.stream));
    const Count3PbarRecursion pbar_recursion = make_count3_pbar_recursion();
    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_pbar, &pbar_recursion, sizeof(Count3PbarRecursion), 0, cudaMemcpyHostToDevice, args.stream));

    // The primaries of nonzero weight, in mesh order: counted per chunk, the
    // offsets of the chunks summed on the host, then listed.
    const size_t nchunks = (nparticles1 + COUNT3_SELECT_THREADS - 1) / COUNT3_SELECT_THREADS;
    unsigned int *chunk_counts = static_cast<unsigned int *>(my_device_malloc(round_up_even(nchunks) * sizeof(unsigned int), args.buffer));
    unsigned int *primaries = static_cast<unsigned int *>(my_device_malloc(round_up_even(nparticles1) * sizeof(unsigned int), args.buffer));
    unsigned int *labels = with_splits ? static_cast<unsigned int *>(my_device_malloc(round_up_even(nparticles1) * sizeof(unsigned int), args.buffer)) : nullptr;

    count3_count_primaries_kernel<<<static_cast<unsigned int>(nchunks), COUNT3_SELECT_THREADS, 0, args.stream>>>(args.mesh1, chunk_counts);
    CUDA_CHECK(cudaGetLastError());
    std::vector<unsigned int> chunk_offsets(nchunks);
    CUDA_CHECK(cudaMemcpyAsync(chunk_offsets.data(), chunk_counts, nchunks * sizeof(unsigned int), cudaMemcpyDeviceToHost, args.stream));
    CUDA_CHECK(cudaStreamSynchronize(args.stream));
    size_t nprimaries = 0;
    for (size_t ichunk = 0; ichunk < nchunks; ichunk++) {
        const unsigned int count = chunk_offsets[ichunk];
        chunk_offsets[ichunk] = static_cast<unsigned int>(nprimaries);
        nprimaries += count;
    }
    CUDA_CHECK(cudaMemcpyAsync(chunk_counts, chunk_offsets.data(), nchunks * sizeof(unsigned int), cudaMemcpyHostToDevice, args.stream));
    count3_list_primaries_kernel<<<static_cast<unsigned int>(nchunks), COUNT3_SELECT_THREADS, 0, args.stream>>>(args.mesh1, chunk_counts, primaries, labels);
    CUDA_CHECK(cudaGetLastError());

    // With splits, the primaries are sorted by label on the host, those of
    // label isplit from split_start[isplit], each label in mesh order.
    std::vector<size_t> split_start = {0, nprimaries};
    if (with_splits && nprimaries > 0) {
        std::vector<unsigned int> primaries_host(nprimaries), labels_host(nprimaries), sorted_primaries(nprimaries);
        CUDA_CHECK(cudaMemcpyAsync(primaries_host.data(), primaries, nprimaries * sizeof(unsigned int), cudaMemcpyDeviceToHost, args.stream));
        CUDA_CHECK(cudaMemcpyAsync(labels_host.data(), labels, nprimaries * sizeof(unsigned int), cudaMemcpyDeviceToHost, args.stream));
        CUDA_CHECK(cudaStreamSynchronize(args.stream));
        split_start.assign(nsplits + 1, 0);
        for (const unsigned int label : labels_host) split_start[label + 1]++;
        for (size_t isplit = 0; isplit < nsplits; isplit++) split_start[isplit + 1] += split_start[isplit];
        std::vector<size_t> next(split_start.begin(), split_start.end() - 1);
        for (size_t iprimary = 0; iprimary < nprimaries; iprimary++) sorted_primaries[next[labels_host[iprimary]]++] = primaries_host[iprimary];
        CUDA_CHECK(cudaMemcpyAsync(primaries, sorted_primaries.data(), nprimaries * sizeof(unsigned int), cudaMemcpyHostToDevice, args.stream));
        CUDA_CHECK(cudaStreamSynchronize(args.stream));
    }

    if (nprimaries > 0) {
        const size_t nrows = count3_batch_rows(batch, nprimaries);
        const size_t ncols2 = batch.ncols[0], ncols3 = batch.ncols[1];
        size_t ntiles;
        const std::vector<Count3GemmProblem> problems_host = make_count3_gemm_problems(plan, &ntiles);
        const int nproblems = static_cast<int>(problems_host.size());
        const size_t nparts_max = count3_gemm_nparts(ntiles, nrows);

        Count3GemmProblem *problems = (Count3GemmProblem *)my_device_malloc(problems_host.size() * sizeof(Count3GemmProblem), args.buffer);
        CUDA_CHECK(cudaMemcpyAsync(problems, problems_host.data(), problems_host.size() * sizeof(Count3GemmProblem), cudaMemcpyHostToDevice, args.stream));
        FLOAT *hist2 = static_cast<FLOAT *>(my_device_malloc(nrows * ncols2 * sizeof(FLOAT), args.buffer));
        FLOAT *hist3 = static_cast<FLOAT *>(my_device_malloc(nrows * ncols3 * sizeof(FLOAT), args.buffer));
        FLOAT *products = static_cast<FLOAT *>(my_device_malloc(plan.size * sizeof(FLOAT), args.buffer));
        FLOAT *parts = (nparts_max > 1) ? static_cast<FLOAT *>(my_device_malloc(nparts_max * plan.size * sizeof(FLOAT), args.buffer)) : nullptr;
        // The tiles below the diagonal of the symmetric products are never written: zero, they add nothing.
        if (parts) CUDA_CHECK(cudaMemsetAsync(parts, 0, nparts_max * plan.size * sizeof(FLOAT), args.stream));
        std::vector<FLOAT> products_host(plan.size), counts_host(csize, static_cast<FLOAT>(0.));

        for (size_t isplit = 0; isplit + 1 < split_start.size(); isplit++) {
            const size_t split_end = split_start[isplit + 1];
            if (split_start[isplit] == split_end) continue;
            CUDA_CHECK(cudaMemsetAsync(products, 0, plan.size * sizeof(FLOAT), args.stream));

            for (size_t start = split_start[isplit]; start < split_end; start += nrows) {
                const size_t nbatch = std::min(nrows, split_end - start);

                if (!batch.same_legs) CUDA_CHECK(cudaMemsetAsync(hist2, 0, nbatch * ncols2 * sizeof(FLOAT), args.stream));
                CUDA_CHECK(cudaMemsetAsync(hist3, 0, nbatch * ncols3 * sizeof(FLOAT), args.stream));
                count3_histogram_kernel<<<static_cast<unsigned int>(nbatch), COUNT3_HISTOGRAM_THREADS, 0, args.stream>>>(primaries, start, hist2, hist3, legs);
                CUDA_CHECK(cudaGetLastError());

                size_t nparts = count3_gemm_nparts(ntiles, nbatch);
                size_t depth_part = (nbatch + nparts - 1) / nparts;
                depth_part = (depth_part + COUNT3_GEMM_DEPTH - 1) / COUNT3_GEMM_DEPTH * COUNT3_GEMM_DEPTH;
                nparts = (nbatch + depth_part - 1) / depth_part;
                const dim3 grid(static_cast<unsigned int>(ntiles), static_cast<unsigned int>(nparts));
                if (nparts == 1) {
                    count3_gemm_kernel<<<grid, COUNT3_GEMM_THREADS, 0, args.stream>>>(
                        problems, nproblems, hist2, ncols2, hist3, ncols3, nbatch, depth_part, products, 0, true);
                }
                else {
                    count3_gemm_kernel<<<grid, COUNT3_GEMM_THREADS, 0, args.stream>>>(
                        problems, nproblems, hist2, ncols2, hist3, ncols3, nbatch, depth_part, parts, plan.size, false);
                    const unsigned int nblocks_add = static_cast<unsigned int>(std::min<size_t>((plan.size + 255) / 256, 4096));
                    count3_add_parts_kernel<<<nblocks_add, 256, 0, args.stream>>>(products, parts, plan.size, nparts);
                }
                CUDA_CHECK(cudaGetLastError());
            }

            // The contraction over m, on the host.
            CUDA_CHECK(cudaMemcpyAsync(products_host.data(), products, plan.size * sizeof(FLOAT), cudaMemcpyDeviceToHost, args.stream));
            CUDA_CHECK(cudaStreamSynchronize(args.stream));
            count3_contract(batch, layout, plan, products_host.data(), counts_host.data() + isplit * split_size);
        }
        CUDA_CHECK(cudaMemcpyAsync(args.out, counts_host.data(), csize * sizeof(FLOAT), cudaMemcpyHostToDevice, args.stream));
        CUDA_CHECK(cudaStreamSynchronize(args.stream));

        if (parts) my_device_free(parts, args.buffer);
        my_device_free(products, args.buffer);
        my_device_free(hist3, args.buffer);
        my_device_free(hist2, args.buffer);
        my_device_free(problems, args.buffer);
    }
    CUDA_CHECK(cudaStreamSynchronize(args.stream));

    if (labels) my_device_free(labels, args.buffer);
    my_device_free(primaries, args.buffer);
    my_device_free(chunk_counts, args.buffer);
    free_device_bin_attrs(&legs.leg12.battrs, args.buffer);
    free_device_bin_attrs(&legs.leg13.battrs, args.buffer);
}

}  // namespace cuda
}  // namespace cucount
