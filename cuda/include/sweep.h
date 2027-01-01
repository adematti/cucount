// The sweep of the secondaries around a primary on the GPU, which fills the
// histograms of count3 and countn.

#pragma once

#include "count2.h"
#include "count3_batch.h"
#include "weight2.h"


namespace cucount {
namespace cuda {

// Threads of the histogram kernels, one block per primary; also the cells of a
// chunk of the sweep, whose particles the threads share.
constexpr int COUNT3_HISTOGRAM_THREADS = 256;
// Registers for COUNT3_HISTOGRAM_MIN_BLOCKS blocks of the histogram kernels per
// multiprocessor: 128 per thread, for the sums of the multipoles.
constexpr int COUNT3_HISTOGRAM_MIN_BLOCKS = 2;
// The pairs that a block holds before it sorts them by bin and adds them.
constexpr int COUNT3_SWEEP_PAIRS = 4096;


// One leg of the triplet counts as the histograms sweep it, as the CPU
// Count3Leg: the mesh of its secondaries, its selection and veto, and its
// binning.
struct Count3Leg {
    Mesh mesh;
    MeshAttrs mattrs;
    SelectionAttrs sattrs, veto;
    BinAttrs battrs;
};


// Where the projections of a leg go in a primary's histogram row: the column of
// bin 0 of the cos (0) and sin (1) parts of the multipole ell, order m < norders, -1
// if not histogrammed, and the stride from bin to bin, as in Count3Batch.
struct Count3Columns {
    bool with_poles = false;
    int norders = 0, ellmax = 0;
    size_t nsplits = 1;
    int column[MMAX_SIZE][MMAX_SIZE][2] = {};
    size_t bin_stride[MMAX_SIZE] = {};
};


// The shared memory of a block that sweeps.
struct Count3SweepMemory {
    unsigned int warp_sums[33];
    // The cells of a chunk: the particles of those before, and their first particle.
    unsigned int cell_start[COUNT3_HISTOGRAM_THREADS], cell_first[COUNT3_HISTOGRAM_THREADS];
    // The pairs: the secondary and its bin, then their order once sorted, and where those of each key start in it.
    unsigned int npairs;
    unsigned int index[COUNT3_SWEEP_PAIRS], bin[COUNT3_SWEEP_PAIRS];
    unsigned short order[COUNT3_SWEEP_PAIRS];
    unsigned int key_start[COUNT3_HISTOGRAM_THREADS];
};


// The sum of the values of the threads before this one; that of all of them is left in warp_sums[32].
__device__ __forceinline__ unsigned int scan_block(unsigned int value, unsigned int *warp_sums)
{
    const unsigned int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nwarps = blockDim.x / 32;
    unsigned int inclusive = value;
    for (unsigned int delta = 1; delta < 32; delta *= 2) {
        const unsigned int other = __shfl_up_sync(0xffffffff, inclusive, delta);
        if (lane >= delta) inclusive += other;
    }
    if (lane == 31) warp_sums[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        const unsigned int warp_sum = (lane < nwarps) ? warp_sums[lane] : 0u;
        unsigned int warp_inclusive = warp_sum;
        for (unsigned int delta = 1; delta < 32; delta *= 2) {
            const unsigned int other = __shfl_up_sync(0xffffffff, warp_inclusive, delta);
            if (lane >= delta) warp_inclusive += other;
        }
        if (lane < nwarps) warp_sums[lane] = warp_inclusive - warp_sum;
        if (lane == 31) warp_sums[32] = warp_inclusive;
    }
    __syncthreads();
    return warp_sums[warp] + inclusive - value;
}


// Sorts the pairs in memory by key, their bin divided by 2^shift: as many keys
// as threads at most.
__device__ __forceinline__ void sort_pairs(Count3SweepMemory &memory, unsigned int npairs, unsigned int shift)
{
    const unsigned int lane = threadIdx.x % 32;
    // The lanes of a warp with the same key make one atomic addition
    auto add_to_key = [&](unsigned int ipair) {
        const bool valid = ipair < npairs;
        const unsigned int key = valid ? memory.bin[ipair] >> shift : 0xffffffffu;
        const unsigned int same = __match_any_sync(0xffffffff, key);
        const unsigned int leader = __ffs(same) - 1;
        unsigned int first = 0u;
        if (valid && lane == leader) first = atomicAdd(&memory.key_start[key], __popc(same));
        return __shfl_sync(0xffffffff, first, leader) + __popc(same & ((1u << lane) - 1u));
    };
    const unsigned int warp_begin = threadIdx.x - lane;
    memory.key_start[threadIdx.x] = 0u;
    __syncthreads();
    for (unsigned int ipair = warp_begin; ipair < npairs; ipair += blockDim.x) add_to_key(ipair + lane);
    __syncthreads();
    const unsigned int start = scan_block(memory.key_start[threadIdx.x], memory.warp_sums);
    memory.key_start[threadIdx.x] = start;
    __syncthreads();
    for (unsigned int ipair = warp_begin; ipair < npairs; ipair += blockDim.x) {
        const unsigned int place = add_to_key(ipair + lane);
        if (ipair + lane < npairs) memory.order[place] = static_cast<unsigned short>(ipair + lane);
    }
    __syncthreads();
}


// Adds the projections of the sorted pairs onto the harmonics of the orders
// ORDER_BEGIN <= m < ORDER_END to a primary's histogram row. Each thread takes
// consecutive pairs and sums those of the same bin in registers.
template <int ORDER_BEGIN, int ORDER_END>
__device__ __forceinline__ void add_pairs(
    const Count3Leg &leg,
    const Count3Columns &columns,
    const Count3PbarRecursion &recursion,
    const Count3SweepMemory &memory,
    unsigned int npairs,
    const FLOAT *position1,
    const FLOAT local_frame[3][NDIM],
    FLOAT weight1,
    FLOAT *row)
{
    if (ORDER_BEGIN >= columns.norders) return;
    constexpr int NORDERS = ORDER_END - ORDER_BEGIN, NELLS = MMAX_SIZE - ORDER_BEGIN;
    FLOAT sums[NORDERS][NELLS][2];
    #pragma unroll
    for (int iorder = 0; iorder < NORDERS; iorder++) {
        #pragma unroll
        for (int iell = 0; iell < NELLS; iell++) sums[iorder][iell][0] = sums[iorder][iell][1] = static_cast<FLOAT>(0.);
    }

    const unsigned int end = npairs * (threadIdx.x + 1) / blockDim.x;
    int sums_bin = -1;
    for (unsigned int iorder_pair = npairs * threadIdx.x / blockDim.x; ; iorder_pair++) {
        const unsigned int ipair = (iorder_pair < end) ? memory.order[iorder_pair] : 0u;
        const int ibin = (iorder_pair < end) ? static_cast<int>(memory.bin[ipair]) : -1;
        if (ibin != sums_bin) {
            if (sums_bin >= 0) {
                #pragma unroll
                for (int m = ORDER_BEGIN; m < ORDER_END; m++) {
                    if (m >= columns.norders) break;
                    FLOAT *bin_row = row + static_cast<size_t>(sums_bin) * columns.bin_stride[m];
                    #pragma unroll
                    for (int ell = m; ell < MMAX_SIZE; ell++) {
                        if (ell > columns.ellmax) break;
                        FLOAT *sum = sums[m - ORDER_BEGIN][ell - ORDER_BEGIN];
                        if (columns.column[ell][m][0] >= 0) {
                            atomicAdd(&bin_row[columns.column[ell][m][0]], sum[0]);
                            if (m > 0) atomicAdd(&bin_row[columns.column[ell][m][1]], sum[1]);
                        }
                        sum[0] = sum[1] = static_cast<FLOAT>(0.);
                    }
                }
            }
            sums_bin = ibin;
        }
        if (ibin < 0) break;

        const size_t index = memory.index[ipair];
        FLOAT diff[NDIM];
        difference(diff, mesh_position(leg.mesh, index), position1, leg.mattrs);
        const FLOAT r2 = cucount::pairmath::dot3(diff, diff);
        // The direction in the local frame; that of a secondary at the position of the primary is the line of sight.
        FLOAT direction[NDIM] = {static_cast<FLOAT>(1.), static_cast<FLOAT>(0.), static_cast<FLOAT>(0.)};
        if (r2 > static_cast<FLOAT>(0.)) {
            const FLOAT inverse = static_cast<FLOAT>(1.) / sqrt(r2);
            #pragma unroll
            for (int iaxis = 0; iaxis < NDIM; iaxis++) direction[iaxis] = cucount::pairmath::dot3(diff, local_frame[iaxis]) * inverse;
        }
        const FLOAT mu = direction[0], x = direction[1], y = direction[2];

        // Order by order, Pbar_ell^m(mu) / sin(theta)^m by its recursion in ell, and the weight times
        // sin(theta)^m cos(m phi), sin(theta)^m sin(m phi), the powers of x + i y: unrolled,
        // every index is a constant and nothing leaves the registers.
        FLOAT cos_m = weight1 * cucount::pairmath::get_particle_weight(mesh_value(leg.mesh, index), leg.mesh.index_value);
        FLOAT sin_m = static_cast<FLOAT>(0.);
        #pragma unroll
        for (int m = 0; m < ORDER_END; m++) {
            if (m >= columns.norders) break;
            if (m > 0) {
                const FLOAT cos_next = recursion.diagonal[m] * (cos_m * x - sin_m * y);
                sin_m = recursion.diagonal[m] * (sin_m * x + cos_m * y);
                cos_m = cos_next;
            }
            if (m < ORDER_BEGIN) continue;
            FLOAT pbar_previous = static_cast<FLOAT>(0.), pbar = static_cast<FLOAT>(1.);
            #pragma unroll
            for (int ell = m; ell < MMAX_SIZE; ell++) {
                if (ell > columns.ellmax) break;
                if (ell == m + 1) {
                    pbar_previous = pbar;
                    pbar = recursion.first[m] * mu;
                }
                else if (ell > m + 1) {
                    const FLOAT pbar_next = recursion.up[ell][m][0] * mu * pbar - recursion.up[ell][m][1] * pbar_previous;
                    pbar_previous = pbar;
                    pbar = pbar_next;
                }
                FLOAT *sum = sums[m - ORDER_BEGIN][ell - ORDER_BEGIN];
                sum[0] = fma(cos_m, pbar, sum[0]);
                if (m > 0) sum[1] = fma(sin_m, pbar, sum[1]);
            }
        }
    }
}


// Adds the secondaries of a leg to a primary's histogram row, as sweep_leg
// in cpu/src/count3.cpp, by the whole block: the cells within reach, in the
// order of for_each_window_cell, a chunk of blockDim.x at a time, their
// particles flattened and shared between the threads. Each secondary adds its
// weight, times weight1, in its separation bin, or with multipoles its
// projections onto the harmonics of the primary's local frame, in the columns of the
// leg, where with splits the bins of its label are. The projections are added
// once sorted by bin, a few thousand pairs at a time: an atomic addition of each of them
// would take most of the time, the more so as the bins are few. The columns and the
// recursion of the harmonics are variables in constant memory. Without
// with_coincident, the secondaries at the position of the primary are left out.
__device__ __forceinline__ void sweep_leg(
    const Count3Leg &leg,
    const Count3Columns &columns,
    const Count3PbarRecursion &recursion,
    bool with_coincident,
    const FLOAT *position1,
    const FLOAT *sposition1,
    const FLOAT local_frame[3][NDIM],
    FLOAT weight1,
    FLOAT *row,
    Count3SweepMemory &memory)
{
    const Mesh &mesh = leg.mesh;
    const MeshAttrs &mattrs = leg.mattrs;
    const BinAttrs &battrs = leg.battrs;
    if (battrs.ndim == 0) return;
    const VAR_TYPE var = battrs.var[0];
    if (var != VAR_S && var != VAR_POLE && var != VAR_THETA) return;
    const int nbins = static_cast<int>(battrs.shape[0]);
    const CellWindow window = get_cell_window(mattrs, position1, sposition1);
    const size_t ncells = static_cast<size_t>(window.ncells);
    const unsigned int lane = threadIdx.x % 32;
    unsigned int shift = 0u;
    while (((nbins * columns.nsplits - 1) >> shift) >= blockDim.x) shift++;

    auto add_all_pairs = [&](unsigned int npairs) {
        sort_pairs(memory, npairs, shift);
        add_pairs<0, 2>(leg, columns, recursion, memory, npairs, position1, local_frame, weight1, row);
        add_pairs<2, 4>(leg, columns, recursion, memory, npairs, position1, local_frame, weight1, row);
        add_pairs<4, MMAX_SIZE>(leg, columns, recursion, memory, npairs, position1, local_frame, weight1, row);
        __syncthreads();
    };

    unsigned int npairs = 0u;
    if (threadIdx.x == 0) memory.npairs = 0u;
    for (size_t cell0 = 0; cell0 < ncells; cell0 += blockDim.x) {
        const size_t icell_local = cell0 + threadIdx.x;
        unsigned int cell_nparticles = 0u, cell_first = 0u;
        if (icell_local < ncells) {
            const size_t icell = get_window_cell(mattrs, window, static_cast<int>(icell_local));
            cell_first = static_cast<unsigned int>(mesh.cumnparticles[icell]);
            cell_nparticles = static_cast<unsigned int>(mesh.cumnparticles[icell + 1]) - cell_first;
        }
        memory.cell_start[threadIdx.x] = scan_block(cell_nparticles, memory.warp_sums);
        memory.cell_first[threadIdx.x] = cell_first;
        const unsigned int total = memory.warp_sums[32];
        __syncthreads();

        const int nchunk = static_cast<int>(min(static_cast<size_t>(blockDim.x), ncells - cell0));
        for (unsigned int begin = 0u; begin < total;) {
            // As many candidates as there is room for, if all of them are pairs
            const unsigned int nrounds = (COUNT3_SWEEP_PAIRS - npairs) / blockDim.x;
            for (unsigned int iround = 0; iround < nrounds && begin < total; iround++, begin += blockDim.x) {
                const unsigned int iflat = begin + threadIdx.x;
                size_t index = 0;
                int ibin = -1;
                FLOAT weight = static_cast<FLOAT>(0.);
                if (iflat < total) {
                    // The cell of this particle: the last whose start is <= iflat.
                    int lo = 0, hi = nchunk;
                    while (hi - lo > 1) {
                        const int mid = (lo + hi) / 2;
                        if (memory.cell_start[mid] <= iflat) lo = mid;
                        else hi = mid;
                    }
                    index = memory.cell_first[lo] + (iflat - memory.cell_start[lo]);
                    const FLOAT *position2 = mesh_position(mesh, index);
                    const FLOAT *sposition2 = mesh_sposition(mesh, index);
                    const FLOAT *value2 = mesh_value(mesh, index);

                    bool selected = is_selected_pair(sposition1, sposition2, position1, position2, leg.sattrs, mattrs)
                        && !(leg.veto.ndim && is_selected_pair(sposition1, sposition2, position1, position2, leg.veto, mattrs));
                    FLOAT value = static_cast<FLOAT>(0.);
                    if (selected && var == VAR_THETA) {
                        value = acos(cucount::pairmath::clamp_unit(cucount::pairmath::dot3(sposition1, sposition2))) / DTORAD;
                    }
                    else if (selected) {
                        FLOAT diff[NDIM];
                        difference(diff, position2, position1, mattrs);
                        const FLOAT r2 = cucount::pairmath::dot3(diff, diff);
                        // Most candidates of the cells within reach are out of the bins: those
                        // that no rounding can bring into them are left before the square root.
                        const FLOAT smin = battrs.array[0][0], smax = battrs.array[0][nbins];
                        selected = r2 <= smax * smax * static_cast<FLOAT>(1. + 1e-12) && r2 >= smin * smin * static_cast<FLOAT>(1. - 1e-12)
                            && (with_coincident || r2 > static_cast<FLOAT>(0.));
                        if (selected) value = sqrt(r2);
                    }
                    if (selected) ibin = cucount::pairmath::get_sep_bin_index(value, battrs.array[0], nbins, battrs.bin[0], true);
                    if (ibin >= 0) {
                        weight = cucount::pairmath::get_particle_weight(value2, mesh.index_value);
                        if (weight == static_cast<FLOAT>(0.)) ibin = -1;
                        else if (columns.nsplits > 1) ibin += static_cast<int>(cucount::pairmath::get_split_label(value2, mesh.index_value)) * nbins;
                    }
                }
                if (!columns.with_poles) {
                    if (ibin >= 0) atomicAdd(&row[ibin], weight1 * weight);
                    continue;
                }
                const unsigned int ballot = __ballot_sync(0xffffffff, ibin >= 0);
                unsigned int first = 0u;
                if (lane == 0 && ballot) first = atomicAdd(&memory.npairs, __popc(ballot));
                first = __shfl_sync(0xffffffff, first, 0);
                if (ibin >= 0) {
                    const unsigned int ipair = first + __popc(ballot & ((1u << lane) - 1u));
                    memory.index[ipair] = static_cast<unsigned int>(index);
                    memory.bin[ipair] = static_cast<unsigned int>(ibin);
                }
            }
            __syncthreads();
            npairs = memory.npairs;
            __syncthreads();
            if (npairs + blockDim.x > COUNT3_SWEEP_PAIRS) {
                add_all_pairs(npairs);
                npairs = 0u;
                if (threadIdx.x == 0) memory.npairs = 0u;
                __syncthreads();
            }
        }
    }
    if (npairs > 0u) add_all_pairs(npairs);
    __syncthreads();
}

}  // namespace cuda
}  // namespace cucount
