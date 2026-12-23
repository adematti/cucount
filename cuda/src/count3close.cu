#include "common.h"
#include "count2.h"
#include "cmath.h"
#include "count3.h"
#include "count3close.h"
#include "count3_batch.h"

#include <vector>


using cucount::pairmath::search_bin_index;
using cucount::pairmath::get_sep_bin_index;
using cucount::pairmath::get_interp_sep_index;
using cucount::pairmath::lookup_angular_weight;
DEFINE_COMPUTE_UTILS
DEFINE_BUILD_LOS_FRAME


// ============================================================================
// Count3 layout + constant device state
// ============================================================================

static __device__ __constant__ Count3PoleLayout device_layout;
// Where the Pbar of each ell start in the array of a leg (1, 2), and of a leg
// (1, 3); -1 if the leg has no such multipole.
static __device__ __constant__ int device_ell_offsets1[MMAX_SIZE];
static __device__ __constant__ int device_ell_offsets2[MMAX_SIZE];
// Where the projections of each pair (ell1, ell2) of multipoles start in
// output_index, and their sqrt((2 ell1 + 1) (2 ell2 + 1)).
static __device__ __constant__ int device_proj_offsets[MMAX_SIZE][MMAX_SIZE];
static __device__ __constant__ FLOAT device_ell_norms[MMAX_SIZE][MMAX_SIZE];
// The highest azimuthal order that couples the two legs, min(ellmax1,
// ellmax2): no Pbar of a higher order is ever read.
static __device__ __constant__ int device_mmax;
// The coefficients of the recursions of the Pbar over ell at fixed m.
static __device__ __constant__ Count3PbarRecursion device_pbar;
// Count3Attrs.nearer: the particle outside the close pair must be at least as
// near the first particle of the pair as the second.
static __device__ __constant__ int device_nearer;
// The most Pbar a leg holds: every ell up to ELLMAX, ell + 1 of them each.
#define NPBAR_MAX (MMAX_SIZE * (MMAX_SIZE + 1) / 2)


__device__ inline bool is_nearer(
    const FLOAT *position_first,
    const FLOAT *position_second,
    const FLOAT *position_other,
    const MeshAttrs &mattrs_first,
    const MeshAttrs &mattrs_second)
{
    FLOAT diff_first[NDIM], diff_second[NDIM];
    difference(diff_first, position_other, position_first, mattrs_first);
    difference(diff_second, position_other, position_second, mattrs_second);
    return dot(diff_first, diff_first) <= dot(diff_second, diff_second);
}


// ============================================================================
// Generic candidate traversal
// ============================================================================

DEFINE_FOR_EACH_CANDIDATE_ANGULAR
DEFINE_FOR_EACH_CANDIDATE_CARTESIAN
DEFINE_FOR_EACH_CANDIDATE


#define FULL_MASK 0xffffffffu

// The particles of the cells of target_mesh within reach of a centre, in the
// order for_each_candidate visits them, handed to op(iparticle, valid) one per lane
// of the warp, 32 at a time whatever cells they fall in: on a fine mesh a
// cell holds a particle or two, and a warp walking one cell at a time leaves
// most of its lanes idle. Lane i reads the cell chunk + i of the window, a
// scan of the cell counts over the lanes flattens the chunk, and each lane
// finds the cell of its particle by bisection over that scan. Every lane
// calls op as many times as the others (valid is false past the last
// particle), so op may vote with the whole warp.
template <typename Op>
__device__ inline void for_each_particle(
    const FLOAT *center_position,
    const FLOAT *center_sposition,
    const Mesh &target_mesh,
    const MeshAttrs &target_mattrs,
    Op &op)
{
    const int lane = threadIdx.x % warpSize;
    const bool angular = (target_mattrs.type == MESH_ANGULAR);
    int bounds[2 * NDIM] = {0, 0, 0, 0, 0, 0};
    if (angular) set_angular_bounds(center_sposition, target_mattrs, bounds);
    else set_cartesian_bounds(center_position, target_mattrs, bounds);
    // The window of cells, the last axis running fastest.
    int shape[NDIM];
    int ncells = 1;
    #pragma unroll
    for (int axis = 0; axis < NDIM; axis++) {
        shape[axis] = MAX(bounds[2 * axis + 1] - bounds[2 * axis] + 1, 0);
        ncells *= shape[axis];
    }
    for (int chunk = 0; chunk < ncells; chunk += warpSize) {
        const int iwindow = chunk + lane;
        int cell_count = 0;
        long long start = 0;
        if (iwindow < ncells) {
            int icell;
            if (angular) {
                const int icth = bounds[0] + iwindow / shape[1];
                const int iphi = wrap_periodic_int(bounds[2] + iwindow % shape[1], (int)target_mattrs.meshsize[1]);
                icell = icth * (int)target_mattrs.meshsize[1] + iphi;
            }
            else {
                const int ix = wrap_periodic_int(bounds[0] + iwindow / (shape[1] * shape[2]), (int)target_mattrs.meshsize[0]);
                const int iy = wrap_periodic_int(bounds[2] + (iwindow / shape[2]) % shape[1], (int)target_mattrs.meshsize[1]);
                const int iz = wrap_periodic_int(bounds[4] + iwindow % shape[2], (int)target_mattrs.meshsize[2]);
                icell = (ix * (int)target_mattrs.meshsize[1] + iy) * (int)target_mattrs.meshsize[2] + iz;
            }
            cell_count = (int)target_mesh.nparticles[icell];
            start = (long long)target_mesh.cumnparticles[icell];
        }
        // Inclusive scan of the counts over the lanes; the particle of
        // flattened index flat, in the cell of lane i, is start_i + flat.
        int scan = cell_count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int other = __shfl_up_sync(FULL_MASK, scan, offset);
            if (lane >= offset) scan += other;
        }
        const int total = __shfl_sync(FULL_MASK, scan, 31);
        start -= scan - cell_count;
        for (int base = 0; base < total; base += warpSize) {
            const int flat = base + lane;
            // The cell of the particle: the number of lanes whose scan is at most flat.
            int owner = 0;
            #pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                if (__shfl_sync(FULL_MASK, scan, owner + step - 1) <= flat) owner += step;
            }
            const long long iparticle = __shfl_sync(FULL_MASK, start, owner) + flat;
            op((size_t)iparticle, flat < total);
        }
    }
}


// ============================================================================
// Legs
// ============================================================================

// One leg of a triplet, from its two ends alone: its bin (-1 outside the
// binning; 0 for a leg with no axis), cos(theta), which the angular weight
// needs on every leg, and, for a leg with multipoles, the cosine of the
// separation to the line of sight (mu), its two transverse components (x, y)
// and their norm (rho) in the frame of particle 1. Its Pbar_ell^m(mu) go to
// a separate array, ell by ell, m = 0, ..., ell, the ell starting at
// ell_offsets[ell]; only the orders m <= device_mmax, which couple the two
// legs, are computed, by the recursions over ell at fixed m (count3's).
#define COS_GUARD (16. * 2.220446049250313e-16)

struct Leg {
    int bin;
    FLOAT costheta;
    FLOAT mu, x, y, rho;
};

__device__ inline Leg make_leg(
    const BinAttrs &battrs,
    const FLOAT *cos_edges,
    bool binned,
    bool with_poles,
    const MeshAttrs &mattrs,
    const FLOAT *sposition1,
    const FLOAT *sposition2,
    const FLOAT *position1,
    const FLOAT *position2,
    const FLOAT local_frame[3][NDIM],
    int ellmax,
    const int *ell_offsets,
    FLOAT *pbar)
{
    Leg leg;
    leg.bin = 0;
    leg.costheta = clamp1(dot((FLOAT*)sposition1, (FLOAT*)sposition2));
    leg.mu = leg.x = leg.y = leg.rho = (FLOAT)0.;
    if (!binned) return leg;
    if (cos_edges) {
        // A theta axis, binned by cos(theta) against the cosines of the edges
        // (decreasing), without an arccosine; within COS_GUARD of an edge's
        // cosine, where the two can round apart, the arccosine decides.
        const int nbins = (int)battrs.shape[0];
        const FLOAT costheta = leg.costheta;
        if (costheta > cos_edges[0] + COS_GUARD || costheta < cos_edges[nbins] - COS_GUARD) {
            leg.bin = -1;
            return leg;
        }
        int lo = 0, hi = nbins;
        while (lo + 1 < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (costheta <= cos_edges[mid]) lo = mid;
            else hi = mid;
        }
        if (fabs(costheta - cos_edges[lo]) <= COS_GUARD || fabs(costheta - cos_edges[lo + 1]) <= COS_GUARD) lo = get_bin_index(&battrs, 0, acos(costheta) / DTORAD);
        leg.bin = lo;
        return leg;
    }

    const VAR_TYPE var = battrs.var[0];
    FLOAT diff[NDIM];
    FLOAT r = (FLOAT)0.;
    FLOAT value;
    if (var == VAR_S || var == VAR_POLE) {
        difference(diff, (FLOAT*)position2, (FLOAT*)position1, mattrs);
        r = sqrt(dot(diff, diff));
        value = r;
    }
    else if (var == VAR_THETA) {
        value = acos(leg.costheta) / DTORAD;
    }
    else {
        leg.bin = -1;
        return leg;
    }
    leg.bin = get_bin_index(&battrs, 0, value);
    if (leg.bin < 0 || !with_poles) return leg;

    FLOAT rhat[NDIM];
    #pragma unroll
    for (int icoord = 0; icoord < NDIM; icoord++) {
        rhat[icoord] = (r == (FLOAT)0.) ? local_frame[0][icoord] : diff[icoord] / r;
    }
    FLOAT mu = (FLOAT)0.;
    #pragma unroll
    for (int icoord = 0; icoord < NDIM; icoord++) mu += rhat[icoord] * local_frame[0][icoord];
    leg.mu = clamp1(mu);
    #pragma unroll
    for (int icoord = 0; icoord < NDIM; icoord++) {
        leg.x += rhat[icoord] * local_frame[1][icoord];
        leg.y += rhat[icoord] * local_frame[2][icoord];
    }
    leg.rho = sqrt(MAX((FLOAT)0., (FLOAT)1. - leg.mu * leg.mu));

    // Pbar_m^m = diagonal[m] rho Pbar_{m-1}^{m-1}, rho being sqrt(1 - mu^2).
    FLOAT pbar_mm = (FLOAT)1.;
    for (int m = 0; m <= device_mmax; m++) {
        if (m > 0) pbar_mm *= device_pbar.diagonal[m] * leg.rho;
        FLOAT pbar_previous = (FLOAT)0., pbar_ell = pbar_mm;
        for (int ell = m; ell <= ellmax; ell++) {
            if (ell == m + 1) {
                pbar_previous = pbar_ell;
                pbar_ell = device_pbar.first[m] * leg.mu * pbar_ell;
            }
            else if (ell > m + 1) {
                const FLOAT pbar_next = device_pbar.up[ell][m][0] * leg.mu * pbar_ell - device_pbar.up[ell][m][1] * pbar_previous;
                pbar_previous = pbar_ell;
                pbar_ell = pbar_next;
            }
            const int offset = ell_offsets[ell];
            if (offset >= 0) pbar[offset + m] = pbar_ell;
        }
    }
    return leg;
}


// The weight of a triplet: its individual weights, the 3-dimensional angular
// upweight, indexed by the triangle's three cos(theta), and the negative
// weights.
__device__ inline FLOAT get_triplet_weight(
    const FLOAT *value1, const FLOAT *value2, const FLOAT *value3,
    const IndexValue &index_value1, const IndexValue &index_value2, const IndexValue &index_value3,
    const FLOAT (&costheta)[3],
    const WeightAttrs &wattrs)
{
    FLOAT weight = (FLOAT)1.;
    if (index_value1.size_individual_weight) weight *= value1[index_value1.start_individual_weight];
    if (index_value2.size_individual_weight) weight *= value2[index_value2.start_individual_weight];
    if (index_value3.size_individual_weight) weight *= value3[index_value3.start_individual_weight];
    if (wattrs.angular.size) weight *= lookup_angular_weight<3>(costheta, wattrs.angular);
    if (index_value1.size_negative_weight && index_value2.size_negative_weight && index_value3.size_negative_weight) {
        weight -= value1[index_value1.start_negative_weight] * value2[index_value2.start_negative_weight] * value3[index_value3.start_negative_weight];
    }
    return weight;
}


// Adds a triplet, from its legs (1, 2), (1, 3) and (2, 3) (the last one
// binned only with a (2, 3) axis), to counts: one bin without multipoles,
// otherwise its multipoles, which only couple the legs (1, 2) and (1, 3)
// through the azimuthal angle between them.
__device__ inline void add_triplet(
    FLOAT *counts,
    const Leg &leg12, const FLOAT *pbar12,
    const Leg &leg13, const FLOAT *pbar13,
    const Leg &leg23,
    FLOAT weight,
    size_t nbin13, size_t nbin23, bool has_third)
{
    if (has_third || device_layout.nprojs == 0) {
        size_t ibin = (size_t)leg12.bin * nbin13 + (size_t)leg13.bin;
        if (has_third) ibin = ibin * nbin23 + (size_t)leg23.bin;
        atomicAdd(&counts[ibin], weight);
        return;
    }
    const int mmax = device_mmax;
    FLOAT cdphi = (FLOAT)1., sdphi = (FLOAT)0.;
    if (mmax > 0 && leg12.rho > (FLOAT)1e-12 && leg13.rho > (FLOAT)1e-12) {
        FLOAT inv = (FLOAT)1. / (leg12.rho * leg13.rho);
        cdphi = clamp1((leg12.x * leg13.x + leg12.y * leg13.y) * inv);
        // Oriented (1, 2) x (1, 3), so that sdphi is sin(phi12 - phi13), the
        // sign of the sin parts of count3.
        sdphi = clamp1((leg12.y * leg13.x - leg12.x * leg13.y) * inv);
    }
    FLOAT *counts_bin = counts + ((size_t)leg12.bin * nbin13 + (size_t)leg13.bin) * device_layout.nprojs;
    // Order by order, cos(m dphi) and sin(m dphi) by angle addition.
    FLOAT cos_m = (FLOAT)1., sin_m = (FLOAT)0.;
    for (int m = 0; m <= mmax; m++) {
        if (m > 0) {
            const FLOAT cos_next = cdphi * cos_m - sdphi * sin_m;
            sin_m = sdphi * cos_m + cdphi * sin_m;
            cos_m = cos_next;
        }
        for (size_t i1 = 0; i1 < device_layout.nells1; i1++) {
            const int ell1 = (int)device_layout.ells1[i1];
            if (ell1 < m) continue;
            const FLOAT weight1 = weight * pbar12[device_ell_offsets1[ell1] + m];
            for (size_t i2 = 0; i2 < device_layout.nells2; i2++) {
                const int ell2 = (int)device_layout.ells2[i2];
                if (ell2 < m) continue;
                // The output slots of the cos and sin parts, -1 if not accumulated
                const int iproj = device_proj_offsets[i1][i2];
                const int icos = device_layout.output_index[iproj + m];
                const int isin = (m > 0) ? device_layout.output_index[iproj + MIN(ell1, ell2) + m] : -1;
                if (icos < 0 && isin < 0) continue;
                const FLOAT amp = device_ell_norms[i1][i2] * weight1 * pbar13[device_ell_offsets2[ell2] + m];
                if (icos >= 0) atomicAdd(&counts_bin[icos], amp * cos_m);
                if (isin >= 0) atomicAdd(&counts_bin[isin], amp * sin_m);
            }
        }
    }
}


// ============================================================================
// Kernel
// ============================================================================

// One warp per centre: particle 1 for the close pairs (1, 2) and (1, 3),
// particle 2 for (2, 3). The warp first lists the centre's close partners
// (on mesh2 for (1, 2), mesh3 otherwise) in shared memory, lanes taking
// consecutive particles of the cells within reach (for_each_particle) and a
// ballot keeping the list in visit order; it then sweeps the remaining leg
// (mesh3, mesh2, mesh1 respectively) the same way, each lane pairing its
// candidate with every listed partner.
// So the wide sweep is made once per centre, not once per close pair, the
// legs are computed once each, and lanes stay busy together. More partners
// than the list holds are taken CLOSE_CAPACITY at a time, each pass
// re-listing them and skipping those already done.
//
// Counts accumulate in the block's slice of block_counts, in global memory,
// even when the histogram would fit in shared memory: on sm_80 an FP64
// atomicAdd to shared memory is a compare-and-swap loop that stalls its
// thread, one to global memory a reduction that L2 carries out, and the
// shared memory left free serves as L1 for the stack.

#define CLOSE_CAPACITY 32

// Per-warp shared list of close partners: index in its mesh, leg, Pbar.
struct CloseList {
    size_t *index;
    Leg *leg;
    FLOAT *pbar;
};

// At most COUNT3CLOSE_THREADS threads per block, and registers for
// COUNT3CLOSE_MIN_BLOCKS blocks per multiprocessor: 128 per thread, so that
// 16 warps run on each multiprocessor.
#ifndef COUNT3CLOSE_MIN_BLOCKS
#define COUNT3CLOSE_MIN_BLOCKS 1
#endif
#ifndef COUNT3CLOSE_THREADS
#define COUNT3CLOSE_THREADS 512
#endif

template <CLOSE_PAIR CLOSE, bool POLES>
__global__ void __launch_bounds__(COUNT3CLOSE_THREADS, COUNT3CLOSE_MIN_BLOCKS) count3close_kernel(
    FLOAT *block_counts,
    size_t csize,
    size_t npbar_close,
    Mesh mesh1,
    Mesh mesh2,
    Mesh mesh3,
    MeshAttrs mattrs1,
    MeshAttrs mattrs2,
    MeshAttrs mattrs3,
    SelectionAttrs sattrs12,
    SelectionAttrs sattrs13,
    SelectionAttrs sattrs23,
    SelectionAttrs veto12,
    SelectionAttrs veto13,
    SelectionAttrs veto23,
    BinAttrs battrs12,
    BinAttrs battrs13,
    BinAttrs battrs23,
    const FLOAT *cos_edges12,
    const FLOAT *cos_edges13,
    const FLOAT *cos_edges23,
    WeightAttrs wattrs)
{
    extern __shared__ unsigned char shared_memory[];
    const int lane = threadIdx.x % warpSize;
    const int warp = threadIdx.x / warpSize;
    const unsigned lanemask_lt = (1u << lane) - 1u;

    // Shared memory, per warp: CLOSE_CAPACITY indices, legs and Pbar.
    FLOAT *counts = &block_counts[blockIdx.x * csize];
    const size_t list_bytes = CLOSE_CAPACITY * (sizeof(size_t) + sizeof(Leg) + npbar_close * sizeof(FLOAT));
    unsigned char *list_memory = shared_memory + warp * list_bytes;
    CloseList list;
    list.index = (size_t *)list_memory;
    list.leg = (Leg *)(list_memory + CLOSE_CAPACITY * sizeof(size_t));
    list.pbar = (FLOAT *)(list_memory + CLOSE_CAPACITY * (sizeof(size_t) + sizeof(Leg)));

    for (size_t icount = threadIdx.x; icount < csize; icount += blockDim.x) counts[icount] = (FLOAT)0.;
    __syncthreads();

    const bool has_third = battrs23.ndim > 0;
    const bool with_poles = POLES;  // then has_third is false
    const size_t nbin13 = battrs13.shape[0];
    const size_t nbin23 = has_third ? battrs23.shape[0] : 1;
    // A lane's own leg of the swept particle, and its Pbar.
    FLOAT pbar_other[POLES ? NPBAR_MAX : 1] = {};
    FLOAT pbar_far[POLES ? NPBAR_MAX : 1] = {};
    const Leg no_leg = {0, (FLOAT)1., (FLOAT)0., (FLOAT)0., (FLOAT)0., (FLOAT)0.};

    const size_t nwarps = (size_t)gridDim.x * (blockDim.x / warpSize);
    const size_t warp_id = (size_t)blockIdx.x * (blockDim.x / warpSize) + warp;
    const Mesh &center_mesh = (CLOSE == CLOSE_PAIR_23) ? mesh2 : mesh1;

    for (size_t icenter = warp_id; icenter < center_mesh.total_nparticles; icenter += nwarps) {
        FLOAT *position_center = &(center_mesh.positions[NDIM * icenter]);
        FLOAT *sposition_center = &(center_mesh.spositions[NDIM * icenter]);
        FLOAT local_frame[3][NDIM];
        if (CLOSE != CLOSE_PAIR_23) build_los_frame(sposition_center, get_count3_los(battrs12, battrs13), local_frame);

        size_t skip = 0;
        while (true) {
            // List the close partners skip, ..., skip + CLOSE_CAPACITY - 1.
            size_t total = 0;
            auto list_particle = [&](size_t iparticle, bool valid) {
                Leg leg = no_leg;
                FLOAT *pbar = pbar_other;
                if (valid) {
                    if (CLOSE == CLOSE_PAIR_12) {
                        FLOAT *position2 = &(mesh2.positions[NDIM * iparticle]), *sposition2 = &(mesh2.spositions[NDIM * iparticle]);
                        valid = is_selected_pair(sposition_center, sposition2, position_center, position2, sattrs12, mattrs2)
                                && !(veto12.ndim && is_selected_pair(sposition_center, sposition2, position_center, position2, veto12, mattrs2));
                        if (valid) leg = make_leg(battrs12, cos_edges12, true, with_poles, mattrs2, sposition_center, sposition2, position_center, position2, local_frame,
                                                  device_layout.ellmax1, device_ell_offsets1, pbar);
                    }
                    else if (CLOSE == CLOSE_PAIR_13) {
                        FLOAT *position3 = &(mesh3.positions[NDIM * iparticle]), *sposition3 = &(mesh3.spositions[NDIM * iparticle]);
                        valid = is_selected_pair(sposition_center, sposition3, position_center, position3, sattrs13, mattrs3)
                                && !(veto13.ndim && is_selected_pair(sposition_center, sposition3, position_center, position3, veto13, mattrs3));
                        if (valid) leg = make_leg(battrs13, cos_edges13, true, with_poles, mattrs3, sposition_center, sposition3, position_center, position3, local_frame,
                                                  device_layout.ellmax2, device_ell_offsets2, pbar);
                    }
                    else {
                        FLOAT *position3 = &(mesh3.positions[NDIM * iparticle]), *sposition3 = &(mesh3.spositions[NDIM * iparticle]);
                        valid = is_selected_pair(sposition_center, sposition3, position_center, position3, sattrs23, mattrs3)
                                && !(veto23.ndim && is_selected_pair(sposition_center, sposition3, position_center, position3, veto23, mattrs3));
                        // Leg (2, 3) is binned here only with a (2, 3) axis; it has no multipoles.
                        if (valid) leg = make_leg(battrs23, cos_edges23, has_third, false, mattrs3, sposition_center, sposition3, position_center, position3, local_frame,
                                                  0, nullptr, nullptr);
                    }
                    valid = valid && (leg.bin >= 0);
                }
                unsigned mask = __ballot_sync(FULL_MASK, valid);
                size_t rank = total + __popc(mask & lanemask_lt);
                if (valid && rank >= skip && rank < skip + CLOSE_CAPACITY) {
                    size_t slot = rank - skip;
                    list.index[slot] = iparticle;
                    list.leg[slot] = leg;
                    for (size_t ipbar = 0; ipbar < npbar_close; ipbar++) list.pbar[slot * npbar_close + ipbar] = pbar[ipbar];
                }
                total += __popc(mask);
            };
            if (CLOSE == CLOSE_PAIR_12) for_each_particle(position_center, sposition_center, mesh2, mattrs2, list_particle);
            else for_each_particle(position_center, sposition_center, mesh3, mattrs3, list_particle);
            __syncwarp();
            if (total <= skip) break;
            const size_t nclose = MIN(total - skip, (size_t)CLOSE_CAPACITY);

            // Sweep the remaining leg, each lane its own candidates.
            auto sweep_particle = [&](size_t iparticle, bool valid) {
                if (!valid) return;
                if (CLOSE == CLOSE_PAIR_12 || CLOSE == CLOSE_PAIR_13) {
                    // The far particle: 3 for (1, 2), 2 for (1, 3).
                    const bool far_is_3 = (CLOSE == CLOSE_PAIR_12);
                    const Mesh &far_mesh = far_is_3 ? mesh3 : mesh2;
                    const MeshAttrs &far_mattrs = far_is_3 ? mattrs3 : mattrs2;
                    FLOAT *position_far = &(far_mesh.positions[NDIM * iparticle]), *sposition_far = &(far_mesh.spositions[NDIM * iparticle]);
                    const SelectionAttrs &sattrs_far = far_is_3 ? sattrs13 : sattrs12;
                    const SelectionAttrs &veto_far = far_is_3 ? veto13 : veto12;
                    if (!is_selected_pair(sposition_center, sposition_far, position_center, position_far, sattrs_far, far_mattrs)) return;
                    if (veto_far.ndim && is_selected_pair(sposition_center, sposition_far, position_center, position_far, veto_far, far_mattrs)) return;
                    Leg leg_far = far_is_3
                        ? make_leg(battrs13, cos_edges13, true, with_poles, mattrs3, sposition_center, sposition_far, position_center, position_far, local_frame,
                                   device_layout.ellmax2, device_ell_offsets2, pbar_far)
                        : make_leg(battrs12, cos_edges12, true, with_poles, mattrs2, sposition_center, sposition_far, position_center, position_far, local_frame,
                                   device_layout.ellmax1, device_ell_offsets1, pbar_far);
                    if (leg_far.bin < 0) return;
                    FLOAT *value1 = &(mesh1.values[mesh1.index_value.size * icenter]);
                    FLOAT *value_far = &(far_mesh.values[far_mesh.index_value.size * iparticle]);
                    for (size_t iclose = 0; iclose < nclose; iclose++) {
                        size_t ilisted = list.index[iclose];
                        const Mesh &close_mesh = far_is_3 ? mesh2 : mesh3;
                        FLOAT *position_listed = &(close_mesh.positions[NDIM * ilisted]), *sposition_listed = &(close_mesh.spositions[NDIM * ilisted]);
                        // (2, 3): from particle 2 to particle 3.
                        FLOAT *position2 = far_is_3 ? position_listed : position_far, *sposition2 = far_is_3 ? sposition_listed : sposition_far;
                        FLOAT *position3 = far_is_3 ? position_far : position_listed, *sposition3 = far_is_3 ? sposition_far : sposition_listed;
                        if (!is_selected_pair(sposition2, sposition3, position2, position3, sattrs23, mattrs3)) continue;
                        if (veto23.ndim && is_selected_pair(sposition2, sposition3, position2, position3, veto23, mattrs3)) continue;
                        Leg leg23 = make_leg(battrs23, cos_edges23, has_third, false, mattrs3, sposition2, sposition3, position2, position3, local_frame,
                                             0, nullptr, nullptr);
                        if (leg23.bin < 0) continue;
                        // The close pair (1, 2) keeps 3 nearer 1 than 2, (1, 3) keeps 2 nearer 1 than 3.
                        if (device_nearer && !(far_is_3 ? is_nearer(position_center, position2, position3, mattrs3, mattrs3)
                                                        : is_nearer(position_center, position3, position2, mattrs2, mattrs3))) continue;
                        const Leg &leg12 = far_is_3 ? list.leg[iclose] : leg_far;
                        const Leg &leg13 = far_is_3 ? leg_far : list.leg[iclose];
                        const FLOAT *pbar_list = list.pbar + iclose * npbar_close;
                        FLOAT *value_listed = &(close_mesh.values[close_mesh.index_value.size * ilisted]);
                        FLOAT costheta[3] = {leg12.costheta, leg13.costheta, leg23.costheta};
                        FLOAT weight = far_is_3
                            ? get_triplet_weight(value1, value_listed, value_far, mesh1.index_value, mesh2.index_value, mesh3.index_value, costheta, wattrs)
                            : get_triplet_weight(value1, value_far, value_listed, mesh1.index_value, mesh2.index_value, mesh3.index_value, costheta, wattrs);
                        add_triplet(counts, leg12, far_is_3 ? pbar_list : pbar_far, leg13, far_is_3 ? pbar_far : pbar_list, leg23,
                                    weight, nbin13, nbin23, has_third);
                    }
                }
                else {
                    // Particle 1, around particle 2: its frame, its legs to 2 and to each listed 3.
                    FLOAT *position1 = &(mesh1.positions[NDIM * iparticle]), *sposition1 = &(mesh1.spositions[NDIM * iparticle]);
                    if (!is_selected_pair(sposition1, sposition_center, position1, position_center, sattrs12, mattrs2)) return;
                    if (veto12.ndim && is_selected_pair(sposition1, sposition_center, position1, position_center, veto12, mattrs2)) return;
                    FLOAT frame1[3][NDIM];
                    if (with_poles) build_los_frame(sposition1, get_count3_los(battrs12, battrs13), frame1);
                    Leg leg12 = make_leg(battrs12, cos_edges12, true, with_poles, mattrs2, sposition1, sposition_center, position1, position_center, frame1,
                                         device_layout.ellmax1, device_ell_offsets1, pbar_other);
                    if (leg12.bin < 0) return;
                    FLOAT *value1 = &(mesh1.values[mesh1.index_value.size * iparticle]);
                    FLOAT *value2 = &(mesh2.values[mesh2.index_value.size * icenter]);
                    for (size_t iclose = 0; iclose < nclose; iclose++) {
                        size_t ilisted = list.index[iclose];
                        FLOAT *position3 = &(mesh3.positions[NDIM * ilisted]), *sposition3 = &(mesh3.spositions[NDIM * ilisted]);
                        if (!is_selected_pair(sposition1, sposition3, position1, position3, sattrs13, mattrs3)) continue;
                        if (veto13.ndim && is_selected_pair(sposition1, sposition3, position1, position3, veto13, mattrs3)) continue;
                        Leg leg13 = make_leg(battrs13, cos_edges13, true, with_poles, mattrs3, sposition1, sposition3, position1, position3, frame1,
                                             device_layout.ellmax2, device_ell_offsets2, pbar_far);
                        if (leg13.bin < 0) continue;
                        // The close pair (2, 3) keeps 1 nearer 2 than 3.
                        if (device_nearer && !is_nearer(position_center, position3, position1, mattrs2, mattrs3)) continue;
                        FLOAT *value3 = &(mesh3.values[mesh3.index_value.size * ilisted]);
                        FLOAT costheta[3] = {leg12.costheta, leg13.costheta, list.leg[iclose].costheta};
                        FLOAT weight = get_triplet_weight(value1, value2, value3, mesh1.index_value, mesh2.index_value, mesh3.index_value, costheta, wattrs);
                        add_triplet(counts, leg12, pbar_other, leg13, pbar_far, list.leg[iclose], weight, nbin13, nbin23, has_third);
                    }
                }
            };
            if (CLOSE == CLOSE_PAIR_12) for_each_particle(position_center, sposition_center, mesh3, mattrs3, sweep_particle);
            else if (CLOSE == CLOSE_PAIR_13) for_each_particle(position_center, sposition_center, mesh2, mattrs2, sweep_particle);
            else for_each_particle(position_center, sposition_center, mesh1, mattrs1, sweep_particle);
            __syncwarp();
            if (total - skip <= CLOSE_CAPACITY) break;
            skip += CLOSE_CAPACITY;
        }
    }
}


// ============================================================================
// Host launch
// ============================================================================

// Launches one instantiation: as many warps per block as the kernel's
// registers and the close lists in shared memory allow (at most 16), and as
// many blocks as fit on the device at once, each with its own slice of the
// counts.
template <CLOSE_PAIR CLOSE, bool POLES>
static void launch_count3close_kernel(
    FLOAT *counts, size_t csize, size_t npbar_close,
    Mesh mesh1, Mesh mesh2, Mesh mesh3,
    MeshAttrs mattrs1, MeshAttrs mattrs2, MeshAttrs mattrs3,
    SelectionAttrs sattrs12, SelectionAttrs sattrs13, SelectionAttrs sattrs23,
    SelectionAttrs veto12, SelectionAttrs veto13, SelectionAttrs veto23,
    BinAttrs battrs12, BinAttrs battrs13, BinAttrs battrs23,
    const FLOAT *cos_edges12, const FLOAT *cos_edges13, const FLOAT *cos_edges23,
    WeightAttrs wattrs,
    DeviceMemoryBuffer *buffer, cudaStream_t stream)
{
    auto kernel = count3close_kernel<CLOSE, POLES>;
    int device, nsm, max_shared;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    cudaFuncAttributes attributes;
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));

    const size_t warp_list_bytes = CLOSE_CAPACITY * (sizeof(size_t) + sizeof(Leg) + npbar_close * sizeof(FLOAT));
    // As many warps as the registers allow, and the lists fit in shared memory (with ell up to 7, 11 KB a warp).
    const size_t available_shared = (size_t)max_shared - attributes.sharedSizeBytes;
    const int nwarps = MAX(1, MIN(MIN(COUNT3CLOSE_THREADS / 32, attributes.maxThreadsPerBlock / 32), (int)(available_shared / warp_list_bytes)));
    const int nthreads_per_block = nwarps * 32;
    const size_t shared_bytes = nwarps * warp_list_bytes;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared_bytes));
    int blocks_per_sm = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, nthreads_per_block, shared_bytes));
    int nblocks = nsm * MAX(blocks_per_sm, 1);
    if (buffer) nblocks = MIN(buffer->nblocks, nblocks);
    log_message(LOG_LEVEL_DEBUG, "count3close: %d blocks of %d threads (%d registers each), %zu bytes of shared memory.\n",
                nblocks, nthreads_per_block, attributes.numRegs, shared_bytes);

    FLOAT *block_counts = (FLOAT *) my_device_malloc(nblocks * csize * sizeof(FLOAT), buffer);
    kernel<<<nblocks, nthreads_per_block, shared_bytes, stream>>>(
        block_counts, csize, npbar_close,
        mesh1, mesh2, mesh3, mattrs1, mattrs2, mattrs3,
        sattrs12, sattrs13, sattrs23, veto12, veto13, veto23,
        battrs12, battrs13, battrs23, cos_edges12, cos_edges13, cos_edges23, wattrs);
    CUDA_CHECK(cudaGetLastError());

    const int nthreads_reduce = 256;
    const int nblocks_reduce = MAX(1, MIN((int)((csize + nthreads_reduce - 1) / nthreads_reduce), 4 * nsm));
    reduce_add_kernel<<<nblocks_reduce, nthreads_reduce, 0, stream>>>(block_counts, nblocks, counts, csize);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    my_device_free(block_counts, buffer);
}

#define LAUNCH_COUNT3_CLOSE_KERNEL(CLOSE, POLES)                                  \
    launch_count3close_kernel<CLOSE, POLES>(                                     \
        counts, csize, npbar_close,                                              \
        mesh1, mesh2, mesh3,                                                     \
        mattrs1, mattrs2, mattrs3,                                               \
        sattrs12, sattrs13, sattrs23,                                            \
        veto12, veto13, veto23,                                                  \
        device_battrs12, device_battrs13, device_battrs23,                       \
        cos_edges[0], cos_edges[1], cos_edges[2],                                \
        device_wattrs, buffer, stream)


// ============================================================================
// Higher-level wrapper
// ============================================================================

void count3close(
    FLOAT *counts,
    Mesh mesh1,
    Mesh mesh2,
    Mesh mesh3,
    const Count3Attrs &attrs,
    CLOSE_PAIR close_pair,
    DeviceMemoryBuffer *buffer,
    cudaStream_t stream)
{
    // Unpacked here so the body below reads as it always has: the bundle is
    // the API, these are its members.
    MeshAttrs mattrs1 = attrs.mattrs1;
    MeshAttrs mattrs2 = attrs.mattrs2;
    MeshAttrs mattrs3 = attrs.mattrs3;
    SelectionAttrs sattrs12 = attrs.sattrs12;
    SelectionAttrs sattrs13 = attrs.sattrs13;
    SelectionAttrs sattrs23 = attrs.sattrs23;
    SelectionAttrs veto12 = attrs.veto12;
    SelectionAttrs veto13 = attrs.veto13;
    SelectionAttrs veto23 = attrs.veto23;
    BinAttrs battrs12 = attrs.battrs12;
    BinAttrs battrs13 = attrs.battrs13;
    BinAttrs battrs23 = attrs.battrs23;
    WeightAttrs wattrs = attrs.wattrs;

    Count3PoleLayout layout = make_count3_pole_layout(
        battrs12, battrs13, battrs23, attrs.ells);
    size_t csize = layout.csize;
    if (battrs12.ndim == 0 || battrs13.ndim == 0) {
        CUDA_CHECK(cudaMemsetAsync(counts, 0, csize * sizeof(FLOAT), stream));
        return;
    }

    // Where each ell's Pbar start in a leg's array (-1 for an ell the leg does
    // not have), and how many Pbar a leg has.
    int ell_offsets1[MMAX_SIZE], ell_offsets2[MMAX_SIZE];
    for (int ell = 0; ell < MMAX_SIZE; ell++) ell_offsets1[ell] = ell_offsets2[ell] = -1;
    int npbar1 = 0, npbar2 = 0;
    for (size_t iell = 0; iell < layout.nells1; iell++) { ell_offsets1[layout.ells1[iell]] = npbar1; npbar1 += (int)layout.ells1[iell] + 1; }
    for (size_t iell = 0; iell < layout.nells2; iell++) { ell_offsets2[layout.ells2[iell]] = npbar2; npbar2 += (int)layout.ells2[iell] + 1; }
    // Projections in the order of the layout: (ell1, ell2), then cos m = 0..min(ell1, ell2) and sin m = 1..min(ell1, ell2).
    int proj_offsets[MMAX_SIZE][MMAX_SIZE] = {};
    FLOAT ell_norms[MMAX_SIZE][MMAX_SIZE] = {};
    int iproj = 0;
    for (size_t i1 = 0; i1 < layout.nells1; i1++) {
        for (size_t i2 = 0; i2 < layout.nells2; i2++) {
            const int ell1 = (int)layout.ells1[i1], ell2 = (int)layout.ells2[i2];
            proj_offsets[i1][i2] = iproj;
            ell_norms[i1][i2] = sqrt((FLOAT)((2 * ell1 + 1) * (2 * ell2 + 1)));
            iproj += 2 * MIN(ell1, ell2) + 1;
        }
    }
    const int mmax = MIN(layout.ellmax1, layout.ellmax2);
    const Count3PbarRecursion pbar_recursion = make_count3_pbar_recursion();
    const bool with_poles = (battrs23.ndim == 0) && (layout.nprojs > 0);
    // The listed partner carries the leg (1, 2) for close pair (1, 2), (1, 3)
    // for (1, 3), and (2, 3), without multipoles, for (2, 3).
    size_t npbar_close = 0;
    if (with_poles) {
        if (close_pair == CLOSE_PAIR_12) npbar_close = npbar1;
        else if (close_pair == CLOSE_PAIR_13) npbar_close = npbar2;
    }

    BinAttrs device_battrs12 = battrs12;
    BinAttrs device_battrs13 = battrs13;
    BinAttrs device_battrs23 = battrs23;

    copy_bin_attrs_to_device(&device_battrs12, &battrs12, buffer);
    copy_bin_attrs_to_device(&device_battrs13, &battrs13, buffer);
    copy_bin_attrs_to_device(&device_battrs23, &battrs23, buffer);

    WeightAttrs device_wattrs = wattrs;
    copy_weight_attrs_to_device(&device_wattrs, &wattrs, buffer);

    // The cosines of the edges of each binned theta leg, for make_leg.
    FLOAT *cos_edges[3] = {nullptr, nullptr, nullptr};
    const BinAttrs *leg_battrs[3] = {&battrs12, &battrs13, &battrs23};
    for (int ileg = 0; ileg < 3; ileg++) {
        const BinAttrs &battrs = *leg_battrs[ileg];
        if (battrs.ndim == 0 || battrs.var[0] != VAR_THETA) continue;
        std::vector<FLOAT> cos_edges_host(battrs.shape[0] + 1);
        for (size_t iedge = 0; iedge < cos_edges_host.size(); iedge++) cos_edges_host[iedge] = cos(battrs.array[0][iedge] * DTORAD);
        cos_edges[ileg] = (FLOAT *)my_device_malloc(cos_edges_host.size() * sizeof(FLOAT), buffer);
        CUDA_CHECK(cudaMemcpy(cos_edges[ileg], cos_edges_host.data(), cos_edges_host.size() * sizeof(FLOAT), cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaMemsetAsync(counts, 0, csize * sizeof(FLOAT), stream));
    CUDA_CHECK(cudaMemcpyToSymbol(device_layout, &layout, sizeof(Count3PoleLayout)));
    CUDA_CHECK(cudaMemcpyToSymbol(device_ell_offsets1, ell_offsets1, sizeof(ell_offsets1)));
    CUDA_CHECK(cudaMemcpyToSymbol(device_ell_offsets2, ell_offsets2, sizeof(ell_offsets2)));
    CUDA_CHECK(cudaMemcpyToSymbol(device_proj_offsets, proj_offsets, sizeof(proj_offsets)));
    CUDA_CHECK(cudaMemcpyToSymbol(device_ell_norms, ell_norms, sizeof(ell_norms)));
    CUDA_CHECK(cudaMemcpyToSymbol(device_mmax, &mmax, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(device_pbar, &pbar_recursion, sizeof(Count3PbarRecursion)));
    const int nearer = attrs.nearer ? 1 : 0;
    CUDA_CHECK(cudaMemcpyToSymbol(device_nearer, &nearer, sizeof(int)));

    // One instantiation per close pair, with and without multipoles; the
    // meshes may be angular or cartesian in each.
    if (close_pair == CLOSE_PAIR_12) {
        if (with_poles) LAUNCH_COUNT3_CLOSE_KERNEL(CLOSE_PAIR_12, true);
        else LAUNCH_COUNT3_CLOSE_KERNEL(CLOSE_PAIR_12, false);
    }
    else if (close_pair == CLOSE_PAIR_13) {
        if (with_poles) LAUNCH_COUNT3_CLOSE_KERNEL(CLOSE_PAIR_13, true);
        else LAUNCH_COUNT3_CLOSE_KERNEL(CLOSE_PAIR_13, false);
    }
    else {
        if (with_poles) LAUNCH_COUNT3_CLOSE_KERNEL(CLOSE_PAIR_23, true);
        else LAUNCH_COUNT3_CLOSE_KERNEL(CLOSE_PAIR_23, false);
    }

    free_device_bin_attrs(&device_battrs12, buffer);
    free_device_bin_attrs(&device_battrs13, buffer);
    free_device_bin_attrs(&device_battrs23, buffer);

    free_device_weight_attrs(&device_wattrs, buffer);
    for (int ileg = 2; ileg >= 0; ileg--) {
        if (cos_edges[ileg]) my_device_free(cos_edges[ileg], buffer);
    }
}
