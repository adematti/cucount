#include "common.h"
#include "count2.h"
#include "cmath.h"
#include "count3.h"
#include "count3close.h"


using cucount::pairmath::search_bin_index;
using cucount::pairmath::get_sep_bin_index;
using cucount::pairmath::get_interp_sep_index;
using cucount::pairmath::lookup_angular_weight;
DEFINE_COMPUTE_UTILS
DEFINE_BUILD_LOS_FRAME
DEFINE_COMPUTE_SPHERICAL_HARMONICS


// ============================================================================
// Count3 layout + constant device state
// ============================================================================

static __device__ __constant__ Count3PoleLayout device_layout;
// Count3Attrs.nearer: the particle outside the close pair must be at least as
// near the first particle of the pair as the second.
static __device__ __constant__ int device_nearer;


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
// Host helpers
// ============================================================================

// make_count3_pole_layout is shared, in include/layout.h.


// ============================================================================
// add_weight3
// ============================================================================

__device__ inline void add_weight3(
    FLOAT *counts,
    const FLOAT local_frame[3][NDIM],
    FLOAT *sposition1,
    FLOAT *sposition2,
    FLOAT *sposition3,
    FLOAT *position1,
    FLOAT *position2,
    FLOAT *position3,
    FLOAT *value1,
    FLOAT *value2,
    FLOAT *value3,
    IndexValue index_value1,
    IndexValue index_value2,
    IndexValue index_value3,
    MeshAttrs mattrs1,
    MeshAttrs mattrs2,
    MeshAttrs mattrs3,
    BinAttrs battrs12,
    BinAttrs battrs13,
    BinAttrs battrs23,
    WeightAttrs wattrs)
{
    if (battrs12.ndim == 0 || battrs13.ndim == 0) return;
    const bool has_third = (bool)(battrs23.ndim > 0);
    const int ncoords = has_third ? 3 : 2;

    const bool need_pole = (bool)(device_layout.nprojs > 0);

    const FLOAT *spos1[3] = {sposition1, sposition1, sposition2};
    const FLOAT *spos2[3] = {sposition2, sposition3, sposition3};

    const FLOAT *pos1[3] = {position1, position1, position2};
    const FLOAT *pos2[3] = {position2, position3, position3};

    BinAttrs battrs[3] = {battrs12, battrs13, battrs23};
    MeshAttrs mattrs[3] = {mattrs2, mattrs3, mattrs3};

    FLOAT costheta[3];
    FLOAT diff[3][NDIM];
    FLOAT r[3] = {(FLOAT)0., (FLOAT)0., (FLOAT)0.};

    #pragma unroll
    for (int icoord = 0; icoord < 3; icoord++) {
        costheta[icoord] = clamp1(dot((FLOAT*)spos1[icoord], (FLOAT*)spos2[icoord]));
    }

    size_t ibin = 0;

    #pragma unroll
    for (int icoord = 0; icoord < 3; icoord++) {
        if (icoord >= ncoords) continue;

        const BinAttrs *battr = &battrs[icoord];
        const VAR_TYPE var = battr->var[0];
        FLOAT value;

        if (var == VAR_S || var == VAR_POLE) {
            difference(diff[icoord], (FLOAT*)pos2[icoord], (FLOAT*)pos1[icoord], mattrs[icoord]);
            r[icoord] = sqrt(dot(diff[icoord], diff[icoord]));
            value = r[icoord];
        }
        else if (var == VAR_THETA) {
            value = acos(costheta[icoord]) / DTORAD;
        }
        else {
            return;
        }

        int ib = get_bin_index(battr, 0, value);
        if (ib < 0) return;

        ibin = ibin * (size_t)battr->shape[0] + (size_t)ib;
    }

    FLOAT triplet_weight = (FLOAT)1.;

    if (index_value1.size_individual_weight) triplet_weight *= value1[index_value1.start_individual_weight];
    if (index_value2.size_individual_weight) triplet_weight *= value2[index_value2.start_individual_weight];
    if (index_value3.size_individual_weight) triplet_weight *= value3[index_value3.start_individual_weight];

    {
        AngularWeight angular = wattrs.angular;
        if (angular.size) {
            triplet_weight *= lookup_angular_weight<3>(costheta, angular);
        }
    }

    if (index_value1.size_negative_weight && index_value2.size_negative_weight && index_value3.size_negative_weight) {
        FLOAT triplet_nweight = value1[index_value1.start_negative_weight] * value2[index_value2.start_negative_weight] * value3[index_value3.start_negative_weight];
        triplet_weight -= triplet_nweight;
    }

    if (has_third || !need_pole) {
        atomicAdd(&counts[ibin], triplet_weight);
        return;
    }

    FLOAT rhat[2][NDIM];

    #pragma unroll
    for (int ivec = 0; ivec < 2; ivec++) {

        if (r[ivec] == (FLOAT)0.) {
            #pragma unroll
            for (int icoord = 0; icoord < NDIM; icoord++) {
                rhat[ivec][icoord] = local_frame[0][icoord];
            }
        }
        else {
            #pragma unroll
            for (int icoord = 0; icoord < NDIM; icoord++) {
                rhat[ivec][icoord] = diff[ivec][icoord] / r[ivec];
            }
        }
    }

    const FLOAT *ez = local_frame[0];
    const FLOAT *ex = local_frame[1];
    const FLOAT *ey = local_frame[2];

    FLOAT mu[2] = {(FLOAT)0., (FLOAT)0.};

    #pragma unroll
    for (int ivec = 0; ivec < 2; ivec++) {
        #pragma unroll
        for (int icoord = 0; icoord < NDIM; icoord++) {
            mu[ivec] += rhat[ivec][icoord] * ez[icoord];
        }
        mu[ivec] = clamp1(mu[ivec]);
    }

    FLOAT xy[2][2] = {
        {(FLOAT)0., (FLOAT)0.},
        {(FLOAT)0., (FLOAT)0.}
    };

    #pragma unroll
    for (int ivec = 0; ivec < 2; ivec++) {
        #pragma unroll
        for (int icoord = 0; icoord < NDIM; icoord++) {
            xy[ivec][0] += rhat[ivec][icoord] * ex[icoord];
            xy[ivec][1] += rhat[ivec][icoord] * ey[icoord];
        }
    }

    FLOAT rho[2];

    #pragma unroll
    for (int ivec = 0; ivec < 2; ivec++) {
        rho[ivec] = sqrt(MAX((FLOAT)0., (FLOAT)1. - mu[ivec] * mu[ivec]));
    }

    FLOAT cdphi = (FLOAT)1.;
    FLOAT sdphi = (FLOAT)0.;

    if (rho[0] > (FLOAT)1e-12 && rho[1] > (FLOAT)1e-12) {
        FLOAT inv = (FLOAT)1. / (rho[0] * rho[1]);
        cdphi = clamp1((xy[0][0] * xy[1][0] + xy[0][1] * xy[1][1]) * inv);
        // The cross product is oriented (1, 2) x (1, 3), so that sdphi is
        // sin(phi12 - phi13) and compute_trig_up_to_m raises exp(+i dphi).
        // Taken the other way round it raises the conjugate, which leaves the
        // real coefficients untouched -- cos is even -- and negates every
        // imaginary one against count3.
        sdphi = MIN((FLOAT)1., MAX((FLOAT)-1., (xy[0][1] * xy[1][0] - xy[0][0] * xy[1][1]) * inv));
    }

    const int ellmax1 = device_layout.ellmax1;
    const int ellmax2 = device_layout.ellmax2;
    const int global_mmax = MIN(ellmax1, ellmax2);

    FLOAT cm[MMAX_SIZE], sm[MMAX_SIZE];
    compute_trig_up_to_m(global_mmax, cdphi, sdphi, cm, sm);

    FLOAT P1[MMAX_SIZE][MMAX_SIZE];
    FLOAT P2[MMAX_SIZE][MMAX_SIZE];
    compute_pbar_all_lmax5(ellmax1, mu[0], P1);
    compute_pbar_all_lmax5(ellmax2, mu[1], P2);

    FLOAT *counts_bin = counts + ibin * device_layout.nprojs;

    size_t iproj = 0;

    for (size_t i1 = 0; i1 < device_layout.nells1; i1++) {
        int ell1 = (int)device_layout.ells1[i1];

        for (size_t i2 = 0; i2 < device_layout.nells2; i2++) {
            int ell2 = (int)device_layout.ells2[i2];
            int mmax = MIN(ell1, ell2);

            FLOAT ell_norm = sqrt((FLOAT)((2 * ell1 + 1) * (2 * ell2 + 1)));

            for (int m = 0; m <= mmax; m++) {
                // The output slots of the cos and sin parts, -1 if not accumulated
                const int icos = device_layout.output_index[iproj + (size_t)m];
                const int isin = (m > 0) ? device_layout.output_index[iproj + (size_t)(mmax + m)] : -1;
                if (icos < 0 && isin < 0) continue;
                FLOAT amp = triplet_weight * ell_norm * P1[ell1][m] * P2[ell2][m];
                if (icos >= 0) atomicAdd(&counts_bin[icos], amp * cm[m]);
                if (isin >= 0) atomicAdd(&counts_bin[isin], amp * sm[m]);
            }

            iproj += (size_t)(2 * mmax + 1);
        }
    }
}


// ============================================================================
// Generic candidate traversal
// ============================================================================

DEFINE_FOR_EACH_CANDIDATE_ANGULAR
DEFINE_FOR_EACH_CANDIDATE_CARTESIAN
DEFINE_FOR_EACH_CANDIDATE


// ============================================================================
// Emit original ordering: always add_weight3(1, 2, 3)
// ============================================================================

struct Count3EmitOp {
    FLOAT *local_counts;

    FLOAT *position1;
    FLOAT *sposition1;
    FLOAT *value1;

    FLOAT *position2;
    FLOAT *sposition2;
    FLOAT *value2;

    FLOAT local_frame[3][NDIM];

    Mesh mesh1;
    Mesh mesh2;
    Mesh mesh3;

    MeshAttrs mattrs1;
    MeshAttrs mattrs2;
    MeshAttrs mattrs3;

    SelectionAttrs sattrs12;
    SelectionAttrs sattrs13;
    SelectionAttrs sattrs23;

    SelectionAttrs veto12;
    SelectionAttrs veto13;
    SelectionAttrs veto23;

    BinAttrs battrs12;
    BinAttrs battrs13;
    BinAttrs battrs23;
    WeightAttrs wattrs;

    __device__ inline void operator()(
        size_t i3,
        FLOAT *position3,
        FLOAT *sposition3,
        FLOAT *value3)
    {
        (void)i3;

        if (!is_selected_pair(
                sposition1, sposition3,
                position1, position3,
                sattrs13,
                mattrs3)) return;

        if (!is_selected_pair(
                sposition2, sposition3,
                position2, position3,
                sattrs23,
                mattrs3)) return;

        if (veto12.ndim && is_selected_pair(
                sposition1, sposition2,
                position1, position2,
                veto12,
                mattrs2)) return;

        if (veto13.ndim && is_selected_pair(
                sposition1, sposition3,
                position1, position3,
                veto13,
                mattrs3)) return;

        if (veto23.ndim && is_selected_pair(
                sposition2, sposition3,
                position2, position3,
                veto23,
                mattrs3)) return;

        if (device_nearer && !is_nearer(position1, position2, position3, mattrs3, mattrs3)) return;

        add_weight3(
            local_counts,
            local_frame,
            sposition1, sposition2, sposition3,
            position1, position2, position3,
            value1, value2, value3,
            mesh1.index_value, mesh2.index_value, mesh3.index_value,
            mattrs1, mattrs2, mattrs3,
            battrs12, battrs13, battrs23,
            wattrs
        );
    }
};


// ============================================================================
// close_pair == 0 : close pair is (1, 2), other is 3
// ============================================================================

template <MESH_TYPE OTHER_MESH_TYPE>
struct Count3Close12Op {
    FLOAT *local_counts;

    FLOAT *position1;
    FLOAT *sposition1;
    FLOAT *value1;

    FLOAT local_frame[3][NDIM];

    Mesh mesh1;
    Mesh mesh2;
    Mesh mesh3;

    MeshAttrs mattrs1;
    MeshAttrs mattrs2;
    MeshAttrs mattrs3;

    SelectionAttrs sattrs12;
    SelectionAttrs sattrs13;
    SelectionAttrs sattrs23;

    SelectionAttrs veto12;
    SelectionAttrs veto13;
    SelectionAttrs veto23;

    BinAttrs battrs12;
    BinAttrs battrs13;
    BinAttrs battrs23;
    WeightAttrs wattrs;

    __device__ inline void operator()(
        size_t i2,
        FLOAT *position2,
        FLOAT *sposition2,
        FLOAT *value2)
    {
        (void)i2;

        if (!is_selected_pair(
                sposition1, sposition2,
                position1, position2,
                sattrs12,
                mattrs2)) return;

        if (veto12.ndim && is_selected_pair(
                sposition1, sposition2,
                position1, position2,
                veto12,
                mattrs2)) return;

        Count3EmitOp op{
            local_counts,
            position1, sposition1, value1,
            position2, sposition2, value2,
            {
                {local_frame[0][0], local_frame[0][1], local_frame[0][2]},
                {local_frame[1][0], local_frame[1][1], local_frame[1][2]},
                {local_frame[2][0], local_frame[2][1], local_frame[2][2]}
            },
            mesh1, mesh2, mesh3,
            mattrs1, mattrs2, mattrs3,
            sattrs12, sattrs13, sattrs23,
            veto12, veto13, veto23,
            battrs12, battrs13, battrs23,
            wattrs
        };

        for_each_candidate<OTHER_MESH_TYPE>(
            position1, sposition1,
            mesh3, mattrs3,
            op
        );
    }
};


// ============================================================================
// close_pair == 1 : close pair is (1, 3), other is 2
// ============================================================================

struct Count3EmitWithFixed3Op {
    FLOAT *local_counts;

    FLOAT *position1;
    FLOAT *sposition1;
    FLOAT *value1;

    FLOAT *position3;
    FLOAT *sposition3;
    FLOAT *value3;

    FLOAT local_frame[3][NDIM];

    Mesh mesh1;
    Mesh mesh2;
    Mesh mesh3;

    MeshAttrs mattrs1;
    MeshAttrs mattrs2;
    MeshAttrs mattrs3;

    SelectionAttrs sattrs12;
    SelectionAttrs sattrs13;
    SelectionAttrs sattrs23;

    SelectionAttrs veto12;
    SelectionAttrs veto13;
    SelectionAttrs veto23;

    BinAttrs battrs12;
    BinAttrs battrs13;
    BinAttrs battrs23;
    WeightAttrs wattrs;

    __device__ inline void operator()(
        size_t i2,
        FLOAT *position2,
        FLOAT *sposition2,
        FLOAT *value2)
    {
        (void)i2;

        if (!is_selected_pair(
                sposition1, sposition2,
                position1, position2,
                sattrs12,
                mattrs2)) return;

        if (!is_selected_pair(
                sposition2, sposition3,
                position2, position3,
                sattrs23,
                mattrs3)) return;

        if (veto12.ndim && is_selected_pair(
                sposition1, sposition2,
                position1, position2,
                veto12,
                mattrs2)) return;

        if (veto13.ndim && is_selected_pair(
                sposition1, sposition3,
                position1, position3,
                veto13,
                mattrs3)) return;

        if (veto23.ndim && is_selected_pair(
                sposition2, sposition3,
                position2, position3,
                veto23,
                mattrs3)) return;

        if (device_nearer && !is_nearer(position1, position3, position2, mattrs2, mattrs3)) return;

        add_weight3(
            local_counts,
            local_frame,
            sposition1, sposition2, sposition3,
            position1, position2, position3,
            value1, value2, value3,
            mesh1.index_value, mesh2.index_value, mesh3.index_value,
            mattrs1, mattrs2, mattrs3,
            battrs12, battrs13, battrs23,
            wattrs
        );
    }
};


template <MESH_TYPE OTHER_MESH_TYPE>
struct Count3Close13Op {
    FLOAT *local_counts;

    FLOAT *position1;
    FLOAT *sposition1;
    FLOAT *value1;

    FLOAT local_frame[3][NDIM];

    Mesh mesh1;
    Mesh mesh2;
    Mesh mesh3;

    MeshAttrs mattrs1;
    MeshAttrs mattrs2;
    MeshAttrs mattrs3;

    SelectionAttrs sattrs12;
    SelectionAttrs sattrs13;
    SelectionAttrs sattrs23;

    SelectionAttrs veto12;
    SelectionAttrs veto13;
    SelectionAttrs veto23;

    BinAttrs battrs12;
    BinAttrs battrs13;
    BinAttrs battrs23;
    WeightAttrs wattrs;

    __device__ inline void operator()(
        size_t i3,
        FLOAT *position3,
        FLOAT *sposition3,
        FLOAT *value3)
    {
        (void)i3;

        if (!is_selected_pair(
                sposition1, sposition3,
                position1, position3,
                sattrs13,
                mattrs3)) return;

        if (veto13.ndim && is_selected_pair(
                sposition1, sposition3,
                position1, position3,
                veto13,
                mattrs3)) return;

        Count3EmitWithFixed3Op op{
            local_counts,
            position1, sposition1, value1,
            position3, sposition3, value3,
            {
                {local_frame[0][0], local_frame[0][1], local_frame[0][2]},
                {local_frame[1][0], local_frame[1][1], local_frame[1][2]},
                {local_frame[2][0], local_frame[2][1], local_frame[2][2]}
            },
            mesh1, mesh2, mesh3,
            mattrs1, mattrs2, mattrs3,
            sattrs12, sattrs13, sattrs23,
            veto12, veto13, veto23,
            battrs12, battrs13, battrs23,
            wattrs
        };

        for_each_candidate<OTHER_MESH_TYPE>(
            position1, sposition1,
            mesh2, mattrs2,
            op
        );
    }
};


// ============================================================================
// close_pair == 2 : close pair is (2, 3), other / LOS particle is 1
// ============================================================================

struct Count3EmitWithFixed23Op {
    FLOAT *local_counts;

    FLOAT *position2;
    FLOAT *sposition2;
    FLOAT *value2;

    FLOAT *position3;
    FLOAT *sposition3;
    FLOAT *value3;

    Mesh mesh1;
    Mesh mesh2;
    Mesh mesh3;

    MeshAttrs mattrs1;
    MeshAttrs mattrs2;
    MeshAttrs mattrs3;

    SelectionAttrs sattrs12;
    SelectionAttrs sattrs13;
    SelectionAttrs sattrs23;

    SelectionAttrs veto12;
    SelectionAttrs veto13;
    SelectionAttrs veto23;

    BinAttrs battrs12;
    BinAttrs battrs13;
    BinAttrs battrs23;
    WeightAttrs wattrs;

    __device__ inline void operator()(
        size_t i1,
        FLOAT *position1,
        FLOAT *sposition1,
        FLOAT *value1)
    {
        (void)i1;

        if (!is_selected_pair(
                sposition1, sposition2,
                position1, position2,
                sattrs12,
                mattrs2)) return;

        if (!is_selected_pair(
                sposition1, sposition3,
                position1, position3,
                sattrs13,
                mattrs3)) return;

        if (veto12.ndim && is_selected_pair(
                sposition1, sposition2,
                position1, position2,
                veto12,
                mattrs2)) return;

        if (veto13.ndim && is_selected_pair(
                sposition1, sposition3,
                position1, position3,
                veto13,
                mattrs3)) return;

        if (veto23.ndim && is_selected_pair(
                sposition2, sposition3,
                position2, position3,
                veto23,
                mattrs3)) return;

        if (device_nearer && !is_nearer(position2, position3, position1, mattrs2, mattrs3)) return;

        FLOAT local_frame[3][NDIM];
        build_los_frame(sposition1, get_count3_los(battrs12, battrs13), local_frame);

        add_weight3(
            local_counts,
            local_frame,
            sposition1, sposition2, sposition3,
            position1, position2, position3,
            value1, value2, value3,
            mesh1.index_value, mesh2.index_value, mesh3.index_value,
            mattrs1, mattrs2, mattrs3,
            battrs12, battrs13, battrs23,
            wattrs
        );
    }
};


template <MESH_TYPE OTHER_MESH_TYPE>
struct Count3Close23From2Op {
    FLOAT *local_counts;

    FLOAT *position2;
    FLOAT *sposition2;
    FLOAT *value2;

    Mesh mesh1;
    Mesh mesh2;
    Mesh mesh3;

    MeshAttrs mattrs1;
    MeshAttrs mattrs2;
    MeshAttrs mattrs3;

    SelectionAttrs sattrs12;
    SelectionAttrs sattrs13;
    SelectionAttrs sattrs23;

    SelectionAttrs veto12;
    SelectionAttrs veto13;
    SelectionAttrs veto23;

    BinAttrs battrs12;
    BinAttrs battrs13;
    BinAttrs battrs23;
    WeightAttrs wattrs;

    __device__ inline void operator()(
        size_t i3,
        FLOAT *position3,
        FLOAT *sposition3,
        FLOAT *value3)
    {
        (void)i3;

        if (!is_selected_pair(
                sposition2, sposition3,
                position2, position3,
                sattrs23,
                mattrs3)) return;

        if (veto23.ndim && is_selected_pair(
                sposition2, sposition3,
                position2, position3,
                veto23,
                mattrs3)) return;

        Count3EmitWithFixed23Op op{
            local_counts,
            position2, sposition2, value2,
            position3, sposition3, value3,
            mesh1, mesh2, mesh3,
            mattrs1, mattrs2, mattrs3,
            sattrs12, sattrs13, sattrs23,
            veto12, veto13, veto23,
            battrs12, battrs13, battrs23,
            wattrs
        };

        for_each_candidate<OTHER_MESH_TYPE>(
            position2, sposition2,
            mesh1, mattrs1,
            op
        );
    }
};


// ============================================================================
// Kernel
// ============================================================================

// CLOSE_MESH_TYPE is the mesh the close pair is searched on (mesh2 for close
// pair (1, 2), mesh3 for (1, 3) and (2, 3)); OTHER_MESH_TYPE is the remaining
// leg. Both used to be fixed -- the close pair was assumed angular, and a
// cartesian one exited the process -- so a close-triplet count with no theta
// selection anywhere could not run at all.
template <MESH_TYPE CLOSE_MESH_TYPE, MESH_TYPE OTHER_MESH_TYPE>
__global__ void count3close_kernel(
    FLOAT *block_counts,
    size_t csize,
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
    WeightAttrs wattrs,
    CLOSE_PAIR close_pair)
{
    size_t tid = threadIdx.x;
    FLOAT *local_counts = &block_counts[blockIdx.x * csize];

    for (size_t i = tid; i < csize; i += blockDim.x) {
        local_counts[i] = 0;
    }
    __syncthreads();

    size_t gid = blockIdx.x * blockDim.x + tid;
    size_t stride = gridDim.x * blockDim.x;

    if (close_pair == CLOSE_PAIR_12 || close_pair == CLOSE_PAIR_13) {
        for (size_t i1 = gid; i1 < mesh1.total_nparticles; i1 += stride) {
            FLOAT *position1  = &(mesh1.positions[NDIM * i1]);
            FLOAT *sposition1 = &(mesh1.spositions[NDIM * i1]);
            FLOAT *value1     = &(mesh1.values[mesh1.index_value.size * i1]);

            FLOAT local_frame[3][NDIM];
            build_los_frame(sposition1, get_count3_los(battrs12, battrs13), local_frame);

            if (close_pair == CLOSE_PAIR_12) {
                Count3Close12Op<OTHER_MESH_TYPE> op{
                    local_counts,
                    position1, sposition1, value1,
                    {
                        {local_frame[0][0], local_frame[0][1], local_frame[0][2]},
                        {local_frame[1][0], local_frame[1][1], local_frame[1][2]},
                        {local_frame[2][0], local_frame[2][1], local_frame[2][2]}
                    },
                    mesh1, mesh2, mesh3,
                    mattrs1, mattrs2, mattrs3,
                    sattrs12, sattrs13, sattrs23,
                    veto12, veto13, veto23,
                    battrs12, battrs13, battrs23,
                    wattrs
                };

                for_each_candidate<CLOSE_MESH_TYPE>(
                    position1, sposition1,
                    mesh2, mattrs2,
                    op
                );
            }
            else {
                Count3Close13Op<OTHER_MESH_TYPE> op{
                    local_counts,
                    position1, sposition1, value1,
                    {
                        {local_frame[0][0], local_frame[0][1], local_frame[0][2]},
                        {local_frame[1][0], local_frame[1][1], local_frame[1][2]},
                        {local_frame[2][0], local_frame[2][1], local_frame[2][2]}
                    },
                    mesh1, mesh2, mesh3,
                    mattrs1, mattrs2, mattrs3,
                    sattrs12, sattrs13, sattrs23,
                    veto12, veto13, veto23,
                    battrs12, battrs13, battrs23,
                    wattrs
                };

                for_each_candidate<CLOSE_MESH_TYPE>(
                    position1, sposition1,
                    mesh3, mattrs3,
                    op
                );
            }
        }
    }
    else if (close_pair == CLOSE_PAIR_23) {
        for (size_t i2 = gid; i2 < mesh2.total_nparticles; i2 += stride) {
            FLOAT *position2  = &(mesh2.positions[NDIM * i2]);
            FLOAT *sposition2 = &(mesh2.spositions[NDIM * i2]);
            FLOAT *value2     = &(mesh2.values[mesh2.index_value.size * i2]);

            Count3Close23From2Op<OTHER_MESH_TYPE> op{
                local_counts,
                position2, sposition2, value2,
                mesh1, mesh2, mesh3,
                mattrs1, mattrs2, mattrs3,
                sattrs12, sattrs13, sattrs23,
                veto12, veto13, veto23,
                battrs12, battrs13, battrs23,
                wattrs
            };

            for_each_candidate<CLOSE_MESH_TYPE>(
                position2, sposition2,
                mesh3, mattrs3,
                op
            );
        }
    }
}


// ============================================================================
// Compact host launch
// ============================================================================

#define LAUNCH_COUNT3_CLOSE_KERNEL(CLOSE_MESH_TYPE, OTHER_MESH_TYPE)              \
    count3close_kernel<CLOSE_MESH_TYPE, OTHER_MESH_TYPE>                         \
        <<<nblocks, nthreads_per_block, 0, stream>>>(                             \
        block_counts,                                                            \
        csize,                                                                   \
        mesh1, mesh2, mesh3,                                                     \
        mattrs1, mattrs2, mattrs3,                                               \
        sattrs12, sattrs13, sattrs23,                                            \
        veto12, veto13, veto23,                                                  \
        device_battrs12, device_battrs13, device_battrs23,                       \
        device_wattrs,                                                           \
        close_pair                                                               \
    )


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

    // The mesh the close pair is searched on, and the one the remaining leg
    // is searched on. Each is now a template parameter, so either may be
    // cartesian; the close pair used to have to be angular, and was not
    // declined but exited the process.
    const MeshAttrs *close_mattrs = nullptr;
    const MeshAttrs *other_mattrs = nullptr;

    if (close_pair == CLOSE_PAIR_12) {
        close_mattrs = &mattrs2;
        other_mattrs = &mattrs3;
    }
    else if (close_pair == CLOSE_PAIR_13) {
        close_mattrs = &mattrs3;
        other_mattrs = &mattrs2;
    }
    else {
        close_mattrs = &mattrs3;
        other_mattrs = &mattrs1;
    }

    Count3PoleLayout layout = make_count3_pole_layout(
        battrs12, battrs13, battrs23, attrs.ells);
    size_t csize = layout.csize;

    BinAttrs device_battrs12 = battrs12;
    BinAttrs device_battrs13 = battrs13;
    BinAttrs device_battrs23 = battrs23;

    copy_bin_attrs_to_device(&device_battrs12, &battrs12, buffer);
    copy_bin_attrs_to_device(&device_battrs13, &battrs13, buffer);
    copy_bin_attrs_to_device(&device_battrs23, &battrs23, buffer);

    WeightAttrs device_wattrs = wattrs;
    copy_weight_attrs_to_device(&device_wattrs, &wattrs, buffer);

    int nblocks, nthreads_per_block;
    CONFIGURE_KERNEL_LAUNCH((count3close_kernel<MESH_ANGULAR, MESH_ANGULAR>), nblocks, nthreads_per_block, buffer);

    FLOAT *block_counts = (FLOAT *) my_device_malloc(
        nblocks * csize * sizeof(FLOAT), buffer);

    CUDA_CHECK(cudaMemsetAsync(counts, 0, csize * sizeof(FLOAT), stream));
    CUDA_CHECK(cudaMemcpyToSymbol(device_layout, &layout, sizeof(Count3PoleLayout)));
    const int nearer = attrs.nearer ? 1 : 0;
    CUDA_CHECK(cudaMemcpyToSymbol(device_nearer, &nearer, sizeof(int)));

    // Four instantiations: each leg's mesh is cartesian or angular.
    if (close_mattrs->type == MESH_ANGULAR) {
        if (other_mattrs->type == MESH_ANGULAR) {
            LAUNCH_COUNT3_CLOSE_KERNEL(MESH_ANGULAR, MESH_ANGULAR);
        }
        else {
            LAUNCH_COUNT3_CLOSE_KERNEL(MESH_ANGULAR, MESH_CARTESIAN);
        }
    }
    else {
        if (other_mattrs->type == MESH_ANGULAR) {
            LAUNCH_COUNT3_CLOSE_KERNEL(MESH_CARTESIAN, MESH_ANGULAR);
        }
        else {
            LAUNCH_COUNT3_CLOSE_KERNEL(MESH_CARTESIAN, MESH_CARTESIAN);
        }
    }

    CUDA_CHECK(cudaGetLastError());

    reduce_add_kernel<<<nblocks, nthreads_per_block, 0, stream>>>(block_counts, nblocks, counts, csize);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    my_device_free(block_counts, buffer);

    free_device_bin_attrs(&device_battrs12, buffer);
    free_device_bin_attrs(&device_battrs13, buffer);
    free_device_bin_attrs(&device_battrs23, buffer);

    free_device_weight_attrs(&device_wattrs, buffer);
}

#undef LAUNCH_COUNT3_CLOSE_KERNEL