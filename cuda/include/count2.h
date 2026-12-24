#ifndef _CUCOUNT_COUNT2_
#define _CUCOUNT_COUNT2_

#include <math.h>
#include <stdio.h>
#include <cuda.h>
#include <sm_20_atomic_functions.h>
#include "common.h"
#include "cmath.h"
#include "mesh_math.h"
#include "layout.h"
#include "args.h"


void count2(FLOAT* counts, const Mesh *list_mesh, const Count2Attrs &attrs,
    DeviceMemoryBuffer *buffer, cudaStream_t stream);


// Adds the per-block histograms block_counts (nblocks x csize) to counts.
// Defined in count2.cu, launched by count2 and count3close.
__global__ void reduce_add_kernel(
    const FLOAT *block_counts,
    size_t nblocks,
    FLOAT *counts,
    size_t csize);


// Device helpers of the count2, count3 and count3close kernels: binning and
// the walk over the mesh cells within reach of a particle. They are defined in
// this header so that each kernel file inlines its own copy: a call into
// another file would need relocatable device code, which cannot be inlined.
// The cell windows and pair geometry are those of the CPU backend too.
using cucount::meshmath::wrap_periodic_int;
using cucount::meshmath::difference;
using cucount::meshmath::is_selected_pair;
using cucount::meshmath::set_angular_bounds;
using cucount::meshmath::set_cartesian_bounds;

__device__ inline int get_bin_index(
    const BinAttrs *battrs,
    int idim,
    FLOAT value)
{
    return cucount::pairmath::get_sep_bin_index(
        value,
        battrs->array[idim],
        (int)battrs->shape[idim],
        battrs->bin[idim],
        true);
}


template <typename Op>
__device__ inline void for_each_candidate_angular(
    const FLOAT *center_sposition,
    Mesh target_mesh,
    const MeshAttrs &target_mattrs,
    Op &op)
{
    int bounds[2 * NDIM];
    set_angular_bounds(center_sposition, target_mattrs, bounds);

    for (int icth = bounds[0]; icth <= bounds[1]; icth++) {
        int icth_n = icth * (int)target_mattrs.meshsize[1];

        for (int iphi = bounds[2]; iphi <= bounds[3]; iphi++) {
            int iphi_true = wrap_periodic_int(iphi, (int)target_mattrs.meshsize[1]);
            int icell = iphi_true + icth_n;

            size_t np  = (size_t)target_mesh.nparticles[icell];
            size_t cum = target_mesh.cumnparticles[icell];

            FLOAT *positions  = &(target_mesh.positions[NDIM * cum]);
            FLOAT *spositions = &(target_mesh.spositions[NDIM * cum]);
            FLOAT *values     = &(target_mesh.values[
                target_mesh.index_value.size * cum]);

            for (size_t j = 0; j < np; j++) {
                op(
                    cum + j,
                    &(positions[NDIM * j]),
                    &(spositions[NDIM * j]),
                    &(values[target_mesh.index_value.size * j])
                );
            }
        }
    }
}


template <typename Op>
__device__ inline void for_each_candidate_cartesian(
    const FLOAT *center_position,
    Mesh target_mesh,
    const MeshAttrs &target_mattrs,
    Op &op)
{
    int bounds[2 * NDIM];
    set_cartesian_bounds(center_position, target_mattrs, bounds);

    for (int ix = bounds[0]; ix <= bounds[1]; ix++) {
        int ix_n = wrap_periodic_int(ix, (int)target_mattrs.meshsize[0])
                 * (int)target_mattrs.meshsize[2]
                 * (int)target_mattrs.meshsize[1];

        for (int iy = bounds[2]; iy <= bounds[3]; iy++) {
            int iy_n = wrap_periodic_int(iy, (int)target_mattrs.meshsize[1])
                     * (int)target_mattrs.meshsize[2];

            for (int iz = bounds[4]; iz <= bounds[5]; iz++) {
                int iz_n = wrap_periodic_int(iz, (int)target_mattrs.meshsize[2]);
                int icell = ix_n + iy_n + iz_n;

                size_t np  = (size_t)target_mesh.nparticles[icell];
                size_t cum = target_mesh.cumnparticles[icell];

                FLOAT *positions  = &(target_mesh.positions[NDIM * cum]);
                FLOAT *spositions = &(target_mesh.spositions[NDIM * cum]);
                FLOAT *values     = &(target_mesh.values[
                    target_mesh.index_value.size * cum]);

                for (size_t j = 0; j < np; j++) {
                    op(
                        cum + j,
                        &(positions[NDIM * j]),
                        &(spositions[NDIM * j]),
                        &(values[target_mesh.index_value.size * j])
                    );
                }
            }
        }
    }
}


template <MESH_TYPE TARGET_MESH_TYPE, typename Op>
__device__ inline void for_each_candidate(
    const FLOAT *center_position,
    const FLOAT *center_sposition,
    Mesh target_mesh,
    const MeshAttrs &target_mattrs,
    Op &op)
{
    if constexpr (TARGET_MESH_TYPE == MESH_ANGULAR) {
        for_each_candidate_angular(center_sposition, target_mesh, target_mattrs, op);
    } else if constexpr (TARGET_MESH_TYPE == MESH_CARTESIAN) {
        for_each_candidate_cartesian(center_position, target_mesh, target_mattrs, op);
    }
}


#endif
