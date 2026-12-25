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
// The cell windows, their walk and the pair geometry are those of the CPU
// backend too (include/mesh_math.h).
using cucount::meshmath::wrap_periodic_int;
using cucount::meshmath::difference;
using cucount::meshmath::is_selected_pair;
using cucount::meshmath::CellWindow;
using cucount::meshmath::get_cell_window;
using cucount::meshmath::get_window_cell;
using cucount::meshmath::for_each_window_cell;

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


// Call op(iparticle, position, sposition, value) for each particle of
// target_mesh in the cells within reach of a centre, cell by cell in the order
// of for_each_window_cell.
template <typename Op>
__device__ inline void for_each_candidate(
    const FLOAT *center_position,
    const FLOAT *center_sposition,
    const Mesh &target_mesh,
    const MeshAttrs &target_mattrs,
    Op &op)
{
    const CellWindow window = get_cell_window(target_mattrs, center_position, center_sposition);
    for_each_window_cell(target_mattrs, window, [&](size_t icell) {
        const size_t end = target_mesh.cumnparticles[icell + 1];
        for (size_t iparticle = target_mesh.cumnparticles[icell]; iparticle < end; iparticle++) {
            op(
                iparticle,
                &(target_mesh.positions[NDIM * iparticle]),
                &(target_mesh.spositions[NDIM * iparticle]),
                &(target_mesh.values[target_mesh.index_value.size * iparticle])
            );
        }
    });
}


#endif
