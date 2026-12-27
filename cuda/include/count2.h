#ifndef _CUCOUNT_COUNT2_
#define _CUCOUNT_COUNT2_

#include "device.h"
#include "cmath.h"
#include "mesh_math.h"
#include "layout.h"
#include "args.h"


namespace cucount {
namespace cuda {

// What count2 needs: the shared request bundle, plus what this backend runs
// it with, as the CPU Count2Args: the meshes of the two catalogues, already on
// the device, the buffer its device memory comes from and its stream.
struct Count2Args {
    Mesh mesh1;
    Mesh mesh2;
    Count2Attrs attrs;
    DeviceMemoryBuffer* buffer = nullptr;
    cudaStream_t stream = nullptr;
    // The device histogram of the layout get_count2_layout describes, which count2 zeroes first.
    FLOAT* out = nullptr;
};

void count2(const Count2Args& args);

// The device memory (bytes) count2 takes from a buffer of at most nblocks blocks, beyond the meshes.
size_t count2_scratch_size(const Count2Attrs &attrs, const IndexValue &index_value1, const IndexValue &index_value2,
                           size_t nblocks);


// Adds the per-block histograms block_counts (nblocks x csize) to counts.
// Defined in count2.cu, launched by count2 and count3close.
__global__ void reduce_add_kernel(
    const FLOAT *block_counts,
    size_t nblocks,
    FLOAT *counts,
    size_t csize);


// Device helpers of the count2, count3 and count3close kernels: the walk over
// the mesh cells within reach of a particle. They are defined in this header
// so that each kernel file inlines its own copy: a call into another file
// would need relocatable device code, which cannot be inlined. The cell
// windows, their walk and the pair geometry are those of the CPU backend too
// (include/mesh_math.h).
using cucount::meshmath::difference;
using cucount::meshmath::is_selected_pair;
using cucount::meshmath::CellWindow;
using cucount::meshmath::get_cell_window;
using cucount::meshmath::get_window_cell;
using cucount::meshmath::for_each_window_cell;
using cucount::meshmath::mesh_position;
using cucount::meshmath::mesh_sposition;
using cucount::meshmath::mesh_value;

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
                mesh_position(target_mesh, iparticle),
                mesh_sposition(target_mesh, iparticle),
                mesh_value(target_mesh, iparticle)
            );
        }
    });
}

}  // namespace cuda
}  // namespace cucount

#endif
