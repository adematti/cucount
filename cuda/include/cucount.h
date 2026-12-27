// What the CUDA extensions share (cuda/src/bind.cu, cuda/src/ffi_bind.cu) on
// top of the kernels.

#ifndef _CUCOUNT_CUCOUNT_
#define _CUCOUNT_CUCOUNT_

#include "common.h"
#include "mesh.h"
#include "count3close.h"
#include "attrs.h"
#include "layout.h"
#include "validate.h"

namespace cucount {
namespace cuda {

// One mesh per catalogue, catalogue i with mattrs[i], into meshes, whose other
// entries up to MAX_NMESH stay empty.
inline void set_meshes(const Particles* particles, const MeshAttrs* mattrs, const size_t ncatalogues,
                       Mesh* meshes, DeviceMemoryBuffer* membuffer, cudaStream_t stream)
{
    for (size_t imesh = 0; imesh < MAX_NMESH; imesh++) meshes[imesh] = Mesh{};
    for (size_t icatalogue = 0; icatalogue < ncatalogues; icatalogue++)
        meshes[icatalogue] = set_mesh(particles[icatalogue], mattrs[icatalogue], membuffer, stream);
}

}  // namespace cuda
}  // namespace cucount

#endif
