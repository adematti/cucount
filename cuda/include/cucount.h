// What the CUDA extensions share (cuda/src/bind.cu, cuda/src/ffi_bind.cu) on
// top of the kernels.

#pragma once

#include <vector>

#include "common.h"
#include "mesh.h"
#include "count3close.h"
#include "countn.h"
#include "attrs.h"
#include "layout.h"
#include "validate.h"

namespace cucount {
namespace cuda {

// One mesh per catalogue, catalogue i with mattrs[i].
inline std::vector<Mesh> set_meshes(const Particles* particles, const MeshAttrs* mattrs, const size_t ncatalogues,
                                    DeviceMemoryBuffer* membuffer, cudaStream_t stream)
{
    std::vector<Mesh> meshes;
    for (size_t icatalogue = 0; icatalogue < ncatalogues; icatalogue++)
        meshes.push_back(set_mesh(particles[icatalogue], mattrs[icatalogue], membuffer, stream));
    return meshes;
}

}  // namespace cuda
}  // namespace cucount
