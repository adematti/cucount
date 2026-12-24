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

// The CUDA kernels' name for a close pair, from its code 12, 13 or 23
// (close_pair_code in attrs.h).
inline CLOSE_PAIR close_pair_enum(int code)
{
    if (code == 13) return CLOSE_PAIR_13;
    if (code == 23) return CLOSE_PAIR_23;
    return CLOSE_PAIR_12;
}

// One mesh per catalogue, catalogue i with mattrs[i], into meshes, whose other
// entries up to MAX_NMESH stay empty.
inline void set_meshes(const Particles* particles, const MeshAttrs* mattrs, const size_t ncatalogues,
                       Mesh* meshes, DeviceMemoryBuffer* membuffer, cudaStream_t stream)
{
    for (size_t imesh = 0; imesh < MAX_NMESH; imesh++) meshes[imesh] = Mesh{};
    for (size_t icatalogue = 0; icatalogue < ncatalogues; icatalogue++) {
        // set_mesh builds every catalogue of its list with one mesh attrs.
        Particles list_particles[MAX_NMESH] = {};
        Mesh list_mesh[MAX_NMESH] = {};
        list_particles[0] = particles[icatalogue];
        set_mesh(list_particles, list_mesh, mattrs[icatalogue], membuffer, stream);
        meshes[icatalogue] = list_mesh[0];
    }
}

#endif
