#ifndef _CUCOUNT_COUNT3CLOSE_
#define _CUCOUNT_COUNT3CLOSE_

#include "count3.h"


namespace cucount {
namespace cuda {

typedef enum {
    CLOSE_PAIR_12,
    CLOSE_PAIR_13,
    CLOSE_PAIR_23
} CLOSE_PAIR;

// The kernels' name for a close pair, from its code 12, 13 or 23
// (close_pair_code in attrs.h).
inline CLOSE_PAIR close_pair_enum(int code)
{
    if (code == 13) return CLOSE_PAIR_13;
    if (code == 23) return CLOSE_PAIR_23;
    return CLOSE_PAIR_12;
}

void count3close(const Count3Args& args);

// The device memory (bytes) count3close takes from a buffer of at most nblocks blocks, beyond the meshes.
size_t count3close_scratch_size(const Count3Attrs &attrs, size_t nblocks);

}  // namespace cuda
}  // namespace cucount

#endif
