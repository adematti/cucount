#ifndef _CUCOUNT_CUCOUNT_
#define _CUCOUNT_CUCOUNT_

#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "common.h"
#include "count3close.h"
#include "attrs.h"
#include "layout.h"
#include "validate.h"

namespace py = pybind11;



// The triplet output layout (Count3Layout, get_count3_layout) lives in the
// shared include/layout.h, alongside count2's: one definition per layout, so
// the two backends cannot present their results differently.



// The CUDA kernels' name for a close pair, from its code 12, 13 or 23
// (close_pair_code in attrs.h).
inline CLOSE_PAIR close_pair_enum(int code)
{
    if (code == 13) return CLOSE_PAIR_13;
    if (code == 23) return CLOSE_PAIR_23;
    return CLOSE_PAIR_12;
}

#endif