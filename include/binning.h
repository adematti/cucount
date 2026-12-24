// How the edges of a binning are spaced: the classification BinAttrs_py and
// WeightAttrs_py make (attrs.h), and the CPU count2 driver repeats for the
// small log grids attrs.h leaves BIN_CUSTOM. No pybind11 here, so that the
// CPU kernels can include it.

#ifndef _CUCOUNT_BINNING_
#define _CUCOUNT_BINNING_

#include <cmath>
#include <cstddef>

// Whether the edges increase linearly by step.
inline bool is_linear(const double* array, const size_t size, const double step) {
    for (size_t i = 1; i < size; i++) {
        const double expected_value = array[0] + i * step;
        if (std::abs(array[i] - expected_value) > 1e-6 * std::abs(step)) return false;  // scale-safe tolerance
    }
    return true;
}

// Whether the edges increase logarithmically, at a step that is not near 0.
inline bool is_log(const double* array, const size_t size) {
    if (size < 2 || array[0] <= 0.) return false;
    const double log0 = std::log(array[0]), logstep = std::log(array[1]) - log0;
    if (std::abs(logstep) < 1e-6) return false;  // near-linear grids
    for (size_t i = 1; i < size; i++) {
        if (std::abs(std::log(array[i]) - (log0 + i * logstep)) > 1e-6 * std::abs(logstep)) return false;
    }
    return true;
}

#endif  // _CUCOUNT_BINNING_
