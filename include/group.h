#pragma once

// The grouping of particles in cells, for the counts that take groups of
// particles in place of the particles, on CPU threads. That of the CUDA
// backend, cuda/src/group.cu, returns the same groups.

#include <cstddef>
#include <memory>

#include "cells.h"


// The groups: positions of shape (size, NDIM), and values laid out as those of the particles.
struct Groups {
    size_t size = 0;
    std::unique_ptr<FLOAT[]> positions, values;
};


// Group the particles of the same cell, split label and sign of the weight.
// Each group has the position and values of one of its particles, drawn in
// proportion to its weight, but the total weight and the weighted mean of the
// spin components, carried to that position. The number of threads does not
// change the result.
Groups group_particles(const Particles& particles, const CellAttrs& attrs, int nthreads);
