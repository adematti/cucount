#pragma once

// The grouping of particles in cells, for the counts that take groups of
// particles in place of the particles, on either backend.

#include <cstddef>
#include <cstdint>
#include <memory>

#include "common.h"


struct CellAttrs {
    bool angular;          // cells on the sky, else cubic cells in space
    FLOAT cellsize;        // side of the cells, in degrees on the sky
    FLOAT boxsize[NDIM];   // size of the periodic box, 0 if not periodic
    int spin;              // spin of the spin components of the particles
    uint64_t seed;         // of the draw of one particle per group
};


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
