// The cells that group particles, shared by the groupings of the CPU
// (src/group.cpp) and of the GPU (cuda/src/group.cu): the key of the cell of a
// particle, and the particle that stands for those of a cell. Both backends
// sort the particles by key then index, so that they return the same groups, in
// the same order.

#pragma once

#include <math.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "cmath.h"


struct CellAttrs {
    bool angular;          // cells on the sky, else cubic cells in space
    FLOAT cellsize;        // side of the cells, in degrees on the sky
    FLOAT boxsize[NDIM];   // size of the periodic box, 0 if not periodic
    int spin;              // spin of the spin components of the particles
    uint64_t seed;         // of the draw of one particle per group
};


namespace cucount {
namespace cells {

// The extent of particles, in space and in split labels.
struct Extent {
    FLOAT min[NDIM], max[NDIM];
    int64_t split_min, split_max;
};

// The cells of a catalog: along each index, the first one and their number.
struct Cells {
    CellAttrs attrs;
    bool periodic;
    FLOAT origin[NDIM], shape[NDIM];
    int64_t split_origin;
};


// The extent of no particles, to start from.
inline Extent get_empty_extent() {
    Extent extent;
    for (size_t axis = 0; axis < NDIM; axis++) {
        extent.min[axis] = std::numeric_limits<FLOAT>::infinity();
        extent.max[axis] = -std::numeric_limits<FLOAT>::infinity();
    }
    extent.split_min = std::numeric_limits<int64_t>::max();
    extent.split_max = std::numeric_limits<int64_t>::min();
    return extent;
}


CUCOUNT_HOST_DEVICE inline Extent merge_extents(const Extent& extent1, const Extent& extent2) {
    Extent extent = extent1;
    for (size_t axis = 0; axis < NDIM; axis++) {
        if (extent2.min[axis] < extent.min[axis]) extent.min[axis] = extent2.min[axis];
        if (extent2.max[axis] > extent.max[axis]) extent.max[axis] = extent2.max[axis];
    }
    if (extent2.split_min < extent.split_min) extent.split_min = extent2.split_min;
    if (extent2.split_max > extent.split_max) extent.split_max = extent2.split_max;
    return extent;
}


CUCOUNT_HOST_DEVICE inline const FLOAT* get_values(const Particles& particles, size_t index) {
    return particles.values + index * particles.index_value.size;
}


CUCOUNT_HOST_DEVICE inline FLOAT get_weight(const Particles& particles, size_t index) {
    return get_values(particles, index)[particles.index_value.start_individual_weight];
}


// The split label of a particle, 0 without split labels.
CUCOUNT_HOST_DEVICE inline int64_t get_split(const Particles& particles, size_t index) {
    int64_t split = 0;
    // The labels are integers, stored among the values bit for bit
    if (particles.index_value.size_split) memcpy(&split, get_values(particles, index) + particles.index_value.start_split, sizeof(split));
    return split;
}


CUCOUNT_HOST_DEVICE inline Extent get_extent(const Particles& particles, size_t index) {
    Extent extent;
    for (size_t axis = 0; axis < NDIM; axis++) extent.min[axis] = extent.max[axis] = particles.positions[index * NDIM + axis];
    extent.split_min = extent.split_max = get_split(particles, index);
    return extent;
}


// The number of cells of at most cellsize along size, a power of 2: the cells of a
// smaller cellsize then divide those of a larger one.
inline FLOAT get_ncells(FLOAT size, FLOAT cellsize) {
    return std::exp2(std::max(std::ceil(std::log2(size / cellsize)), FLOAT(0)));
}


// Throws std::invalid_argument for settings or values that cannot be grouped.
inline void validate_cells(const CellAttrs& attrs, const IndexValue& index_value) {
    if (!(attrs.cellsize > 0)) throw std::invalid_argument("the size of the cells must be positive");
    if (index_value.size_spin > 0 && index_value.size_spin != 2) throw std::invalid_argument("spin values must have 2 components");
    if (index_value.size_individual_weight != 1) throw std::invalid_argument("particles must have an individual weight");
}


// The cells for particles of a given extent, that of the particles of nonzero weight.
inline Cells get_cells(const CellAttrs& attrs, const Extent& extent) {
    Cells cells;
    cells.attrs = attrs;
    cells.periodic = !attrs.angular && attrs.boxsize[0] > 0;
    for (size_t axis = 0; axis < NDIM; axis++) {
        cells.origin[axis] = 0;
        if (attrs.angular) cells.shape[axis] = axis == 0 ? 6 : get_ncells(90, attrs.cellsize);
        else if (cells.periodic) cells.shape[axis] = get_ncells(attrs.boxsize[axis], attrs.cellsize);
        else {
            cells.origin[axis] = std::floor(extent.min[axis] / attrs.cellsize);
            cells.shape[axis] = std::max(std::floor(extent.max[axis] / attrs.cellsize) - cells.origin[axis] + 1, FLOAT(1));
        }
    }
    cells.split_origin = extent.split_min;
    const FLOAT split_shape = std::max(static_cast<FLOAT>(extent.split_max) - extent.split_min + 1, FLOAT(1));
    // The integer that numbers the cells, split labels and signs of the weight
    if (!(2 * split_shape * cells.shape[0] * cells.shape[1] * cells.shape[2] < std::exp2(63)))
        throw std::invalid_argument("too many cells to number them: increase their size, or check that the positions are finite");
    return cells;
}


CUCOUNT_HOST_DEVICE inline void normalize(const FLOAT* position, FLOAT* direction) {
    const FLOAT norm = sqrt(position[0] * position[0] + position[1] * position[1] + position[2] * position[2]);
    for (size_t axis = 0; axis < NDIM; axis++) direction[axis] = position[axis] / norm;
}


// The cell of a direction: the face of the cube around the sphere it goes through, and its cell among the
// ncells x ncells of the face, of equal angles along each axis.
CUCOUNT_HOST_DEVICE inline void get_angular_cell(const FLOAT* direction, FLOAT ncells, FLOAT* cell) {
    size_t axis = 0;
    for (size_t other = 1; other < NDIM; other++) {
        if (fabs(direction[other]) > fabs(direction[axis])) axis = other;
    }
    cell[0] = 2 * axis + (direction[axis] < 0);
    for (size_t shift = 1; shift < NDIM; shift++) {
        const FLOAT angle = atan(direction[(axis + shift) % NDIM] / fabs(direction[axis]));
        cell[shift] = fmin(fmax(floor((0.5 + angle * (2. / M_PI)) * ncells), 0.), ncells - 1);
    }
}


// The key of the group of a particle of nonzero weight: one integer per cell, split label and sign of the weight.
CUCOUNT_HOST_DEVICE inline uint64_t get_key(const Particles& particles, size_t index, const Cells& cells) {
    const CellAttrs& attrs = cells.attrs;
    const FLOAT* position = particles.positions + index * NDIM;
    FLOAT cell[NDIM];
    if (attrs.angular) {
        FLOAT direction[NDIM];
        normalize(position, direction);
        get_angular_cell(direction, cells.shape[1], cell);
    }
    else for (size_t axis = 0; axis < NDIM; axis++) {
        if (cells.periodic) {
            const FLOAT wrapped = position[axis] - attrs.boxsize[axis] * floor(position[axis] / attrs.boxsize[axis]);
            cell[axis] = fmin(floor(wrapped / attrs.boxsize[axis] * cells.shape[axis]), cells.shape[axis] - 1);
        }
        else cell[axis] = floor(position[axis] / attrs.cellsize) - cells.origin[axis];
    }
    uint64_t key = static_cast<uint64_t>(get_split(particles, index) - cells.split_origin);
    for (size_t axis = 0; axis < NDIM; axis++) key = key * static_cast<uint64_t>(cells.shape[axis]) + static_cast<uint64_t>(cell[axis]);
    key = 2 * key + (get_weight(particles, index) < 0);
    // Multiplied by an odd number, different keys remain different, and their first bits are evenly distributed
    return key * 0x9E3779B97F4A7C15ull;
}


// A hash of 64 bits, that of splitmix64.
CUCOUNT_HOST_DEVICE inline uint64_t get_hash(uint64_t value) {
    value += 0x9E3779B97F4A7C15ull;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}


// The unit vectors towards the east and the north at a direction.
CUCOUNT_HOST_DEVICE inline void get_basis(const FLOAT* direction, FLOAT* east, FLOAT* north) {
    const FLOAT norm = hypot(direction[0], direction[1]);
    const FLOAT cos_ra = norm > 0 ? direction[0] / norm : 1, sin_ra = norm > 0 ? direction[1] / norm : 0;
    east[0] = -sin_ra; east[1] = cos_ra; east[2] = 0;
    north[0] = -direction[2] * cos_ra; north[1] = -direction[2] * sin_ra; north[2] = norm;
}


// Add weight times the spin components of a particle, carried to the direction of its group along the great circle that joins them.
CUCOUNT_HOST_DEVICE inline void add_carried_spin(const FLOAT* direction, const FLOAT* components, FLOAT weight, int spin,
                                                 const FLOAT* group_direction, const FLOAT* group_east, const FLOAT* group_north, FLOAT* sum) {
    using cucount::pairmath::dot3;
    FLOAT east[NDIM], north[NDIM];
    get_basis(direction, east, north);
    const FLOAT factor = dot3(east, group_direction) / (1 + dot3(direction, group_direction));
    for (size_t axis = 0; axis < NDIM; axis++) east[axis] -= factor * (direction[axis] + group_direction[axis]);
    // The angle of the carried east from that of the group, by which the position angles, from north through east, decrease
    const FLOAT angle = spin * atan2(dot3(east, group_north), dot3(east, group_east));
    const FLOAT cos_angle = cos(angle), sin_angle = sin(angle);
    sum[0] += weight * (components[0] * cos_angle + components[1] * sin_angle);
    sum[1] += weight * (components[1] * cos_angle - components[0] * sin_angle);
}


// Set the position and values of the group of the particles indices[0] to indices[size - 1], of the same key: those of one
// of them, drawn in proportion to its weight, but the total weight and the weighted mean of the spin components, carried
// to that position.
template <typename Indices>
CUCOUNT_HOST_DEVICE inline void set_group(const Particles& particles, const Indices& indices, size_t size, uint64_t key, const Cells& cells,
                                          FLOAT* group_position, FLOAT* group_values) {
    const IndexValue& index_value = particles.index_value;
    FLOAT sum_weight = 0;
    for (size_t i = 0; i < size; i++) sum_weight += get_weight(particles, indices[i]);
    // A number in [0, 1) for this group: the cells of another size draw independently
    const uint64_t hash = get_hash(get_hash(get_hash(key) + static_cast<uint64_t>(cells.shape[1])) + cells.attrs.seed);
    const FLOAT draw = ldexp(static_cast<FLOAT>(hash >> 11), -53);
    size_t drawn = 0;
    for (FLOAT cumulative = 0; drawn + 1 < size; drawn++) {
        cumulative += get_weight(particles, indices[drawn]);
        // Of the same sign as the total
        if (fabs(cumulative) > draw * fabs(sum_weight)) break;
    }
    const FLOAT* position = particles.positions + indices[drawn] * NDIM;
    const FLOAT* values = get_values(particles, indices[drawn]);
    for (size_t axis = 0; axis < NDIM; axis++) group_position[axis] = position[axis];
    for (size_t ivalue = 0; ivalue < index_value.size; ivalue++) group_values[ivalue] = values[ivalue];
    group_values[index_value.start_individual_weight] = sum_weight;
    if (index_value.size_spin == 0) return;
    FLOAT direction[NDIM], group_direction[NDIM], group_east[NDIM], group_north[NDIM], sum_spin[2] = {0, 0};
    normalize(position, group_direction);
    get_basis(group_direction, group_east, group_north);
    for (size_t i = 0; i < size; i++) {
        normalize(particles.positions + indices[i] * NDIM, direction);
        add_carried_spin(direction, get_values(particles, indices[i]) + index_value.start_spin, get_weight(particles, indices[i]), cells.attrs.spin,
                         group_direction, group_east, group_north, sum_spin);
    }
    for (size_t i = 0; i < 2; i++) group_values[index_value.start_spin + i] = sum_spin[i] / sum_weight;
}

}  // namespace cells
}  // namespace cucount
