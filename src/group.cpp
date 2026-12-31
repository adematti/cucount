#include "group.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>


namespace {

// The key of the particles of zero weight, which no group holds.
constexpr uint64_t KEY_NONE = std::numeric_limits<uint64_t>::max();

struct Entry {
    uint64_t key;
    size_t index;
    bool operator<(const Entry& other) const { return key < other.key || (key == other.key && index < other.index); }
};


// A hash of 64 bits, that of splitmix64, and a number in [0, 1) from it.
inline uint64_t get_hash(uint64_t value) {
    value += 0x9E3779B97F4A7C15ull;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

inline FLOAT get_uniform(uint64_t value) {
    return std::ldexp(static_cast<FLOAT>(get_hash(value) >> 11), -53);
}


// The number of cells of at most cellsize along size, a power of 2: the cells of a
// smaller cellsize then divide those of a larger one.
inline FLOAT get_ncells(FLOAT size, FLOAT cellsize) {
    return std::exp2(std::max(std::ceil(std::log2(size / cellsize)), FLOAT(0)));
}


inline void normalize(const FLOAT* position, FLOAT* direction) {
    const FLOAT norm = std::sqrt(position[0] * position[0] + position[1] * position[1] + position[2] * position[2]);
    for (size_t axis = 0; axis < NDIM; axis++) direction[axis] = position[axis] / norm;
}


// The cell of a direction: the face of the cube around the sphere it goes through, and its cell among the
// ncells x ncells of the face, of equal angles along each axis.
inline void get_angular_cell(const FLOAT* direction, FLOAT ncells, FLOAT* cell) {
    size_t axis = 0;
    for (size_t other = 1; other < NDIM; other++) {
        if (std::abs(direction[other]) > std::abs(direction[axis])) axis = other;
    }
    cell[0] = 2 * axis + (direction[axis] < 0);
    for (size_t shift = 1; shift < NDIM; shift++) {
        const FLOAT angle = std::atan(direction[(axis + shift) % NDIM] / std::abs(direction[axis]));
        cell[shift] = std::min(std::max(std::floor((0.5 + angle * (2. / M_PI)) * ncells), FLOAT(0)), ncells - 1);
    }
}


// The unit vectors towards the east and the north at a direction.
inline void get_basis(const FLOAT* direction, FLOAT* east, FLOAT* north) {
    const FLOAT norm = std::hypot(direction[0], direction[1]);
    const FLOAT cos_ra = norm > 0 ? direction[0] / norm : 1, sin_ra = norm > 0 ? direction[1] / norm : 0;
    east[0] = -sin_ra; east[1] = cos_ra; east[2] = 0;
    north[0] = -direction[2] * cos_ra; north[1] = -direction[2] * sin_ra; north[2] = norm;
}


inline FLOAT dot(const FLOAT* vector1, const FLOAT* vector2) {
    return vector1[0] * vector2[0] + vector1[1] * vector2[1] + vector1[2] * vector2[2];
}


// Add weight times the spin components of a particle, carried to the direction of its group along the great circle that joins them.
inline void add_carried_spin(const FLOAT* direction, const FLOAT* components, FLOAT weight, int spin,
                             const FLOAT* group_direction, const FLOAT* group_east, const FLOAT* group_north, FLOAT* sum) {
    FLOAT east[NDIM], north[NDIM];
    get_basis(direction, east, north);
    const FLOAT factor = dot(east, group_direction) / (1 + dot(direction, group_direction));
    for (size_t axis = 0; axis < NDIM; axis++) east[axis] -= factor * (direction[axis] + group_direction[axis]);
    // The angle of the carried east from that of the group, by which the position angles, from north through east, decrease
    const FLOAT angle = spin * std::atan2(dot(east, group_north), dot(east, group_east));
    const FLOAT cos_angle = std::cos(angle), sin_angle = std::sin(angle);
    sum[0] += weight * (components[0] * cos_angle + components[1] * sin_angle);
    sum[1] += weight * (components[1] * cos_angle - components[0] * sin_angle);
}

}  // namespace


Groups group_particles(const Particles& particles, const CellAttrs& attrs, int nthreads) {
    const IndexValue& index_value = particles.index_value;
    const bool with_split = index_value.size_split > 0, with_spin = index_value.size_spin > 0;
    const bool periodic = !attrs.angular && attrs.boxsize[0] > 0;
    if (!(attrs.cellsize > 0)) throw std::invalid_argument("the size of the cells must be positive");
    if (with_spin && index_value.size_spin != 2) throw std::invalid_argument("spin values must have 2 components");
    if (index_value.size_individual_weight != 1) throw std::invalid_argument("particles must have an individual weight");
    const size_t nparticles = particles.size;
    nthreads = std::max(nthreads, 1);
    // One chunk of particles per thread
    const size_t nchunks = nthreads;
    auto get_start = [&](size_t ichunk) { return nparticles / nchunks * ichunk + std::min(ichunk, nparticles % nchunks); };

    auto get_values = [&](size_t index) { return particles.values + index * index_value.size; };
    auto get_weight = [&](size_t index) { return get_values(index)[index_value.start_individual_weight]; };
    auto get_split = [&](size_t index) {
        int64_t split = 0;
        // The labels are integers, stored among the values bit for bit
        if (with_split) std::memcpy(&split, get_values(index) + index_value.start_split, sizeof(split));
        return split;
    };
    // The position in the cells: the direction on the sky, or that in the box if periodic
    auto get_position = [&](size_t index, FLOAT* position) {
        const FLOAT* input = particles.positions + index * NDIM;
        if (attrs.angular) normalize(input, position);
        else for (size_t axis = 0; axis < NDIM; axis++) {
            position[axis] = periodic ? input[axis] - attrs.boxsize[axis] * std::floor(input[axis] / attrs.boxsize[axis]) : input[axis];
        }
    };

    // The extent of the positions, if it sets the cells, and of the split labels
    std::vector<FLOAT> min(NDIM * nchunks, std::numeric_limits<FLOAT>::infinity()), max(NDIM * nchunks, -std::numeric_limits<FLOAT>::infinity());
    std::vector<int64_t> split_min(nchunks, std::numeric_limits<int64_t>::max()), split_max(nchunks, std::numeric_limits<int64_t>::min());
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t ichunk = 0; ichunk < nchunks; ichunk++) {
        FLOAT chunk_min[NDIM], chunk_max[NDIM];
        for (size_t axis = 0; axis < NDIM; axis++) { chunk_min[axis] = min[axis]; chunk_max[axis] = max[axis]; }
        for (size_t index = get_start(ichunk); index < get_start(ichunk + 1); index++) {
            const FLOAT* position = particles.positions + index * NDIM;
            if (get_weight(index) == 0) continue;
            for (size_t axis = 0; axis < NDIM; axis++) {
                chunk_min[axis] = std::min(chunk_min[axis], position[axis]);
                chunk_max[axis] = std::max(chunk_max[axis], position[axis]);
            }
            split_min[ichunk] = std::min(split_min[ichunk], get_split(index));
            split_max[ichunk] = std::max(split_max[ichunk], get_split(index));
        }
        for (size_t axis = 0; axis < NDIM; axis++) { min[ichunk * NDIM + axis] = chunk_min[axis]; max[ichunk * NDIM + axis] = chunk_max[axis]; }
    }
    // The cells along each index: the first one, and their number
    FLOAT origin[NDIM] = {0}, shape[NDIM];
    for (size_t axis = 0; axis < NDIM; axis++) {
        if (attrs.angular) shape[axis] = axis == 0 ? 6 : get_ncells(90, attrs.cellsize);
        else if (periodic) shape[axis] = get_ncells(attrs.boxsize[axis], attrs.cellsize);
        else {
            for (size_t ichunk = 1; ichunk < nchunks; ichunk++) {
                min[axis] = std::min(min[axis], min[ichunk * NDIM + axis]);
                max[axis] = std::max(max[axis], max[ichunk * NDIM + axis]);
            }
            origin[axis] = std::floor(min[axis] / attrs.cellsize);
            shape[axis] = std::max(std::floor(max[axis] / attrs.cellsize) - origin[axis] + 1, FLOAT(1));
        }
    }
    const int64_t split_origin = *std::min_element(split_min.begin(), split_min.end());
    const FLOAT split_shape = std::max(static_cast<FLOAT>(*std::max_element(split_max.begin(), split_max.end())) - split_origin + 1, FLOAT(1));
    // The integer that numbers the cells, split labels and signs of the weight
    if (nparticles && !(2 * split_shape * shape[0] * shape[1] * shape[2] < std::exp2(63)))
        throw std::invalid_argument("too many cells to number them: increase their size, or check that the positions are finite");

    auto get_key = [&](size_t index) {
        const FLOAT weight = get_weight(index);
        if (weight == 0) return KEY_NONE;
        FLOAT position[NDIM], cell[NDIM];
        get_position(index, position);
        if (attrs.angular) get_angular_cell(position, shape[1], cell);
        else for (size_t axis = 0; axis < NDIM; axis++) {
            cell[axis] = periodic ? std::min(std::floor(position[axis] / attrs.boxsize[axis] * shape[axis]), shape[axis] - 1) : std::floor(position[axis] / attrs.cellsize) - origin[axis];
        }
        uint64_t key = static_cast<uint64_t>(get_split(index) - split_origin);
        for (size_t axis = 0; axis < NDIM; axis++) key = key * static_cast<uint64_t>(shape[axis]) + static_cast<uint64_t>(cell[axis]);
        return 2 * key + (weight < 0);
    };

    // The particles by bucket, those of a group in the same one, in buckets that fit in cache
    size_t log2_nbuckets = 0;
    while (log2_nbuckets < 12 && (nparticles >> log2_nbuckets) > 16384) log2_nbuckets++;
    const size_t nbuckets = size_t(1) << log2_nbuckets;
    auto get_bucket = [&](uint64_t key) -> size_t { return log2_nbuckets ? (key * 0x9E3779B97F4A7C15ull) >> (64 - log2_nbuckets) : 0; };
    std::unique_ptr<uint64_t[]> keys(new uint64_t[nparticles]);
    std::vector<size_t> offsets(nchunks * nbuckets, 0);
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t ichunk = 0; ichunk < nchunks; ichunk++) {
        std::vector<size_t> sizes(nbuckets, 0);
        for (size_t index = get_start(ichunk); index < get_start(ichunk + 1); index++) {
            keys[index] = get_key(index);
            if (keys[index] != KEY_NONE) sizes[get_bucket(keys[index])]++;
        }
        std::copy(sizes.begin(), sizes.end(), offsets.begin() + ichunk * nbuckets);
    }
    std::vector<size_t> bucket_starts(nbuckets + 1, 0);
    size_t nentries = 0;
    for (size_t ibucket = 0; ibucket < nbuckets; ibucket++) {
        bucket_starts[ibucket] = nentries;
        for (size_t ichunk = 0; ichunk < nchunks; ichunk++) {
            const size_t size = offsets[ichunk * nbuckets + ibucket];
            offsets[ichunk * nbuckets + ibucket] = nentries;
            nentries += size;
        }
    }
    bucket_starts[nbuckets] = nentries;
    std::unique_ptr<Entry[]> entries(new Entry[nentries]);
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t ichunk = 0; ichunk < nchunks; ichunk++) {
        size_t* chunk_offsets = offsets.data() + ichunk * nbuckets;
        for (size_t index = get_start(ichunk); index < get_start(ichunk + 1); index++) {
            if (keys[index] != KEY_NONE) entries[chunk_offsets[get_bucket(keys[index])]++] = {keys[index], index};
        }
    }
    keys.reset();

    // The groups are the runs of the same key in the sorted buckets, within which the particles are in order
    std::vector<size_t> group_starts(nbuckets + 1, 0);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic)
    for (size_t ibucket = 0; ibucket < nbuckets; ibucket++) {
        std::sort(entries.get() + bucket_starts[ibucket], entries.get() + bucket_starts[ibucket + 1]);
        size_t ngroups = 0;
        for (size_t i = bucket_starts[ibucket]; i < bucket_starts[ibucket + 1]; i++) ngroups += i == bucket_starts[ibucket] || entries[i].key != entries[i - 1].key;
        group_starts[ibucket + 1] = ngroups;
    }
    for (size_t ibucket = 0; ibucket < nbuckets; ibucket++) group_starts[ibucket + 1] += group_starts[ibucket];

    Groups groups;
    groups.size = group_starts[nbuckets];
    groups.positions.reset(new FLOAT[groups.size * NDIM]);
    groups.values.reset(new FLOAT[groups.size * index_value.size]);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic)
    for (size_t ibucket = 0; ibucket < nbuckets; ibucket++) {
        size_t igroup = group_starts[ibucket];
        for (size_t start = bucket_starts[ibucket], stop = start; start < bucket_starts[ibucket + 1]; start = stop, igroup++) {
            FLOAT sum_weight = 0;
            for (; stop < bucket_starts[ibucket + 1] && entries[stop].key == entries[start].key; stop++) sum_weight += get_weight(entries[stop].index);
            // A number in [0, 1) for this group: the cells of another size draw independently
            const FLOAT draw = get_uniform(get_hash(get_hash(entries[start].key) + static_cast<uint64_t>(shape[1])) + attrs.seed);
            size_t drawn = start;
            for (FLOAT cumulative = 0; drawn + 1 < stop; drawn++) {
                cumulative += get_weight(entries[drawn].index);
                // Of the same sign as the total
                if (std::abs(cumulative) > draw * std::abs(sum_weight)) break;
            }
            const FLOAT* position = particles.positions + entries[drawn].index * NDIM;
            FLOAT* values = &groups.values[igroup * index_value.size];
            std::copy(position, position + NDIM, &groups.positions[igroup * NDIM]);
            std::copy(get_values(entries[drawn].index), get_values(entries[drawn].index) + index_value.size, values);
            values[index_value.start_individual_weight] = sum_weight;
            if (with_spin) {
                FLOAT direction[NDIM], group_direction[NDIM], group_east[NDIM], group_north[NDIM], sum_spin[2] = {0, 0};
                normalize(position, group_direction);
                get_basis(group_direction, group_east, group_north);
                for (size_t i = start; i < stop; i++) {
                    normalize(particles.positions + entries[i].index * NDIM, direction);
                    add_carried_spin(direction, get_values(entries[i].index) + index_value.start_spin, get_weight(entries[i].index), attrs.spin,
                                     group_direction, group_east, group_north, sum_spin);
                }
                for (size_t i = 0; i < 2; i++) values[index_value.start_spin + i] = sum_spin[i] / sum_weight;
            }
        }
    }
    return groups;
}
