#include "group.h"

#include <algorithm>
#include <cstdint>
#include <vector>

using namespace cucount::cells;


namespace {

// A particle, by the key of its group and its index in the catalog.
struct Entry {
    uint64_t key;
    size_t index;
    bool operator<(const Entry& other) const { return key < other.key || (key == other.key && index < other.index); }
};

// The indices of consecutive entries, as set_group reads them.
struct EntryIndices {
    const Entry* entries;
    size_t operator[](size_t i) const { return entries[i].index; }
};

}  // namespace


Groups group_particles(const Particles& particles, const CellAttrs& attrs, int nthreads) {
    const IndexValue& index_value = particles.index_value;
    validate_cells(attrs, index_value);
    const size_t nparticles = particles.size;
    nthreads = std::max(nthreads, 1);
    // One chunk of particles per thread
    const size_t nchunks = nthreads;
    auto get_start = [&](size_t ichunk) { return nparticles / nchunks * ichunk + std::min(ichunk, nparticles % nchunks); };

    std::vector<Extent> extents(nchunks, get_empty_extent());
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t ichunk = 0; ichunk < nchunks; ichunk++) {
        Extent extent = extents[ichunk];
        for (size_t index = get_start(ichunk); index < get_start(ichunk + 1); index++) {
            if (get_weight(particles, index) != 0) extent = merge_extents(extent, get_extent(particles, index));
        }
        extents[ichunk] = extent;
    }
    for (size_t ichunk = 1; ichunk < nchunks; ichunk++) extents[0] = merge_extents(extents[0], extents[ichunk]);
    const Cells cells = get_cells(attrs, extents[0]);

    // The particles of nonzero weight by bucket, the first bits of the key, in buckets that fit in cache
    size_t log2_nbuckets = 0;
    while (log2_nbuckets < 12 && (nparticles >> log2_nbuckets) > 16384) log2_nbuckets++;
    const size_t nbuckets = size_t(1) << log2_nbuckets;
    auto get_bucket = [&](uint64_t key) -> size_t { return log2_nbuckets ? key >> (64 - log2_nbuckets) : 0; };
    std::unique_ptr<uint64_t[]> keys(new uint64_t[nparticles]);
    std::vector<size_t> offsets(nchunks * nbuckets, 0);
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t ichunk = 0; ichunk < nchunks; ichunk++) {
        std::vector<size_t> sizes(nbuckets, 0);
        for (size_t index = get_start(ichunk); index < get_start(ichunk + 1); index++) {
            if (get_weight(particles, index) == 0) continue;
            keys[index] = get_key(particles, index, cells);
            sizes[get_bucket(keys[index])]++;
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
            if (get_weight(particles, index) != 0) entries[chunk_offsets[get_bucket(keys[index])]++] = {keys[index], index};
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
            while (stop < bucket_starts[ibucket + 1] && entries[stop].key == entries[start].key) stop++;
            set_group(particles, EntryIndices{&entries[start]}, stop - start, entries[start].key, cells,
                      &groups.positions[igroup * NDIM], &groups.values[igroup * index_value.size]);
        }
    }
    return groups;
}
