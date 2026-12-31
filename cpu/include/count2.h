// The CPU pair counts, as cuda/include/count2.h declares them: the entry point
// of both CPU bindings (cpu/src/bind.cpp and cpu/src/ffi_bind.cpp), the two
// paths it takes, and the walk over the mesh cells within reach of a particle,
// which the triplet counts take too.
//
// count2_kernel is the Highway kernel for the shapes worth a kernel of their
// own -- s, (s, mu), (s, pole) and (rp, pi) binning on a cartesian mesh, and theta
// binning on an angular one, as bins in the distance between the points on the unit sphere.
// count2_generic is the generic path serving everything else the CUDA backend
// accepts (the other combinations of the axes): a vectorised sweep
// bins and weights the pairs, and leaves those near the edge of a bin to the scalar
// code of the CUDA backend (include/weight2.h). count2 says which one a request takes.
//
// The two are compiled apart, both from cpu/src/count2.cpp (cpu/CMakeLists.txt).
// Folding the generic cases into the kernel would put runtime branches in its
// inner loop.
//
// Nothing here depends on Highway, so this header is safe to include once per
// program rather than once per SIMD target; the code compiled per target is in
// cpu/src/count2.cpp and count2-inl.h.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

// BIN_TYPE, LOS_TYPE and the rest of the shared vocabulary. Both backends
// classify a request with the same enumerators.
#include "common.h"
// The per-pair math, the shared request bundle and the pair weighting, identical
// on both backends.
#include "cmath.h"
#include "args.h"
#include "layout.h"
#include "weight2.h"
#include "mesh.h"

namespace cucount {
namespace cpu {

// ---------------------------------------------------------------------------
// The entry point
// ---------------------------------------------------------------------------

// What count2 needs: the shared request bundle, plus what this backend runs
// it with. Plain descriptors holding borrowed pointers into
// buffers the caller keeps alive for the duration of the call.
struct Count2Args {
    Particles particles1;
    Particles particles2;
    Count2Attrs attrs;

    int nthreads = 1;

    // nchannels * spattrs.size * battrs.size accumulators, channel-major, the
    // layout get_count2_layout describes. Zeroed by the caller.
    double* out = nullptr;

    // Optional [mesh_seconds, count_seconds], to separate setup from the counting.
    double* timings = nullptr;
};

// The tuning of the vectorised kernel. The generic path ignores it.
struct Count2Tuning {
    // The two catalogues are the same particles (an autocorrelation): each
    // unordered pair is visited once, for the same counts in about half the time.
    bool symmetric = false;
    bool float32 = false;
    ScatterKind scatter = ScatterKind::Scalar;
};

// Fills args.out, zeroed by the caller, with the counts of the request: the
// Highway kernel (count2_kernel) when it covers the request, else the generic
// path (count2_generic).
void count2(const Count2Args& args, const Count2Tuning& tuning = Count2Tuning());


// ---------------------------------------------------------------------------
// The Highway kernel
// ---------------------------------------------------------------------------

struct Config {
    int ndim = 1;  // 1: s or (s, pole); 2: (s, mu) or (rp, pi)
    bool rp_pi = false;  // (rp, pi): the edges of rp and pi are those of s and mu below
    // The vectorised kernel serves BIN_LIN, BIN_LOG and BIN_CUSTOM (arbitrary
    // edges); the line of sight is ignored without a mu axis or multipoles,
    // and LOS_FIRSTPOINT / LOS_ENDPOINT need spositions carried through the mesh.
    BIN_TYPE sbin = BIN_LIN;
    BIN_TYPE mubin = BIN_LIN;  // of mu or pi: BIN_LIN, else along the edges
    LOS_TYPE los = LOS_Z;
    bool float32 = false;
    ScatterKind scatter = ScatterKind::Scalar;
};

// The number of edges a value has passed, without a search, for x a positive monotonic function
// of the value. The exponent and leading mantissa bits of x pick a cell: the edges of the cells
// before it are all passed, and those of the cell, ncompared at most, are left to compare.
template <class Float>
struct EdgeCells {
    using Word = std::conditional_t<sizeof(Float) == sizeof(uint64_t), uint64_t, uint32_t>;
    using Index = std::make_signed_t<Word>;
    std::vector<Index> npassed;  // by cell
    size_t ncompared = 0;
    Float x_min = 0;  // of the first cell, which takes the values below too
    Word bits_min = 0;
    int shift = 0;

    static Word get_bits(Float x) {
        Word bits;
        std::memcpy(&bits, &x, sizeof(Float));
        return bits;
    }

    // As the kernel computes it from vectors (GetEdgeCell, cpu/include/count2-inl.h).
    size_t get_cell(Float x) const {
        return std::min(static_cast<size_t>((get_bits(std::max(x, x_min)) - bits_min) >> shift), npassed.size() - 1);
    }

    // The cells from x_min to x_max. With descending, the values pass the edges from the largest x to the smallest.
    void set(const std::vector<Float>& x_edges, Float p_x_min, Float x_max, bool descending) {
        x_min = p_x_min;
        bits_min = get_bits(x_min);
        // The coarsest cells with one edge each, or of 4096 cells at most.
        for (int nmantissa = 0; nmantissa <= 12; ++nmantissa) {
            const int finer_shift = std::numeric_limits<Float>::digits - 1 - nmantissa;
            const size_t ncells = static_cast<size_t>((get_bits(x_max) - bits_min) >> finer_shift) + 1;
            if (nmantissa && ncells > 4096) break;
            shift = finer_shift;
            npassed.assign(ncells, 0);
            std::vector<size_t> nedges(ncells, 0);
            for (const Float x : x_edges) ++nedges[get_cell(x)];
            ncompared = *std::max_element(nedges.begin(), nedges.end());
            Index total = 0;
            for (size_t i = 0; i < ncells; ++i) {
                const size_t icell = descending ? ncells - 1 - i : i;
                npassed[icell] = total;
                total += static_cast<Index>(nedges[icell]);
            }
            if (ncompared <= 1) break;
        }
    }
};

// Bin edges held in the working precision.
//
// Only BIN_LIN needs s itself; BIN_LOG and BIN_CUSTOM are evaluated against
// s^2 so the kernel can skip the square root entirely when ndim == 1. sq holds
// the squared edges for those two, and is left empty for the mu axis.
template <class Float>
struct BinSpec {
    // The most bins found by comparing to the edges one by one: beyond, through cells.
    static constexpr size_t kMaxLadder = 32;
    EdgeCells<Float> cells;  // of s^2
    std::vector<Float> sq;
    std::vector<Float> edges;  // of a mu or pi axis that is not linear, else empty
    Float lo = 0, hi = 0;
    Float sq_lo = 0, sq_hi = 0;
    Float inv_step = 0;  // Linear: 1/step. Log: 1/log(step), halved so it applies to s^2.
    Float log_sq_lo = 0;  // Log only: log of the first squared edge.
    size_t nbins = 0;
    Float last = 0;  // the last index, nbins - 1

    void set(const double* bin_edges, size_t size, bool squared) {
        nbins = size;
        last = static_cast<Float>(size ? size - 1 : 0);
        lo = static_cast<Float>(bin_edges[0]);
        hi = static_cast<Float>(bin_edges[size]);
        if (squared) {
            sq.resize(size + 1);
            for (size_t i = 0; i <= size; ++i) {
                const Float edge = static_cast<Float>(bin_edges[i]);
                sq[i] = edge * edge;
            }
            sq_lo = sq.front();
            sq_hi = sq.back();
        }
    }

    void set_cells() {
        const Float first = *std::upper_bound(sq.begin(), sq.end(), Float(0));  // the first positive edge
        cells.set(std::vector<Float>(sq.begin() + 1, sq.end() - 1), first / 2, sq_hi, /*descending=*/false);
        sq.back() = std::numeric_limits<Float>::infinity();  // the index stops at the last bin
    }
};

// What the kernel subtracts from cos(theta): nothing in double precision; 1 in
// single precision, which cannot tell the cosines of small angles from 1. It
// then has cos(theta) - 1 from the distance between the points on the sphere.
template <class Float>
constexpr double kCosThetaOrigin = (sizeof(Float) == sizeof(double)) ? 0. : 1.;

// The factor of a pair from its bitwise (PIP) realizations
// (pair_bitwise_weight, include/cmath.h), tabulated by number of bits.
template <class Float>
struct BitwiseTable {
    std::vector<Float> weight;  // by number of bits the pair shares
    // The inverse of the correction, by number of bits of particle 1, then of
    // particle 2 (ncorrection numbers each); empty without.
    std::vector<Float> inverse_correction;
    size_t ncorrection = 0;
    // The number of bits in common for which the weight is the default value,
    // without the correction.
    int ndefault = 0;
    // Whether the correction is the same with the two particles swapped.
    bool symmetric = true;

    void set(size_t nbitwise, double default_value, double nrealizations, int noffset, size_t p_nbits, const double* p_correction) {
        ndefault = -noffset;
        for (int nbits = noffset; nbits <= noffset + 64 * static_cast<int>(nbitwise); ++nbits)
            weight.push_back(static_cast<Float>(nbits ? nrealizations / nbits : default_value));
        ncorrection = p_nbits;
        for (size_t ibits1 = 0; ibits1 < p_nbits; ++ibits1)
            for (size_t ibits2 = 0; ibits2 < p_nbits; ++ibits2) {
                const double correction = p_correction[ibits1 * p_nbits + ibits2];
                inverse_correction.push_back(static_cast<Float>(1. / correction));
                if (std::abs(correction - p_correction[ibits2 * p_nbits + ibits1]) > 1e-14 * std::abs(correction)) symmetric = false;
            }
    }
};

// The 1D angular upweight (lookup_angular_weight, include/cmath.h) against
// value = cos(theta) - kCosThetaOrigin: in a bin along edges, weight plus slope
// times the distance to its lower edge.
template <class Float>
struct AngularTable {
    std::vector<Float> edges, weight, slope;  // the last edge is infinite: the index stops at the last bin
    Float lo = 0, hi = 0;  // the range of the table, bounds included
    EdgeCells<Float> cells;  // of 1 - cos(theta) = x_origin - value

    static constexpr Float x_origin = static_cast<Float>(1. - kCosThetaOrigin<Float>);

    // sep: the edges of the size bins, or without sep_is_edges the size points between which the weights are interpolated.
    void set(const double* sep, const double* weights, size_t size, bool sep_is_edges) {
        const size_t nbins = sep_is_edges ? size : size - 1;
        for (size_t ibin = 0; ibin < nbins; ++ibin) {
            const double width = sep[ibin + 1] - sep[ibin];
            weight.push_back(static_cast<Float>(weights[ibin]));
            slope.push_back(static_cast<Float>((sep_is_edges || width == 0.) ? 0. : (weights[ibin + 1] - weights[ibin]) / width));
        }
        Float x_min = 2;
        std::vector<Float> x_edges;
        for (size_t iedge = 0; iedge <= nbins; ++iedge) {
            edges.push_back(static_cast<Float>(sep[iedge] - kCosThetaOrigin<Float>));
            const Float x = x_origin - edges.back();
            if (x > 0) x_min = std::min(x_min, x / 2);
            if (iedge > 0 && iedge < nbins) x_edges.push_back(x);
        }
        lo = edges.front();
        hi = edges.back();
        edges.back() = std::numeric_limits<Float>::infinity();
        cells.set(x_edges, x_min, Float(2), /*descending=*/true);
    }
};

// Everything the entry point needs, in double regardless of the working
// precision; conversion happens once the Float type has been chosen.
struct Count2KernelArgs {
    const double* positions1 = nullptr;  // interleaved xyz, nparticles1 * 3
    const double* weights1 = nullptr;
    size_t nparticles1 = 0;
    const double* positions2 = nullptr;
    const double* weights2 = nullptr;
    size_t nparticles2 = 0;

    const double* sedges = nullptr;
    size_t nsbins = 0;
    const double* muedges = nullptr;
    size_t nmubins = 0;

    // Optional spin-2 components, interleaved (e1, e2) per particle, nN * 2;
    // null when that catalogue carries none. The order is the spin the
    // components transform with (2 for shear); meaningful only with a non-null
    // pointer on the same side.
    const double* spin1 = nullptr;
    const double* spin2 = nullptr;
    int spin_order1 = 0;
    int spin_order2 = 0;

    // Optional PIP (bitwise) weighting: nbitwise 64-bit realization masks per
    // particle stored as doubles, interleaved; applied only when both sides
    // carry them, like the CUDA kernel. The correction table, when present,
    // is (p_nbits x p_nbits) doubles indexed by the per-particle popcounts.
    const double* bitwise_weights1 = nullptr;
    const double* bitwise_weights2 = nullptr;
    size_t nbitwise = 0;
    double bitwise_default = 0.;
    double bitwise_nrealizations = 0.;
    int bitwise_noffset = 0;
    size_t bitwise_p_nbits = 0;
    const double* bitwise_p_correction = nullptr;

    // Optional negative weights (one column per side; subtracted as
    // negative_weights1 * negative_weights2 when both sides carry one, after the bitwise factor).
    const double* negative_weights1 = nullptr;
    const double* negative_weights2 = nullptr;

    // Optional pair selections (VAR_S / VAR_THETA), INCLUSIVE on both ends
    // like is_selected_pair.
    bool select_s = false;
    double select_s_min = 0., select_s_max = 0.;
    bool select_theta = false;
    double costheta_min = 0., costheta_max = 0.;

    // Optional multipole axis (VAR_POLE). It is the FASTEST bin axis: for
    // each pair the kernel adds (2 ell + 1) P_ell(mu) into nells consecutive
    // bins, so mu is computed but never binned. ells_even picks the
    // even-only closed forms in set_legendre (else the full recursion).
    const int* ells = nullptr;
    size_t nells = 0;
    bool ells_even = false;

    // Optional 1D angular (PIP) upweight, tabulated against ascending
    // cos(theta) (the Python layer converts from degrees): interpolation
    // points or bin edges per angular_sep_is_edges, policy angular_bin
    // (a BIN_TYPE value), applied as a factor between bitwise and negative.
    const double* angular_sep = nullptr;
    const double* angular_weight = nullptr;
    size_t angular_shape = 0;
    int angular_bin = 0;
    bool angular_sep_is_edges = false;

    // Optional split label of each particle, in [0, nsplits); given
    // for both catalogs or for none.
    // The splits are the jackknife ones, or with split_matrix one histogram per
    // ordered pair of labels.
    const size_t* split1 = nullptr;
    const size_t* split2 = nullptr;
    size_t nsplits = 0;
    bool split_matrix = false;

    // Whether the pairs (i, j) and (j, i) are both in the request, i.e. the
    // first catalog (summed over the devices) is the second one. Each pair of
    // particles in different cells is then visited once and counted in both
    // orders. The counts are the same.
    bool symmetric = false;

    // Whether the positions are on the unit sphere (theta bins, sedges being
    // the distances between the points on the sphere).
    bool on_sphere = false;

    // The mesh, exactly as the CUDA backend receives it: the kernel buckets the
    // particles into its cells and sweeps the window of cells of
    // include/mesh_math.h, so any resolution is correct and the caller's choice
    // is honoured.
    MeshAttrs mattrs = {};

    Config config;
    int nthreads = 1;

    // The weight channels, get_count2_weight_names (include/layout.h).
    size_t nchannels = 1;

    // nchannels * max(3 * nsplits, 1) * nsbins * nmubins accumulators, with
    // nsplits * nsplits in place of 3 * nsplits for split_matrix
    // (channel-major, matching the CUDA layout), always double: the
    // point of float32 is twice the lanes through the geometry, not a narrower
    // accumulator.
    double* out = nullptr;

    // Optional [mesh_seconds, count_seconds], to separate setup from the counting.
    double* timings = nullptr;
};

void count2_kernel(const Count2KernelArgs& args);

// The part of the kernel for one precision, one shape (0: s, 1: (s, pole),
// 2: (s, mu), 3: (rp, pi)) and one s or rp binning, each defined by a compilation of
// cpu/src/count2.cpp of its own; count2_kernel picks one.
template <bool Float32, int Shape, BIN_TYPE SBin>
void count2_kernel_part(const Count2KernelArgs& args);




// ---------------------------------------------------------------------------
// The generic path
// ---------------------------------------------------------------------------
//
// The sweep computes the pair variables (s, mu, theta, rp, pi) and their bins
// a vector of candidates at a time, as the scalar add_weight2 does, operation
// for operation. A candidate within a narrow guard of a bin edge or of a
// selection bound -- where a last-bit difference (theta and log bins go
// through Highway's acos and log, not libm's) could change the outcome -- is
// handed to the scalar add_weight2 whole; the others are binned and weighted
// by the sweep. The counts are thus binned exactly as the scalar path bins them.

// A binned axis, as get_sep_bin_index reads it, with the guards of the sweep.
struct GenericAxis {
    VAR_TYPE var = VAR_NONE;
    BIN_TYPE bin = BIN_LIN;
    const double* edges = nullptr;
    size_t nbins = 0;
    double min = 0., max = 0.;  // edges[0] and edges[nbins]
    // The sweep multiplies by the inverses, 1 / step or 1 / logstep: the
    // guards cover the last bit by which that differs from the division.
    double inverse_step = 0.;
    // A value closer than guard to an edge, or a fractional bin index closer
    // than guard_index to an integer, is binned by the scalar code.
    double guard = 0.;
    double guard_index = 0.;
    // Every pair is binned by the scalar code: log bins starting at or below
    // zero, which get_sep_bin_index serves through its own early return.
    bool scalar_only = false;
};

// The guard on a value, relative to the largest edge of its axis: far above
// the few units in the last place by which Highway's acos and log, the only
// operations the sweep does not share with the scalar code, differ from
// libm's, and still so narrow that next to no pair falls within it.
constexpr double kGenericGuard = 1e-12;

// The axis of a binning variable, with its guards (cpu/src/count2.cpp).
GenericAxis make_generic_axis(VAR_TYPE var, BIN_TYPE bin, const double* edges, size_t nbins);

// A request, as the sweep runs it.
struct GenericPlan {
    const Count2Attrs* attrs = nullptr;
    Count2PoleLayout layout;
    const Mesh* mesh1 = nullptr;
    const Mesh* mesh2 = nullptr;

    // The leading binned axes of the layout.
    GenericAxis axes[MAX_NBIN];

    // The two catalogues, SoA, in the order of their scalar meshes, without
    // runs; each column filled only when the sweep reads it.
    VectorMesh<double> particles1, particles2;
    bool with_positions = false, with_spositions = false;

    // The factors of the weight of a pair (get_pair_weight, include/weight2.h),
    // what its spins and its split labels make of it.
    bool with_bitwise = false, with_angular = false, with_negative = false, with_spin = false, with_splits = false;
    BitwiseTable<double> bitwise;
    AngularTable<double> angular;
    // The most entries a pair adds to the histograms, over the channels, splits and multipoles.
    size_t nentries = 1;
    // The k of a (k, pole) tail.
    std::vector<double> k;

    // The selections of is_selected_pair, and the guards of their bounds on
    // cos(theta) and s^2.
    SelectionRanges selection;
    double costheta_guard = 0., s2_guard = 0.;

    // Bounds no binned pair crosses, with a margin: candidates beyond them
    // are dropped before s, mu or theta are computed.
    double cull_s2 = 0.;                   // on s^2
    double cull_costheta_min = 0., cull_costheta_max = 0.;  // on cos(theta)
};

// What the sweep has found for one primary: the bins and weights to add to the
// histograms, and the candidates left to the scalar add_weight2. Added up
// before they can overflow, so they stay in cache.
struct GenericScratch {
    static constexpr size_t kCapacity = 1024;
    std::vector<std::pair<size_t, size_t>> ranges;
    std::vector<int64_t> ambiguous;
    std::vector<double> bin, weight;
    // The spherical Bessel functions of a (k, pole) tail, over (lane, ell, k).
    std::vector<double> bessel;
};

// The plan of a request, over the two catalogues' scalar meshes.
GenericPlan make_generic_plan(const Count2Attrs& attrs, const Mesh& mesh1, const Mesh& mesh2,
                              const Count2PoleLayout& layout, int nthreads);

// The place in the counts of a thread of the bin of the layout given: the
// same, but for a (k, pole) tail, where the counts of a thread have k last.
inline size_t get_generic_index(const Count2PoleLayout& layout, size_t index) {
    if (layout.tail != Count2Tail::KPole) return index;
    const size_t ill = index % layout.nells, ik = (index / layout.nells) % layout.nk;
    return index - (ik * layout.nells + ill) + ill * layout.nk + ik;
}

// Adds the nambiguous candidates of primary i1 in scratch to the counts of a
// thread, through the scalar add_weight2.
void add_ambiguous(const GenericPlan& plan, size_t i1, const GenericScratch& scratch, size_t nambiguous, double* counts);

// The counts of any request count2 accepts, one primary's candidates at a time
// through the vectorised sweep; count2 takes it for what count2_kernel does not cover.
void count2_generic(const Count2Args& args);


// ---------------------------------------------------------------------------
// Candidate windows
// ---------------------------------------------------------------------------

// Call `op(begin, end)` for the particles of `mesh` in the cells the candidate
// window reaches, where [begin, end) indexes the cell-ordered mesh. Cells
// whose particles follow each other in memory are merged into one range, so
// the vectorised sweeps load whole vectors across cell boundaries; the
// particles are visited in the order, and with the multiplicity, of the cell
// walk itself.
template <class Op>
inline void for_each_candidate_range(const MeshAttrs& mattrs, const Mesh& mesh,
                                     const double* position1, const double* sposition1,
                                     Op&& op) {
    size_t begin = 0, end = 0;
    // The cells are walked in the order of include/mesh_math.h, the CUDA kernels' too.
    for_each_window_cell(mattrs, get_cell_window(mattrs, position1, sposition1), [&](size_t icell) {
        if (mesh.cumnparticles[icell] == mesh.cumnparticles[icell + 1]) return;
        if (mesh.cumnparticles[icell] != end) {
            if (end > begin) op(begin, end);
            begin = mesh.cumnparticles[icell];
        }
        end = mesh.cumnparticles[icell + 1];
    });
    if (end > begin) op(begin, end);
}

// Call `op(j)` for every particle of `mesh` in a cell the candidate window
// reaches, in the order of for_each_candidate_range.
template <class Op>
inline void for_each_candidate(const MeshAttrs& mattrs, const Mesh& mesh,
                               const double* position1, const double* sposition1,
                               Op&& op) {
    for_each_candidate_range(mattrs, mesh, position1, sposition1, [&](size_t begin, size_t end) {
        for (size_t j = begin; j < end; j++) op(j);
    });
}

}  // namespace cpu
}  // namespace cucount
