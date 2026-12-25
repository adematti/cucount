// The CPU pair counts, as cuda/include/count2.h declares them: the entry point
// of both CPU bindings (cpu/src/bind.cpp and cpu/src/ffi_bind.cpp), the two
// paths it takes, and the walk over the mesh cells within reach of a particle,
// which the triplet counts take too.
//
// count2_kernel is the Highway kernel for the shapes worth a kernel of their
// own -- s, (s, mu) and (s, pole) binning on a cartesian mesh. count2_generic
// is the generic path serving everything else the CUDA backend accepts (theta /
// rp / pi / k axes in any combination, the angular mesh): a vectorised sweep
// bins the pairs, and the scalar weighting of the CUDA backend
// (include/weight2.h) weights them. is_vectorized says which one a request
// takes.
//
// The two are compiled apart, both from cpu/src/count2.cpp (cpu/CMakeLists.txt).
// Folding the generic cases into the kernel would put runtime branches in its
// inner loop, which the A/B benchmark has twice shown costs the plain path
// 2-8% even when the branch is never taken.
//
// Nothing here depends on Highway, so this header is safe to include once per
// program rather than once per SIMD target; the code compiled per target is in
// cpu/src/count2.cpp and count2-inl.h.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// BIN_TYPE, LOS_TYPE and the rest of the shared vocabulary. Both backends
// classify a request with the same enumerators, so this header carries no
// mirror of its own. The CUDA include is skipped: nothing here needs it.
#ifndef CUCOUNT_NO_CUDA
#define CUCOUNT_NO_CUDA
#endif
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

// How the histogram is written back. No CUDA counterpart: it is a CPU tuning
// knob, not part of what a request asks for. See the scatter note in
// cpu/src/count2.cpp for what the two strategies cost.
enum class ScatterKind { Scalar, BinMajor };

// What count2 needs: the shared request bundle, plus what this backend runs
// it with. Plain descriptors holding borrowed pointers into
// buffers the caller keeps alive for the duration of the call.
struct Count2Args {
    Particles p1;
    Particles p2;
    Count2Attrs attrs;

    int nthreads = 1;

    // nweights * spattrs.size * battrs.size accumulators, channel-major, the
    // layout get_count2_layout describes. Zeroed by the caller.
    double* out = nullptr;

    // Optional [mesh_seconds, count_seconds], to separate setup from the counting.
    double* timings = nullptr;
};

// The tuning of the vectorised kernel. The scalar path ignores it.
struct Count2Tuning {
    // The two catalogues are the same particles (an autocorrelation): each
    // unordered pair is visited once, for the same counts in about half the time.
    bool symmetric = false;
    bool float32 = false;
    ScatterKind scatter = ScatterKind::Scalar;
};

// Fills args.out, zeroed by the caller, with the counts of the request: the
// Highway kernel (count2_kernel) when it covers the request (is_vectorized),
// else the generic path (count2_generic).
void count2(const Count2Args& args, const Count2Tuning& tuning = Count2Tuning());


// ---------------------------------------------------------------------------
// The Highway kernel
// ---------------------------------------------------------------------------

struct Config {
    int ndim = 1;  // 1 -> bin in s; 2 -> bin in (s, mu)
    // The vectorised kernel serves BIN_LIN, BIN_LOG and BIN_CUSTOM (arbitrary
    // edges); the line of sight is ignored when ndim == 1, and LOS_FIRSTPOINT
    // / LOS_ENDPOINT need spositions carried through the mesh.
    BIN_TYPE sbin = BIN_LIN;
    LOS_TYPE los = LOS_Z;
    bool float32 = false;
    ScatterKind scatter = ScatterKind::Scalar;
};

// Bin edges held in the working precision.
//
// Only BIN_LIN needs s itself; BIN_LOG and BIN_CUSTOM are evaluated against
// s^2 so the kernel can skip the square root entirely when ndim == 1. sq holds
// the squared edges for those two, and is left empty for the mu axis.
template <class Float>
struct BinSpec {
    std::vector<Float> edges;
    std::vector<Float> sq;
    Float lo = 0, hi = 0;
    Float sq_lo = 0, sq_hi = 0;
    Float inv_step = 0;  // Linear: 1/step. Log: 1/log(step), halved so it applies to s^2.
    Float log_sq_lo = 0;  // Log only: log of the first squared edge.
    size_t nbins = 0;
    Float last = 0;  // the last index, nbins - 1

    void set(const double* e, size_t n, bool squared) {
        nbins = n;
        last = static_cast<Float>(n ? n - 1 : 0);
        edges.assign(e, e + n + 1);
        lo = edges.front();
        hi = edges.back();
        if (squared) {
            sq.resize(n + 1);
            for (size_t i = 0; i <= n; ++i) sq[i] = edges[i] * edges[i];
            sq_lo = sq.front();
            sq_hi = sq.back();
        }
    }
};

// Everything the entry point needs, in double regardless of the working
// precision; conversion happens once the Float type has been chosen.
struct Count2KernelArgs {
    const double* pos1 = nullptr;  // interleaved xyz, n1 * 3
    const double* w1 = nullptr;
    size_t n1 = 0;
    const double* pos2 = nullptr;
    const double* w2 = nullptr;
    size_t n2 = 0;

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
    const double* bw1 = nullptr;
    const double* bw2 = nullptr;
    size_t nbitwise = 0;
    double bitwise_default = 0.;
    double bitwise_nrealizations = 0.;
    int bitwise_noffset = 0;
    size_t bitwise_p_nbits = 0;
    const double* bitwise_p_correction = nullptr;

    // Optional negative weights (one column per side; subtracted as
    // nw1 * nw2 when both sides carry one, after the bitwise factor).
    const double* nw1 = nullptr;
    const double* nw2 = nullptr;

    // Optional pair selections (VAR_S / VAR_THETA), INCLUSIVE on both ends
    // like is_selected_pair. A selection routes the request through the
    // scalar tail, so the plain vector path stays untouched.
    bool sel_s = false;
    double sel_s_min = 0., sel_s_max = 0.;
    bool sel_theta = false;
    double sel_ct_min = 0., sel_ct_max = 0.;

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

    // Optional jackknife split label of each particle, in [0, nsplits); given
    // for both catalogs or for none, and for the plain w1 * w2 weighting only.
    const size_t* split1 = nullptr;
    const size_t* split2 = nullptr;
    size_t nsplits = 0;

    // Whether the pairs (i, j) and (j, i) are both in the request, i.e. the
    // first catalog (summed over the devices) is the second one. Each pair of
    // particles in different cells is then visited once and counted in both
    // orders. The counts are the same; requests that take the scalar tail
    // ignore it.
    bool symmetric = false;

    // The mesh, exactly as the CUDA backend receives it: the kernel buckets the
    // particles into its cells and sweeps the window of cells of
    // include/mesh_math.h, so any resolution is correct and the caller's choice
    // is honoured.
    MeshAttrs mattrs = {};

    Config cfg;
    int nthreads = 1;

    // nweights * max(3 * nsplits, 1) * nsbins * nmubins accumulators
    // (channel-major, matching the CUDA layout; nweights = 1 + one per side
    // with spin), always double: the
    // point of float32 is twice the lanes through the geometry, not a narrower
    // accumulator.
    double* out = nullptr;

    // Optional [mesh_seconds, count_seconds], to separate setup from the counting.
    double* timings = nullptr;
};

void count2_kernel(const Count2KernelArgs& args);

// The part of the kernel for one precision, one shape (0: s, 1: (s, pole),
// 2: (s, mu)) and one s binning, each defined by a compilation of
// cpu/src/count2.cpp of its own; count2_kernel picks one.
template <bool Float32, int Shape, BIN_TYPE SBin>
void count2_kernel_part(const Count2KernelArgs& args);

// Jackknife split label of each particle, empty if it carries none. The labels
// ride the packed double values as 64-bit integers.
inline std::vector<size_t> extract_splits(const Particles& p) {
    const IndexValue& iv = p.index_value;
    std::vector<size_t> splits(iv.size_split ? p.size : 0);
    for (size_t i = 0; i < splits.size(); i++) splits[i] = static_cast<size_t>(pairmath::get_split_label(&p.values[i * iv.size], iv));
    return splits;
}

// Whether the vectorised kernel covers a request. Anything outside it is served
// by the generic path, which is slower but complete; the result is the same.
inline bool is_vectorized(const IndexValue& index_value1, const IndexValue& index_value2,
                          const BinAttrs& battrs, const WeightAttrs& wattrs,
                          const SelectionAttrs& sattrs, const MeshAttrs& mattrs,
                          const SplitAttrs& spattrs) {
    if (mattrs.type != MESH_CARTESIAN) return false;
    const bool with_s = (battrs.ndim == 1 && battrs.var[0] == VAR_S);
    const bool with_mu = (battrs.ndim == 2 && battrs.var[0] == VAR_S &&
                          battrs.var[1] == VAR_MU && battrs.bin[1] == BIN_LIN);
    const bool with_poles = (battrs.ndim == 2 && battrs.var[0] == VAR_S &&
                             battrs.var[1] == VAR_POLE);
    if (spattrs.nsplits || index_value1.size_split || index_value2.size_split) {
        // Jackknife splits choose the histogram of a pair, which the kernel
        // does for the w1 * w2 weighting, without selections or multipoles.
        const bool with_splits = spattrs.mode == SPLIT_JACKKNIFE && spattrs.nsplits &&
                                 index_value1.size_split && index_value2.size_split;
        const bool plain = !(index_value1.size_spin || index_value2.size_spin ||
                             (index_value1.size_bitwise_weight && index_value2.size_bitwise_weight) ||
                             (index_value1.size_negative_weight && index_value2.size_negative_weight) ||
                             wattrs.angular.size || sattrs.ndim);
        return with_splits && plain && (with_s || with_mu);
    }
    return with_s || with_mu || with_poles;
}



// ---------------------------------------------------------------------------
// The generic path
// ---------------------------------------------------------------------------
//
// The sweep computes the pair variables (s, mu, theta, rp, pi) and their bins
// a vector of candidates at a time, as the scalar add_weight2 does, operation
// for operation. A candidate within a narrow guard of a bin edge or of a
// selection bound -- where a last-bit difference (theta and log bins go
// through Highway's acos and log, not libm's) could change the outcome -- is
// handed to the scalar add_weight2 whole; the others are binned by the sweep,
// and only their weighting and accumulation, which need no comparison, run in
// scalar. The counts are thus binned exactly as the scalar path bins them.

// A binned axis, as get_sep_bin_index reads it, with the guards of the sweep.
struct GenericAxis {
    VAR_TYPE var = VAR_NONE;
    BIN_TYPE bin = BIN_LIN;
    const double* edges = nullptr;
    size_t nbins = 0;
    double min = 0., max = 0.;  // edges[0] and edges[nbins]
    double step = 0.;           // BIN_LIN: edges[1] - edges[0]
    double logstep = 0.;        // BIN_LOG: log(edges[1] / edges[0])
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

    // Which of s, mu and mu2 the tail reads.
    bool tail_s = false, tail_mu = false, tail_mu2 = false;
    // Pairs weighted by the product of the individual weights alone, and
    // accumulated plainly: the sweep computes the weight, and the tail is a
    // single add. w holds the second catalogue's individual weights, if any.
    bool plain_weights = false;
    std::vector<double> w;
    // The k of a (k, pole) tail.
    std::vector<double> k;

    // The second catalogue's positions and unit-sphere positions, SoA, in the
    // order of its scalar mesh; each filled only when the sweep reads it.
    bool with_positions = false, with_spositions = false;
    std::vector<double> x, y, z, sx, sy, sz;

    // The selections of is_selected_pair, intersected: cos(theta) in
    // [ct_min, ct_max], s^2 in [s2_min, s2_max], each with its guard.
    bool select_theta = false, select_s = false;
    double ct_min = 0., ct_max = 0., ct_guard = 0.;
    double s2_min = 0., s2_max = 0., s2_guard = 0.;

    // Bounds no binned pair crosses, with a margin: candidates beyond them
    // are dropped before s, mu or theta are computed.
    double cull_s2 = 0.;                   // on s^2
    double cull_ct_min = 0., cull_ct_max = 0.;  // on cos(theta)
};

// The candidates of one primary as the sweep sorts them: those it binned,
// with what the tail reads, and those left to the scalar add_weight2. Flushed
// before they can overflow, so they stay in cache.
struct GenericScratch {
    static constexpr size_t kCapacity = 1024;
    std::vector<std::pair<size_t, size_t>> ranges;
    std::vector<int64_t> index, ambiguous;
    std::vector<double> bin, weight, s, mu, mu2;
    // The spherical Bessel functions of a (k, pole) tail, one per k.
    std::vector<double> bessel;
};

// The plan of a request, over the two catalogues' scalar meshes.
GenericPlan make_generic_plan(const Count2Attrs& attrs, const Mesh& mesh1, const Mesh& mesh2,
                              const Count2PoleLayout& layout);

// Accumulates the candidates of primary ii in scratch into counts: the first
// nbinned with the bins the sweep found, the first nambiguous through the
// scalar add_weight2.
void flush_generic(const GenericPlan& plan, size_t ii, GenericScratch& scratch, size_t nbinned,
                   size_t nambiguous, double* counts);

// The counts of any request count2 accepts, a row of primaries at a time through
// the vectorised sweep; count2 takes it for what count2_kernel does not cover.
void count2_generic(const Count2Args& args);


// ---------------------------------------------------------------------------
// Candidate windows
// ---------------------------------------------------------------------------

// Call `op(icell)` for each cell the candidate window around a primary
// reaches, in the order of the cell walk (include/mesh_math.h), the CUDA
// kernels' too.
template <class Op>
inline void for_each_candidate_cell(const MeshAttrs& mattrs, const double* position1,
                                    const double* sposition1, Op&& op) {
    for_each_window_cell(mattrs, get_cell_window(mattrs, position1, sposition1), op);
}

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
    for_each_candidate_cell(mattrs, position1, sposition1, [&](size_t icell) {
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
