// The generic pair counts: what the vectorised sweep of cpu/src/count2_generic.cpp
// shares with the scalar code beside it.
//
// The sweep computes the pair variables (s, mu, theta, rp, pi) and their bins
// a vector of candidates at a time, as the scalar add_weight2 does, operation
// for operation. A candidate within a narrow guard of a bin edge or of a
// selection bound -- where a last-bit difference (theta and log bins go
// through Highway's acos and log, not libm's) could change the outcome -- is
// handed to the scalar add_weight2 whole; the others are binned by the sweep,
// and only their weighting and accumulation, which need no comparison, run in
// scalar. The counts are thus binned exactly as the scalar path bins them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "count2.h"
#include "layout.h"
#include "mesh.h"

namespace cucount {
namespace cpu {

// How a binned pair is accumulated, as add_weight2 reads it off the axes
// after the binned ones: plainly, onto the multipoles, onto the multipoles
// times spherical Bessel functions of k s, or, for axes add_weight2 does not
// serve, not at all.
enum class GenericTail { None, Plain, Pole, KPole };

// The tail of a request, and the number of leading binned axes, those before
// the first multipole or k axis.
inline GenericTail get_generic_tail(const BinAttrs& battrs, size_t* nbinned) {
    size_t i = 0;
    while (i < battrs.ndim && battrs.var[i] != VAR_POLE && battrs.var[i] != VAR_K) i++;
    *nbinned = i;
    if (i == battrs.ndim) return GenericTail::Plain;
    if (i == battrs.ndim - 1 && battrs.var[i] == VAR_POLE) return GenericTail::Pole;
    if (i + 2 == battrs.ndim && battrs.var[i] == VAR_K && battrs.var[i + 1] == VAR_POLE) return GenericTail::KPole;
    return GenericTail::None;
}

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

// The axis of a binning variable, with its guards (count2_generic.cpp).
GenericAxis make_generic_axis(VAR_TYPE var, BIN_TYPE bin, const double* edges, size_t nbins);

// A request, as the sweep runs it.
struct GenericPlan {
    const Count2Attrs* attrs = nullptr;
    Count2PoleLayout layout;
    const ScalarMesh* mesh1 = nullptr;
    const ScalarMesh* mesh2 = nullptr;

    GenericTail tail = GenericTail::None;
    size_t nbinned = 0;
    GenericAxis axes[MAX_NBIN];

    // The variables add_weight2 computes for every pair, and its line of sight.
    LOS_TYPE los = LOS_NONE;
    bool required_s = false, required_mu = false, required_mu2 = false;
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
GenericPlan make_generic_plan(const Count2Attrs& attrs, const ScalarMesh& mesh1, const ScalarMesh& mesh2,
                              const Count2PoleLayout& layout);

// Accumulates the candidates of primary ii in scratch into counts: the first
// nbinned with the bins the sweep found, the first nambiguous through the
// scalar add_weight2.
void flush_generic(const GenericPlan& plan, size_t ii, GenericScratch& scratch, size_t nbinned,
                   size_t nambiguous, double* counts);

// The counts of any request count2 accepts, a row of primaries at a time through
// the vectorised sweep; count2 takes it for what count2_kernel does not cover.
void count2_generic(const Count2Args& args);

}  // namespace cpu
}  // namespace cucount
