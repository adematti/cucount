// The CPU pair counts: both entry points, and the data layout they share.
//
// count2_kernel is the Highway kernel for the shapes worth a kernel of their
// own -- s, (s, mu) and (s, pole) binning on a cartesian mesh. count2_generic is the
// generic path serving everything else the CUDA backend accepts (theta / rp /
// pi / k axes in any combination, the angular mesh) over the shared attrs
// structs: a vectorised sweep bins the pairs, and scalar code weights them
// (cpu/include/count2_generic.h). is_vectorized says which one a request takes.
//
// The two are deliberately separate translation units. Folding the generic
// cases into the kernel would put runtime branches in its inner loop, which
// the A/B benchmark has twice shown costs the plain path 2-8% even when the
// branch is never taken.
//
// Nothing here depends on Highway, so this header is safe to include once per
// program rather than once per SIMD target; the kernel body that is compiled
// per target lives in count2_kernel-inl.h.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// BIN_TYPE, LOS_TYPE and the rest of the shared vocabulary. Both backends
// classify a request with the same enumerators, so this header carries no
// mirror of its own. The CUDA include is skipped: nothing here needs it.
#ifndef CUCOUNT_NO_CUDA
#define CUCOUNT_NO_CUDA
#endif
#include "common.h"
// The scalar per-pair math, and the shared request bundle: what to count,
// identical on both backends.
#include "cmath.h"
#include "args.h"

namespace cucount {
namespace cpu {

// How the histogram is written back. No CUDA counterpart: it is a CPU tuning
// knob, not part of what a request asks for. See the scatter note in
// count2_kernel-inl.h for what the two strategies cost.
enum class ScatterKind { Scalar, BinMajor };

struct Config {
    int ndim = 1;  // 1 -> bin in s; 2 -> bin in (s, mu)
    // The vectorised kernel serves BIN_LIN, BIN_LOG and BIN_CUSTOM (arbitrary
    // edges); the line of sight is ignored when ndim == 1, and LOS_FIRSTPOINT
    // / LOS_ENDPOINT need spositions carried through the mesh.
    BIN_TYPE sbin = BIN_LIN;
    LOS_TYPE los = LOS_Z;
    bool periodic = false;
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

    double boxsize[3] = {0, 0, 0};
    double origin[3] = {0, 0, 0};

    // The mesh, from MeshAttrs, exactly as the CUDA backend receives it: the
    // kernel sweeps ceil(smax / boxsize * meshsize) cells each way, so any
    // resolution is correct and the caller's choice is honoured. Both are
    // required -- every entry point has a MeshAttrs to take them from, and
    // MeshAttrs rejects a meshsize below 1, so the kernel has no heuristic of
    // its own to fall back to and no way for the two backends to disagree on
    // which mesh ran.
    size_t meshsize[3] = {0, 0, 0};
    double smax = 0.;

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
// count2_kernel_part.cpp of its own; count2_kernel picks one.
template <bool Float32, int Shape, BIN_TYPE SBin>
void count2_kernel_part(const Count2KernelArgs& args);

// Jackknife split label of each particle, empty if it carries none. The labels
// ride the packed double values as 64-bit integers.
inline std::vector<size_t> extract_splits(const Particles& p) {
    const IndexValue& iv = p.index_value;
    std::vector<size_t> splits(iv.size_split ? p.size : 0);
    for (size_t i = 0; i < splits.size(); i++) {
        long split;
        std::memcpy(&split, &p.values[i * iv.size + iv.start_split], sizeof(long));
        splits[i] = static_cast<size_t>(split);
    }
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



// Force Highway to a specific ISA, for the cross-target determinism check and
// the SIMD-width scaling measurement. Empty string restores the default.
// Returns the name of the target actually selected afterwards.
const char* set_target(const char* name);

const char* current_target();

std::vector<const char*> available_targets();

}  // namespace cpu
}  // namespace cucount
