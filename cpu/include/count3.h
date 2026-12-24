// Factorized triplet counts on the CPU.
//
// For each primary in catalogue 1, catalogue 2 is histogrammed against the
// (1, 2) separation and catalogue 3 against the (1, 3) separation, and the
// outer product of the two histograms is accumulated. There is no binning or
// selection on the (2, 3) separation, which is what makes the cost O(n * k)
// rather than O(n * k^2). When both legs carry a multipole axis the
// histograms are projections onto the real spherical harmonics of the local
// line-of-sight frame, and the outer product contracts over m.
//
// A port of cuda/src/count3.cu, over the same attrs structs and the same
// mesh; the per-pair math comes from the shared include/cmath.h.
#pragma once

#include <cstdint>
#include <vector>

// Count3PbarRecursion and the histogram layout, shared with the CUDA backend.
#include "count3_batch.h"
// VectorMesh.
#include "count2.h"

namespace cucount {
namespace cpu {

// One leg of the triplet counts as the vectorised fill sweeps it: on a
// cartesian mesh, binned in s, with selections and vetos on s only. The
// secondaries are SoA, in the cells of their scalar mesh, each with its
// weight; and each projection of a pair has its slot, a column of bin 0 in a
// primary's histogram row and a stride from bin to bin.
struct Count3Leg {
    VectorMesh<double> mesh;
    MeshAttrs mattrs;
    BIN_TYPE bin = BIN_LIN;
    const double* edges = nullptr;
    size_t nbins = 0;
    // The squared separations kept: those that rounding may bring into the
    // bins; in the selection, inclusive; out of the veto, inclusive.
    double s2_min = 0., s2_max = 0.;
    bool selection = false, veto = false;
    double selection_s2_min = 0., selection_s2_max = 0.;
    double veto_s2_min = 0., veto_s2_max = 0.;
    // Cells farther than this from the primary hold no pair in range.
    double cull_s2 = 0.;
    // Orders 0, ..., norders - 1 of the multipoles up to ellmax; slot[ell][m]
    // of the cos (0) and sin (1) parts, -1 if not histogrammed. Without
    // multipoles, ellmax = 0 and the slot of (0, 0) is the weight.
    int norders = 1, ellmax = 0;
    int slot[MMAX_SIZE][MMAX_SIZE][2] = {};
    std::vector<size_t> slot_column, slot_stride;
    Count3PbarRecursion pbar_recursion;
};

// A thread's buffers for the vectorised fill, kept from primary to primary:
// the pairs in range as swept, then sorted by bin.
struct Count3Scratch {
    std::vector<double> dx, dy, dz, separation, weight;
    std::vector<double> sorted_dx, sorted_dy, sorted_dz, sorted_separation, sorted_weight;
    std::vector<int64_t> bin;
    std::vector<size_t> bin_start, bin_fill;
    std::vector<double> sums;
};

// Adds the secondaries of one leg to a primary's histogram row (count3.cpp):
// their weights, times weight1, in their separation bins, or with multipoles
// their projections onto the harmonics of the primary's local frame.
void count3_fill_row(const Count3Leg& leg, const double* position1, const double (*local_frame)[3],
                     double weight1, double* row, Count3Scratch& scratch);

// What both triplet entry points need. One struct for the two, because
// count3 is count3close without a (2, 3) axis: it simply leaves the (2, 3)
// members of Count3Attrs default.
struct Count3Args {
    Particles p1;
    Particles p2;
    Particles p3;

    Count3Attrs attrs;

    int nthreads = 1;

    // Count3Close only: the close pair, 12, 13 or 23, which picks the search
    // strategy (see count3close.h). Count3 ignores it.
    int close_pair = 12;

    // The accumulators get_count3_layout describes. Zeroed by the caller.
    double* out = nullptr;

    // Optional [mesh_seconds, count_seconds], to separate setup from the counting.
    double* timings = nullptr;
};


void Count3(const Count3Args& args);

}  // namespace cpu
}  // namespace cucount
