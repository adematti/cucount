// Factorized triplet counts on the CPU, as cuda/include/count3.h declares them:
// the entry point, the vectorised fill of a leg it runs, and the accumulated
// matrix products of the legs' histograms.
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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "hwy/aligned_allocator.h"

// Count3PbarRecursion and the histogram layout, shared with the CUDA backend.
#include "count3_batch.h"
// VectorMesh.
#include "mesh.h"
// GenericAxis, the vectorised binning; the candidate walk.
#include "count2.h"

namespace cucount {
namespace cpu {

// What both triplet entry points need. One struct for the two, because
// count3 is count3close without a (2, 3) axis: it simply leaves the (2, 3)
// members of Count3Attrs default.
struct Count3Args {
    Particles particles1;
    Particles particles2;
    Particles particles3;

    Count3Attrs attrs;

    int nthreads = 1;

    // count3close only: the close pair, 12, 13 or 23, which picks the search
    // strategy (see cpu/include/count3close.h). count3 ignores it.
    int close_pair = 12;

    // The accumulators get_count3_layout describes. Zeroed by the caller.
    double* out = nullptr;

    // Optional [mesh_seconds, count_seconds], to separate setup from the counting.
    double* timings = nullptr;
};


void count3(const Count3Args& args);



// ---------------------------------------------------------------------------
// The vectorised fill of a leg
// ---------------------------------------------------------------------------

// One leg of the triplet counts as the vectorised fill sweeps it, on either
// mesh: binned in s (VAR_S, VAR_POLE) or in theta (VAR_THETA), with
// selections and vetos on s and theta, the variables is_selected_pair knows.
// The secondaries are SoA, in the cells of their scalar mesh, each with its
// weight (and its position on the unit sphere when theta enters), in a mesh
// the two legs share when they sweep the same particles; and each
// projection of a pair has its slot, a column of bin 0 in a primary's
// histogram row and a stride from bin to bin. A leg with no slot, unbinned or
// binned in another variable, adds nothing.
struct Count3Leg {
    std::shared_ptr<const VectorMesh<double>> mesh;
    MeshAttrs mattrs;
    VAR_TYPE var = VAR_S;
    BIN_TYPE bin = BIN_LIN;
    const double* edges = nullptr;
    size_t nbins = 0;
    // With splits, each label of the secondaries has its own nbins bins in the
    // row: split_bin is the first bin of the label of each particle of the
    // mesh, empty without splits.
    size_t nsplits = 1;
    std::vector<int64_t> split_bin;
    // The axis, in s or theta, with the guards of its edges.
    GenericAxis axis;
    // Binned in s, the squared separations kept: those that rounding may
    // bring into the bins.
    double s2_min = 0., s2_max = 0.;
    // A pair is selected when it is in the ranges of the selection, vetoed
    // when it is in those of an active veto.
    SelectionRanges selection, veto;
    // Whether the sweep needs the separations, and cos(theta).
    bool with_s = false, with_theta = false;
    // Cells farther than this from the primary hold no pair in range;
    // infinite without a bound on s.
    double cull_s2 = INFINITY;
    // Orders 0, ..., norders - 1 of the multipoles up to ellmax; slot[ell][m]
    // of the cos (0) and sin (1) parts, -1 if not histogrammed. Without
    // multipoles, ellmax = 0 and the slot of (0, 0) is the weight.
    int norders = 1, ellmax = 0;
    int slot[MMAX_SIZE][MMAX_SIZE][2] = {};
    std::vector<size_t> slot_column, slot_stride;
    // Pbar_ell^m(mu) = (1 - mu^2)^(m / 2) times the sum over the powers of
    // power_coefficients[ell][m][power] mu^power.
    double power_coefficients[MMAX_SIZE][MMAX_SIZE][MMAX_SIZE] = {};
};

// The leg as the vectorised fill sweeps it, but for its mesh. column[ell][m] is
// the column of bin 0 of the cos (0) and sin (1) parts of the multipole ell,
// order m < norders, in a primary's histogram row, -1 if not histogrammed, and
// bin_stride[m] the stride from bin to bin; without multipoles, norders = 1 and
// ellmax = 0. The multipoles are those of the recursion. The leg refers to the edges of battrs.
Count3Leg make_leg(const MeshAttrs& mattrs, const BinAttrs& battrs, const SelectionAttrs& sattrs, const SelectionAttrs& veto,
                   const int (*column)[MMAX_SIZE][2], const size_t* bin_stride, int norders, int ellmax,
                   const Count3PbarRecursion& recursion, size_t nsplits = 1);

// A thread's buffers for the vectorised fill, kept from primary to primary:
// the pairs in range as swept, then their directions and weights, four values a
// pair, in the blocks of their bin: each bin has its number of pairs and its last block,
// and each block the previous one of its bin. The sweep leaves the bin
// kRecheckBin where the scalar code decides it.
struct Count3Scratch {
    std::vector<double> dx, dy, dz, separation, weight;
    std::vector<int64_t> bin;
    // The first bin of the label of each pair.
    std::vector<int64_t> split_bin;
    std::vector<size_t> bin_npairs, bin_block, previous_block;
    hwy::AlignedFreeUniquePtr<double[]> directions;
    size_t directions_size = 0;
    std::vector<double> moments;
    // Binned in theta, the summed weight of each bin.
    std::vector<double> bin_weight;
};

// Adds the secondaries of one leg to a primary's histogram row (cpu/src/count3.cpp):
// their weights, times weight1, in their separation bins, or with multipoles
// their projections onto the harmonics of the primary's local frame.
void sweep_leg(const Count3Leg& leg, const double* position1, const double* sposition1,
               const double (*local_frame)[3], double weight1, double* row, Count3Scratch& scratch);



// ---------------------------------------------------------------------------
// The products of the plan
// ---------------------------------------------------------------------------
//
// The products of the plan (count3_batch.h), as gemm_kernel in
// cuda/src/gemm.cu: each Count3Product C (rows x cols, row-major, at
// c_offset in the products) += A^T B, A the columns a_offset, ...,
// a_offset + rows - 1 of the histograms of leg (1, 2) of a batch of
// primaries (one row per primary), B the columns b_offset, ...,
// b_offset + cols - 1 of those of leg (1, 3). Of a symmetric product, the
// blocks below its diagonal are left out, and only the entries on and above
// it are certain to be accumulated (count3_contract copies them across).

// Rows of C in the kernel's register tile (its columns are two SIMD vectors).
constexpr size_t kCount3GemmTileRows = 6;

// The columns of A or B that products read, packed in tiles of width columns
// (zero-padded) from offset in the packed buffer of a depth chunk.
struct Count3GemmPanelSource {
    const double* source;
    size_t ld, count, width, offset;
};

// The packed panels, kept from call to call so that a sequence of small
// accumulations does not allocate (and fault in) them each time.
struct Count3GemmWorkspace {
    hwy::AlignedFreeUniquePtr<double[]> packed;
    size_t size = 0;
};

// Accumulates every product over the depth rows of hist2 (ncols2 columns)
// and hist3 (ncols3 columns) into out, the threads sharing the blocks
// of all of them.
void count3_gemm(const Count3Product* problems, size_t nproblems, const double* hist2, size_t ncols2,
                 const double* hist3, size_t ncols3, size_t depth, double* out, int nthreads,
                 Count3GemmWorkspace& workspace);

}  // namespace cpu
}  // namespace cucount
