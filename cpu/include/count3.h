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
// GenericAxis, the vectorised binning in theta; the candidate walk.
#include "count2.h"

namespace cucount {
namespace cpu {

// What both triplet entry points need. One struct for the two, because
// count3 is count3close without a (2, 3) axis: it simply leaves the (2, 3)
// members of Count3Attrs default.
struct Count3Args {
    Particles p1;
    Particles p2;
    Particles p3;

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
    // Binned in theta, the axis, with the guards of its edges.
    GenericAxis theta_axis;
    // Binned in s, the squared separations kept: those that rounding may
    // bring into the bins.
    double s2_min = 0., s2_max = 0.;
    // A pair is selected when it is in every range of the selection, vetoed
    // when the veto is active and the pair is in every range of it, bounds
    // included: one range of s^2 and one of cos(theta) each, the
    // intersections of the attrs' ranges; with_s or with_theta false, that
    // range does not constrain. A veto with neither vetoes every pair, as
    // is_selected_pair has it.
    struct Ranges {
        bool active = false, with_s = false, with_theta = false;
        double s2_min = 0., s2_max = INFINITY;
        double cos_min = -INFINITY, cos_max = INFINITY;
    };
    Ranges selection, veto;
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
    Count3PbarRecursion pbar_recursion;
};

// A thread's buffers for the vectorised fill, kept from primary to primary:
// the pairs in range as swept, then sorted by bin. The sweep leaves the bin
// kRecheck where the scalar code decides it.
struct Count3Scratch {
    static constexpr int64_t kRecheck = -2;
    std::vector<double> dx, dy, dz, separation, weight;
    std::vector<double> sorted_dx, sorted_dy, sorted_dz, sorted_separation, sorted_weight;
    std::vector<int64_t> bin;
    std::vector<size_t> bin_start, bin_fill;
    std::vector<double> sums;
    // Binned in theta, the summed weight of each bin.
    std::vector<double> bin_weight;
};

// Adds the secondaries of one leg to a primary's histogram row (cpu/src/count3.cpp):
// their weights, times weight1, in their separation bins, or with multipoles
// their projections onto the harmonics of the primary's local frame.
void sweep_leg(const Count3Leg& leg, const double* position1, const double* sposition1,
                     const double (*local_frame)[3], double weight1, double* row, Count3Scratch& scratch);



// ---------------------------------------------------------------------------
// Accumulated matrix products
// ---------------------------------------------------------------------------
//
// Accumulated matrix products C += A^T B on the CPU, for the factorized
// triplet counts (count3): A and B are the histograms of the same batch of
// primaries (one row per primary), C the products of the two legs.

// Rows of C in the kernel's register tile (its columns are two SIMD vectors).
constexpr size_t kGemmTileRows = 6;

// One product: C (rows x cols, row-major, leading dimension ldc) +=
// A^T B, with A (depth x rows, leading dimension lda) and B (depth x cols,
// leading dimension ldb) both row-major; depth is the gemm_tn_accumulate argument.
// With upper (a symmetric product), the blocks of C below its diagonal are
// left out, and only the entries on and above it are certain to be accumulated.
struct GemmProblem {
    size_t rows = 0, cols = 0;
    const double* a = nullptr;
    size_t lda = 0;
    const double* b = nullptr;
    size_t ldb = 0;
    double* c = nullptr;
    size_t ldc = 0;
    bool upper = false;
};

// The columns of A or B that products read, packed in tiles of width columns
// (zero-padded) from offset in the packed buffer of a depth chunk.
struct GemmPanelSource {
    const double* source;
    size_t ld, count, width, offset;
};

// The packed panels, kept from call to call so that a sequence of small
// accumulations does not allocate (and fault in) them each time.
struct GemmWorkspace {
    hwy::AlignedFreeUniquePtr<double[]> packed;
    size_t size = 0;
};

// Accumulates every product, the threads sharing the blocks of all of them.
void gemm_tn_accumulate(const GemmProblem* problems, size_t nproblems, size_t depth, int nthreads, GemmWorkspace& workspace);

}  // namespace cpu
}  // namespace cucount
