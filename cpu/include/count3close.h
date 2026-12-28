// Close triplet counts on the CPU, as cuda/include/count3close.h declares them:
// the entry point, over the request struct of count3.h, and the vectorised
// kernels it runs.
#pragma once

#include <cstdint>
#include <vector>

#include "count3.h"

namespace cucount {
namespace cpu {

// Close triplet counts: every (1, 2, 3) triplet is formed and binned, with an
// optional (2, 3) axis, so unlike count3 there is no factorization. This is
// where the 3-dimensional angular upweight applies, indexed by the three
// cos(theta) of the triangle.
//
// `close_pair` (Count3Args::close_pair: 12, 13 or 23) picks the search
// strategy, as on CUDA; all of them enumerate the same triplets. (1, 2) and
// (1, 3) walk from each particle 1: the close leg first, then the other one,
// so mattrs2 has to bound the (1, 2) separation and mattrs3 the (1, 3) one.
// (2, 3) walks from each particle 2: its close particles 3 in mattrs3's
// window, which bounds the (2, 3) separation, then particle 1 in mattrs1's,
// which bounds the (1, 2) one.
//
// That makes the meshes part of the contract: one too narrow for the leg it
// is walked over drops triplets rather than rejecting them, which is quietly
// wrong rather than merely slow. The frontends size the default meshes for
// close_pair, as for CUDA, and check any mesh passed in by hand.
void count3close(const Count3Args& args);



// ---------------------------------------------------------------------------
// The vectorised legs
// ---------------------------------------------------------------------------

// Bins along edges of any spacing without a search: a monotonic function of
// the value picks a cell, in which base counts the inner edges the value is
// past for certain and threshold is the one inner edge the cell may hold (NaN
// if none), so the bin is base, plus one at or past the threshold. A cell
// holding two inner edges has base -1, its values left to the scalar path.
// For theta bins, guard_lower and guard_upper are the edges (two at most, NaN
// if none) a value of the cell may be within the guard of; a cell near three
// has base -1. The cells: along s, floor((s - origin) inv_cell); along
// cos(theta), the exponent and leading mantissa bits of 1 - cos(theta), at
// least x_min, from bits_min, in units of 2^shift.
struct Count3CloseEdgeTable {
    std::vector<int64_t> base;
    std::vector<double> threshold, guard_lower, guard_upper;
    double origin = 0., inv_cell = 0.;
    double x_min = 0.;
    uint64_t bits_min = 0;
    int shift = 0;
};

// A leg of the close triplets, (1, 2), (1, 3) or (2, 3), from one particle to
// many, as the vectorised kernel of cpu/src/count3close.cpp computes it: its
// selection and veto (a kept pair is in the ranges of the selection and not in
// those of an active veto), its bins, and its axis of the angular upweight table.
struct Count3CloseLeg {
    SelectionRanges selection, veto;
    // kTheta: the bins along cos_edges, the cosines of the edges (decreasing),
    // from table; within guard of an edge, left to the scalar path. kLinear:
    // get_sep_bin_index's formula on s. kTable: the bins along edges in s,
    // from table; with a guard, left to the scalar path within it of an edge.
    enum Binning { kUnbinned, kTheta, kLinear, kTable } binning = kUnbinned;
    std::vector<double> cos_edges;
    double guard = 0.;
    const double* edges = nullptr;
    int64_t nbins = 0;
    Count3CloseEdgeTable table;
    // The edges of the table's axis, ascending cos(theta), or the points
    // between which it is interpolated, with their table and the guard of
    // its bins; kOutside: no pair is in the table.
    enum AngularAxis { kNoAngular, kOutside, kEdges, kInterpolated } angular = kNoAngular;
    const double* angular_edges = nullptr;
    int64_t angular_nbins = 0;
    double angular_guard = 0.;
    Count3CloseEdgeTable angular_table;
    // The kernel only selects: every pair it keeps goes to the scalar path,
    // for the bins it cannot serve.
    bool recheck_all = false;
    bool periodic = false;
    double boxsize[3] = {};
    // What is kept of the pairs besides their bins: the squared separation,
    // and with multipoles the separation vector, zero for a leg binned in
    // theta, which has no direction of its own.
    bool keep_s2 = false, keep_separation = false, null_separation = false;
};

// The pairs a leg keeps: where the particle at the other end is among the
// candidates, the bin of the pair (kRecheckBin where the scalar path decides),
// its index along the angular axis (-1 outside the table) and the fraction of
// the way to the next one, its squared separation and its separation vector;
// each only if the leg has it. nrechecked counts the pairs left to the scalar path.
struct Count3CloseKept {
    std::vector<int64_t> index, bin, angular;
    std::vector<double> frac, s2, separation[3];
    size_t nrechecked = 0;
};

// The leg from the particle at position and sposition to the candidates 0, ...,
// ncandidates - 1 whose positions and positions on the sphere are ends[0..2]
// and ends[3..5] (SoA): the pairs it keeps, in kept, in their order; returns
// how many. With s2_min, only those of squared separation at least s2_min[candidate].
size_t count3close_pairs(const Count3CloseLeg& leg, const double* position, const double* sposition,
                         const double* const* ends, size_t ncandidates, const double* s2_min, Count3CloseKept& kept);

// outputs[icolumn][i] = sources[icolumn][index[i]] for i < size. The outputs have room for a vector more.
void count3close_gather(const double* const* sources, double* const* outputs, size_t ncolumns, const int64_t* index, size_t size);


// ---------------------------------------------------------------------------
// The weights and the multipoles of the triplets
// ---------------------------------------------------------------------------

// The triplets of a close partner: the products of the weights and negative
// weights of the centre and the close partner, the part of the bin of the close
// leg, the strides of the bins of the other two, and with the angular upweight
// the axes of its table that the three legs are along, and where the close leg is on its own.
struct Count3CloseShared {
    double weight = 1., negative = 1.;
    bool with_negative = false;
    int64_t bin = 0, wide_stride = 1, third_stride = 1;
    const AngularWeight* angular = nullptr;
    int close_axis = 0, wide_axis = 1, third_axis = 2;
    int64_t close_angular = 0;
    double close_frac = 0.;
};

// The columns of the wide candidates that the weights read.
struct Count3CloseWide {
    const int64_t *bin = nullptr, *angular = nullptr;
    const double *frac = nullptr, *weight = nullptr, *negative = nullptr;
};

// The bin and the weight (get_triplet_weight, include/cmath.h) of the triplets of
// a close partner with the size wide candidates kept.index, whose third legs are kept.
void count3close_weights(const Count3CloseShared& shared, const Count3CloseWide& wide, const Count3CloseKept& kept, size_t size,
                         int64_t* bin, double* weight);

// The multipoles of a leg, as a row of columns: order by order, for the
// multipoles ell >= m of the leg, Pbar_ell^m(mu) cos(m phi), then for m > 0
// Pbar_ell^m(mu) sin(m phi). For each order, the first column of each part and
// the number of ell; column gives the place of each ell in them, -1 if none.
struct Count3CloseRow {
    int ellmax = 0, norders = 1;
    size_t cos[MMAX_SIZE] = {}, sin[MMAX_SIZE] = {}, count[MMAX_SIZE] = {};
    int column[MMAX_SIZE][MMAX_SIZE] = {};
    size_t ncolumns = 0;
};

// Vectors of the multipoles have this many lanes at most, and what they
// write is padded to it: the columns past those asked for are never read.
constexpr size_t kCount3CloseLanes = 8;

// The products of the multipole (ell1, m) of the leg (1, 2) with count
// successive ones of the same order of the leg (1, 3): the columns of the rows,
// and where the real and imaginary parts go in the sums of a bin, -1 if not asked for.
struct Count3CloseProduct {
    size_t cos1, sin1, cos2, sin2, count;
    int m;
    int64_t real, imaginary;
};

// A projection of the counts: its place in the sums of a bin, and its normalization.
struct Count3CloseOutput {
    size_t sum, projection;
    double norm;
};

// What the multipoles of the triplets take: the rows of the legs (1, 2) and
// (1, 3), their products, size sums per bin, and the projections made of them.
struct Count3ClosePoles {
    Count3CloseRow rows[2];
    std::vector<Count3CloseProduct> products;
    std::vector<Count3CloseOutput> outputs;
    size_t size = 0;
    Count3PbarRecursion pbar_recursion;
};

// The rows of size legs, one after the other, from their separation vectors
// times sign (zero for a leg along the axis of the frame), in the frame of
// particle 1: frame[3 i + j] points to coordinate j of its axis i (ez, ex, ey), to one
// value for all the legs with one_frame, else to one per leg. rows has room for kCount3CloseLanes more.
void count3close_rows(const Count3ClosePoles& poles, int ileg, const double* const* separation, double sign,
                      const double* const* frame, bool one_frame, size_t size, double* rows);

// A thread's sums of the rows of the wide candidates in each of their bins.
struct Count3CloseRowSums {
    std::vector<double> sums;
    std::vector<unsigned char> filled;
    std::vector<int64_t> bins;
};

// Adds the triplets of a close partner, of row close_row, to the sums of
// their bins, the close leg being (1, 2) if close_is_12, else (1, 3): the row of
// each wide candidate index[i], times weight[i], summed in its bin wide_bin[index[i]]
// first, then the products of these sums with the close row. bin and stride: as in Count3CloseShared.
void count3close_add_factorized(const Count3ClosePoles& poles, bool close_is_12, const double* close_row, const double* wide_rows,
                                const int64_t* wide_bin, const int64_t* index, const double* weight, size_t size,
                                int64_t bin, int64_t stride, Count3CloseRowSums& row_sums, double* sums);

// Adds triplets to the sums of their bins, one by one, from the row index[i] of
// rows12 and the row i of rows13.
void count3close_add_triplets(const Count3ClosePoles& poles, const double* rows12, const int64_t* index, const double* rows13,
                              const int64_t* bin, const double* weight, size_t size, double* sums);

}  // namespace cpu
}  // namespace cucount
