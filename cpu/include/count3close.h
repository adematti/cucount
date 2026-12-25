// Close triplet counts on the CPU, as cuda/include/count3close.h declares them:
// the entry point, over the request struct of count3.h, and the vectorised
// third legs it runs.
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
// close_pair, as for CUDA, when the module has `count3close_strategies` (an
// older build walked every close pair from particle 1, and needed the (1, 2)
// sizing whatever close_pair said), and check any mesh passed in by hand.
void count3close(const Count3Args& args);



// ---------------------------------------------------------------------------
// The vectorised third legs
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

// The third leg of the close triplets, between a close partner and the wide
// candidates, as the vectorised kernel of cpu/src/count3close.cpp computes it: its
// selections, all of which a kept pair passes, and vetos, all of which a
// rejected pair passes, each on cos(theta) or on s^2, bounds included; its
// bins; and its axis of the angular upweight table.
struct Count3CloseThirdLeg {
    struct Range {
        bool theta = false;
        double min = 0., max = 0.;
    };
    std::vector<Range> selection, veto;
    // kTheta: the bins of CosThetaBins, along the cosines of the edges
    // (decreasing), from table; within guard of an edge, left to the scalar
    // path. kLinear: get_sep_bin_index's formula on s. kTable: the bins of
    // SeparationBins on s, from table.
    enum Binning { kUnbinned, kTheta, kLinear, kTable } binning = kUnbinned;
    std::vector<double> cos_edges;
    double guard = 0.;
    const double* edges = nullptr;
    int64_t nbins = 0;
    Count3CloseEdgeTable table;
    // The edges of the table's axis, ascending cos(theta), with their
    // table; none if angular_nbins is 0.
    const double* angular_edges = nullptr;
    int64_t angular_nbins = 0;
    Count3CloseEdgeTable angular_table;
    // The kernel only selects: every pair it keeps goes to the scalar path,
    // for the third legs it cannot bin.
    bool recheck_all = false;
    bool periodic = false;
    double boxsize[3] = {};
};

// What the kernel keeps of the wide candidates for one close partner: where
// each kept one is in the candidates' arrays, its third leg's bin (kRecheck
// where the scalar path decides) and its index along the angular axis (-1
// outside the table).
struct Count3CloseKept {
    static constexpr int64_t kRecheck = -2;
    std::vector<int64_t> index, bin, angular;
};

// The third legs from one close partner, at position and sposition, to the
// candidates 0, ..., ncandidates - 1 whose positions and positions on the
// sphere are ends[0..2] and ends[3..5] (SoA): those leg keeps, in kept;
// returns how many (cpu/src/count3close.cpp).
size_t count3close_third_legs(const Count3CloseThirdLeg& leg, const double* position, const double* sposition,
                              const double* const* ends, size_t ncandidates, Count3CloseKept& kept);


}  // namespace cpu
}  // namespace cucount
