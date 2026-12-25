// The vectorised third legs of the close triplet counts (count3close_kernel.cpp),
// which count3close (count3close.h) runs.
#pragma once

// Count3Attrs, and through it cmath.h and the shared args.h.
#include "count3_kernel.h"

#include <cstdint>
#include <vector>

namespace cucount {
namespace cpu {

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
// candidates, as the vectorised kernel of count3close_kernel.cpp computes it: its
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
// returns how many (count3close_kernel.cpp).
size_t count3close_third_legs(const Count3CloseThirdLeg& leg, const double* position, const double* sposition,
                              const double* const* ends, size_t ncandidates, Count3CloseKept& kept);


}  // namespace cpu
}  // namespace cucount
