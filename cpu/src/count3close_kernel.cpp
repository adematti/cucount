// The vectorised third legs of the close triplet counts: see
// cpu/include/count3close_kernel.h, and count3close.cpp for the walks that
// call them.
//
// Multi-ISA translation unit, as count2_kernel.cpp: foreach_target.h re-includes this
// file once per SIMD target, and count3close_third_legs dispatches to the
// best target the machine supports.

#include "count3close_kernel.h"

#include <algorithm>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/count3close_kernel.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// The cell of s in table: floor((s - origin) inv_cell), within the table.
// separation_cell in count3close.cpp computes the same, in scalar.
template <class D>
HWY_INLINE hn::Vec<hn::RebindToSigned<D>> SeparationCell(D d, hn::Vec<D> s, const Count3CloseEdgeTable& table) {
    const hn::RebindToSigned<D> di;
    const auto cell = hn::Floor(hn::Mul(hn::Sub(s, hn::Set(d, table.origin)), hn::Set(d, table.inv_cell)));
    return hn::ConvertTo(di, hn::Min(hn::Max(cell, hn::Zero(d)), hn::Set(d, static_cast<double>(table.base.size() - 1))));
}

// The cell of cos(theta) in table: the exponent and leading mantissa bits of
// 1 - cos(theta), at least x_min, positive, so that its bits increase with
// it. cosine_cell in count3close.cpp computes the same, in scalar.
template <class D>
HWY_INLINE hn::Vec<hn::RebindToSigned<D>> CosineCell(D d, hn::Vec<D> costheta, const Count3CloseEdgeTable& table) {
    const hn::RebindToSigned<D> di;
    const hn::RebindToUnsigned<D> du;
    const auto x = hn::Max(hn::Sub(hn::Set(d, 1.), costheta), hn::Set(d, table.x_min));
    const auto cell = hn::BitCast(di, hn::ShiftRightSame(hn::Sub(hn::BitCast(du, x), hn::Set(du, table.bits_min)), table.shift));
    return hn::Min(cell, hn::Set(di, static_cast<int64_t>(table.base.size()) - 1));
}

// The bin of value, in cell of table: the edges the cell's values are all
// past, plus one where value is at or past the cell's threshold (at or above
// it if kAbove, else at or below it). ambiguous returns the lanes whose cell
// leaves the bin to the scalar path.
template <bool kAbove, class D>
HWY_INLINE hn::Vec<hn::RebindToSigned<D>> TableBin(D d, hn::Vec<D> value, hn::Vec<hn::RebindToSigned<D>> cell,
                                                   const Count3CloseEdgeTable& table, hn::Mask<D>& ambiguous) {
    const hn::RebindToSigned<D> di;
    const auto base = hn::GatherIndex(di, table.base.data(), cell);
    const auto threshold = hn::GatherIndex(d, table.threshold.data(), cell);
    // False for a NaN threshold, in a cell without an edge.
    const auto past = kAbove ? hn::Ge(value, threshold) : hn::Le(value, threshold);
    ambiguous = hn::RebindMask(d, hn::Lt(base, hn::Zero(di)));
    // A true lane is all ones, -1 as an integer.
    return hn::Sub(base, hn::BitCast(di, hn::VecFromMask(d, past)));
}

// The third legs from one close partner, at position and sposition, to the
// candidates 0, ..., ncandidates - 1 whose positions and positions on the
// sphere are ends[0..2] and ends[3..5] (SoA): those Count3CloseThirdLeg keeps,
// in kept; returns how many. cos(theta) and s^2 are summed in the order of
// dot3, tested as is_selected_pair does and binned as make_leg does.
size_t Count3CloseThirdLegs(const Count3CloseThirdLeg& leg, const double* position, const double* sposition,
                            const double* const* ends, size_t ncandidates, Count3CloseKept& kept) {
    const hn::ScalableTag<double> d;
    const hn::RebindToSigned<decltype(d)> di;
    const size_t lanes = hn::Lanes(d);
    // CompressStore may write a whole vector.
    if (kept.index.size() < ncandidates + lanes) {
        const size_t size = 2 * (ncandidates + lanes);
        kept.index.resize(size);
        kept.bin.resize(size);
        kept.angular.resize(size);
    }
    const auto x0 = hn::Set(d, position[0]), y0 = hn::Set(d, position[1]), z0 = hn::Set(d, position[2]);
    const auto sx0 = hn::Set(d, sposition[0]), sy0 = hn::Set(d, sposition[1]), sz0 = hn::Set(d, sposition[2]);
    const auto one = hn::Set(d, 1.);
    const bool binned_in_s = (leg.binning == Count3CloseThirdLeg::kLinear || leg.binning == Count3CloseThirdLeg::kTable);
    bool with_s2 = binned_in_s;
    for (const auto& range : leg.selection) with_s2 = with_s2 || !range.theta;
    for (const auto& range : leg.veto) with_s2 = with_s2 || !range.theta;

    size_t nkept = 0;
    for (size_t icandidate = 0; icandidate < ncandidates; icandidate += lanes) {
        const size_t n = std::min(lanes, ncandidates - icandidate);
        auto keep = hn::FirstN(d, n);
        const auto costheta_raw = hn::MulAdd(hn::LoadN(d, ends[5] + icandidate, n), sz0,
                                             hn::MulAdd(hn::LoadN(d, ends[4] + icandidate, n), sy0,
                                                        hn::Mul(hn::LoadN(d, ends[3] + icandidate, n), sx0)));
        auto s2 = hn::Zero(d);
        if (with_s2) {
            auto dx = hn::Sub(hn::LoadN(d, ends[0] + icandidate, n), x0);
            auto dy = hn::Sub(hn::LoadN(d, ends[1] + icandidate, n), y0);
            auto dz = hn::Sub(hn::LoadN(d, ends[2] + icandidate, n), z0);
            if (leg.periodic) {
                // The nearest image, as the scalar wrap_periodic_float.
                dx = hn::Sub(dx, hn::Mul(hn::Set(d, leg.boxsize[0]), hn::Round(hn::Div(dx, hn::Set(d, leg.boxsize[0])))));
                dy = hn::Sub(dy, hn::Mul(hn::Set(d, leg.boxsize[1]), hn::Round(hn::Div(dy, hn::Set(d, leg.boxsize[1])))));
                dz = hn::Sub(dz, hn::Mul(hn::Set(d, leg.boxsize[2]), hn::Round(hn::Div(dz, hn::Set(d, leg.boxsize[2])))));
            }
            s2 = hn::MulAdd(dz, dz, hn::MulAdd(dy, dy, hn::Mul(dx, dx)));
        }
        for (const auto& range : leg.selection) {
            const auto value = range.theta ? costheta_raw : s2;
            keep = hn::And(keep, hn::And(hn::Ge(value, hn::Set(d, range.min)), hn::Le(value, hn::Set(d, range.max))));
        }
        if (!leg.veto.empty()) {
            auto vetoed = hn::FirstN(d, lanes);
            for (const auto& range : leg.veto) {
                const auto value = range.theta ? costheta_raw : s2;
                vetoed = hn::And(vetoed, hn::And(hn::Ge(value, hn::Set(d, range.min)), hn::Le(value, hn::Set(d, range.max))));
            }
            keep = hn::AndNot(vetoed, keep);
        }
        if (hn::AllFalse(d, keep)) continue;
        const auto costheta = hn::Min(hn::Max(costheta_raw, hn::Set(d, -1.)), one);

        auto bin = hn::Zero(di);
        auto recheck = hn::MaskFalse(d);
        if (leg.binning == Count3CloseThirdLeg::kTheta) {
            const int64_t nbins = static_cast<int64_t>(leg.cos_edges.size()) - 1;
            const auto guard = hn::Set(d, leg.guard);
            const auto inside = hn::And(hn::Le(costheta, hn::Set(d, leg.cos_edges[0] + leg.guard)),
                                        hn::Ge(costheta, hn::Set(d, leg.cos_edges[nbins] - leg.guard)));
            keep = hn::And(keep, inside);
            if (hn::AllFalse(d, keep)) continue;
            const auto cell = CosineCell(d, costheta, leg.table);
            auto ambiguous = hn::MaskFalse(d);
            bin = TableBin<false>(d, costheta, cell, leg.table, ambiguous);
            // Within the guard of an edge, the arccosine decides, in the scalar path.
            const auto near_lower = hn::Le(hn::Abs(hn::Sub(costheta, hn::GatherIndex(d, leg.table.guard_lower.data(), cell))), guard);
            const auto near_upper = hn::Le(hn::Abs(hn::Sub(costheta, hn::GatherIndex(d, leg.table.guard_upper.data(), cell))), guard);
            recheck = hn::Or(ambiguous, hn::Or(near_lower, near_upper));
        }
        else if (binned_in_s) {
            const auto s = hn::Sqrt(s2);
            const auto edge_min = hn::Set(d, leg.edges[0]);
            const auto inside = hn::And(hn::Ge(s, edge_min), hn::Lt(s, hn::Set(d, leg.edges[leg.nbins])));
            if (leg.binning == Count3CloseThirdLeg::kLinear) {
                // Out of the bins, the index is not used: zero, so that its conversion is defined.
                bin = hn::ConvertTo(di, hn::IfThenElseZero(inside, hn::Floor(hn::Div(hn::Sub(s, edge_min), hn::Set(d, leg.edges[1] - leg.edges[0])))));
                const auto valid = hn::And(hn::Ge(bin, hn::Zero(di)), hn::Lt(bin, hn::Set(di, leg.nbins)));
                keep = hn::And(keep, hn::And(inside, hn::RebindMask(d, valid)));
            }
            else {
                keep = hn::And(keep, inside);
                bin = TableBin<true>(d, s, SeparationCell(d, s, leg.table), leg.table, recheck);
            }
        }
        if (hn::AllFalse(d, keep)) continue;

        auto angular = hn::Zero(di);
        if (leg.angular_nbins > 0) {
            const auto inside = hn::And(hn::Ge(costheta, hn::Set(d, leg.angular_edges[0])),
                                        hn::Lt(costheta, hn::Set(d, leg.angular_edges[leg.angular_nbins])));
            auto ambiguous = hn::MaskFalse(d);
            angular = TableBin<true>(d, costheta, CosineCell(d, costheta, leg.angular_table), leg.angular_table, ambiguous);
            angular = hn::IfThenElse(hn::RebindMask(di, inside), angular, hn::Set(di, -1));
            recheck = hn::Or(recheck, hn::And(inside, ambiguous));
        }

        if (leg.recheck_all) recheck = keep;
        bin = hn::IfThenElse(hn::RebindMask(di, recheck), hn::Set(di, Count3CloseKept::kRecheck), bin);
        const auto keep_index = hn::RebindMask(di, keep);
        hn::CompressStore(hn::Iota(di, static_cast<int64_t>(icandidate)), keep_index, di, &kept.index[nkept]);
        hn::CompressStore(bin, keep_index, di, &kept.bin[nkept]);
        nkept += hn::CompressStore(angular, keep_index, di, &kept.angular[nkept]);
    }
    return nkept;
}

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace cucount {
namespace cpu {

HWY_EXPORT(Count3CloseThirdLegs);

size_t count3close_third_legs(const Count3CloseThirdLeg& leg, const double* position, const double* sposition,
                              const double* const* ends, size_t ncandidates, Count3CloseKept& kept) {
    return HWY_DYNAMIC_DISPATCH(Count3CloseThirdLegs)(leg, position, sposition, ends, ncandidates, kept);
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
