// Close triplet counts: see cpu/include/count3close.h, as cuda/src/count3close.cu.
//
// The traversals of cuda/src/count3close.cu: from each particle 1 for
// close_pair (1, 2) and (1, 3), from each particle 2 for (2, 3). All enumerate
// the same triplets; the meshes must be sized for the strategy (see count3close.h).
//
// Each walk keeps the legs from the particle it is centred on to its close
// partners (a short list) and, a chunk at a time, to the wide candidates (a
// long one), and forms the triplets close partner by close partner: the third
// leg, between the two, from each close partner to the whole chunk. One
// vectorised kernel (count3close_pairs) does the three legs: it selects the
// pairs and bins them, but for the rare ones near the edge of a bin, which it
// leaves to the scalar code of the CUDA backend. The others weight the
// triplets and add up their multipoles.
//
// The multipoles of a triplet are the products of those of the legs (1, 2) and
// (1, 3), which factorize in the azimuths: cos(m (phi12 - phi13)) =
// cos(m phi12) cos(m phi13) + sin(m phi12) sin(m phi13), and likewise for the
// sine. So for the walks from particle 1, the multipoles of the wide candidates
// are summed bin by bin, for each close partner, before they are multiplied by its own.
//
// Multi-ISA translation unit: foreach_target.h re-includes this file once per
// SIMD target for the kernels, and HWY_DYNAMIC_DISPATCH picks the best target
// the machine supports. The rest, in the HWY_ONCE part, is compiled once.

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "count3close.h"
#include "layout.h"
#include "count3_batch.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/count3close.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h

#include "hwy/highway.h"
// NearestImage; per target, like this file.
#include "count2-inl.h"

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// The cell of s in table: floor((s - origin) inv_cell), within the table.
// make_separation_table computes the same, in scalar.
template <class D>
HWY_INLINE hn::Vec<hn::RebindToSigned<D>> SeparationCell(D d, hn::Vec<D> s, const Count3CloseEdgeTable& table) {
    const hn::RebindToSigned<D> di;
    const auto cell = hn::Floor(hn::Mul(hn::Sub(s, hn::Set(d, table.origin)), hn::Set(d, table.inv_cell)));
    return hn::ConvertTo(di, hn::Min(hn::Max(cell, hn::Zero(d)), hn::Set(d, static_cast<double>(table.base.size() - 1))));
}

// The cell of cos(theta) in table: the exponent and leading mantissa bits of
// 1 - cos(theta), at least x_min, positive, so that its bits increase with
// it. make_cosine_table computes the same, in scalar.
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

// Whether value is within guard of an edge of its bin, along nbins bins of edges.
template <class D>
HWY_INLINE hn::Mask<D> NearEdge(D d, hn::Vec<D> value, hn::Vec<hn::RebindToSigned<D>> bin, const double* edges, int64_t nbins, double guard) {
    const hn::RebindToSigned<D> di;
    const auto index = hn::Min(hn::Max(bin, hn::Zero(di)), hn::Set(di, nbins - 1));
    const auto distance = hn::Min(hn::Abs(value - hn::GatherIndex(d, edges, index)), hn::Abs(hn::GatherIndex(d, edges + 1, index) - value));
    return hn::Le(distance, hn::Set(d, guard));
}

// The pairs of a leg (count3close_pairs). cos(theta) and s^2 are summed in the
// order of dot3, tested as is_selected_pair does and binned as get_sep_bin_index does.
size_t Count3ClosePairs(const Count3CloseLeg& leg, const double* position, const double* sposition,
                        const double* const* ends, size_t ncandidates, const double* s2_min, Count3CloseKept& kept) {
    const hn::ScalableTag<double> d;
    const hn::RebindToSigned<decltype(d)> di;
    const size_t lanes = hn::Lanes(d);
    // CompressStore may write a whole vector.
    if (kept.index.size() < ncandidates + lanes) {
        const size_t size = 2 * (ncandidates + lanes);
        for (auto* column : {&kept.index, &kept.bin, &kept.angular}) column->resize(size);
        for (auto* column : {&kept.frac, &kept.s2, &kept.separation[0], &kept.separation[1], &kept.separation[2]}) column->resize(size);
    }
    kept.nrechecked = 0;
    const auto x0 = hn::Set(d, position[0]), y0 = hn::Set(d, position[1]), z0 = hn::Set(d, position[2]);
    const auto sx0 = hn::Set(d, sposition[0]), sy0 = hn::Set(d, sposition[1]), sz0 = hn::Set(d, sposition[2]);
    const auto one = hn::Set(d, 1.);
    const SelectionRanges& selection = leg.selection;
    const SelectionRanges& veto = leg.veto;
    const bool binned_in_s = (leg.binning == Count3CloseLeg::kLinear || leg.binning == Count3CloseLeg::kTable);
    const bool with_s2 = binned_in_s || selection.with_s || veto.with_s || leg.keep_s2 || leg.keep_separation;
    const bool with_angular = (leg.angular == Count3CloseLeg::kEdges || leg.angular == Count3CloseLeg::kInterpolated);

    size_t nkept = 0;
    for (size_t icandidate = 0; icandidate < ncandidates; icandidate += lanes) {
        const size_t n = std::min(lanes, ncandidates - icandidate);
        auto keep = hn::FirstN(d, n);
        const auto costheta_raw = hn::MulAdd(hn::LoadN(d, ends[5] + icandidate, n), sz0,
                                             hn::MulAdd(hn::LoadN(d, ends[4] + icandidate, n), sy0,
                                                        hn::Mul(hn::LoadN(d, ends[3] + icandidate, n), sx0)));
        auto dx = hn::Zero(d), dy = hn::Zero(d), dz = hn::Zero(d), s2 = hn::Zero(d);
        if (with_s2) {
            dx = hn::Sub(hn::LoadN(d, ends[0] + icandidate, n), x0);
            dy = hn::Sub(hn::LoadN(d, ends[1] + icandidate, n), y0);
            dz = hn::Sub(hn::LoadN(d, ends[2] + icandidate, n), z0);
            if (leg.periodic) {
                dx = NearestImage(d, dx, leg.boxsize[0]);
                dy = NearestImage(d, dy, leg.boxsize[1]);
                dz = NearestImage(d, dz, leg.boxsize[2]);
            }
            s2 = hn::MulAdd(dz, dz, hn::MulAdd(dy, dy, hn::Mul(dx, dx)));
        }
        if (selection.with_s)
            keep = hn::And(keep, hn::And(hn::Ge(s2, hn::Set(d, selection.s2_min)), hn::Le(s2, hn::Set(d, selection.s2_max))));
        if (selection.with_theta)
            keep = hn::And(keep, hn::And(hn::Ge(costheta_raw, hn::Set(d, selection.costheta_min)), hn::Le(costheta_raw, hn::Set(d, selection.costheta_max))));
        if (veto.active) {
            auto vetoed = keep;
            if (veto.with_s)
                vetoed = hn::And(vetoed, hn::And(hn::Ge(s2, hn::Set(d, veto.s2_min)), hn::Le(s2, hn::Set(d, veto.s2_max))));
            if (veto.with_theta)
                vetoed = hn::And(vetoed, hn::And(hn::Ge(costheta_raw, hn::Set(d, veto.costheta_min)), hn::Le(costheta_raw, hn::Set(d, veto.costheta_max))));
            keep = hn::AndNot(vetoed, keep);
        }
        if (s2_min) keep = hn::And(keep, hn::Le(hn::LoadN(d, s2_min + icandidate, n), s2));
        if (hn::AllFalse(d, keep)) continue;
        const auto costheta = hn::Min(hn::Max(costheta_raw, hn::Set(d, -1.)), one);

        auto bin = hn::Zero(di);
        auto recheck = hn::MaskFalse(d);
        if (leg.binning == Count3CloseLeg::kTheta) {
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
            if (leg.binning == Count3CloseLeg::kLinear) {
                // Out of the bins, the index is not used: zero, so that its conversion is defined.
                bin = hn::ConvertTo(di, hn::IfThenElseZero(inside, hn::Floor(hn::Div(hn::Sub(s, edge_min), hn::Set(d, leg.edges[1] - leg.edges[0])))));
                const auto valid = hn::And(hn::Ge(bin, hn::Zero(di)), hn::Lt(bin, hn::Set(di, leg.nbins)));
                keep = hn::And(keep, hn::And(inside, hn::RebindMask(d, valid)));
            }
            else {
                keep = hn::And(keep, inside);
                if (hn::AllFalse(d, keep)) continue;
                bin = TableBin<true>(d, s, SeparationCell(d, s, leg.table), leg.table, recheck);
                if (leg.guard > 0.) recheck = hn::Or(recheck, NearEdge(d, s, bin, leg.edges, leg.nbins, leg.guard));
            }
        }
        if (hn::AllFalse(d, keep)) continue;

        const auto keep_index = hn::RebindMask(di, keep);
        if (with_angular) {
            const auto edge_max = hn::Set(d, leg.angular_edges[leg.angular_nbins]);
            // The range of the points of an interpolation includes the last one.
            const auto inside = hn::And(hn::Ge(costheta, hn::Set(d, leg.angular_edges[0])),
                                        (leg.angular == Count3CloseLeg::kInterpolated) ? hn::Le(costheta, edge_max) : hn::Lt(costheta, edge_max));
            auto ambiguous = hn::MaskFalse(d);
            auto angular = TableBin<true>(d, costheta, CosineCell(d, costheta, leg.angular_table), leg.angular_table, ambiguous);
            if (leg.angular_guard > 0.) ambiguous = hn::Or(ambiguous, NearEdge(d, costheta, angular, leg.angular_edges, leg.angular_nbins, leg.angular_guard));
            recheck = hn::Or(recheck, hn::And(inside, ambiguous));
            if (leg.angular == Count3CloseLeg::kInterpolated) {
                const auto index = hn::IfThenElseZero(hn::Ge(angular, hn::Zero(di)), angular);
                const auto lower = hn::GatherIndex(d, leg.angular_edges, index);
                const auto width = hn::Sub(hn::GatherIndex(d, leg.angular_edges + 1, index), lower);
                const auto empty = hn::Eq(width, hn::Zero(d));
                hn::CompressStore(hn::IfThenZeroElse(empty, hn::Div(hn::Sub(costheta, lower), hn::IfThenElse(empty, one, width))), keep, d, &kept.frac[nkept]);
            }
            angular = hn::IfThenElse(hn::RebindMask(di, inside), angular, hn::Set(di, -1));
            hn::CompressStore(angular, keep_index, di, &kept.angular[nkept]);
        }
        else if (leg.angular == Count3CloseLeg::kOutside) {
            hn::StoreU(hn::Set(di, -1), di, &kept.angular[nkept]);
        }
        if (leg.keep_s2) hn::CompressStore(s2, keep, d, &kept.s2[nkept]);
        if (leg.keep_separation) {
            if (leg.null_separation) dx = dy = dz = hn::Zero(d);
            hn::CompressStore(dx, keep, d, &kept.separation[0][nkept]);
            hn::CompressStore(dy, keep, d, &kept.separation[1][nkept]);
            hn::CompressStore(dz, keep, d, &kept.separation[2][nkept]);
        }

        if (leg.recheck_all) recheck = keep;
        recheck = hn::And(recheck, keep);
        kept.nrechecked += hn::CountTrue(d, recheck);
        bin = hn::IfThenElse(hn::RebindMask(di, recheck), hn::Set(di, kRecheckBin), bin);
        hn::CompressStore(bin, keep_index, di, &kept.bin[nkept]);
        nkept += hn::CompressStore(hn::Iota(di, static_cast<int64_t>(icandidate)), keep_index, di, &kept.index[nkept]);
    }
    return nkept;
}

void Count3CloseGather(const double* const* sources, double* const* outputs, size_t ncolumns, const int64_t* index, size_t size) {
    const hn::ScalableTag<double> d;
    const hn::RebindToSigned<decltype(d)> di;
    const size_t lanes = hn::Lanes(d);
    // Past the end, the first particle: the outputs there are not read.
    for (size_t i = 0; i < size; i += lanes) {
        const auto index_vector = hn::LoadN(di, index + i, std::min(lanes, size - i));
        for (size_t icolumn = 0; icolumn < ncolumns; icolumn++) hn::StoreU(hn::GatherIndex(d, sources[icolumn], index_vector), d, outputs[icolumn] + i);
    }
}

void Count3CloseWeights(const Count3CloseShared& shared, const Count3CloseWide& wide, const Count3CloseKept& kept, size_t size,
                        int64_t* bin, double* weight) {
    const hn::ScalableTag<double> d;
    const hn::RebindToSigned<decltype(d)> di;
    const size_t lanes = hn::Lanes(d);
    const auto zero = hn::Zero(di);
    const auto one = hn::Set(d, 1.);
    // Of the table of the angular upweight: the stride of each leg, and whether it is interpolated along it.
    int64_t close_stride = 0, wide_stride = 0, third_stride = 0;
    int interpolated = 0;  // bit 0 for the close leg, 1 for the wide one, 2 for the third one
    if (shared.angular) {
        const int64_t strides[3] = {static_cast<int64_t>(shared.angular->shape[1] * shared.angular->shape[2]), static_cast<int64_t>(shared.angular->shape[2]), 1};
        close_stride = strides[shared.close_axis];
        wide_stride = strides[shared.wide_axis];
        third_stride = strides[shared.third_axis];
        interpolated = (shared.angular->sep_is_edges[shared.close_axis] ? 0 : 1) + (shared.angular->sep_is_edges[shared.wide_axis] ? 0 : 2)
                       + (shared.angular->sep_is_edges[shared.third_axis] ? 0 : 4);
    }
    for (size_t i = 0; i < size; i += lanes) {
        const size_t n = std::min(lanes, size - i);
        const auto index = hn::LoadN(di, &kept.index[i], n);
        auto triplet_weight = hn::Set(d, shared.weight) * hn::GatherIndex(d, wide.weight, index);
        // As angular_weight_at: 1 for a triplet with a leg outside the table.
        if (shared.angular && shared.close_angular >= 0) {
            const auto wide_angular = hn::GatherIndex(di, wide.angular, index), third_angular = hn::LoadN(di, &kept.angular[i], n);
            const auto tabulated = hn::And(hn::Ge(wide_angular, zero), hn::Ge(third_angular, zero));
            const auto cell = hn::IfThenElseZero(tabulated, hn::Set(di, shared.close_angular * close_stride) + hn::Mul(wide_angular, hn::Set(di, wide_stride))
                                                            + hn::Mul(third_angular, hn::Set(di, third_stride)));
            const auto wide_frac = (interpolated & 2) ? hn::GatherIndex(d, wide.frac, index) : one;
            const auto third_frac = (interpolated & 4) ? hn::LoadN(d, &kept.frac[i], n) : one;
            auto factor = hn::Zero(d);
            for (int corner = 0; corner < 8; corner++) {
                if (corner & ~interpolated) continue;
                const double* table = shared.angular->weight + ((corner & 1) ? close_stride : 0) + ((corner & 2) ? wide_stride : 0) + ((corner & 4) ? third_stride : 0);
                auto value = hn::GatherIndex(d, table, cell);
                if (interpolated & 1) value = value * hn::Set(d, (corner & 1) ? shared.close_frac : 1. - shared.close_frac);
                if (interpolated & 2) value = value * ((corner & 2) ? wide_frac : one - wide_frac);
                if (interpolated & 4) value = value * ((corner & 4) ? third_frac : one - third_frac);
                factor = factor + value;
            }
            triplet_weight = triplet_weight * hn::IfThenElse(hn::RebindMask(d, tabulated), factor, one);
        }
        if (shared.with_negative) triplet_weight = triplet_weight - hn::Set(d, shared.negative) * hn::GatherIndex(d, wide.negative, index);
        hn::StoreN(triplet_weight, d, weight + i, n);
        const auto triplet_bin = hn::Set(di, shared.bin) + hn::Mul(hn::GatherIndex(di, wide.bin, index), hn::Set(di, shared.wide_stride))
                                 + hn::Mul(hn::LoadN(di, &kept.bin[i], n), hn::Set(di, shared.third_stride));
        hn::StoreN(triplet_bin, di, bin + i, n);
    }
}

// The multipoles of the legs, as SweepLeg of cpu/src/count3.cpp computes them.
void Count3CloseRows(const Count3ClosePoles& poles, int ileg, const double* const* separation, double sign,
                     const double* const* frame, bool one_frame, size_t size, double* rows) {
    const Count3CloseRow& row = poles.rows[ileg];
    if (row.ellmax == 0) {
        // Pbar_0^0 alone, which has no direction.
        std::fill(rows, rows + size, 1.);
        return;
    }
    const hn::ScalableTag<double> d;
    using V = hn::Vec<decltype(d)>;
    const size_t lanes = hn::Lanes(d);
    const Count3PbarRecursion& pbar_recursion = poles.pbar_recursion;
    const V zero = hn::Zero(d), one = hn::Set(d, 1.);
    HWY_ALIGN double columns[2 * MMAX_SIZE * MMAX_SIZE * HWY_MAX_LANES_D(decltype(d))];
    for (size_t ileg0 = 0; ileg0 < size; ileg0 += lanes) {
        const size_t n = std::min(lanes, size - ileg0);
        const auto axis = [&](int iaxis, int icoord) HWY_ATTR {
            const double* value = frame[3 * iaxis + icoord];
            return one_frame ? hn::Set(d, *value) : hn::LoadN(d, value + ileg0, n);
        };
        const V ez_x = axis(0, 0), ez_y = axis(0, 1), ez_z = axis(0, 2);
        const V dx = hn::LoadN(d, separation[0] + ileg0, n), dy = hn::LoadN(d, separation[1] + ileg0, n), dz = hn::LoadN(d, separation[2] + ileg0, n);
        const V norm = hn::Sqrt(dx * dx + dy * dy + dz * dz);
        // Coincident particles, and a leg binned in theta, have no direction: along the frame's own axis, as on CUDA.
        const auto coincident = hn::Eq(norm, zero);
        const V inverse_norm = hn::Set(d, sign) / hn::IfThenElse(coincident, one, norm);
        const V rx = hn::IfThenElse(coincident, ez_x, dx * inverse_norm);
        const V ry = hn::IfThenElse(coincident, ez_y, dy * inverse_norm);
        const V rz = hn::IfThenElse(coincident, ez_z, dz * inverse_norm);
        const V mu = hn::Min(hn::Max(rx * ez_x + ry * ez_y + rz * ez_z, hn::Set(d, -1.)), one);
        const V x = rx * axis(1, 0) + ry * axis(1, 1) + rz * axis(1, 2);
        const V y = rx * axis(2, 0) + ry * axis(2, 1) + rz * axis(2, 2);
        const V rho = hn::Sqrt(x * x + y * y);
        const auto off_axis = hn::Gt(rho, hn::Set(d, 1e-12));
        const V inverse_rho = one / hn::IfThenElse(off_axis, rho, one);
        const V cos_phi = hn::IfThenElse(off_axis, x * inverse_rho, one), sin_phi = hn::IfThenElseZero(off_axis, y * inverse_rho);
        const V sin_theta = hn::Sqrt(hn::Max(zero, one - mu * mu));

        V cos_m = one, sin_m = zero, pbar_mm = one;
        for (int m = 0; m < row.norders; m++) {
            if (m > 0) {
                const V cos_next = cos_m * cos_phi - sin_m * sin_phi;
                sin_m = sin_m * cos_phi + cos_m * sin_phi;
                cos_m = cos_next;
                pbar_mm = pbar_mm * (hn::Set(d, pbar_recursion.diagonal[m]) * sin_theta);
            }
            V pbar_previous = zero, pbar = pbar_mm;
            for (int ell = m; ell <= row.ellmax; ell++) {
                if (ell == m + 1) {
                    pbar_previous = pbar;
                    pbar = hn::Set(d, pbar_recursion.first[m]) * mu * pbar;
                }
                else if (ell > m + 1) {
                    const V pbar_next = hn::Set(d, pbar_recursion.up[ell][m][0]) * mu * pbar - hn::Set(d, pbar_recursion.up[ell][m][1]) * pbar_previous;
                    pbar_previous = pbar;
                    pbar = pbar_next;
                }
                if (row.column[ell][m] < 0) continue;
                const size_t column = static_cast<size_t>(row.column[ell][m]);
                hn::Store(pbar * cos_m, d, columns + (row.cos[m] + column) * lanes);
                if (m > 0) hn::Store(pbar * sin_m, d, columns + (row.sin[m] + column) * lanes);
            }
        }
        for (size_t lane = 0; lane < n; lane++) {
            double* out = rows + (ileg0 + lane) * row.ncolumns;
            for (size_t icolumn = 0; icolumn < row.ncolumns; icolumn++) out[icolumn] = columns[icolumn * lanes + lane];
        }
    }
}

// Adds scale times the products of the multipoles row12 and row13 of the legs (1, 2) and (1, 3) to the sums of a bin.
template <class D>
HWY_INLINE void AddProducts(D d, const Count3ClosePoles& poles, const double* row12, const double* row13, double scale, double* sums) {
    const size_t lanes = hn::Lanes(d);
    for (const Count3CloseProduct& product : poles.products) {
        const auto cos1 = hn::Set(d, scale * row12[product.cos1]);
        if (product.m == 0) {
            for (size_t i = 0; i < product.count; i += lanes) {
                double* real = sums + product.real + i;
                hn::StoreU(hn::MulAdd(cos1, hn::LoadU(d, row13 + product.cos2 + i), hn::LoadU(d, real)), d, real);
            }
            continue;
        }
        const auto sin1 = hn::Set(d, scale * row12[product.sin1]);
        for (size_t i = 0; i < product.count; i += lanes) {
            const auto cos2 = hn::LoadU(d, row13 + product.cos2 + i), sin2 = hn::LoadU(d, row13 + product.sin2 + i);
            if (product.real >= 0) {
                double* real = sums + product.real + i;
                hn::StoreU(hn::LoadU(d, real) + cos1 * cos2 + sin1 * sin2, d, real);
            }
            if (product.imaginary >= 0) {
                double* imaginary = sums + product.imaginary + i;
                hn::StoreU(hn::LoadU(d, imaginary) + sin1 * cos2 - cos1 * sin2, d, imaginary);
            }
        }
    }
}

void Count3CloseAddFactorized(const Count3ClosePoles& poles, bool close_is_12, const double* close_row, const double* wide_rows,
                              const int64_t* wide_bin, const int64_t* index, const double* weight, size_t size,
                              int64_t bin, int64_t stride, Count3CloseRowSums& row_sums, double* sums) {
    const hn::CappedTag<double, kCount3CloseLanes> d;
    const size_t lanes = hn::Lanes(d);
    const size_t ncolumns = poles.rows[close_is_12 ? 1 : 0].ncolumns;
    const size_t row_size = hwy::RoundUpTo(ncolumns, kCount3CloseLanes);
    row_sums.bins.clear();
    for (size_t i = 0; i < size; i++) {
        const int64_t ibin = wide_bin[index[i]];
        if (!row_sums.filled[static_cast<size_t>(ibin)]) {
            row_sums.filled[static_cast<size_t>(ibin)] = 1;
            row_sums.bins.push_back(ibin);
        }
        const double* row = wide_rows + static_cast<size_t>(index[i]) * ncolumns;
        double* row_sum = &row_sums.sums[static_cast<size_t>(ibin) * row_size];
        const auto weight_vector = hn::Set(d, weight[i]);
        for (size_t icolumn = 0; icolumn < ncolumns; icolumn += lanes)
            hn::StoreU(hn::MulAdd(weight_vector, hn::LoadU(d, row + icolumn), hn::LoadU(d, row_sum + icolumn)), d, row_sum + icolumn);
    }
    for (const int64_t ibin : row_sums.bins) {
        double* row_sum = &row_sums.sums[static_cast<size_t>(ibin) * row_size];
        double* bin_sums = sums + static_cast<size_t>(bin + ibin * stride) * poles.size;
        if (close_is_12) AddProducts(d, poles, close_row, row_sum, 1., bin_sums);
        else AddProducts(d, poles, row_sum, close_row, 1., bin_sums);
        std::fill(row_sum, row_sum + row_size, 0.);
        row_sums.filled[static_cast<size_t>(ibin)] = 0;
    }
}

void Count3CloseAddTriplets(const Count3ClosePoles& poles, const double* rows12, const int64_t* index, const double* rows13,
                            const int64_t* bin, const double* weight, size_t size, double* sums) {
    const hn::CappedTag<double, kCount3CloseLanes> d;
    for (size_t i = 0; i < size; i++)
        AddProducts(d, poles, rows12 + static_cast<size_t>(index[i]) * poles.rows[0].ncolumns, rows13 + i * poles.rows[1].ncolumns, weight[i],
                    sums + static_cast<size_t>(bin[i]) * poles.size);
}

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace cucount {
namespace cpu {

HWY_EXPORT(Count3ClosePairs);
HWY_EXPORT(Count3CloseGather);
HWY_EXPORT(Count3CloseWeights);
HWY_EXPORT(Count3CloseRows);
HWY_EXPORT(Count3CloseAddFactorized);
HWY_EXPORT(Count3CloseAddTriplets);

size_t count3close_pairs(const Count3CloseLeg& leg, const double* position, const double* sposition,
                         const double* const* ends, size_t ncandidates, const double* s2_min, Count3CloseKept& kept) {
    return HWY_DYNAMIC_DISPATCH(Count3ClosePairs)(leg, position, sposition, ends, ncandidates, s2_min, kept);
}

void count3close_gather(const double* const* sources, double* const* outputs, size_t ncolumns, const int64_t* index, size_t size) {
    HWY_DYNAMIC_DISPATCH(Count3CloseGather)(sources, outputs, ncolumns, index, size);
}

void count3close_weights(const Count3CloseShared& shared, const Count3CloseWide& wide, const Count3CloseKept& kept, size_t size,
                         int64_t* bin, double* weight) {
    HWY_DYNAMIC_DISPATCH(Count3CloseWeights)(shared, wide, kept, size, bin, weight);
}

void count3close_rows(const Count3ClosePoles& poles, int ileg, const double* const* separation, double sign,
                      const double* const* frame, bool one_frame, size_t size, double* rows) {
    HWY_DYNAMIC_DISPATCH(Count3CloseRows)(poles, ileg, separation, sign, frame, one_frame, size, rows);
}

void count3close_add_factorized(const Count3ClosePoles& poles, bool close_is_12, const double* close_row, const double* wide_rows,
                                const int64_t* wide_bin, const int64_t* index, const double* weight, size_t size,
                                int64_t bin, int64_t stride, Count3CloseRowSums& row_sums, double* sums) {
    HWY_DYNAMIC_DISPATCH(Count3CloseAddFactorized)(poles, close_is_12, close_row, wide_rows, wide_bin, index, weight, size, bin, stride, row_sums, sums);
}

void count3close_add_triplets(const Count3ClosePoles& poles, const double* rows12, const int64_t* index, const double* rows13,
                              const int64_t* bin, const double* weight, size_t size, double* sums) {
    HWY_DYNAMIC_DISPATCH(Count3CloseAddTriplets)(poles, rows12, index, rows13, bin, weight, size, sums);
}


namespace {

using pairmath::clamp_unit;
using pairmath::dot3;

// What a vector store may write past the end of a column, for the longest vectors of any target (2048 bits). HWY_MAX_BYTES is
// that of the lowest target here, as this part of the file is compiled only once.
constexpr size_t kColumnPadding = 256 / sizeof(double);

// The most cells of the tables that bin a separation in constant time.
constexpr size_t kMaxTableCells = 1 << 16;

// The width of the narrowest nonempty bin of nbins bins along increasing
// edges, or their range if every bin is empty.
inline double get_narrowest_bin_width(const double* edges, int64_t nbins) {
    double min_width = edges[nbins] - edges[0];
    for (int64_t ibin = 0; ibin < nbins; ibin++) {
        const double width = edges[ibin + 1] - edges[ibin];
        if (width > 0.) min_width = std::min(min_width, width);
    }
    return min_width;
}

// Fills the base and threshold of table (ncells cells, which cell_of gives)
// for the inner edges of nbins bins: the bins increase with the cells, or
// decrease if reversed. The cells are monotonic in the value, so that the
// inner edges in the cells before a value's are all passed, those after it
// none: only the cell's own edge needs a comparison.
template <class CellOf>
void fill_edge_table(Count3CloseEdgeTable& table, size_t ncells, const double* edges, int64_t nbins, bool reversed, CellOf cell_of) {
    table.base.assign(ncells, 0);
    table.threshold.assign(ncells, std::numeric_limits<double>::quiet_NaN());
    std::vector<int64_t> count(ncells, 0);
    for (int64_t iedge = 1; iedge < nbins; iedge++) {
        const size_t cell = cell_of(edges[iedge]);
        count[cell]++;
        table.threshold[cell] = edges[iedge];
    }
    int64_t passed = 0;
    for (size_t istep = 0; istep < ncells; istep++) {
        const size_t cell = reversed ? ncells - 1 - istep : istep;
        table.base[cell] = (count[cell] > 1) ? -1 : passed;
        passed += count[cell];
    }
}

// The Count3CloseEdgeTable of nbins bins along increasing edges in s (range > 0): cells half the narrowest bin, kMaxTableCells at most.
Count3CloseEdgeTable make_separation_table(const double* edges, int64_t nbins) {
    Count3CloseEdgeTable table;
    const double range = edges[nbins] - edges[0];
    const size_t ncells = static_cast<size_t>(std::min(std::ceil(2. * range / get_narrowest_bin_width(edges, nbins)),
                                                       static_cast<double>(kMaxTableCells - 1))) + 1;
    table.origin = edges[0];
    table.inv_cell = static_cast<double>(ncells - 1) / range;
    table.base.resize(ncells);
    // The kernel's cell of s (SeparationCell), in scalar.
    auto cell_of = [&](double s) {
        const double cell = std::floor((s - table.origin) * table.inv_cell);
        return static_cast<size_t>(std::min(std::max(cell, 0.), static_cast<double>(table.base.size() - 1)));
    };
    fill_edge_table(table, ncells, edges, nbins, false, cell_of);
    return table;
}

// The Count3CloseEdgeTable of nbins bins along cos_edges, decreasing (theta
// bins, then with the edges within guard) or increasing (the angular axis):
// cells a third of the narrowest bin in log(1 - cos(theta)), kMaxTableCells
// at most, from half the smallest positive 1 - cos(edge).
Count3CloseEdgeTable make_cosine_table(const double* cos_edges, int64_t nbins, bool descending, double guard) {
    Count3CloseEdgeTable table;
    double x_min = 2.;
    // The narrowest bin, in octaves of 1 - cos(theta).
    double min_octaves = std::numeric_limits<double>::infinity();
    for (int64_t iedge = 0; iedge <= nbins; iedge++) {
        const double x = 1. - cos_edges[iedge];
        if (x > 0.) x_min = std::min(x_min, x);
        if (iedge == nbins) continue;
        const double x_next = 1. - cos_edges[iedge + 1];
        if (x > 0. && x_next > 0. && x_next != x) min_octaves = std::min(min_octaves, std::abs(std::log2(x_next / x)));
    }
    table.x_min = 0.5 * x_min;
    const double x_max = 2.;
    table.bits_min = hwy::BitCastScalar<uint64_t>(table.x_min);
    const uint64_t bits_max = hwy::BitCastScalar<uint64_t>(x_max);
    // A cell of 2^-m of an octave's mantissa spans at most 1.45 2^-m octaves.
    int mantissa_bits = std::isfinite(min_octaves) ? static_cast<int>(std::ceil(std::log2(4.5 / min_octaves))) : 0;
    mantissa_bits = std::min(std::max(mantissa_bits, 0), 20);
    while (mantissa_bits > 0 && ((bits_max - table.bits_min) >> (52 - mantissa_bits)) >= kMaxTableCells) mantissa_bits--;
    table.shift = 52 - mantissa_bits;
    const size_t ncells = static_cast<size_t>((bits_max - table.bits_min) >> table.shift) + 1;
    table.base.resize(ncells);
    // The kernel's cell of cos(theta) (CosineCell), in scalar.
    auto cell_of = [&](double costheta) {
        const uint64_t bits = hwy::BitCastScalar<uint64_t>(std::max(1. - costheta, table.x_min));
        return static_cast<size_t>(std::min<uint64_t>((bits - table.bits_min) >> table.shift, table.base.size() - 1));
    };
    // 1 - cos(theta), and so the cells, increase with the theta bins, and decrease with the angular ones.
    fill_edge_table(table, ncells, cos_edges, nbins, !descending, cell_of);
    if (guard > 0.) {
        table.guard_lower.assign(ncells, std::numeric_limits<double>::quiet_NaN());
        table.guard_upper.assign(ncells, std::numeric_limits<double>::quiet_NaN());
        for (int64_t iedge = 0; iedge <= nbins; iedge++) {
            const double edge = cos_edges[iedge];
            // The cells decrease with cos(theta); twice the guard, for the rounding of edge +- guard.
            for (size_t cell = cell_of(edge + 2. * guard); cell <= cell_of(edge - 2. * guard); cell++) {
                if (std::isnan(table.guard_lower[cell])) table.guard_lower[cell] = edge;
                else if (std::isnan(table.guard_upper[cell])) table.guard_upper[cell] = edge;
                else table.base[cell] = -1;
            }
        }
    }
    return table;
}

// The leg along axis idim of the triplets, (1, 2), (1, 3) or (2, 3), as the
// vectorised kernel computes it: battrs its bins (none if ndim is 0), mattrs
// the box of its separations. It leaves to the scalar path the pairs near the
// edges that get_sep_bin_index and angular_weight_index place by a formula or
// an arccosine, and all of them for bins with neither a formula nor a table.
Count3CloseLeg make_close_leg(const BinAttrs& battrs, const SelectionAttrs& sattrs, const SelectionAttrs& veto,
                              const MeshAttrs& mattrs, const AngularWeight& angular, int idim) {
    Count3CloseLeg leg;
    leg.selection = get_selection_ranges(sattrs);
    leg.veto = get_selection_ranges(veto);
    leg.periodic = mattrs.periodic;
    for (int axis = 0; axis < 3; axis++) leg.boxsize[axis] = mattrs.boxsize[axis];
    if (battrs.ndim) {
        const VAR_TYPE var = battrs.var[0];
        leg.edges = battrs.array[0];
        leg.nbins = static_cast<int64_t>(battrs.shape[0]);
        if (var == VAR_THETA) {
            for (int64_t iedge = 0; iedge <= leg.nbins; iedge++) leg.cos_edges.push_back(std::cos(leg.edges[iedge] * DTORAD));
            leg.binning = Count3CloseLeg::kTheta;
            leg.guard = pairmath::kCosThetaGuard;
            leg.table = make_cosine_table(leg.cos_edges.data(), leg.nbins, true, leg.guard);
        }
        else if (battrs.bin[0] == BIN_LIN) {
            leg.binning = Count3CloseLeg::kLinear;
        }
        else if (leg.nbins > 0 && leg.edges[leg.nbins] > leg.edges[0] && (battrs.bin[0] == BIN_CUSTOM || leg.edges[0] > 0.)) {
            leg.binning = Count3CloseLeg::kTable;
            leg.guard = (battrs.bin[0] == BIN_CUSTOM) ? 0. : kGenericGuard * leg.edges[leg.nbins];
            leg.table = make_separation_table(leg.edges, leg.nbins);
        }
        else {
            leg.recheck_all = true;
        }
    }
    if (angular.size) {
        const bool interpolated = !angular.sep_is_edges[idim];
        leg.angular_edges = angular.sep[idim];
        leg.angular_nbins = static_cast<int64_t>(angular.shape[idim]) - (interpolated ? 1 : 0);
        leg.angular = Count3CloseLeg::kOutside;
        if (leg.angular_nbins > 0) {
            leg.angular = interpolated ? Count3CloseLeg::kInterpolated : Count3CloseLeg::kEdges;
            leg.angular_guard = (interpolated || angular.bin[idim] == BIN_CUSTOM) ? 0. : kGenericGuard;
            leg.angular_table = make_cosine_table(leg.angular_edges, leg.angular_nbins, false, 0.);
        }
    }
    return leg;
}

// Bins in scalar, as make_leg of cuda/src/count3close.cu, the pairs that the
// kernel left aside among the nkept of kept, and removes those out of the bins;
// returns how many remain. The other arguments are those of count3close_pairs and make_close_leg.
size_t recheck_pairs(const Count3CloseLeg& leg, const BinAttrs& battrs, const AngularWeight& angular, int idim, const MeshAttrs& mattrs,
                     const double* position, const double* sposition, const double* const* ends, size_t nkept, Count3CloseKept& kept) {
    if (kept.nrechecked == 0) return nkept;
    size_t size = 0;
    for (size_t ikept = 0; ikept < nkept; ikept++) {
        if (kept.bin[ikept] == kRecheckBin) {
            const size_t iend = static_cast<size_t>(kept.index[ikept]);
            const double end[3] = {ends[0][iend], ends[1][iend], ends[2][iend]}, send[3] = {ends[3][iend], ends[4][iend], ends[5][iend]};
            const double costheta = clamp_unit(dot3(sposition, send));
            int bin = 0;
            if (battrs.ndim && battrs.var[0] == VAR_THETA) {
                bin = pairmath::get_cos_theta_bin(costheta, leg.cos_edges.data(), leg.edges, static_cast<int>(leg.nbins), battrs.bin[0]);
            }
            else if (battrs.ndim) {
                double diff[NDIM];
                difference(diff, end, position, mattrs);
                bin = pairmath::get_sep_bin_index(std::sqrt(dot3(diff, diff)), leg.edges, static_cast<int>(leg.nbins), battrs.bin[0], true);
            }
            if (bin < 0) continue;
            kept.bin[ikept] = bin;
            if (angular.size) kept.angular[ikept] = pairmath::angular_weight_index(costheta, angular, idim, &kept.frac[ikept]);
        }
        for (auto* column : {&kept.index, &kept.bin, &kept.angular}) (*column)[size] = (*column)[ikept];
        for (auto* column : {&kept.frac, &kept.s2, &kept.separation[0], &kept.separation[1], &kept.separation[2]}) (*column)[size] = (*column)[ikept];
        size++;
    }
    return size;
}

// The legs a walk keeps from the particle it is centred on to the particles
// of one catalogue, SoA: what the kernel has kept of them, with index in the
// mesh of the catalogue, and of their far ends the weights, and the position and the position on
// the sphere, from which the third legs start; with multipoles, their rows.
struct LegList {
    size_t size = 0;
    std::vector<int64_t> index, bin, angular;
    std::vector<double> frac, s2, separation[3], weight, negative, ends[6], rows;

    // Adds nkept pairs, of the particles from begin on.
    void append(const Count3CloseKept& kept, size_t nkept, const VectorMesh<double>& particles, size_t begin) {
        if (index.size() < size + nkept + kColumnPadding) {
            const size_t capacity = 2 * (size + nkept + kColumnPadding);
            for (auto* column : {&index, &bin, &angular}) column->resize(capacity);
            for (auto* column : {&frac, &s2, &separation[0], &separation[1], &separation[2], &weight, &negative}) column->resize(capacity);
            for (auto& column : ends) column.resize(capacity);
        }
        for (size_t ikept = 0; ikept < nkept; ikept++) index[size + ikept] = static_cast<int64_t>(begin) + kept.index[ikept];
        std::copy_n(kept.bin.begin(), nkept, bin.begin() + size);
        std::copy_n(kept.angular.begin(), nkept, angular.begin() + size);
        std::copy_n(kept.frac.begin(), nkept, frac.begin() + size);
        std::copy_n(kept.s2.begin(), nkept, s2.begin() + size);
        for (int axis = 0; axis < 3; axis++) std::copy_n(kept.separation[axis].begin(), nkept, separation[axis].begin() + size);
        const double* sources[8] = {particles.x.data(), particles.y.data(), particles.z.data(), particles.sx.data(), particles.sy.data(), particles.sz.data(),
                                    particles.weight.data(), particles.negative_weight.data()};
        double* outputs[8] = {&ends[0][size], &ends[1][size], &ends[2][size], &ends[3][size], &ends[4][size], &ends[5][size], &weight[size], &negative[size]};
        count3close_gather(sources, outputs, 8, &index[size], nkept);
        size += nkept;
    }
};

// The rows of multipoles of the two legs, their products and the projections made of them.
Count3ClosePoles make_close_poles(const Count3PoleLayout& layout) {
    Count3ClosePoles poles;
    poles.pbar_recursion = make_count3_pbar_recursion();
    // The highest azimuthal order that couples the two legs.
    const int mmax = std::min(layout.ellmax1, layout.ellmax2);
    for (int ileg = 0; ileg < 2; ileg++) {
        const size_t* ells = ileg ? layout.ells2 : layout.ells1;
        const size_t nells = ileg ? layout.nells2 : layout.nells1;
        Count3CloseRow& row = poles.rows[ileg];
        row.ellmax = ileg ? layout.ellmax2 : layout.ellmax1;
        row.norders = mmax + 1;
        for (auto& columns : row.column) std::fill(columns, columns + MMAX_SIZE, -1);
        for (int m = 0; m <= mmax; m++) {
            for (size_t iell = 0; iell < nells; iell++)
                if (static_cast<int>(ells[iell]) >= m) row.column[ells[iell]][m] = static_cast<int>(row.count[m]++);
            row.cos[m] = row.ncolumns;
            row.ncolumns += row.count[m];
            if (m == 0) continue;
            row.sin[m] = row.ncolumns;
            row.ncolumns += row.count[m];
        }
    }
    // Projections are in the order of the layout: (ell1, ell2), then cos m = 0..min(ell1, ell2) and sin m = 1..min(ell1, ell2).
    std::vector<size_t> first_projection;
    size_t nprojections = 0;
    for (size_t iell1 = 0; iell1 < layout.nells1; iell1++)
        for (size_t iell2 = 0; iell2 < layout.nells2; iell2++) {
            first_projection.push_back(nprojections);
            nprojections += 2 * std::min(layout.ells1[iell1], layout.ells2[iell2]) + 1;
        }
    for (int m = 0; m <= mmax; m++) {
        for (size_t iell1 = 0; iell1 < layout.nells1; iell1++) {
            const size_t ell1 = layout.ells1[iell1];
            if (static_cast<int>(ell1) < m) continue;
            // The projections asked for: the columns of the leg (1, 3) from the first to the last of them.
            struct Term { size_t column, projection; double norm; };
            std::vector<Term> terms[2];
            size_t first = MMAX_SIZE, last = 0;
            for (size_t iell2 = 0; iell2 < layout.nells2; iell2++) {
                const size_t ell2 = layout.ells2[iell2];
                if (static_cast<int>(ell2) < m) continue;
                const size_t column = static_cast<size_t>(poles.rows[1].column[ell2][m]), start = first_projection[iell1 * layout.nells2 + iell2];
                for (int part = 0; part < (m > 0 ? 2 : 1); part++) {
                    const int projection = layout.output_index[start + (part ? std::min(ell1, ell2) : 0) + static_cast<size_t>(m)];
                    if (projection < 0) continue;
                    terms[part].push_back({column, static_cast<size_t>(projection), std::sqrt(static_cast<double>((2 * ell1 + 1) * (2 * ell2 + 1)))});
                    first = std::min(first, column);
                    last = std::max(last, column);
                }
            }
            if (terms[0].empty() && terms[1].empty()) continue;
            const Count3CloseRow &row1 = poles.rows[0], &row2 = poles.rows[1];
            const size_t column1 = static_cast<size_t>(row1.column[ell1][m]);
            Count3CloseProduct product{row1.cos[m] + column1, row1.sin[m] + column1, row2.cos[m] + first, row2.sin[m] + first, last - first + 1, m, -1, -1};
            for (int part = 0; part < 2; part++) {
                if (terms[part].empty()) continue;
                (part ? product.imaginary : product.real) = static_cast<int64_t>(poles.size);
                for (const Term& term : terms[part]) poles.outputs.push_back({poles.size + term.column - first, term.projection, term.norm});
                poles.size += hwy::RoundUpTo(product.count, kCount3CloseLanes);
            }
            poles.products.push_back(product);
        }
    }
    return poles;
}

}  // namespace

void count3close(const Count3Args& args) {
    CountTimer timer;

    const Count3Attrs& attrs = args.attrs;
    Mesh meshes[3] = {};
    const FreeMeshesAtExit free_meshes{&meshes[0], &meshes[1], &meshes[2]};
    meshes[0] = set_mesh(args.particles1, attrs.mattrs1, args.nthreads);
    meshes[1] = set_mesh(args.particles2, attrs.mattrs2, args.nthreads);
    meshes[2] = set_mesh(args.particles3, attrs.mattrs3, args.nthreads);
    MeshColumns columns;
    columns.positions = columns.spositions = columns.weight = columns.negative_weight = true;
    VectorMesh<double> particles[3];
    for (int icatalog = 0; icatalog < 3; icatalog++) particles[icatalog] = copy_mesh(meshes[icatalog], columns, args.nthreads);

    timer.meshed();

    const Count3PoleLayout layout = make_count3_pole_layout(attrs.battrs12, attrs.battrs13, attrs.battrs23, attrs.ells);
    // Nothing is counted without both of these axes.
    if (attrs.battrs12.ndim == 0 || attrs.battrs13.ndim == 0) return;

    // Where the centre of the walk, the close partners and the wide candidates
    // are among the particles 1, 2 and 3 of a triplet (0, 1, 2). The leg between
    // the particles i and j is along the axis i + j - 1 of the triplets: (1, 2), (1, 3), (2, 3).
    const int centre = (args.close_pair == 23) ? 1 : 0;
    const int close_partner = (args.close_pair == 12) ? 1 : 2;
    const int wide_candidate = 3 - centre - close_partner;
    const int close_axis = centre + close_partner - 1, wide_axis = centre + wide_candidate - 1, third_axis = close_partner + wide_candidate - 1;
    const MeshAttrs* mattrs[3] = {&attrs.mattrs1, &attrs.mattrs2, &attrs.mattrs3};

    // The legs (1, 2), (1, 3) and (2, 3), with the mesh that gives the box of their separations.
    const AngularWeight& angular = attrs.wattrs.angular;
    const BinAttrs* battrs[3] = {&attrs.battrs12, &attrs.battrs13, &attrs.battrs23};
    const MeshAttrs* leg_mattrs[3] = {&attrs.mattrs2, &attrs.mattrs3, &attrs.mattrs3};
    Count3CloseLeg legs[3] = {make_close_leg(attrs.battrs12, attrs.sattrs12, attrs.veto12, attrs.mattrs2, angular, 0),
                              make_close_leg(attrs.battrs13, attrs.sattrs13, attrs.veto13, attrs.mattrs3, angular, 1),
                              make_close_leg(attrs.battrs23, attrs.sattrs23, attrs.veto23, attrs.mattrs3, angular, 2)};
    // Count3Attrs.nearer: the particle outside the close pair must be at least
    // as near the first particle of the pair, the end of the wide leg, as the second, that of the third one.
    if (attrs.nearer) legs[wide_axis].keep_s2 = legs[third_axis].keep_s2 = true;

    // Without multipoles (no pole axis, or a (2, 3) axis, which is binned without them), a triplet adds its weight to its
    // bin. With them, the products of the multipoles of its legs (1, 2) and (1, 3).
    const bool with_poles = (layout.nprojs > 0);
    Count3ClosePoles poles;
    if (with_poles) {
        poles = make_close_poles(layout);
        for (int ileg = 0; ileg < 2; ileg++) {
            legs[ileg].keep_separation = (poles.rows[ileg].ellmax > 0);
            legs[ileg].null_separation = (battrs[ileg]->var[0] == VAR_THETA);
        }
    }
    const size_t nbins13 = attrs.battrs13.shape[0], nbins23 = attrs.battrs23.ndim ? attrs.battrs23.shape[0] : 1;
    const int64_t bin_strides[3] = {static_cast<int64_t>(nbins13 * nbins23), static_cast<int64_t>(nbins23), 1};
    const size_t nbins = attrs.battrs12.shape[0] * nbins13 * nbins23;
    // The walk from particle 2 meets each particle 1 many times: its line-of-sight frame is built once, here. Its legs
    // (1, 2) and (1, 3) are swept towards particle 1: their separations are taken with the opposite sign.
    const LOS_TYPE los = pairmath::get_count3_los(attrs.battrs12, attrs.battrs13);
    const bool from_particle1 = (centre == 0);
    const double sign = from_particle1 ? 1. : -1.;
    std::vector<double> frames1[9];
    if (with_poles && !from_particle1) {
        const long total1 = static_cast<long>(meshes[0].total_nparticles);
        for (auto& column : frames1) column.resize(meshes[0].total_nparticles);
#ifdef _OPENMP
#pragma omp parallel for num_threads(args.nthreads) schedule(static)
#endif
        for (long i1 = 0; i1 < total1; i1++) {
            double local_frame[3][3];
            pairmath::build_los_frame(mesh_sposition(meshes[0], i1), los, local_frame);
            for (int i = 0; i < 9; i++) frames1[i][i1] = local_frame[i / 3][i % 3];
        }
    }

    // How many candidates are swept at a time, and wide ones kept before the triplets with them are formed.
    constexpr size_t kChunk = 512;

#ifdef _OPENMP
#pragma omp parallel num_threads(args.nthreads)
#endif
    {
        // With multipoles, poles.size sums per bin; the projections are made of them at the end.
        std::vector<double> local(nbins * (with_poles ? poles.size : 1), 0.);
        // The legs to the close partners and, a chunk at a time, to the wide candidates; the pairs of the leg being swept.
        LegList close, wide;
        Count3CloseKept kept;
        // The bins and the weights of the triplets of a close partner, the rows of their third legs, and frames of particles 1.
        std::vector<int64_t> bin;
        std::vector<double> weight, third_rows, wide_frames[9], third_frames[9];
        Count3CloseRowSums row_sums;
        if (with_poles && from_particle1) {
            const size_t nwide = battrs[wide_axis]->shape[0];
            row_sums.sums.assign(nwide * hwy::RoundUpTo(poles.rows[wide_axis].ncolumns, kCount3CloseLanes) + kCount3CloseLanes, 0.);
            row_sums.filled.assign(nwide, 0);
        }
        // The frame of particle 1, one for all its legs.
        double local_frame[3][3] = {};
        const double *centre_frame[9], *frame[9];
        for (int i = 0; i < 9; i++) centre_frame[i] = &local_frame[i / 3][i % 3];
        size_t icentre = 0;

        // The rows of the legs of list, along axis ileg.
        const auto set_rows = [&](LegList& list, int ileg, const double* const* frames, bool one_frame) {
            const size_t size = list.size * poles.rows[ileg].ncolumns + kCount3CloseLanes;
            if (list.rows.size() < size) list.rows.resize(2 * size);
            const double* separation[3] = {list.separation[0].data(), list.separation[1].data(), list.separation[2].data()};
            count3close_rows(poles, ileg, separation, sign, frames, one_frame, list.size, list.rows.data());
        };

        // Gathers the frames of the legs index of sources (one column per coordinate) in outputs, to which frame then points.
        const auto gather_frames = [&](const std::vector<double>* sources, std::vector<double>* outputs, const int64_t* index, size_t size) {
            const double* source_columns[9];
            double* output_columns[9];
            for (int i = 0; i < 9; i++) {
                if (outputs[i].size() < size + kColumnPadding) outputs[i].resize(2 * (size + kColumnPadding));
                source_columns[i] = sources[i].data();
                frame[i] = output_columns[i] = outputs[i].data();
            }
            count3close_gather(source_columns, output_columns, 9, index, size);
        };

        // The triplets of the close partners with the wide candidates kept so far.
        const auto flush = [&]() {
            if (wide.size == 0) return;
            if (with_poles) {
                if (!from_particle1) gather_frames(frames1, wide_frames, wide.index.data(), wide.size);
                set_rows(wide, wide_axis, from_particle1 ? centre_frame : frame, from_particle1);
            }
            const double* ends[6];
            for (int iend = 0; iend < 6; iend++) ends[iend] = wide.ends[iend].data();
            const Count3CloseWide wide_columns{wide.bin.data(), wide.angular.data(), wide.frac.data(), wide.weight.data(), wide.negative.data()};
            if (bin.size() < wide.size) {
                bin.resize(2 * wide.size);
                weight.resize(2 * wide.size);
            }
            for (size_t iclose = 0; iclose < close.size; iclose++) {
                const double position[3] = {close.ends[0][iclose], close.ends[1][iclose], close.ends[2][iclose]};
                const double sposition[3] = {close.ends[3][iclose], close.ends[4][iclose], close.ends[5][iclose]};
                size_t ntriplets = count3close_pairs(legs[third_axis], position, sposition, ends, wide.size, attrs.nearer ? wide.s2.data() : nullptr, kept);
                ntriplets = recheck_pairs(legs[third_axis], *battrs[third_axis], angular, third_axis, *leg_mattrs[third_axis], position, sposition, ends, ntriplets, kept);
                if (ntriplets == 0) continue;
                Count3CloseShared shared;
                shared.weight = particles[centre].weight[icentre] * close.weight[iclose];
                shared.negative = particles[centre].negative_weight[icentre] * close.negative[iclose];
                shared.with_negative = meshes[0].index_value.size_negative_weight && meshes[1].index_value.size_negative_weight && meshes[2].index_value.size_negative_weight;
                shared.bin = close.bin[iclose] * bin_strides[close_axis];
                shared.wide_stride = bin_strides[wide_axis];
                shared.third_stride = bin_strides[third_axis];
                if (angular.size) {
                    shared.angular = &angular;
                    shared.close_axis = close_axis;
                    shared.wide_axis = wide_axis;
                    shared.third_axis = third_axis;
                    shared.close_angular = close.angular[iclose];
                    shared.close_frac = close.frac[iclose];
                }
                count3close_weights(shared, wide_columns, kept, ntriplets, bin.data(), weight.data());
                if (!with_poles) {
                    for (size_t itriplet = 0; itriplet < ntriplets; itriplet++) local[static_cast<size_t>(bin[itriplet])] += weight[itriplet];
                }
                else if (from_particle1) {
                    count3close_add_factorized(poles, close_axis == 0, close.rows.data() + iclose * poles.rows[close_axis].ncolumns, wide.rows.data(),
                                               wide.bin.data(), kept.index.data(), weight.data(), ntriplets, shared.bin, shared.wide_stride, row_sums, local.data());
                }
                else {
                    // The third leg, (1, 3), in the frame of particle 1, the wide candidate.
                    const size_t size = ntriplets * poles.rows[1].ncolumns + kCount3CloseLanes;
                    if (third_rows.size() < size) third_rows.resize(2 * size);
                    if (poles.rows[1].ellmax > 0) gather_frames(wide_frames, third_frames, kept.index.data(), ntriplets);
                    const double* separation[3] = {kept.separation[0].data(), kept.separation[1].data(), kept.separation[2].data()};
                    count3close_rows(poles, 1, separation, sign, frame, false, ntriplets, third_rows.data());
                    count3close_add_triplets(poles, wide.rows.data(), kept.index.data(), third_rows.data(), bin.data(), weight.data(), ntriplets, local.data());
                }
            }
            wide.size = 0;
        };

        // Sweeps the leg along axis from the centre to the particles of icatalog, into list; with chunked, forms the triplets
        // every kChunk legs.
        const auto sweep = [&](LegList& list, int axis, int icatalog, bool chunked) {
            const double* position = mesh_position(meshes[centre], icentre);
            const double* sposition = mesh_sposition(meshes[centre], icentre);
            const VectorMesh<double>& candidates = particles[icatalog];
            for_each_candidate_range(*mattrs[icatalog], meshes[icatalog], position, sposition, [&](size_t range_begin, size_t range_end) {
                for (size_t begin = range_begin; begin < range_end; begin += kChunk) {
                    const double* ends[6] = {&candidates.x[begin], &candidates.y[begin], &candidates.z[begin], &candidates.sx[begin], &candidates.sy[begin], &candidates.sz[begin]};
                    size_t nkept = count3close_pairs(legs[axis], position, sposition, ends, std::min(kChunk, range_end - begin), nullptr, kept);
                    nkept = recheck_pairs(legs[axis], *battrs[axis], angular, axis, *leg_mattrs[axis], position, sposition, ends, nkept, kept);
                    if (nkept) list.append(kept, nkept, candidates, begin);
                    if (chunked && list.size >= kChunk) flush();
                }
            });
        };

        const long ncentres = static_cast<long>(meshes[centre].total_nparticles);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
        for (long i = 0; i < ncentres; i++) {
            icentre = static_cast<size_t>(i);
            // The close partners first: most centres have none, and then the wide window is never swept.
            close.size = 0;
            sweep(close, close_axis, close_partner, false);
            if (close.size == 0) continue;
            if (with_poles && from_particle1) {
                pairmath::build_los_frame(mesh_sposition(meshes[0], icentre), los, local_frame);
                set_rows(close, close_axis, centre_frame, true);
            }
            sweep(wide, wide_axis, wide_candidate, true);
            flush();
        }

#ifdef _OPENMP
#pragma omp critical
#endif
        for (size_t ibin = 0; ibin < nbins; ibin++) {
            if (!with_poles) args.out[ibin] += local[ibin];
            for (const Count3CloseOutput& output : poles.outputs) args.out[ibin * layout.nprojs + output.projection] += output.norm * local[ibin * poles.size + output.sum];
        }
    }

    timer.write(args.timings);
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
