// Close triplet counts: see cpu/include/count3close.h, as cuda/src/count3close.cu.
//
// The legs (make_leg, pole_leg) and the traversals of cuda/src/count3close.cu:
// from each particle 1 for close_pair (1, 2) and (1, 3), from each particle 2
// for (2, 3). All enumerate the same triplets; the meshes must be sized for
// the strategy (see count3close.h).
//
// Each walk keeps the legs from the particle it is centred on to its close
// partners (a short list) and, a chunk at a time, to the wide candidates (a
// long one), and forms the triplets close partner by close partner: the third
// leg, between the two, from each close partner to the whole chunk. That
// innermost loop is vectorised (count3close_third_legs): the kernel keeps the
// pairs selected and bins them, or leaves the ones it cannot bin to the
// scalar path.
//
// Multi-ISA translation unit: foreach_target.h re-includes this file once per
// SIMD target for the third legs (Count3CloseThirdLegs), and
// count3close_third_legs dispatches to the best target the machine supports.
// The rest, in the HWY_ONCE part, is compiled once.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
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

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// The cell of s in table: floor((s - origin) inv_cell), within the table.
// separation_cell below computes the same, in scalar.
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


namespace {

using pairmath::build_los_frame;
using pairmath::clamp_unit;
using pairmath::dot3;
using pairmath::get_count3_los;
using pairmath::get_sep_bin_index;

// Where a leg's cos(theta) falls along its axis of the 3-dimensional angular
// upweight table (see angular_weight_index): axis 0 for the leg (1, 2), 1 for
// (1, 3), 2 for (2, 3). Found once per leg rather than once per triplet.
struct AngularAxis {
    int index = 0;
    double frac = 0.;
};

inline AngularAxis angular_axis(double costheta, const AngularWeight& angular, int idim) {
    AngularAxis axis;
    if (angular.size) axis.index = pairmath::angular_weight_index(costheta, angular, idim, &axis.frac);
    return axis;
}

// The weight of a triplet (cmath.h), with the 3-dimensional angular upweight
// at the table positions of the triangle's three cos(theta) -- the only place
// an N-dimensional angular table is used on either backend.
inline double get_triplet_weight(const double* value1, const double* value2, const double* value3,
                                 const IndexValue& index_value1, const IndexValue& index_value2,
                                 const IndexValue& index_value3, const AngularAxis& angular12,
                                 const AngularAxis& angular13, const AngularAxis& angular23,
                                 const WeightAttrs& wattrs) {
    double angular_weight = 1.;
    if (wattrs.angular.size) {
        const int index[3] = {angular12.index, angular13.index, angular23.index};
        const double frac[3] = {angular12.frac, angular13.frac, angular23.frac};
        angular_weight = pairmath::angular_weight_at<3>(index, frac, wattrs.angular);
    }
    return pairmath::get_triplet_weight(value1, value2, value3, index_value1, index_value2, index_value3, angular_weight);
}

// One leg of a triplet: its bin, -1 outside the binning (or for a variable
// that is not binned), 0 for a leg with no axis, and its cos(theta), which
// the angular weight needs on every leg, with where it falls in the table.
struct Leg {
    int bin = 0;
    double costheta = 1.;
    AngularAxis angular;
};

// Theta bins looked up from cos(theta) against the cosines of the edges
// (decreasing), without an arccosine per pair. Where cos(theta) lies within
// kGuard of an edge's cosine, the arccosine and get_sep_bin_index decide, so
// the bin is always the one they give: the two can only round apart there,
// by ~1e-15 at most.
struct CosThetaBins {
    static constexpr double kGuard = 16. * std::numeric_limits<double>::epsilon();
    std::vector<double> cos_edges;

    CosThetaBins(const BinAttrs& battrs, bool binned) {
        if (!binned || battrs.ndim == 0 || battrs.var[0] != VAR_THETA) return;
        for (size_t iedge = 0; iedge <= battrs.shape[0]; iedge++)
            cos_edges.push_back(std::cos(battrs.array[0][iedge] * DTORAD));
    }

    bool enabled() const { return !cos_edges.empty(); }

    int bin(double costheta, const BinAttrs& battrs) const {
        const int nbins = static_cast<int>(cos_edges.size()) - 1;
        if (costheta > cos_edges[0] + kGuard || costheta < cos_edges[nbins] - kGuard) return -1;
        int lo = 0, hi = nbins;
        while (lo + 1 < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (costheta <= cos_edges[mid]) lo = mid;
            else hi = mid;
        }
        if (std::abs(costheta - cos_edges[lo]) <= kGuard || std::abs(costheta - cos_edges[lo + 1]) <= kGuard)
            return get_sep_bin_index(std::acos(costheta) / DTORAD, battrs.array[0], nbins, battrs.bin[0], true);
        return lo;
    }
};

// The bin of a separation (s, or theta in degrees) along a binned axis, as
// get_sep_bin_index gives it, in constant time for edges of any spacing
// (BIN_CUSTOM), which get_sep_bin_index bisects, mispredicting most of its
// branches when the separations are spread over the bins: a uniform grid over
// the edges' range, its cells no wider than the narrowest bin (kMaxCells at
// most), holds the bin of each cell's lower end, from which the edges settle
// the bin in a step or two. Linear and logarithmic edges keep
// get_sep_bin_index's formula, which may round apart from the edges.
struct SeparationBins {
    static constexpr size_t kMaxCells = 1 << 16;
    const double* edges = nullptr;
    int nbins = 0;
    BIN_TYPE bin_type = BIN_LIN;
    std::vector<int64_t> cell_bins;
    double inv_cell = 0.;

    explicit SeparationBins(const BinAttrs& battrs) {
        if (battrs.ndim == 0) return;
        edges = battrs.array[0];
        nbins = static_cast<int>(battrs.shape[0]);
        bin_type = battrs.bin[0];
        const double range = (nbins > 0) ? edges[nbins] - edges[0] : 0.;
        if (bin_type != BIN_CUSTOM || !(range > 0.)) return;
        double min_width = range;
        for (int ibin = 0; ibin < nbins; ibin++) {
            const double width = edges[ibin + 1] - edges[ibin];
            if (width > 0.) min_width = std::min(min_width, width);
        }
        const size_t ncells = static_cast<size_t>(std::min(std::ceil(range / min_width), static_cast<double>(kMaxCells)));
        inv_cell = static_cast<double>(ncells) / range;
        cell_bins.resize(ncells);
        for (size_t icell = 0; icell < ncells; icell++) {
            const int ibin = pairmath::search_bin_index(edges[0] + static_cast<double>(icell) / inv_cell, edges, nbins);
            cell_bins[icell] = (ibin < 0) ? nbins - 1 : ibin;
        }
    }

    int bin(double value) const {
        if (cell_bins.empty()) return get_sep_bin_index(value, edges, nbins, bin_type, true);
        if (value < edges[0] || value >= edges[nbins]) return -1;
        const double cell = (value - edges[0]) * inv_cell;
        int64_t ibin = cell_bins[(cell < static_cast<double>(cell_bins.size())) ? static_cast<size_t>(cell) : cell_bins.size() - 1];
        while (value < edges[ibin]) ibin--;
        while (value >= edges[ibin + 1]) ibin++;
        return static_cast<int>(ibin);
    }
};

inline Leg make_leg(const BinAttrs& battrs, bool binned, const MeshAttrs& mattrs,
                    const double* sposition1, const double* sposition2,
                    const double* position1, const double* position2,
                    const CosThetaBins& cos_bins, const SeparationBins& separation_bins,
                    const AngularWeight& angular, int angular_idim) {
    Leg leg;
    leg.costheta = clamp_unit(dot3(sposition1, sposition2));
    if (binned) {
        if (cos_bins.enabled()) {
            leg.bin = cos_bins.bin(leg.costheta, battrs);
        }
        else {
            const VAR_TYPE var = battrs.var[0];
            if (var == VAR_S || var == VAR_POLE) {
                double diff[NDIM];
                difference(diff, position2, position1, mattrs);
                leg.bin = separation_bins.bin(std::sqrt(dot3(diff, diff)));
            }
            else if (var == VAR_THETA) {
                leg.bin = separation_bins.bin(std::acos(leg.costheta) / DTORAD);
            }
            else {
                leg.bin = -1;
            }
        }
        if (leg.bin < 0) return leg;
    }
    leg.angular = angular_axis(leg.costheta, angular, angular_idim);
    return leg;
}

// One leg of a triplet with multipoles, from its two ends alone: the bin,
// cos(theta) and where it falls in the angular upweight table, the cosine of
// the separation to the line of sight (mu), its two transverse components and
// their norm, computed with the operations of make_leg in
// cuda/src/count3close.cu, in its order. The leg's Pbar_ell^m(mu), for the
// multipoles of its axis only (m <= ell), go to a separate flat array, see
// pole_leg.
struct PoleLeg {
    int bin = -1;
    double costheta = 1.;
    AngularAxis angular;
    double mu = 0., x = 0., y = 0., rho = 0.;
};

// The direction of a leg of separation diff, of norm r, in local_frame: mu,
// its transverse components and their norm, and its Pbar_ell^m(mu), kept in
// pbar in the order of the axis's multipoles, ell by ell, m = 0, ..., ell:
// ell_offsets[ell] gives where each ell starts, -1 for an ell the axis does
// not have. Only the orders m <= mmax,
// which couple the two legs, are computed (the others are never read), by the
// recursions over ell at fixed m, as count3 does; the transverse components
// only when mmax > 0, and the direction not at all for ellmax = 0, as no
// multipole reads them then. A leg of zero separation points along the line
// of sight.
inline void set_pole_direction(PoleLeg& leg, double* pbar, const double diff[NDIM], double r,
                               const double local_frame[3][3], int ellmax, const int* ell_offsets,
                               int mmax, const Count3PbarRecursion& pbar_recursion) {
    // Pbar_0^0 = 1 is all a monopole leg has.
    if (ellmax == 0) {
        pbar[ell_offsets[0]] = 1.;
        return;
    }

    double rhat[NDIM];
    if (r == 0.) {
        for (int icoord = 0; icoord < NDIM; icoord++) rhat[icoord] = local_frame[0][icoord];
    }
    else {
        for (int icoord = 0; icoord < NDIM; icoord++) rhat[icoord] = diff[icoord] / r;
    }
    double mu = 0.;
    for (int icoord = 0; icoord < NDIM; icoord++) mu += rhat[icoord] * local_frame[0][icoord];
    leg.mu = clamp_unit(mu);
    if (mmax > 0) {
        for (int icoord = 0; icoord < NDIM; icoord++) {
            leg.x += rhat[icoord] * local_frame[1][icoord];
            leg.y += rhat[icoord] * local_frame[2][icoord];
        }
        leg.rho = std::sqrt(std::max(0., 1. - leg.mu * leg.mu));
    }

    // Pbar_m^m = diagonal[m] rho Pbar_{m-1}^{m-1}, rho being sqrt(1 - mu^2).
    double pbar_mm = 1.;
    for (int m = 0; m <= mmax; m++) {
        if (m > 0) pbar_mm *= pbar_recursion.diagonal[m] * leg.rho;
        double pbar_previous = 0., pbar_ell = pbar_mm;
        for (int ell = m; ell <= ellmax; ell++) {
            if (ell == m + 1) {
                pbar_previous = pbar_ell;
                pbar_ell = pbar_recursion.first[m] * leg.mu * pbar_ell;
            }
            else if (ell > m + 1) {
                const double pbar_next = pbar_recursion.up[ell][m][0] * leg.mu * pbar_ell - pbar_recursion.up[ell][m][1] * pbar_previous;
                pbar_previous = pbar_ell;
                pbar_ell = pbar_next;
            }
            const int offset = ell_offsets[ell];
            if (offset >= 0) pbar[offset + m] = pbar_ell;
        }
    }
}

// One leg with multipoles, from its two ends: its bin, cos(theta) and angular
// axis and, within the binning, its direction (set_pole_direction). Returns
// the leg; its bin is -1 outside the binning.
inline PoleLeg pole_leg(double* pbar, const BinAttrs& battrs, const MeshAttrs& mattrs,
                        const double* sposition1, const double* sposition2,
                        const double* position1, const double* position2,
                        const double local_frame[3][3], int ellmax, const int* ell_offsets,
                        int mmax, const Count3PbarRecursion& pbar_recursion,
                        const SeparationBins& separation_bins, const AngularWeight& angular, int angular_idim) {
    PoleLeg leg;
    leg.costheta = clamp_unit(dot3(sposition1, sposition2));
    const VAR_TYPE var = battrs.var[0];
    double diff[NDIM];
    double r = 0.;
    double value;
    if (var == VAR_S || var == VAR_POLE) {
        difference(diff, position2, position1, mattrs);
        r = std::sqrt(dot3(diff, diff));
        value = r;
    }
    else if (var == VAR_THETA) {
        value = std::acos(leg.costheta) / DTORAD;
    }
    else return leg;
    leg.bin = separation_bins.bin(value);
    if (leg.bin < 0) return leg;
    leg.angular = angular_axis(leg.costheta, angular, angular_idim);
    set_pole_direction(leg, pbar, diff, r, local_frame, ellmax, ell_offsets, mmax, pbar_recursion);
    return leg;
}

// A leg as a triplet reads it: its bin, angular axis, transverse components
// and norm, and Pbar (with multipoles).
struct LegView {
    int bin = 0;
    AngularAxis angular;
    double x = 0., y = 0., rho = 0.;
    const double* pbar = nullptr;
};

// A particle's individual weight (1 without) and negative weight (0 without).
inline double individual_weight(const Mesh& mesh, size_t iparticle) {
    return mesh.index_value.size_individual_weight ? mesh_value(mesh, iparticle)[mesh.index_value.start_individual_weight] : 1.;
}

inline double negative_weight(const Mesh& mesh, size_t iparticle) {
    return mesh.index_value.size_negative_weight ? mesh_value(mesh, iparticle)[mesh.index_value.start_negative_weight] : 0.;
}

// The legs a walk keeps from the particle it is centred on to the particles
// of one catalogue, with their far ends: index in their mesh, weights, and
// position and position on the sphere, SoA, for the third leg. npbar Pbar
// per leg with multipoles, none without.
struct LegList {
    size_t npbar = 0;
    std::vector<size_t> index;
    std::vector<int> bin;
    std::vector<AngularAxis> angular;
    std::vector<double> weight, negative, x, y, rho, pbar;
    std::vector<double> ends[6];

    size_t size() const { return index.size(); }

    void clear() {
        index.clear(); bin.clear(); angular.clear();
        weight.clear(); negative.clear(); x.clear(); y.clear(); rho.clear(); pbar.clear();
        for (auto& end : ends) end.clear();
    }

    void push(size_t iparticle, const Mesh& mesh, int leg_bin, const AngularAxis& leg_angular,
              double leg_x, double leg_y, double leg_rho, const double* leg_pbar) {
        index.push_back(iparticle);
        bin.push_back(leg_bin);
        angular.push_back(leg_angular);
        weight.push_back(individual_weight(mesh, iparticle));
        negative.push_back(negative_weight(mesh, iparticle));
        x.push_back(leg_x);
        y.push_back(leg_y);
        rho.push_back(leg_rho);
        pbar.insert(pbar.end(), leg_pbar, leg_pbar + npbar);
        for (int icoord = 0; icoord < 3; icoord++) {
            ends[icoord].push_back(mesh_position(mesh, iparticle)[icoord]);
            ends[3 + icoord].push_back(mesh_sposition(mesh, iparticle)[icoord]);
        }
    }

    LegView view(size_t ileg) const {
        return {bin[ileg], angular[ileg], x[ileg], y[ileg], rho[ileg], pbar.data() + ileg * npbar};
    }
};

constexpr size_t kMaxTableCells = 1 << 16;

// The kernel's cells (SeparationCell, CosineCell), in scalar.
inline size_t separation_cell(double s, const Count3CloseEdgeTable& table) {
    const double cell = std::floor((s - table.origin) * table.inv_cell);
    return static_cast<size_t>(std::min(std::max(cell, 0.), static_cast<double>(table.base.size() - 1)));
}

inline size_t cosine_cell(double costheta, const Count3CloseEdgeTable& table) {
    const double x = std::max(1. - costheta, table.x_min);
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof(double));
    return static_cast<size_t>(std::min<uint64_t>((bits - table.bits_min) >> table.shift, table.base.size() - 1));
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
    double min_width = range;
    for (int64_t ibin = 0; ibin < nbins; ibin++) {
        const double width = edges[ibin + 1] - edges[ibin];
        if (width > 0.) min_width = std::min(min_width, width);
    }
    const size_t ncells = static_cast<size_t>(std::min(std::ceil(2. * range / min_width), static_cast<double>(kMaxTableCells - 1))) + 1;
    table.origin = edges[0];
    table.inv_cell = static_cast<double>(ncells - 1) / range;
    table.base.resize(ncells);
    fill_edge_table(table, ncells, edges, nbins, false, [&](double s) { return separation_cell(s, table); });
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
    uint64_t bits_max;
    std::memcpy(&table.bits_min, &table.x_min, sizeof(double));
    std::memcpy(&bits_max, &x_max, sizeof(double));
    // A cell of 2^-m of an octave's mantissa spans at most 1.45 2^-m octaves.
    int mantissa_bits = std::isfinite(min_octaves) ? static_cast<int>(std::ceil(std::log2(4.5 / min_octaves))) : 0;
    mantissa_bits = std::min(std::max(mantissa_bits, 0), 20);
    while (mantissa_bits > 0 && ((bits_max - table.bits_min) >> (52 - mantissa_bits)) >= kMaxTableCells) mantissa_bits--;
    table.shift = 52 - mantissa_bits;
    const size_t ncells = static_cast<size_t>((bits_max - table.bits_min) >> table.shift) + 1;
    table.base.resize(ncells);
    auto cell_of = [&](double costheta) { return cosine_cell(costheta, table); };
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

}  // namespace

void count3close(const Count3Args& args) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    Mesh mesh1{}, mesh2{}, mesh3{};
    const FreeMeshesAtExit free_meshes{&mesh1, &mesh2, &mesh3};
    mesh1 = set_mesh(args.p1, args.attrs.mattrs1, args.nthreads);
    mesh2 = set_mesh(args.p2, args.attrs.mattrs2, args.nthreads);
    mesh3 = set_mesh(args.p3, args.attrs.mattrs3, args.nthreads);

    const auto t1 = Clock::now();

    const Count3PoleLayout layout =
        make_count3_pole_layout(args.attrs.battrs12, args.attrs.battrs13, args.attrs.battrs23, args.attrs.ells);
    const size_t csize = layout.csize;

    const LOS_TYPE los = get_count3_los(args.attrs.battrs12, args.attrs.battrs13);
    const Count3Attrs& at = args.attrs;
    // Nothing is counted without both of these axes.
    if (at.battrs12.ndim == 0 || at.battrs13.ndim == 0) return;

    // The (1, 2) and (1, 3) tests, and the (2, 3) ones, shared by every strategy.
    auto keep12 = [&](const double* s1, const double* s2, const double* p1, const double* p2) {
        if (!is_selected_pair(s1, s2, p1, p2, at.sattrs12, at.mattrs2)) return false;
        return !(at.veto12.ndim && is_selected_pair(s1, s2, p1, p2, at.veto12, at.mattrs2));
    };
    auto keep13 = [&](const double* s1, const double* s3, const double* p1, const double* p3) {
        if (!is_selected_pair(s1, s3, p1, p3, at.sattrs13, at.mattrs3)) return false;
        return !(at.veto13.ndim && is_selected_pair(s1, s3, p1, p3, at.veto13, at.mattrs3));
    };
    auto keep23 = [&](const double* s2, const double* s3, const double* p2, const double* p3) {
        if (!is_selected_pair(s2, s3, p2, p3, at.sattrs23, at.mattrs3)) return false;
        return !(at.veto23.ndim && is_selected_pair(s2, s3, p2, p3, at.veto23, at.mattrs3));
    };

    // Without multipoles (no pole axis, or a (2, 3) axis, which is binned
    // without them), a triplet is its three legs' bins and cos(theta), and
    // each leg only depends on its two ends: it is computed once, where the
    // walk fixes them, rather than once per triplet, and a pair outside the
    // binning is dropped there. With multipoles, likewise for the legs
    // (1, 2) and (1, 3) (PoleLeg).
    const bool has_third = (at.battrs23.ndim > 0);
    const bool fast = has_third || (layout.nprojs == 0);
    const size_t n13 = at.battrs13.shape[0], n23 = has_third ? at.battrs23.shape[0] : 1;
    const CosThetaBins cos_bins12(at.battrs12, true), cos_bins13(at.battrs13, true), cos_bins23(at.battrs23, has_third);
    const SeparationBins separation_bins12(at.battrs12), separation_bins13(at.battrs13), separation_bins23(at.battrs23);
    const AngularWeight& angular = at.wattrs.angular;
    auto leg12 = [&](size_t i1, size_t i2) { return make_leg(at.battrs12, true, at.mattrs2, mesh_sposition(mesh1, i1), mesh_sposition(mesh2, i2), mesh_position(mesh1, i1), mesh_position(mesh2, i2), cos_bins12, separation_bins12, angular, 0); };
    auto leg13 = [&](size_t i1, size_t i3) { return make_leg(at.battrs13, true, at.mattrs3, mesh_sposition(mesh1, i1), mesh_sposition(mesh3, i3), mesh_position(mesh1, i1), mesh_position(mesh3, i3), cos_bins13, separation_bins13, angular, 1); };
    auto leg23 = [&](size_t i2, size_t i3) { return make_leg(at.battrs23, has_third, at.mattrs3, mesh_sposition(mesh2, i2), mesh_sposition(mesh3, i3), mesh_position(mesh2, i2), mesh_position(mesh3, i3), cos_bins23, separation_bins23, angular, 2); };
    // Count3Attrs.nearer: the particle outside the close pair must be at least
    // as near the first particle of the pair as the second.
    auto is_nearer = [&](size_t i1, size_t i2, size_t i3) {
        if (!at.nearer) return true;
        const double* p1 = mesh_position(mesh1, i1);
        const double* p2 = mesh_position(mesh2, i2);
        const double* p3 = mesh_position(mesh3, i3);
        double diff_first[NDIM], diff_second[NDIM];
        if (args.close_pair == 12) {
            difference(diff_first, p3, p1, at.mattrs3);
            difference(diff_second, p3, p2, at.mattrs3);
        }
        else if (args.close_pair == 13) {
            difference(diff_first, p2, p1, at.mattrs2);
            difference(diff_second, p2, p3, at.mattrs3);
        }
        else {
            difference(diff_first, p1, p2, at.mattrs2);
            difference(diff_second, p1, p3, at.mattrs3);
        }
        return dot3(diff_first, diff_first) <= dot3(diff_second, diff_second);
    };
    // With multipoles, the legs (1, 2) and (1, 3) are computed once where the
    // walk fixes them too (pole_leg), with their Pbar_ell^m; a triplet then
    // only combines them through the azimuthal angle between them, with the
    // operations of add_triplet in cuda/src/count3close.cu, in its order.
    // Where each ell's Pbar start in a leg's array (-1 for an ell the leg does
    // not have), and how many Pbar a leg has.
    int ell_offsets1[MMAX_SIZE], ell_offsets2[MMAX_SIZE];
    std::fill(ell_offsets1, ell_offsets1 + MMAX_SIZE, -1);
    std::fill(ell_offsets2, ell_offsets2 + MMAX_SIZE, -1);
    size_t npbar1 = 0, npbar2 = 0;
    for (size_t iell = 0; iell < layout.nells1; iell++) { ell_offsets1[layout.ells1[iell]] = static_cast<int>(npbar1); npbar1 += layout.ells1[iell] + 1; }
    for (size_t iell = 0; iell < layout.nells2; iell++) { ell_offsets2[layout.ells2[iell]] = static_cast<int>(npbar2); npbar2 += layout.ells2[iell] + 1; }
    // The highest azimuthal order that couples the two legs: no Pbar of a higher order is ever read.
    const int global_mmax = std::min(layout.ellmax1, layout.ellmax2);
    // The (ell1, ell2, m) terms with an output, in the order of the loops of add_triplet in cuda/src/count3close.cu (m, then
    // ell1, then ell2), so that a triplet only visits these: where the legs' Pbar_ell1^m and Pbar_ell2^m sit, the
    // normalization sqrt((2 ell1 + 1) (2 ell2 + 1)), and the output slots of the cos and sin parts, -1 if not accumulated.
    // Projections are in the order of the layout: (ell1, ell2), then cos m = 0..min(ell1, ell2) and sin m = 1..min(ell1, ell2).
    struct PoleTerm {
        int m, pbar_offset1, pbar_offset2;
        double norm;
        int icos, isin;
    };
    std::vector<PoleTerm> pole_terms;
    for (int m = 0; m <= global_mmax; m++) {
        size_t proj_offset = 0;
        for (size_t iell1 = 0; iell1 < layout.nells1; iell1++) {
            const int ell1 = static_cast<int>(layout.ells1[iell1]);
            for (size_t iell2 = 0; iell2 < layout.nells2; iell2++) {
                const int ell2 = static_cast<int>(layout.ells2[iell2]);
                const size_t iproj = proj_offset;
                proj_offset += 2 * std::min(ell1, ell2) + 1;
                if (ell1 < m || ell2 < m) continue;
                const int icos = layout.output_index[iproj + static_cast<size_t>(m)];
                const int isin = (m > 0) ? layout.output_index[iproj + static_cast<size_t>(std::min(ell1, ell2) + m)] : -1;
                if (icos < 0 && isin < 0) continue;
                pole_terms.push_back({m, ell_offsets1[ell1] + m, ell_offsets2[ell2] + m,
                                      std::sqrt(static_cast<double>((2 * ell1 + 1) * (2 * ell2 + 1))), icos, isin});
            }
        }
    }
    const Count3PbarRecursion pbar_recursion = make_count3_pbar_recursion();
    auto pole_leg12 = [&](double* pbar, const double local_frame[3][3], size_t i1, size_t i2) {
        return pole_leg(pbar, at.battrs12, at.mattrs2, mesh_sposition(mesh1, i1), mesh_sposition(mesh2, i2), mesh_position(mesh1, i1), mesh_position(mesh2, i2),
                        local_frame, layout.ellmax1, ell_offsets1, global_mmax, pbar_recursion, separation_bins12, angular, 0);
    };
    auto pole_leg13 = [&](double* pbar, const double local_frame[3][3], size_t i1, size_t i3) {
        return pole_leg(pbar, at.battrs13, at.mattrs3, mesh_sposition(mesh1, i1), mesh_sposition(mesh3, i3), mesh_position(mesh1, i1), mesh_position(mesh3, i3),
                        local_frame, layout.ellmax2, ell_offsets2, global_mmax, pbar_recursion, separation_bins13, angular, 1);
    };
    // Adds the multipoles of a triplet of weight weight to its bin's, which
    // only couple the legs (1, 2) and (1, 3) through the azimuthal angle
    // between them.
    auto add_poles = [&](double* counts_bin, double weight, const LegView& l12, const LegView& l13) {
        // Order by order, cos(m dphi) and sin(m dphi) by angle addition.
        double cos_m[MMAX_SIZE] = {1.}, sin_m[MMAX_SIZE] = {0.};
        if (global_mmax > 0) {
            double cdphi = 1., sdphi = 0.;
            if (l12.rho > 1e-12 && l13.rho > 1e-12) {
                const double inv = 1. / (l12.rho * l13.rho);
                cdphi = clamp_unit((l12.x * l13.x + l12.y * l13.y) * inv);
                sdphi = clamp_unit((l12.y * l13.x - l12.x * l13.y) * inv);
            }
            for (int m = 1; m <= global_mmax; m++) {
                cos_m[m] = cdphi * cos_m[m - 1] - sdphi * sin_m[m - 1];
                sin_m[m] = sdphi * cos_m[m - 1] + cdphi * sin_m[m - 1];
            }
        }
        for (const PoleTerm& term : pole_terms) {
            const double amp = term.norm * (weight * l12.pbar[term.pbar_offset1]) * l13.pbar[term.pbar_offset2];
            if (term.icos >= 0) counts_bin[term.icos] += amp * cos_m[term.m];
            if (term.isin >= 0) counts_bin[term.isin] += amp * sin_m[term.m];
        }
    };
    // Adds a triplet, from its three legs: one bin without multipoles, else its multipoles.
    auto add_triplet = [&](double* local, const LegView& l12, const LegView& l13, const LegView& l23, size_t i1, size_t i2, size_t i3) {
        if (!is_nearer(i1, i2, i3)) return;
        const double weight = get_triplet_weight(mesh_value(mesh1, i1), mesh_value(mesh2, i2), mesh_value(mesh3, i3), mesh1.index_value, mesh2.index_value, mesh3.index_value, l12.angular, l13.angular, l23.angular, at.wattrs);
        if (fast) local[((static_cast<size_t>(l12.bin) * n13) + static_cast<size_t>(l13.bin)) * n23 + static_cast<size_t>(l23.bin)] += weight;
        else add_poles(local + (static_cast<size_t>(l12.bin) * n13 + static_cast<size_t>(l13.bin)) * layout.nprojs, weight, l12, l13);
    };
    // With multipoles, the walk from particle 2 meets each particle 1 many times: its line-of-sight frame is built once, here.
    std::vector<double> frames1;
    if (args.close_pair == 23 && !fast) {
        frames1.resize(9 * mesh1.total_nparticles);
        const long total1 = static_cast<long>(mesh1.total_nparticles);
#ifdef _OPENMP
#pragma omp parallel for num_threads(args.nthreads) schedule(static)
#endif
        for (long i1 = 0; i1 < total1; i1++)
            build_los_frame(mesh_sposition(mesh1, i1), los, reinterpret_cast<double (*)[3]>(frames1.data() + 9 * i1));
    }
    auto frame1 = [&](size_t i1) { return reinterpret_cast<const double (*)[3]>(frames1.data() + 9 * i1); };

    // The third leg: (2, 3), between the close partner and the wide candidate,
    // for the walks from particle 1; (1, 3), between the wide candidate and
    // the close partner, for the walk from particle 2. The kernel bins it
    // where it can; with multipoles on it, the kept loop then adds its
    // direction. Where it cannot -- theta bins in its pole leg (an
    // arccosine), bins with neither a formula nor a table, an angular axis
    // without custom edges -- it keeps the pairs selected and within the range
    // of the bins, and leaves each to the scalar path.
    const bool third_is_23 = (args.close_pair != 23);
    Count3CloseThirdLeg third;
    {
        const SelectionAttrs& selection = third_is_23 ? at.sattrs23 : at.sattrs13;
        const SelectionAttrs& veto = third_is_23 ? at.veto23 : at.veto13;
        const BinAttrs& battrs = third_is_23 ? at.battrs23 : at.battrs13;
        const bool binned = third_is_23 ? has_third : true;
        const int angular_idim = third_is_23 ? 2 : 1;
        for (const auto* sattrs : {&selection, &veto}) {
            auto& ranges = (sattrs == &selection) ? third.selection : third.veto;
            for (size_t idim = 0; idim < sattrs->ndim; idim++) {
                if (sattrs->var[idim] == VAR_THETA) ranges.push_back({true, sattrs->smin[idim], sattrs->smax[idim]});
                else if (sattrs->var[idim] == VAR_S) ranges.push_back({false, sattrs->smin[idim] * sattrs->smin[idim], sattrs->smax[idim] * sattrs->smax[idim]});
                // is_selected_pair ignores the other variables: a veto on them alone vetoes every pair.
                else if (sattrs == &veto) ranges.push_back({true, -INFINITY, INFINITY});
            }
        }
        if (binned) {
            const VAR_TYPE var = battrs.var[0];
            const SeparationBins& separation_bins = third_is_23 ? separation_bins23 : separation_bins13;
            if (var == VAR_THETA && (third_is_23 || fast)) {
                third.binning = Count3CloseThirdLeg::kTheta;
                third.cos_edges = (third_is_23 ? cos_bins23 : cos_bins13).cos_edges;
                third.table = make_cosine_table(third.cos_edges.data(), static_cast<int64_t>(third.cos_edges.size()) - 1, true, CosThetaBins::kGuard);
                third.guard = CosThetaBins::kGuard;
            }
            else if ((var == VAR_S || var == VAR_POLE) && battrs.bin[0] == BIN_LIN) {
                third.binning = Count3CloseThirdLeg::kLinear;
                third.edges = battrs.array[0];
                third.nbins = static_cast<int64_t>(battrs.shape[0]);
            }
            else if ((var == VAR_S || var == VAR_POLE) && !separation_bins.cell_bins.empty()) {
                third.binning = Count3CloseThirdLeg::kTable;
                third.edges = battrs.array[0];
                third.nbins = static_cast<int64_t>(battrs.shape[0]);
                third.table = make_separation_table(third.edges, third.nbins);
            }
            else {
                third.recheck_all = true;
            }
        }
        if (angular.size) {
            if (angular.sep_is_edges[angular_idim] && angular.bin[angular_idim] == BIN_CUSTOM) {
                third.angular_edges = angular.sep[angular_idim];
                third.angular_nbins = static_cast<int64_t>(angular.shape[angular_idim]);
                third.angular_table = make_cosine_table(third.angular_edges, third.angular_nbins, false, 0.);
            }
            else {
                third.recheck_all = true;
            }
        }
        if (third.recheck_all) {
            third.binning = Count3CloseThirdLeg::kUnbinned;
            third.angular_nbins = 0;
            // The range of the bins, with margins no rounding crosses, as a selection.
            if (binned) {
                const VAR_TYPE var = battrs.var[0];
                const double edge_min = battrs.array[0][0], edge_max = battrs.array[0][battrs.shape[0]];
                if (var == VAR_S || var == VAR_POLE)
                    third.selection.push_back({false, edge_min * edge_min * (1. - 1e-12), edge_max * edge_max * (1. + 1e-12)});
                else if (var == VAR_THETA)
                    third.selection.push_back({true, (edge_max < 180.) ? std::cos(edge_max * DTORAD) - 1e-12 : -INFINITY,
                                               (edge_min > 0.) ? std::cos(edge_min * DTORAD) + 1e-12 : INFINITY});
            }
        }
        third.periodic = at.mattrs3.periodic;
        for (int axis = 0; axis < 3; axis++) third.boxsize[axis] = at.mattrs3.boxsize[axis];
    }
    // Pbar_0^0 of a monopole third leg (1, 3), as pole_leg leaves it.
    const double unit_pbar[1] = {1.};
    // Where the close, wide and third legs go: the strides of their bins in
    // the counts (the (2, 3) leg is not an axis with multipoles), and their
    // axes of the angular upweight table. For the strategies (1, 2), (1, 3)
    // and (2, 3), the close leg is (1, 2), (1, 3) and (2, 3); the wide one
    // (1, 3), (1, 2) and (1, 2); the third one (2, 3), (2, 3) and (1, 3).
    const size_t stride12 = fast ? n13 * n23 : n13, stride13 = fast ? n23 : 1, stride23 = fast ? 1 : 0;
    const size_t close_stride = (args.close_pair == 12) ? stride12 : (args.close_pair == 13) ? stride13 : stride23;
    const size_t wide_stride = (args.close_pair == 12) ? stride13 : stride12;
    const size_t third_stride = third_is_23 ? stride23 : stride13;
    const int close_axis = (args.close_pair == 12) ? 0 : (args.close_pair == 13) ? 1 : 2;
    const int wide_axis = (args.close_pair == 12) ? 1 : 0;
    const int third_axis = third_is_23 ? 2 : 1;
    // The weights multiply in the order of get_triplet_weight, particles 1, 2 and
    // 3: the close partner second for the strategy (1, 2), else last (the
    // centre and the wide candidate commute for (2, 3)).
    const bool close_second = (args.close_pair == 12);
    const bool with_negative = mesh1.index_value.size_negative_weight && mesh2.index_value.size_negative_weight && mesh3.index_value.size_negative_weight;

    // How many wide candidates are kept before the triplets with them are formed.
    constexpr size_t kChunk = 512;

#ifdef _OPENMP
#pragma omp parallel num_threads(args.nthreads)
#endif
    {
        std::vector<double> local(csize, 0.);
        // The legs to the close partners and, a chunk at a time, to the wide
        // candidates; for (1, 2), the close partners are particles 2 and the
        // wide candidates particles 3; for (1, 3), the reverse; for (2, 3),
        // particles 3 and particles 1.
        LegList close, wide;
        if (!fast) {
            close.npbar = (args.close_pair == 12) ? npbar1 : (args.close_pair == 13) ? npbar2 : 0;
            wide.npbar = (args.close_pair == 12) ? npbar2 : npbar1;
        }
        std::vector<double> pbar(std::max(npbar1, npbar2) + 1), pbar_third(npbar2 + 1);
        Count3CloseKept kept;
        // The particle the walk is centred on, and its weights.
        size_t centre = 0;
        double centre_weight = 1., centre_negative = 0.;

        // The scalar third leg, from close partner iclose to wide candidate
        // iwide: false if the pair is not selected or out of the binning.
        auto scalar_third_leg = [&](size_t iclose, size_t iwide, LegView& view) {
            if (third_is_23) {
                const size_t i2 = (args.close_pair == 12) ? close.index[iclose] : wide.index[iwide];
                const size_t i3 = (args.close_pair == 12) ? wide.index[iwide] : close.index[iclose];
                if (!keep23(mesh_sposition(mesh2, i2), mesh_sposition(mesh3, i3), mesh_position(mesh2, i2), mesh_position(mesh3, i3))) return false;
                const Leg leg = leg23(i2, i3);
                view = {leg.bin, leg.angular, 0., 0., 0., nullptr};
                return leg.bin >= 0;
            }
            const size_t i1 = wide.index[iwide], i3 = close.index[iclose];
            if (!keep13(mesh_sposition(mesh1, i1), mesh_sposition(mesh3, i3), mesh_position(mesh1, i1), mesh_position(mesh3, i3))) return false;
            if (fast) {
                const Leg leg = leg13(i1, i3);
                view = {leg.bin, leg.angular, 0., 0., 0., nullptr};
                return leg.bin >= 0;
            }
            const PoleLeg leg = pole_leg13(pbar_third.data(), frame1(i1), i1, i3);
            view = {leg.bin, leg.angular, leg.x, leg.y, leg.rho, pbar_third.data()};
            return leg.bin >= 0;
        };
        // The triplet of close partner iclose and wide candidate iwide with its third leg.
        auto add = [&](size_t iclose, size_t iwide, const LegView& third_leg) {
            const LegView close_leg = close.view(iclose), wide_leg = wide.view(iwide);
            if (args.close_pair == 12)
                add_triplet(local.data(), close_leg, wide_leg, third_leg, centre, close.index[iclose], wide.index[iwide]);
            else if (args.close_pair == 13)
                add_triplet(local.data(), wide_leg, close_leg, third_leg, centre, wide.index[iwide], close.index[iclose]);
            else
                add_triplet(local.data(), wide_leg, third_leg, close_leg, wide.index[iwide], centre, close.index[iclose]);
        };
        // The triplets of the close partners with the chunk of wide candidates kept so far.
        auto flush = [&]() {
            if (wide.size() == 0) return;
            const double* ends[6];
            for (int iend = 0; iend < 6; iend++) ends[iend] = wide.ends[iend].data();
            for (size_t iclose = 0; iclose < close.size(); iclose++) {
                LegView third_leg;
                const double position[3] = {close.ends[0][iclose], close.ends[1][iclose], close.ends[2][iclose]};
                const double sposition[3] = {close.ends[3][iclose], close.ends[4][iclose], close.ends[5][iclose]};
                const size_t nkept = count3close_third_legs(third, position, sposition, ends, wide.size(), kept);
                // What the triplets with this close partner share, then
                // each one's weight, as get_triplet_weight computes it, and bin.
                const size_t close_offset = static_cast<size_t>(close.bin[iclose]) * close_stride;
                const double close_weight = close.weight[iclose], close_negative = close.negative[iclose];
                const double centre_close_weight = centre_weight * close_weight, centre_close_negative = centre_negative * close_negative;
                int angular_index[3];
                double angular_frac[3];
                angular_index[close_axis] = close.angular[iclose].index;
                angular_frac[close_axis] = close.angular[iclose].frac;
                angular_frac[third_axis] = 0.;
                for (size_t ikept = 0; ikept < nkept; ikept++) {
                    const size_t iwide = static_cast<size_t>(kept.index[ikept]);
                    const int64_t third_bin = kept.bin[ikept];
                    if (third_bin == Count3CloseKept::kRecheck) {
                        if (scalar_third_leg(iclose, iwide, third_leg)) add(iclose, iwide, third_leg);
                        continue;
                    }
                    if (at.nearer) {
                        // The particles 1, 2 and 3, as add orders them.
                        const size_t iclose_particle = close.index[iclose], iwide_particle = wide.index[iwide];
                        const bool nearer = (args.close_pair == 12) ? is_nearer(centre, iclose_particle, iwide_particle)
                                          : (args.close_pair == 13) ? is_nearer(centre, iwide_particle, iclose_particle)
                                          : is_nearer(iwide_particle, centre, iclose_particle);
                        if (!nearer) continue;
                    }
                    double weight = close_second ? centre_close_weight * wide.weight[iwide] : (centre_weight * wide.weight[iwide]) * close_weight;
                    if (angular.size) {
                        angular_index[wide_axis] = wide.angular[iwide].index;
                        angular_frac[wide_axis] = wide.angular[iwide].frac;
                        angular_index[third_axis] = static_cast<int>(kept.angular[ikept]);
                        weight *= pairmath::angular_weight_at<3>(angular_index, angular_frac, angular);
                    }
                    if (with_negative)
                        weight -= close_second ? centre_close_negative * wide.negative[iwide] : (centre_negative * wide.negative[iwide]) * close_negative;
                    const size_t ibin = close_offset + static_cast<size_t>(wide.bin[iwide]) * wide_stride + static_cast<size_t>(third_bin) * third_stride;
                    if (fast) {
                        local[ibin] += weight;
                        continue;
                    }
                    // Multipoles on the legs (1, 2) and (1, 3). The third leg, when it
                    // is one of them, the (1, 3) leg of the walk from particle 2, is
                    // projected in the frame of particle 1, as pole_leg13 does.
                    third_leg = {static_cast<int>(third_bin), {}, 0., 0., 0., unit_pbar};
                    if (!third_is_23 && layout.ellmax2 > 0) {
                        const size_t i1 = wide.index[iwide], i3 = close.index[iclose];
                        double diff[NDIM];
                        difference(diff, mesh_position(mesh3, i3), mesh_position(mesh1, i1), at.mattrs3);
                        PoleLeg leg;
                        set_pole_direction(leg, pbar_third.data(), diff, std::sqrt(dot3(diff, diff)), frame1(i1),
                                           layout.ellmax2, ell_offsets2, global_mmax, pbar_recursion);
                        third_leg = {static_cast<int>(third_bin), {}, leg.x, leg.y, leg.rho, pbar_third.data()};
                    }
                    const LegView close_leg = close.view(iclose), wide_leg = wide.view(iwide);
                    const LegView& leg12 = (args.close_pair == 12) ? close_leg : wide_leg;
                    const LegView& leg13 = (args.close_pair == 12) ? wide_leg : (args.close_pair == 13) ? close_leg : third_leg;
                    add_poles(local.data() + ibin * layout.nprojs, weight, leg12, leg13);
                }
            }
            wide.clear();
        };
        // Keeps the leg (1, 2) or (1, 3) from particle 1 to particle i of mesh, as leg or pole_leg gives it, in list.
        auto keep_leg = [&](LegList& list, size_t i, const Mesh& mesh, const Leg& leg) {
            if (leg.bin >= 0) list.push(i, mesh, leg.bin, leg.angular, 0., 0., 0., nullptr);
        };
        auto keep_pole_leg = [&](LegList& list, size_t i, const Mesh& mesh, const PoleLeg& leg) {
            if (leg.bin >= 0) list.push(i, mesh, leg.bin, leg.angular, leg.x, leg.y, leg.rho, pbar.data());
        };

        if (args.close_pair == 23) {
            // Walk from each particle 2, as CUDA does: its close particles 3
            // first, in the (2, 3) window, then particle 1 in the (1, 2) one.
            // Centred on particle 1 instead, the (1, 3) leg -- often unbounded
            // here -- made every primary sweep the whole of catalogue 3.
            // The frame is particle 1's (frames1).
            const long total2 = static_cast<long>(mesh2.total_nparticles);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
            for (long i2 = 0; i2 < total2; i2++) {
                centre = static_cast<size_t>(i2);
                centre_weight = individual_weight(mesh2, centre);
                centre_negative = negative_weight(mesh2, centre);
                const double* position2 = mesh_position(mesh2, i2);
                const double* sposition2 = mesh_sposition(mesh2, i2);

                close.clear();
                for_each_candidate(at.mattrs3, mesh3, position2, sposition2, [&](size_t i3) {
                    if (!keep23(sposition2, mesh_sposition(mesh3, i3), position2, mesh_position(mesh3, i3))) return;
                    const Leg l23 = leg23(i2, i3);
                    if (fast && l23.bin < 0) return;
                    close.push(i3, mesh3, l23.bin, l23.angular, 0., 0., 0., nullptr);
                });
                if (close.size() == 0) continue;

                for_each_candidate(at.mattrs1, mesh1, position2, sposition2, [&](size_t i1) {
                    if (!keep12(mesh_sposition(mesh1, i1), sposition2, mesh_position(mesh1, i1), position2)) return;
                    if (fast) keep_leg(wide, i1, mesh1, leg12(i1, i2));
                    else keep_pole_leg(wide, i1, mesh1, pole_leg12(pbar.data(), frame1(i1), i1, i2));
                    if (wide.size() == kChunk) flush();
                });
                flush();
            }
        }
        else {
            const long total1 = static_cast<long>(mesh1.total_nparticles);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
            for (long i1 = 0; i1 < total1; i1++) {
                centre = static_cast<size_t>(i1);
                centre_weight = individual_weight(mesh1, centre);
                centre_negative = negative_weight(mesh1, centre);
                const double* position1 = mesh_position(mesh1, i1);
                const double* sposition1 = mesh_sposition(mesh1, i1);

                double local_frame[3][3] = {};
                if (!fast) build_los_frame(sposition1, los, local_frame);

                // The legs from particle 1 to particle 2 (from the mesh of
                // catalogue 2, whose window bounds the (1, 2) leg) and to
                // particle 3, for the close or the wide list.
                auto sweep2 = [&](LegList& list, bool chunked) {
                    for_each_candidate(at.mattrs2, mesh2, position1, sposition1, [&](size_t i2) {
                        if (!keep12(sposition1, mesh_sposition(mesh2, i2), position1, mesh_position(mesh2, i2))) return;
                        if (fast) keep_leg(list, i2, mesh2, leg12(i1, i2));
                        else keep_pole_leg(list, i2, mesh2, pole_leg12(pbar.data(), local_frame, i1, i2));
                        if (chunked && list.size() == kChunk) flush();
                    });
                };
                auto sweep3 = [&](LegList& list, bool chunked) {
                    for_each_candidate(at.mattrs3, mesh3, position1, sposition1, [&](size_t i3) {
                        if (!keep13(sposition1, mesh_sposition(mesh3, i3), position1, mesh_position(mesh3, i3))) return;
                        if (fast) keep_leg(list, i3, mesh3, leg13(i1, i3));
                        else keep_pole_leg(list, i3, mesh3, pole_leg13(pbar.data(), local_frame, i1, i3));
                        if (chunked && list.size() == kChunk) flush();
                    });
                };

                // The close partners first: most primaries have none, and
                // then the wide window is never swept.
                close.clear();
                if (args.close_pair == 12) sweep2(close, false);
                else sweep3(close, false);
                if (close.size() == 0) continue;
                if (args.close_pair == 12) sweep3(wide, true);
                else sweep2(wide, true);
                flush();
            }
        }

#ifdef _OPENMP
#pragma omp critical
#endif
        for (size_t b = 0; b < csize; b++) args.out[b] += local[b];
    }

    if (args.timings) {
        using Sec = std::chrono::duration<double>;
        args.timings[0] = Sec(t1 - t0).count();
        args.timings[1] = Sec(Clock::now() - t1).count();
    }
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
