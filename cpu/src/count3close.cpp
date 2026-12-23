// Close triplet counts: see cpu/include/count3.h.
//
// The legs (make_leg, pole_leg) and the traversals of cuda/src/count3close.cu:
// from each particle 1 for close_pair (1, 2) and (1, 3), from each particle 2
// for (2, 3). All enumerate the same triplets; the meshes must be sized for
// the strategy (see count3close.h).

#include "count3close.h"
#include "mesh.h"
#include "layout.h"
#include "count3_batch.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace cucount {
namespace cpu {
namespace {

using pairmath::build_los_frame;
using pairmath::clamp_unit;
using pairmath::dot3;
using pairmath::get_count3_los;
using pairmath::get_sep_bin_index;
using pairmath::lookup_angular_weight;

// The weight of a triplet: its individual weights, the 3-dimensional angular
// upweight, indexed by the triangle's three cos(theta) -- the only place an
// N-dimensional angular table is used on either backend -- and the negative
// weights. Shared by both paths of Count3Close.
inline double triplet_weight(const double* value1, const double* value2, const double* value3,
                             const IndexValue& index_value1, const IndexValue& index_value2,
                             const IndexValue& index_value3, const double (&costheta)[3],
                             const WeightAttrs& wattrs) {
    double weight = 1.;
    if (index_value1.size_individual_weight)
        weight *= value1[index_value1.start_individual_weight];
    if (index_value2.size_individual_weight)
        weight *= value2[index_value2.start_individual_weight];
    if (index_value3.size_individual_weight)
        weight *= value3[index_value3.start_individual_weight];
    if (wattrs.angular.size)
        weight *= lookup_angular_weight<3>(costheta, wattrs.angular);
    if (index_value1.size_negative_weight && index_value2.size_negative_weight &&
        index_value3.size_negative_weight) {
        weight -= value1[index_value1.start_negative_weight] *
                  value2[index_value2.start_negative_weight] *
                  value3[index_value3.start_negative_weight];
    }
    return weight;
}

// One leg of a triplet: its cos(theta), which the angular weight needs on
// every leg, and its bin, -1 outside the binning (or for a variable that is
// not binned), 0 for a leg with no axis.
struct Leg {
    int bin = 0;
    double costheta = 1.;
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

inline Leg make_leg(const BinAttrs& battrs, bool binned, const MeshAttrs& mattrs,
                    const double* sposition1, const double* sposition2,
                    const double* position1, const double* position2,
                    const CosThetaBins& cos_bins) {
    Leg leg;
    leg.costheta = clamp_unit(dot3(sposition1, sposition2));
    if (!binned) return leg;
    if (cos_bins.enabled()) {
        leg.bin = cos_bins.bin(leg.costheta, battrs);
        return leg;
    }
    const VAR_TYPE var = battrs.var[0];
    double value;
    if (var == VAR_S || var == VAR_POLE) {
        double diff[NDIM];
        difference(diff, position2, position1, mattrs);
        value = std::sqrt(dot3(diff, diff));
    }
    else if (var == VAR_THETA) {
        value = std::acos(leg.costheta) / DTORAD;
    }
    else {
        leg.bin = -1;
        return leg;
    }
    leg.bin = get_sep_bin_index(value, battrs.array[0], static_cast<int>(battrs.shape[0]),
                                battrs.bin[0], true);
    return leg;
}

// One leg of a triplet with multipoles, from its two ends alone: the bin,
// cos(theta), the cosine of the separation to the line of sight (mu), its two
// transverse components and their norm, computed with the operations of
// make_leg in cuda/src/count3close.cu, in its order. The leg's Pbar_ell^m(mu),
// for the multipoles of its axis only (m <= ell), go to a separate flat array,
// see pole_leg.
struct PoleLeg {
    int bin = -1;
    double costheta = 1.;
    double mu = 0., x = 0., y = 0., rho = 0.;
};

// The Pbar_ell^m(mu) of one leg kept in pbar, in the order of the axis's
// multipoles, ell by ell, m = 0, ..., ell: ell_offsets[ell] gives where each
// ell starts, -1 for an ell the axis does not have. Only the orders m <= mmax,
// which couple the two legs, are computed (the others are never read), by the
// recursions over ell at fixed m, as count3 does. Returns the leg; its bin is
// -1 outside the binning.
inline PoleLeg pole_leg(double* pbar, const BinAttrs& battrs, const MeshAttrs& mattrs,
                        const double* sposition1, const double* sposition2,
                        const double* position1, const double* position2,
                        const double local_frame[3][3], int ellmax, const int* ell_offsets,
                        int mmax, const Count3PbarRecursion& pbar_recursion) {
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
    leg.bin = get_sep_bin_index(value, battrs.array[0], static_cast<int>(battrs.shape[0]),
                                battrs.bin[0], true);
    if (leg.bin < 0) return leg;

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
    for (int icoord = 0; icoord < NDIM; icoord++) {
        leg.x += rhat[icoord] * local_frame[1][icoord];
        leg.y += rhat[icoord] * local_frame[2][icoord];
    }
    leg.rho = std::sqrt(std::max(0., 1. - leg.mu * leg.mu));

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
    return leg;
}

}  // namespace

void Count3Close(const Count3Args& args) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const ScalarMesh m1 = build_mesh(args.p1, args.attrs.mattrs1);
    const ScalarMesh m2 = build_mesh(args.p2, args.attrs.mattrs2);
    const ScalarMesh m3 = build_mesh(args.p3, args.attrs.mattrs3);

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
    auto leg12 = [&](size_t i1, size_t i2) { return make_leg(at.battrs12, true, at.mattrs2, m1.sposition(i1), m2.sposition(i2), m1.position(i1), m2.position(i2), cos_bins12); };
    auto leg13 = [&](size_t i1, size_t i3) { return make_leg(at.battrs13, true, at.mattrs3, m1.sposition(i1), m3.sposition(i3), m1.position(i1), m3.position(i3), cos_bins13); };
    auto leg23 = [&](size_t i2, size_t i3) { return make_leg(at.battrs23, has_third, at.mattrs3, m2.sposition(i2), m3.sposition(i3), m2.position(i2), m3.position(i3), cos_bins23); };
    // Count3Attrs.nearer: the particle outside the close pair must be at least
    // as near the first particle of the pair as the second.
    auto is_nearer = [&](size_t i1, size_t i2, size_t i3) {
        if (!at.nearer) return true;
        const double* p1 = m1.position(i1);
        const double* p2 = m2.position(i2);
        const double* p3 = m3.position(i3);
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
    auto emit_legs = [&](double* local, const Leg& l12, const Leg& l13, const Leg& l23, size_t i1, size_t i2, size_t i3) {
        if (l23.bin < 0) return;
        if (!is_nearer(i1, i2, i3)) return;
        const size_t ibin = ((static_cast<size_t>(l12.bin) * n13) + static_cast<size_t>(l13.bin)) * n23 + static_cast<size_t>(l23.bin);
        const double costheta[3] = {l12.costheta, l13.costheta, l23.costheta};
        local[ibin] += triplet_weight(m1.value(i1), m2.value(i2), m3.value(i3), m1.iv, m2.iv, m3.iv, costheta, at.wattrs);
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
    // Projections in the order of the layout: (ell1, ell2), then cos m = 0..min(ell1, ell2) and sin m = 1..min(ell1, ell2).
    double ell_norms[MMAX_SIZE][MMAX_SIZE] = {};
    size_t proj_offsets[MMAX_SIZE][MMAX_SIZE] = {};
    size_t iproj = 0;
    for (size_t iell1 = 0; iell1 < layout.nells1; iell1++) {
        for (size_t iell2 = 0; iell2 < layout.nells2; iell2++) {
            ell_norms[iell1][iell2] = std::sqrt(static_cast<double>((2 * layout.ells1[iell1] + 1) * (2 * layout.ells2[iell2] + 1)));
            proj_offsets[iell1][iell2] = iproj;
            iproj += 2 * std::min(layout.ells1[iell1], layout.ells2[iell2]) + 1;
        }
    }
    // The highest azimuthal order that couples the two legs: no Pbar of a higher order is ever read.
    const int global_mmax = std::min(layout.ellmax1, layout.ellmax2);
    const Count3PbarRecursion pbar_recursion = make_count3_pbar_recursion();
    auto pole_leg12 = [&](double* pbar, const double local_frame[3][3], size_t i1, size_t i2) {
        return pole_leg(pbar, at.battrs12, at.mattrs2, m1.sposition(i1), m2.sposition(i2), m1.position(i1), m2.position(i2),
                        local_frame, layout.ellmax1, ell_offsets1, global_mmax, pbar_recursion);
    };
    auto pole_leg13 = [&](double* pbar, const double local_frame[3][3], size_t i1, size_t i3) {
        return pole_leg(pbar, at.battrs13, at.mattrs3, m1.sposition(i1), m3.sposition(i3), m1.position(i1), m3.position(i3),
                        local_frame, layout.ellmax2, ell_offsets2, global_mmax, pbar_recursion);
    };
    auto emit_poles = [&](double* local, const PoleLeg& l12, const double* pbar12, const PoleLeg& l13, const double* pbar13,
                          size_t i1, size_t i2, size_t i3) {
        if (!is_nearer(i1, i2, i3)) return;
        const size_t ibin = static_cast<size_t>(l12.bin) * n13 + static_cast<size_t>(l13.bin);
        const double costheta[3] = {l12.costheta, l13.costheta, clamp_unit(dot3(m2.sposition(i2), m3.sposition(i3)))};
        const double weight = triplet_weight(m1.value(i1), m2.value(i2), m3.value(i3), m1.iv, m2.iv, m3.iv, costheta, at.wattrs);
        double cdphi = 1., sdphi = 0.;
        if (global_mmax > 0 && l12.rho > 1e-12 && l13.rho > 1e-12) {
            const double inv = 1. / (l12.rho * l13.rho);
            cdphi = clamp_unit((l12.x * l13.x + l12.y * l13.y) * inv);
            sdphi = clamp_unit((l12.y * l13.x - l12.x * l13.y) * inv);
        }
        double* counts_bin = local + ibin * layout.nprojs;
        // Order by order, cos(m dphi) and sin(m dphi) by angle addition.
        double cos_m = 1., sin_m = 0.;
        for (int m = 0; m <= global_mmax; m++) {
            if (m > 0) {
                const double cos_next = cdphi * cos_m - sdphi * sin_m;
                sin_m = sdphi * cos_m + cdphi * sin_m;
                cos_m = cos_next;
            }
            for (size_t iell1 = 0; iell1 < layout.nells1; iell1++) {
                const int ell1 = static_cast<int>(layout.ells1[iell1]);
                if (ell1 < m) continue;
                const double weight1 = weight * pbar12[ell_offsets1[ell1] + m];
                for (size_t iell2 = 0; iell2 < layout.nells2; iell2++) {
                    const int ell2 = static_cast<int>(layout.ells2[iell2]);
                    if (ell2 < m) continue;
                    // The output slots of the cos and sin parts, -1 if not accumulated
                    const size_t iproj = proj_offsets[iell1][iell2];
                    const int icos = layout.output_index[iproj + static_cast<size_t>(m)];
                    const int isin = (m > 0) ? layout.output_index[iproj + static_cast<size_t>(std::min(ell1, ell2) + m)] : -1;
                    if (icos < 0 && isin < 0) continue;
                    const double amp = ell_norms[iell1][iell2] * weight1 * pbar13[ell_offsets2[ell2] + m];
                    if (icos >= 0) counts_bin[icos] += amp * cos_m;
                    if (isin >= 0) counts_bin[isin] += amp * sin_m;
                }
            }
        }
    };

#ifdef _OPENMP
#pragma omp parallel num_threads(args.nthreads)
#endif
    {
        std::vector<double> local(csize, 0.);
        // Each candidate with its leg to the particle the walk is centred on
        // (unused, and left default, outside the fast path).
        std::vector<std::pair<size_t, Leg>> close, cand3;
        // With multipoles, the pole legs of these candidates, and their Pbar
        // (npbar1 or npbar2 per candidate).
        std::vector<PoleLeg> close_poles, cand3_poles;
        std::vector<double> close_pbar, cand3_pbar;
        std::vector<double> pbar12(npbar1), pbar13(npbar2);

        if (args.close_pair == 23) {
            // Walk from each particle 2, as CUDA does: its close particles 3
            // first, in the (2, 3) window, then particle 1 in the (1, 2) one.
            // Centred on particle 1 instead, the (1, 3) leg -- often unbounded
            // here -- made every primary sweep the whole of catalogue 3.
            // The frame is particle 1's, so it is built per particle 1, and
            // only when a pole needs it.
            const long total2 = static_cast<long>(m2.total);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
            for (long i2 = 0; i2 < total2; i2++) {
                const double* position2 = m2.position(i2);
                const double* sposition2 = m2.sposition(i2);

                close.clear();
                for_each_candidate(at.mattrs3, m3, position2, sposition2, [&](size_t i3) {
                    if (!keep23(sposition2, m3.sposition(i3), position2, m3.position(i3))) return;
                    Leg l23;
                    if (fast && (l23 = leg23(i2, i3)).bin < 0) return;
                    close.emplace_back(i3, l23);
                });
                if (close.empty()) continue;

                for_each_candidate(at.mattrs1, m1, position2, sposition2, [&](size_t i1) {
                    const double* position1 = m1.position(i1);
                    const double* sposition1 = m1.sposition(i1);
                    if (!keep12(sposition1, sposition2, position1, position2)) return;
                    if (fast) {
                        const Leg l12 = leg12(i1, i2);
                        if (l12.bin < 0) return;
                        for (const auto& [i3, l23] : close) {
                            if (!keep13(sposition1, m3.sposition(i3), position1, m3.position(i3))) continue;
                            const Leg l13 = leg13(i1, i3);
                            if (l13.bin < 0) continue;
                            emit_legs(local.data(), l12, l13, l23, i1, i2, i3);
                        }
                        return;
                    }
                    double local_frame[3][3] = {};
                    build_los_frame(sposition1, los, local_frame);
                    const PoleLeg l12 = pole_leg12(pbar12.data(), local_frame, i1, i2);
                    if (l12.bin < 0) return;
                    for (const auto& [i3, l23] : close) {
                        if (!keep13(sposition1, m3.sposition(i3), position1, m3.position(i3))) continue;
                        const PoleLeg l13 = pole_leg13(pbar13.data(), local_frame, i1, i3);
                        if (l13.bin < 0) continue;
                        emit_poles(local.data(), l12, pbar12.data(), l13, pbar13.data(), i1, i2, i3);
                    }
                });
            }
        }
        else {
            const long total1 = static_cast<long>(m1.total);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
            for (long i1 = 0; i1 < total1; i1++) {
                const double* position1 = m1.position(i1);
                const double* sposition1 = m1.sposition(i1);

                double local_frame[3][3] = {};
                if (!fast) build_los_frame(sposition1, los, local_frame);

                // Leg 3's candidates, and the (1, 3) tests, depend only on the
                // primary, so they are gathered once here rather than re-walked
                // for every candidate of leg 2. Centred on particle 1, like the
                // CUDA traversal: the (1, 3) window bounds this leg, not (2, 3).
                auto gather3 = [&]() {
                    cand3.clear();
                    cand3_poles.clear();
                    cand3_pbar.clear();
                    for_each_candidate(at.mattrs3, m3, position1, sposition1, [&](size_t i3) {
                        if (!keep13(sposition1, m3.sposition(i3), position1, m3.position(i3))) return;
                        Leg l13;
                        if (fast) {
                            if ((l13 = leg13(i1, i3)).bin < 0) return;
                        }
                        else {
                            const PoleLeg pole = pole_leg13(pbar13.data(), local_frame, i1, i3);
                            if (pole.bin < 0) return;
                            cand3_poles.push_back(pole);
                            cand3_pbar.insert(cand3_pbar.end(), pbar13.begin(), pbar13.end());
                        }
                        cand3.emplace_back(i3, l13);
                    });
                };
                // The triplets of particle 1 with particle 2 and its leg.
                auto triplets = [&](size_t i2, const Leg& l12) {
                    for (const auto& [i3, l13] : cand3) {
                        if (!keep23(m2.sposition(i2), m3.sposition(i3), m2.position(i2), m3.position(i3))) continue;
                        emit_legs(local.data(), l12, l13, leg23(i2, i3), i1, i2, i3);
                    }
                };
                auto triplets_poles = [&](size_t i2, const PoleLeg& l12, const double* pbar) {
                    for (size_t icand = 0; icand < cand3.size(); icand++) {
                        const size_t i3 = cand3[icand].first;
                        if (!keep23(m2.sposition(i2), m3.sposition(i3), m2.position(i2), m3.position(i3))) continue;
                        emit_poles(local.data(), l12, pbar, cand3_poles[icand], cand3_pbar.data() + icand * npbar2, i1, i2, i3);
                    }
                };

                if (args.close_pair == 12) {
                    // The close particles 2 first: most primaries have none,
                    // and then the wide (1, 3) window is never swept. The
                    // visit order is that of the walk below, so the
                    // accumulation order is unchanged.
                    close.clear();
                    close_poles.clear();
                    close_pbar.clear();
                    for_each_candidate(at.mattrs2, m2, position1, sposition1, [&](size_t i2) {
                        if (!keep12(sposition1, m2.sposition(i2), position1, m2.position(i2))) return;
                        Leg l12;
                        if (fast) {
                            if ((l12 = leg12(i1, i2)).bin < 0) return;
                        }
                        else {
                            const PoleLeg pole = pole_leg12(pbar12.data(), local_frame, i1, i2);
                            if (pole.bin < 0) return;
                            close_poles.push_back(pole);
                            close_pbar.insert(close_pbar.end(), pbar12.begin(), pbar12.end());
                        }
                        close.emplace_back(i2, l12);
                    });
                    if (close.empty()) continue;
                    gather3();
                    for (size_t iclose = 0; iclose < close.size(); iclose++) {
                        if (fast) triplets(close[iclose].first, close[iclose].second);
                        else triplets_poles(close[iclose].first, close_poles[iclose], close_pbar.data() + iclose * npbar1);
                    }
                    continue;
                }

                gather3();
                if (cand3.empty()) continue;
                for_each_candidate(at.mattrs2, m2, position1, sposition1, [&](size_t i2) {
                    if (!keep12(sposition1, m2.sposition(i2), position1, m2.position(i2))) return;
                    if (fast) {
                        const Leg l12 = leg12(i1, i2);
                        if (l12.bin < 0) return;
                        triplets(i2, l12);
                        return;
                    }
                    const PoleLeg l12 = pole_leg12(pbar12.data(), local_frame, i1, i2);
                    if (l12.bin < 0) return;
                    triplets_poles(i2, l12, pbar12.data());
                });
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
