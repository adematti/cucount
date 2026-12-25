// The vectorised fill of the factorized triplet counts: see cpu/include/count3.h
// for the request, and count3_driver.cpp for the driver that calls it.
//
// Multi-ISA translation unit, as count2.cpp: foreach_target.h re-includes this
// file once per SIMD target for the fill of a histogram row (Count3FillRow),
// and count3_fill_row dispatches to the best target the machine supports.

#include "count3.h"
#include "mesh.h"

#include <algorithm>
#include <cmath>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/count3.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h

#include "hwy/highway.h"
// Theta and BinAxis, for the legs binned in theta.
#include "bin_axis-inl.h"

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Adds the secondaries of one leg to a primary's histogram row: their
// weights, times weight1, in their separation bins, or with multipoles their
// projections onto the harmonics of the primary's local frame. In three passes
// over the pairs, a vector of them at a time: the sweep of the cells within
// reach keeps the pairs selected and in range; their separations are binned;
// and the pairs, sorted by bin, are projected and summed bin by bin, so that
// each bin's columns are written once. A pair binned in theta has no
// direction of its own: as the CUDA kernel, it is projected along the frame's
// own axis, as a coincident pair is.
void Count3FillRow(const Count3Leg& leg, const double* position1, const double* sposition1,
                   const double (*local_frame)[3], double weight1, double* row, Count3Scratch& scratch) {
    if (leg.slot_column.empty()) return;
    if (leg.veto.active && !leg.veto.with_s && !leg.veto.with_theta) return;
    const hn::ScalableTag<double> d;
    const hn::RebindToSigned<decltype(d)> di;
    const size_t lanes = hn::Lanes(d);
    const VectorMesh<double>& mesh = leg.mesh;
    const MeshAttrs& mattrs = leg.mattrs;
    const bool binned_in_theta = (leg.var == VAR_THETA);

    // The sweep of the cells, as for_each_candidate walks them. Binned in s,
    // the pairs kept leave their weight, separation vector and squared
    // separation; binned in theta, their weight goes to their bin's sum, the
    // scalar arccosine binning those within the guard of an edge: every pair
    // of a bin then has the same projections, along the frame's axis.
    const double boxsize[3] = {mattrs.boxsize[0], mattrs.boxsize[1], mattrs.boxsize[2]};
    const bool cull = std::isfinite(leg.cull_s2);
    const auto x1 = hn::Set(d, position1[0]), y1 = hn::Set(d, position1[1]), z1 = hn::Set(d, position1[2]);
    const auto sx1 = hn::Set(d, sposition1[0]), sy1 = hn::Set(d, sposition1[1]), sz1 = hn::Set(d, sposition1[2]);
    const auto s2_min = hn::Set(d, leg.s2_min), s2_max = hn::Set(d, leg.s2_max);
    const auto weight1_vector = hn::Set(d, weight1);
    const Count3Leg::Ranges& selection = leg.selection;
    const Count3Leg::Ranges& veto = leg.veto;
    if (binned_in_theta) scratch.bin_weight.assign(leg.nbins, 0.);
    size_t npairs = 0;
    for_each_candidate_cell(mattrs, position1, sposition1, [&](size_t icell) {
        for (size_t irun = mesh.start[icell]; irun < mesh.start[icell + 1]; irun++) {
            const auto& run = mesh.runs[irun];
            if (cull && MinSquaredSeparation(position1, position1, run.lo, run.hi, mattrs.periodic, boxsize) > leg.cull_s2) continue;
            for (size_t j = run.begin; j < run.end; j += lanes) {
                const size_t n = std::min(lanes, run.end - j);
                auto keep = hn::FirstN(d, n);
                auto dx = hn::Zero(d), dy = hn::Zero(d), dz = hn::Zero(d), s2 = hn::Zero(d), costheta = hn::Zero(d);
                if (leg.with_s) {
                    dx = hn::LoadN(d, &mesh.x[j], n) - x1;
                    dy = hn::LoadN(d, &mesh.y[j], n) - y1;
                    dz = hn::LoadN(d, &mesh.z[j], n) - z1;
                    if (mattrs.periodic) {
                        // The nearest image, as the scalar wrap_periodic_float.
                        dx = dx - hn::Set(d, boxsize[0]) * hn::Round(dx / hn::Set(d, boxsize[0]));
                        dy = dy - hn::Set(d, boxsize[1]) * hn::Round(dy / hn::Set(d, boxsize[1]));
                        dz = dz - hn::Set(d, boxsize[2]) * hn::Round(dz / hn::Set(d, boxsize[2]));
                    }
                    s2 = dx * dx + dy * dy + dz * dz;
                    if (!binned_in_theta) keep = hn::And(keep, hn::And(hn::Ge(s2, s2_min), hn::Le(s2, s2_max)));
                }
                if (leg.with_theta)
                    costheta = sx1 * hn::LoadN(d, &mesh.sx[j], n) + sy1 * hn::LoadN(d, &mesh.sy[j], n) + sz1 * hn::LoadN(d, &mesh.sz[j], n);
                if (selection.with_s)
                    keep = hn::And(keep, hn::And(hn::Ge(s2, hn::Set(d, selection.s2_min)), hn::Le(s2, hn::Set(d, selection.s2_max))));
                if (selection.with_theta)
                    keep = hn::And(keep, hn::And(hn::Ge(costheta, hn::Set(d, selection.cos_min)), hn::Le(costheta, hn::Set(d, selection.cos_max))));
                if (veto.active) {
                    auto vetoed = keep;
                    if (veto.with_s)
                        vetoed = hn::And(vetoed, hn::And(hn::Ge(s2, hn::Set(d, veto.s2_min)), hn::Le(s2, hn::Set(d, veto.s2_max))));
                    if (veto.with_theta)
                        vetoed = hn::And(vetoed, hn::And(hn::Ge(costheta, hn::Set(d, veto.cos_min)), hn::Le(costheta, hn::Set(d, veto.cos_max))));
                    keep = hn::AndNot(vetoed, keep);
                }
                if (hn::AllFalse(d, keep)) continue;
                const auto weight = hn::LoadN(d, &mesh.w[j], n) * weight1_vector;
                if (binned_in_theta) {
                    auto alive = keep, sure = keep;
                    auto flat = hn::Zero(d);
                    BinAxis(d, leg.theta_axis, Theta(d, costheta), alive, sure, flat);
                    keep = alive;
                    if (hn::AllFalse(d, keep)) continue;
                    const auto ibin = hn::IfThenElse(hn::RebindMask(di, sure), hn::ConvertTo(di, hn::IfThenElseZero(sure, flat)),
                                                     hn::Set(di, Count3Scratch::kRecheck));
                    // CompressStore may write a whole vector.
                    HWY_ALIGN int64_t lane_bin[HWY_MAX_BYTES / sizeof(int64_t)];
                    HWY_ALIGN double lane_weight[HWY_MAX_BYTES / sizeof(double)], lane_costheta[HWY_MAX_BYTES / sizeof(double)];
                    const size_t nkept = hn::CompressStore(ibin, hn::RebindMask(di, keep), di, lane_bin);
                    hn::CompressStore(weight, keep, d, lane_weight);
                    hn::CompressStore(costheta, keep, d, lane_costheta);
                    for (size_t ikept = 0; ikept < nkept; ikept++) {
                        int64_t bin = lane_bin[ikept];
                        if (bin == Count3Scratch::kRecheck) {
                            const double theta = std::acos(pairmath::clamp_unit(lane_costheta[ikept])) / DTORAD;
                            bin = pairmath::get_sep_bin_index(theta, leg.edges, static_cast<int>(leg.nbins), leg.bin, true);
                        }
                        if (bin >= 0) scratch.bin_weight[static_cast<size_t>(bin)] += lane_weight[ikept];
                    }
                    continue;
                }
                // CompressStore may write a whole vector.
                if (npairs + lanes > scratch.dx.size()) {
                    const size_t size = 2 * (npairs + lanes);
                    for (auto* buffer : {&scratch.dx, &scratch.dy, &scratch.dz, &scratch.separation, &scratch.weight}) buffer->resize(size);
                    scratch.bin.resize(size);
                }
                hn::CompressStore(dx, keep, d, &scratch.dx[npairs]);
                hn::CompressStore(dy, keep, d, &scratch.dy[npairs]);
                hn::CompressStore(dz, keep, d, &scratch.dz[npairs]);
                hn::CompressStore(s2, keep, d, &scratch.separation[npairs]);
                npairs += hn::CompressStore(weight, keep, d, &scratch.weight[npairs]);
            }
        }
    });
    // Binned in theta, one pair per bin, of its summed weight and zero
    // separation, projected as each of its pairs is.
    if (binned_in_theta) {
        if (scratch.dx.size() < leg.nbins + lanes) {
            const size_t size = 2 * (leg.nbins + lanes);
            for (auto* buffer : {&scratch.dx, &scratch.dy, &scratch.dz, &scratch.separation, &scratch.weight}) buffer->resize(size);
            scratch.bin.resize(size);
        }
        for (size_t ibin = 0; ibin < leg.nbins; ibin++) {
            if (scratch.bin_weight[ibin] == 0.) continue;
            scratch.dx[npairs] = scratch.dy[npairs] = scratch.dz[npairs] = scratch.separation[npairs] = 0.;
            scratch.weight[npairs] = scratch.bin_weight[ibin];
            scratch.bin[npairs] = static_cast<int64_t>(ibin);
            npairs++;
        }
    }
    if (npairs == 0) return;

    // Binned in s, the separations, in place of their squares, and their
    // bins, -1 out of them, as get_sep_bin_index computes them.
    if (binned_in_theta) {
        // Binned in the sweep.
    }
    else if (leg.bin == BIN_LIN) {
        const auto edge_min = hn::Set(d, leg.edges[0]), edge_max = hn::Set(d, leg.edges[leg.nbins]);
        const auto step = hn::Set(d, leg.edges[1] - leg.edges[0]);
        const auto nbins = hn::Set(di, static_cast<int64_t>(leg.nbins));
        for (size_t ipair = 0; ipair < npairs; ipair += lanes) {
            const size_t n = std::min(lanes, npairs - ipair);
            const auto separation = hn::Sqrt(hn::LoadN(d, &scratch.separation[ipair], n));
            hn::StoreN(separation, d, &scratch.separation[ipair], n);
            const auto inside = hn::And(hn::Ge(separation, edge_min), hn::Lt(separation, edge_max));
            // Out of the bins, the index is not used: zero, so that its conversion is defined.
            const auto ibin = hn::ConvertTo(di, hn::IfThenElseZero(inside, hn::Floor((separation - edge_min) / step)));
            const auto valid = hn::And(hn::RebindMask(di, inside), hn::And(hn::Ge(ibin, hn::Zero(di)), hn::Lt(ibin, nbins)));
            hn::StoreN(hn::IfThenElse(valid, ibin, hn::Set(di, int64_t{-1})), di, &scratch.bin[ipair], n);
        }
    }
    else {
        for (size_t ipair = 0; ipair < npairs; ipair++) {
            scratch.separation[ipair] = std::sqrt(scratch.separation[ipair]);
            scratch.bin[ipair] = pairmath::get_sep_bin_index(scratch.separation[ipair], leg.edges, static_cast<int>(leg.nbins), leg.bin, true);
        }
    }

    // A single column per bin, the weight: no projection.
    if (leg.ellmax == 0) {
        const size_t column = leg.slot_column[0], stride = leg.slot_stride[0];
        for (size_t ipair = 0; ipair < npairs; ipair++) {
            if (scratch.bin[ipair] < 0) continue;
            row[column + static_cast<size_t>(scratch.bin[ipair]) * stride] += scratch.weight[ipair];
        }
        return;
    }

    // The pairs, sorted by bin.
    scratch.bin_start.assign(leg.nbins + 1, 0);
    for (size_t ipair = 0; ipair < npairs; ipair++)
        if (scratch.bin[ipair] >= 0) scratch.bin_start[static_cast<size_t>(scratch.bin[ipair]) + 1]++;
    for (size_t ibin = 0; ibin < leg.nbins; ibin++) scratch.bin_start[ibin + 1] += scratch.bin_start[ibin];
    if (scratch.sorted_dx.size() < npairs) {
        for (auto* buffer : {&scratch.sorted_dx, &scratch.sorted_dy, &scratch.sorted_dz, &scratch.sorted_separation, &scratch.sorted_weight})
            buffer->resize(scratch.dx.size());
    }
    scratch.bin_fill.assign(scratch.bin_start.begin(), scratch.bin_start.end() - 1);
    for (size_t ipair = 0; ipair < npairs; ipair++) {
        if (scratch.bin[ipair] < 0) continue;
        const size_t isorted = scratch.bin_fill[static_cast<size_t>(scratch.bin[ipair])]++;
        scratch.sorted_dx[isorted] = scratch.dx[ipair];
        scratch.sorted_dy[isorted] = scratch.dy[ipair];
        scratch.sorted_dz[isorted] = scratch.dz[ipair];
        scratch.sorted_separation[isorted] = scratch.separation[ipair];
        scratch.sorted_weight[isorted] = scratch.weight[ipair];
    }

    // Bin by bin, the projections of its pairs summed lane by lane, each slot
    // in its vector of sums, then across the lanes into the row. The lanes
    // past the last pair load zero weight and a zero separation, which takes
    // the coincident branch: their projections are zero, and finite.
    const size_t nslots = leg.slot_column.size();
    if (scratch.sums.size() < nslots * lanes) scratch.sums.resize(nslots * lanes);
    double* sums = scratch.sums.data();
    const auto ez_x = hn::Set(d, local_frame[0][0]), ez_y = hn::Set(d, local_frame[0][1]), ez_z = hn::Set(d, local_frame[0][2]);
    const auto ex_x = hn::Set(d, local_frame[1][0]), ex_y = hn::Set(d, local_frame[1][1]), ex_z = hn::Set(d, local_frame[1][2]);
    const auto ey_x = hn::Set(d, local_frame[2][0]), ey_y = hn::Set(d, local_frame[2][1]), ey_z = hn::Set(d, local_frame[2][2]);
    const auto zero = hn::Zero(d), one = hn::Set(d, 1.);
    const Count3PbarRecursion& pbar_recursion = leg.pbar_recursion;
    for (size_t ibin = 0; ibin < leg.nbins; ibin++) {
        const size_t begin = scratch.bin_start[ibin], end = scratch.bin_start[ibin + 1];
        if (begin == end) continue;
        std::fill(sums, sums + nslots * lanes, 0.);
        for (size_t ipair = begin; ipair < end; ipair += lanes) {
            const size_t n = std::min(lanes, end - ipair);
            const auto separation = hn::LoadN(d, &scratch.sorted_separation[ipair], n);
            // A coincident secondary has no direction of its own; the CUDA
            // kernel points it along the frame's own axis rather than dividing by zero.
            const auto coincident = hn::Eq(separation, zero);
            const auto inverse_separation = one / hn::IfThenElse(coincident, one, separation);
            const auto rx = hn::IfThenElse(coincident, ez_x, hn::LoadN(d, &scratch.sorted_dx[ipair], n) * inverse_separation);
            const auto ry = hn::IfThenElse(coincident, ez_y, hn::LoadN(d, &scratch.sorted_dy[ipair], n) * inverse_separation);
            const auto rz = hn::IfThenElse(coincident, ez_z, hn::LoadN(d, &scratch.sorted_dz[ipair], n) * inverse_separation);
            const auto mu = hn::Min(hn::Max(rx * ez_x + ry * ez_y + rz * ez_z, hn::Set(d, -1.)), one);
            const auto x = rx * ex_x + ry * ex_y + rz * ex_z;
            const auto y = rx * ey_x + ry * ey_y + rz * ey_z;
            const auto rho = hn::Sqrt(hn::Max(zero, x * x + y * y));
            const auto off_axis = hn::Gt(rho, hn::Set(d, 1e-12));
            const auto inverse_rho = one / hn::IfThenElse(off_axis, rho, one);
            const auto cos_phi = hn::IfThenElse(off_axis, x * inverse_rho, one);
            const auto sin_phi = hn::IfThenElseZero(off_axis, y * inverse_rho);
            const auto sin_theta = hn::Sqrt(hn::Max(zero, one - mu * mu));

            // The weight rides Pbar_m^m, and so every Pbar_ell^m.
            auto cos_m = one, sin_m = zero;
            auto pbar_mm = hn::LoadN(d, &scratch.sorted_weight[ipair], n);
            for (int m = 0; m < leg.norders; m++) {
                if (m > 0) {
                    const auto cos_next = cos_m * cos_phi - sin_m * sin_phi;
                    sin_m = sin_m * cos_phi + cos_m * sin_phi;
                    cos_m = cos_next;
                    pbar_mm = pbar_mm * (hn::Set(d, pbar_recursion.diagonal[m]) * sin_theta);
                }
                auto pbar_previous = zero, pbar = pbar_mm;
                for (int ell = m; ell <= leg.ellmax; ell++) {
                    if (ell == m + 1) {
                        pbar_previous = pbar;
                        pbar = hn::Set(d, pbar_recursion.first[m]) * mu * pbar;
                    }
                    else if (ell > m + 1) {
                        const auto pbar_next = hn::Set(d, pbar_recursion.up[ell][m][0]) * mu * pbar - hn::Set(d, pbar_recursion.up[ell][m][1]) * pbar_previous;
                        pbar_previous = pbar;
                        pbar = pbar_next;
                    }
                    const int slot_cos = leg.slot[ell][m][0];
                    if (slot_cos < 0) continue;
                    double* sum_cos = sums + static_cast<size_t>(slot_cos) * lanes;
                    hn::StoreU(hn::LoadU(d, sum_cos) + pbar * cos_m, d, sum_cos);
                    if (m > 0) {
                        double* sum_sin = sums + static_cast<size_t>(leg.slot[ell][m][1]) * lanes;
                        hn::StoreU(hn::LoadU(d, sum_sin) + pbar * sin_m, d, sum_sin);
                    }
                }
            }
        }
        for (size_t islot = 0; islot < nslots; islot++)
            row[leg.slot_column[islot] + ibin * leg.slot_stride[islot]] += hn::ReduceSum(d, hn::LoadU(d, sums + islot * lanes));
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace cucount {
namespace cpu {

HWY_EXPORT(Count3FillRow);

void count3_fill_row(const Count3Leg& leg, const double* position1, const double* sposition1,
                     const double (*local_frame)[3], double weight1, double* row, Count3Scratch& scratch) {
    HWY_DYNAMIC_DISPATCH(Count3FillRow)(leg, position1, sposition1, local_frame, weight1, row, scratch);
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
