// Factorized triplet counts: see cpu/include/count3.h.
//
// The per-pair math (the frame of the primary, the projections onto its real
// spherical harmonics) is that of cuda/src/count3.cu, from the shared
// include/cmath.h and include/count3_batch.h. The outer products of the two
// legs' histograms are accumulated as matrix products over batches of
// primaries, and contracted into the counts once, at the end. Phase 1 fills
// the histograms of a batch, one primary per thread at a time; phase 2
// multiplies them (gemm.h), the threads sharing the blocks of the products.
//
// Multi-ISA translation unit, as count2.cpp: foreach_target.h re-includes this
// file once per SIMD target for the vectorised fill of a histogram row
// (Count3FillRow), and HWY_DYNAMIC_DISPATCH picks the best target the machine
// supports. The rest, in the HWY_ONCE part, is compiled once: the scalar fill,
// for the requests the vectorised one does not serve, and the driver.

#include "count3.h"
#include "mesh.h"
#include "layout.h"
#include "count3_batch.h"
#include "gemm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/count3.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Adds the secondaries of one leg to a primary's histogram row, as the scalar
// add_pair_weight does: their weights, times weight1, in their separation
// bins, or with multipoles their projections onto the harmonics of the
// primary's local frame. In three passes over the pairs, a vector of them at a
// time: the sweep of the cells within reach keeps the pairs in range; their
// separations are binned; and the pairs, sorted by bin, are projected and
// summed bin by bin, so that each bin's columns are written once.
void Count3FillRow(const Count3Leg& leg, const double* position1, const double (*local_frame)[3],
                   double weight1, double* row, Count3Scratch& scratch) {
    if (leg.slot_column.empty()) return;
    const hn::ScalableTag<double> d;
    const hn::RebindToSigned<decltype(d)> di;
    const size_t lanes = hn::Lanes(d);
    const VectorMesh<double>& mesh = leg.mesh;
    const MeshAttrs& mattrs = leg.mattrs;

    // The sweep of the cells, as for_each_candidate walks them.
    const double boxsize[3] = {mattrs.boxsize[0], mattrs.boxsize[1], mattrs.boxsize[2]};
    const auto x1 = hn::Set(d, position1[0]), y1 = hn::Set(d, position1[1]), z1 = hn::Set(d, position1[2]);
    const auto s2_min = hn::Set(d, leg.s2_min), s2_max = hn::Set(d, leg.s2_max);
    const auto weight1_vector = hn::Set(d, weight1);
    int bounds[2 * NDIM] = {0};
    set_cartesian_bounds(position1, mattrs, bounds);
    size_t npairs = 0;
    for (int i0 = bounds[0]; i0 <= bounds[1]; i0++) {
        const size_t n0 = static_cast<size_t>(wrap_periodic_int(i0, static_cast<int>(mattrs.meshsize[0]))) * mattrs.meshsize[1] * mattrs.meshsize[2];
        for (int i1 = bounds[2]; i1 <= bounds[3]; i1++) {
            const size_t n1 = static_cast<size_t>(wrap_periodic_int(i1, static_cast<int>(mattrs.meshsize[1]))) * mattrs.meshsize[2];
            for (int i2 = bounds[4]; i2 <= bounds[5]; i2++) {
                const size_t icell = n0 + n1 + static_cast<size_t>(wrap_periodic_int(i2, static_cast<int>(mattrs.meshsize[2])));
                for (size_t irun = mesh.start[icell]; irun < mesh.start[icell + 1]; irun++) {
                    const auto& run = mesh.runs[irun];
                    if (MinSquaredSeparation(position1, position1, run.lo, run.hi, mattrs.periodic, boxsize) > leg.cull_s2) continue;
                    for (size_t j = run.begin; j < run.end; j += lanes) {
                        const size_t n = std::min(lanes, run.end - j);
                        auto dx = hn::LoadN(d, &mesh.x[j], n) - x1;
                        auto dy = hn::LoadN(d, &mesh.y[j], n) - y1;
                        auto dz = hn::LoadN(d, &mesh.z[j], n) - z1;
                        if (mattrs.periodic) {
                            // The nearest image, as the scalar wrap_periodic_float.
                            dx = dx - hn::Set(d, boxsize[0]) * hn::Round(dx / hn::Set(d, boxsize[0]));
                            dy = dy - hn::Set(d, boxsize[1]) * hn::Round(dy / hn::Set(d, boxsize[1]));
                            dz = dz - hn::Set(d, boxsize[2]) * hn::Round(dz / hn::Set(d, boxsize[2]));
                        }
                        const auto s2 = dx * dx + dy * dy + dz * dz;
                        auto keep = hn::And(hn::FirstN(d, n), hn::And(hn::Ge(s2, s2_min), hn::Le(s2, s2_max)));
                        if (leg.selection)
                            keep = hn::And(keep, hn::And(hn::Ge(s2, hn::Set(d, leg.selection_s2_min)), hn::Le(s2, hn::Set(d, leg.selection_s2_max))));
                        if (leg.veto)
                            keep = hn::AndNot(hn::And(hn::Ge(s2, hn::Set(d, leg.veto_s2_min)), hn::Le(s2, hn::Set(d, leg.veto_s2_max))), keep);
                        if (hn::AllFalse(d, keep)) continue;
                        // CompressStore may write a whole vector.
                        if (npairs + lanes > scratch.dx.size()) {
                            const size_t size = 2 * (npairs + lanes);
                            for (auto* buffer : {&scratch.dx, &scratch.dy, &scratch.dz, &scratch.separation, &scratch.weight}) buffer->resize(size);
                        }
                        const auto weight = hn::LoadN(d, &mesh.w[j], n) * weight1_vector;
                        hn::CompressStore(dx, keep, d, &scratch.dx[npairs]);
                        hn::CompressStore(dy, keep, d, &scratch.dy[npairs]);
                        hn::CompressStore(dz, keep, d, &scratch.dz[npairs]);
                        hn::CompressStore(s2, keep, d, &scratch.separation[npairs]);
                        npairs += hn::CompressStore(weight, keep, d, &scratch.weight[npairs]);
                    }
                }
            }
        }
    }
    if (npairs == 0) return;

    // The separations, in place of their squares, and their bins, -1 out of
    // them, as get_sep_bin_index computes them.
    if (scratch.bin.size() < npairs + lanes) scratch.bin.resize(2 * (npairs + lanes));
    if (leg.bin == BIN_LIN) {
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

namespace {

using pairmath::build_los_frame;
using pairmath::clamp_unit;
using pairmath::dot3;
using pairmath::get_count3_los;
using pairmath::get_sep_bin_index;

// Adds one secondary to a primary's histogram row (leg 0 for (1, 2), 1 for
// (1, 3)): its weight, times weight1, in its separation bin, or with
// multipoles its projections onto the harmonics of the primary's local frame,
// order by order (m < batch.norders), in the columns of count3_batch.h:
// Pbar_ell^m(mu) by its recursion in ell (up to the leg's ellmax), cos(m phi)
// and sin(m phi) by angle addition, as the CUDA kernel computes them.
void add_pair_weight(double* row, double weight1, int leg, const Count3Batch& batch,
                     const Count3PbarRecursion& pbar_recursion,
                     const double local_frame[3][3],
                     const double* sposition1, const double* sposition2,
                     const double* position1, const double* position2,
                     const double* value2, const IndexValue& index_value2,
                     const BinAttrs& battrs, size_t nprojs, int ellmax, const MeshAttrs& mattrs) {
    if (battrs.ndim == 0) return;

    double diff[NDIM];
    double r = 0.;
    double value;

    const VAR_TYPE var = battrs.var[0];

    if (var == VAR_S || var == VAR_POLE) {
        difference(diff, position2, position1, mattrs);
        const double r2 = dot3(diff, diff);
        // Most candidates of the cells within reach are out of the bins: those
        // that no rounding can bring into them are left before the square root.
        const double smin = battrs.array[0][0], smax = battrs.array[0][battrs.shape[0]];
        if (r2 > smax * smax * (1. + 1e-12) || r2 < smin * smin * (1. - 1e-12)) return;
        r = std::sqrt(r2);
        value = r;
    }
    else if (var == VAR_THETA) {
        value = std::acos(clamp_unit(dot3(sposition1, sposition2))) / DTORAD;
    }
    else return;

    const int ibin = get_sep_bin_index(value, battrs.array[0],
                                       static_cast<int>(battrs.shape[0]),
                                       battrs.bin[0], true);
    if (ibin < 0) return;

    double weight = 1.;
    if (index_value2.size_individual_weight)
        weight *= value2[index_value2.start_individual_weight];
    if (index_value2.size_negative_weight)
        weight -= value2[index_value2.start_negative_weight];
    if (weight == 0.) return;
    weight *= weight1;

    if (nprojs == 0) {
        row[ibin] += weight;
        return;
    }

    // A coincident secondary has no direction of its own; the CUDA kernel
    // points it along the frame's own axis rather than dividing by zero.
    double rhat[NDIM];
    if (r == 0.) {
        for (int icoord = 0; icoord < NDIM; icoord++) rhat[icoord] = local_frame[0][icoord];
    }
    else {
        for (int icoord = 0; icoord < NDIM; icoord++) rhat[icoord] = diff[icoord] / r;
    }

    const double* ez = local_frame[0];
    const double* ex = local_frame[1];
    const double* ey = local_frame[2];

    double mu = 0., x = 0., y = 0.;
    for (int icoord = 0; icoord < NDIM; icoord++) {
        mu += rhat[icoord] * ez[icoord];
        x += rhat[icoord] * ex[icoord];
        y += rhat[icoord] * ey[icoord];
    }
    mu = clamp_unit(mu);

    const double rho = std::sqrt(std::max(0., x * x + y * y));
    double cphi = 1., sphi = 0.;
    if (rho > 1e-12) {
        cphi = x / rho;
        sphi = y / rho;
    }

    const int mmax = batch.norders - 1;
    const double sin_theta = std::sqrt(std::max(0., 1. - mu * mu));
    double cos_m = 1., sin_m = 0., pbar_mm = 1.;
    for (int m = 0; m <= mmax; m++) {
        if (m > 0) {
            const double cos_next = cos_m * cphi - sin_m * sphi;
            sin_m = sin_m * cphi + cos_m * sphi;
            cos_m = cos_next;
            pbar_mm *= pbar_recursion.diagonal[m] * sin_theta;
        }
        double* bin_row = row + static_cast<size_t>(ibin) * batch.bin_stride[leg][m];
        double pbar_previous = 0., pbar = pbar_mm;
        for (int ell = m; ell <= ellmax; ell++) {
            if (ell == m + 1) {
                pbar_previous = pbar;
                pbar = pbar_recursion.first[m] * mu * pbar;
            }
            else if (ell > m + 1) {
                const double pbar_next = pbar_recursion.up[ell][m][0] * mu * pbar - pbar_recursion.up[ell][m][1] * pbar_previous;
                pbar_previous = pbar;
                pbar = pbar_next;
            }
            const int icos = batch.column[leg][ell][m][0];
            if (icos < 0) continue;
            const double amplitude = weight * pbar;
            bin_row[icos] += amplitude * cos_m;
            if (m > 0) bin_row[batch.column[leg][ell][m][1]] += amplitude * sin_m;
        }
    }
}

// One leg's candidate sweep, with its selection and its veto.
template <class Op>
void sweep_leg(const MeshAttrs& mattrs, const ScalarMesh& mesh,
               const double* position1, const double* sposition1,
               const SelectionAttrs& sattrs, const SelectionAttrs& veto, Op&& op) {
    for_each_candidate(mattrs, mesh, position1, sposition1, [&](size_t j) {
        const double* position = mesh.position(j);
        const double* sposition = mesh.sposition(j);

        if (!is_selected_pair(sposition1, sposition, position1, position, sattrs, mattrs))
            return;
        if (veto.ndim && is_selected_pair(sposition1, sposition, position1, position,
                                          veto, mattrs))
            return;

        op(j, position, sposition, mesh.value(j));
    });
}

// Whether the vectorised fill serves a leg: a cartesian mesh, a binning in s,
// selections and vetos on s only.
bool is_vectorized_leg(const BinAttrs& battrs, const SelectionAttrs& sattrs,
                       const SelectionAttrs& veto, const MeshAttrs& mattrs) {
    if (mattrs.type != MESH_CARTESIAN || battrs.ndim == 0) return false;
    if (battrs.var[0] != VAR_S && battrs.var[0] != VAR_POLE) return false;
    for (size_t idim = 0; idim < sattrs.ndim; idim++)
        if (sattrs.var[idim] != VAR_S) return false;
    for (size_t idim = 0; idim < veto.ndim; idim++)
        if (veto.var[idim] != VAR_S) return false;
    return true;
}

// The leg (0 for (1, 2), 1 for (1, 3)) as the vectorised fill sweeps it.
Count3Leg make_leg(const ScalarMesh& mesh, const MeshAttrs& mattrs, const BinAttrs& battrs,
                   const SelectionAttrs& sattrs, const SelectionAttrs& veto,
                   const Count3Batch& batch, int leg, size_t nprojs, int ellmax) {
    Count3Leg fill;
    fill.mesh = vector_mesh(mesh);
    fill.mattrs = mattrs;
    fill.bin = battrs.bin[0];
    fill.edges = battrs.array[0];
    fill.nbins = battrs.shape[0];
    const double smin = fill.edges[0], smax = fill.edges[fill.nbins];
    // The same margins as add_pair_weight's.
    fill.s2_min = smin * smin * (1. - 1e-12);
    fill.s2_max = smax * smax * (1. + 1e-12);
    double cull_smax = smax;
    // A pair is selected when every selection selects it, vetoed when every
    // veto does: the intersection of the ranges, with is_selected_pair's squares.
    if (sattrs.ndim) {
        fill.selection = true;
        fill.selection_s2_min = 0.;
        fill.selection_s2_max = INFINITY;
        for (size_t idim = 0; idim < sattrs.ndim; idim++) {
            fill.selection_s2_min = std::max(fill.selection_s2_min, sattrs.smin[idim] * sattrs.smin[idim]);
            fill.selection_s2_max = std::min(fill.selection_s2_max, sattrs.smax[idim] * sattrs.smax[idim]);
            cull_smax = std::min(cull_smax, static_cast<double>(sattrs.smax[idim]));
        }
    }
    if (veto.ndim) {
        fill.veto = true;
        fill.veto_s2_min = 0.;
        fill.veto_s2_max = INFINITY;
        for (size_t idim = 0; idim < veto.ndim; idim++) {
            fill.veto_s2_min = std::max(fill.veto_s2_min, veto.smin[idim] * veto.smin[idim]);
            fill.veto_s2_max = std::min(fill.veto_s2_max, veto.smax[idim] * veto.smax[idim]);
        }
    }
    fill.cull_s2 = cull_smax * cull_smax * (1. + 1e-5);
    fill.norders = (nprojs == 0) ? 1 : batch.norders;
    fill.ellmax = (nprojs == 0) ? 0 : ellmax;
    for (int ell = 0; ell < MMAX_SIZE; ell++)
        for (int m = 0; m < MMAX_SIZE; m++)
            for (int part = 0; part < 2; part++) {
                fill.slot[ell][m][part] = -1;
                if (m >= fill.norders || ell > fill.ellmax || (part == 1 && m == 0)) continue;
                const int column = batch.column[leg][ell][m][part];
                if (column < 0) continue;
                fill.slot[ell][m][part] = static_cast<int>(fill.slot_column.size());
                fill.slot_column.push_back(static_cast<size_t>(column));
                fill.slot_stride.push_back(batch.bin_stride[leg][m]);
            }
    fill.pbar_recursion = make_count3_pbar_recursion();
    return fill;
}

}  // namespace

void Count3(const Count3Args& args) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const ScalarMesh m1 = build_mesh(args.p1, args.attrs.mattrs1);
    const ScalarMesh m2 = build_mesh(args.p2, args.attrs.mattrs2);
    const ScalarMesh m3 = build_mesh(args.p3, args.attrs.mattrs3);

    const auto t1 = Clock::now();

    BinAttrs battrs23{};
    const Count3PoleLayout layout =
        make_count3_pole_layout(args.attrs.battrs12, args.attrs.battrs13, battrs23, args.attrs.ells);
    const Count3Batch batch = make_count3_batch(layout, args.attrs.battrs12, args.attrs.battrs13, count3_same_legs(args.attrs));
    const Count3Plan plan = make_count3_plan(batch, layout);
    const Count3PbarRecursion pbar_recursion = make_count3_pbar_recursion();
    const LOS_TYPE los = get_count3_los(args.attrs.battrs12, args.attrs.battrs13);

    // The primaries that count: those of nonzero weight (a subset of the
    // randoms is often passed as the rest at zero weight).
    std::vector<size_t> primaries;
    std::vector<double> weights1;
    for (size_t i1 = 0; i1 < m1.total; i1++) {
        const double* value1 = m1.value(i1);
        double w1 = 1.;
        if (m1.iv.size_individual_weight)
            w1 *= value1[m1.iv.start_individual_weight];
        if (m1.iv.size_negative_weight)
            w1 -= value1[m1.iv.start_negative_weight];
        if (w1 == 0.) continue;
        primaries.push_back(i1);
        weights1.push_back(w1);
    }

    if (batch.norders > 0 && !primaries.empty()) {
        const size_t nrows = count3_batch_rows(batch, primaries.size());
        const size_t ncols2 = batch.ncols[0], ncols3 = batch.ncols[1];
        std::vector<double> hist2(nrows * ncols2), hist3(nrows * ncols3);
        std::vector<double> products(plan.size, 0.);

        std::vector<GemmProblem> problems(plan.products.size());
        for (size_t iproduct = 0; iproduct < plan.products.size(); iproduct++) {
            const Count3Product& product = plan.products[iproduct];
            GemmProblem& problem = problems[iproduct];
            problem.rows = product.rows;
            problem.cols = product.cols;
            problem.a = hist2.data() + product.a_offset;
            problem.lda = ncols2;
            problem.b = hist3.data() + product.b_offset;
            problem.ldb = ncols3;
            problem.c = products.data() + product.c_offset;
            problem.ldc = product.cols;
            problem.upper = product.symmetric;
        }

        // The legs the vectorised fill serves; the leg (1, 2) is not swept
        // with the same legs.
        const bool vectorized12 = !batch.same_legs && is_vectorized_leg(args.attrs.battrs12, args.attrs.sattrs12, args.attrs.veto12, args.attrs.mattrs2);
        const bool vectorized13 = is_vectorized_leg(args.attrs.battrs13, args.attrs.sattrs13, args.attrs.veto13, args.attrs.mattrs3);
        Count3Leg leg12, leg13;
        if (vectorized12)
            leg12 = make_leg(m2, args.attrs.mattrs2, args.attrs.battrs12, args.attrs.sattrs12, args.attrs.veto12, batch, 0, layout.nprojs1, layout.ellmax1);
        if (vectorized13)
            leg13 = make_leg(m3, args.attrs.mattrs3, args.attrs.battrs13, args.attrs.sattrs13, args.attrs.veto13, batch, 1, layout.nprojs2, layout.ellmax2);
        std::vector<Count3Scratch> scratches(static_cast<size_t>(std::max(args.nthreads, 1)));
        GemmWorkspace workspace;

        for (size_t start = 0; start < primaries.size(); start += nrows) {
            const long nbatch = static_cast<long>(std::min(nrows, primaries.size() - start));

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(args.nthreads)
#endif
            for (long irow = 0; irow < nbatch; irow++) {
#ifdef _OPENMP
                Count3Scratch& scratch = scratches[static_cast<size_t>(omp_get_thread_num())];
#else
                Count3Scratch& scratch = scratches[0];
#endif
                const size_t i1 = primaries[start + static_cast<size_t>(irow)];
                const double w1 = weights1[start + static_cast<size_t>(irow)];
                const double* position1 = m1.position(i1);
                const double* sposition1 = m1.sposition(i1);
                double* row2 = hist2.data() + static_cast<size_t>(irow) * ncols2;
                double* row3 = hist3.data() + static_cast<size_t>(irow) * ncols3;
                std::fill(row2, row2 + ncols2, 0.);
                std::fill(row3, row3 + ncols3, 0.);

                double local_frame[3][3];
                build_los_frame(sposition1, los, local_frame);

                if (vectorized12)
                    HWY_DYNAMIC_DISPATCH(Count3FillRow)(leg12, position1, local_frame, w1, row2, scratch);
                else if (!batch.same_legs)
                    sweep_leg(args.attrs.mattrs2, m2, position1, sposition1, args.attrs.sattrs12, args.attrs.veto12,
                              [&](size_t, const double* position, const double* sposition, const double* value) {
                                  add_pair_weight(row2, w1, 0, batch, pbar_recursion, local_frame, sposition1, sposition, position1, position,
                                                  value, m2.iv, args.attrs.battrs12, layout.nprojs1, layout.ellmax1, args.attrs.mattrs2);
                              });

                if (vectorized13)
                    HWY_DYNAMIC_DISPATCH(Count3FillRow)(leg13, position1, local_frame, 1., row3, scratch);
                else
                    sweep_leg(args.attrs.mattrs3, m3, position1, sposition1, args.attrs.sattrs13, args.attrs.veto13,
                              [&](size_t, const double* position, const double* sposition, const double* value) {
                                  add_pair_weight(row3, 1., 1, batch, pbar_recursion, local_frame, sposition1, sposition, position1, position,
                                                  value, m3.iv, args.attrs.battrs13, layout.nprojs2, layout.ellmax2, args.attrs.mattrs3);
                              });
                if (batch.same_legs)
                    for (size_t icol = 0; icol < ncols3; icol++) row2[icol] = w1 * row3[icol];
            }

            GemmTnAccumulate(problems.data(), problems.size(), static_cast<size_t>(nbatch), args.nthreads, workspace);
        }

        count3_contract(batch, layout, plan, products.data(), args.out);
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
