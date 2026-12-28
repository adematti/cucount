// Factorized triplet counts: see cpu/include/count3.h, as cuda/src/count3.cu.
//
// The per-pair math (the frame of the primary, the projections onto its real
// spherical harmonics) is that of cuda/src/count3.cu, from the shared
// include/cmath.h and include/count3_batch.h. The outer products of the two
// legs' histograms are accumulated as matrix products over batches of
// primaries, and contracted into the counts once, at the end. Phase 1 fills
// the histograms of a batch, one primary per thread at a time; phase 2
// multiplies them (count3_gemm), the threads sharing the blocks of the
// products.
//
// Multi-ISA translation unit: foreach_target.h re-includes this file once per
// SIMD target for the vectorised fill of a histogram row (SweepLeg) and the
// kernel of the matrix products (Count3GemmPanel, Count3GemmPack), and
// HWY_DYNAMIC_DISPATCH picks the best target the machine supports. The rest, in the HWY_ONCE part,
// is compiled once: the threading of the products, so that no OpenMP region is
// outlined inside target-specific code, the legs as the fill sweeps them, and
// the driver.
//
// Blocked and packed as GotoBLAS does. The depth is walked in chunks: the
// rows of a chunk, read once and in order, are copied by all the threads,
// tile by tile, depth-major and zero-padded, into the panels of every
// product; then each thread accumulates its blocks of C (the same blocks from
// chunk to chunk, so they stay in its caches) from the packed panels, with a
// register-tiled inner loop (kCount3GemmTileRows rows x two vectors of
// columns) that reads both contiguously. A and B, the histograms of a batch, are
// read from memory once per product.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "count3.h"
#include "layout.h"
#include "count3_batch.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/count3.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h

#include "hwy/highway.h"
#include "hwy/aligned_allocator.h"
// Theta and BinAxis, for the legs binned in theta.
#include "count2-inl.h"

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
void SweepLeg(const Count3Leg& leg, const double* position1, const double* sposition1,
              const double (*local_frame)[3], double weight1, double* row, Count3Scratch& scratch) {
    if (leg.slot_column.empty()) return;
    if (leg.veto.active && !leg.veto.with_s && !leg.veto.with_theta) return;
    const hn::ScalableTag<double> d;
    const hn::RebindToSigned<decltype(d)> di;
    const size_t lanes = hn::Lanes(d);
    const VectorMesh<double>& mesh = *leg.mesh;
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
    const SelectionRanges& selection = leg.selection;
    const SelectionRanges& veto = leg.veto;
    const size_t nbins_total = leg.nsplits * leg.nbins;
    const bool with_splits = !leg.split_bin.empty();
    if (binned_in_theta) scratch.bin_weight.assign(nbins_total, 0.);
    size_t npairs = 0;
    for_each_window_cell(mattrs, get_cell_window(mattrs, position1, sposition1), [&](size_t icell) {
        for (size_t irun = mesh.start[icell]; irun < mesh.start[icell + 1]; irun++) {
            const auto& run = mesh.runs[irun];
            if (cull && min_squared_separation(position1, position1, run.lo, run.hi, mattrs.periodic, boxsize) > leg.cull_s2) continue;
            for (size_t j = run.begin; j < run.end; j += lanes) {
                const size_t n = std::min(lanes, run.end - j);
                auto keep = hn::FirstN(d, n);
                auto dx = hn::Zero(d), dy = hn::Zero(d), dz = hn::Zero(d), s2 = hn::Zero(d), costheta = hn::Zero(d);
                if (leg.with_s) {
                    dx = hn::LoadN(d, &mesh.x[j], n) - x1;
                    dy = hn::LoadN(d, &mesh.y[j], n) - y1;
                    dz = hn::LoadN(d, &mesh.z[j], n) - z1;
                    if (mattrs.periodic) {
                        dx = NearestImage(d, dx, boxsize[0]);
                        dy = NearestImage(d, dy, boxsize[1]);
                        dz = NearestImage(d, dz, boxsize[2]);
                    }
                    s2 = dx * dx + dy * dy + dz * dz;
                    if (!binned_in_theta) keep = hn::And(keep, hn::And(hn::Ge(s2, s2_min), hn::Le(s2, s2_max)));
                }
                if (leg.with_theta)
                    costheta = sx1 * hn::LoadN(d, &mesh.sx[j], n) + sy1 * hn::LoadN(d, &mesh.sy[j], n) + sz1 * hn::LoadN(d, &mesh.sz[j], n);
                if (selection.with_s)
                    keep = hn::And(keep, hn::And(hn::Ge(s2, hn::Set(d, selection.s2_min)), hn::Le(s2, hn::Set(d, selection.s2_max))));
                if (selection.with_theta)
                    keep = hn::And(keep, hn::And(hn::Ge(costheta, hn::Set(d, selection.costheta_min)), hn::Le(costheta, hn::Set(d, selection.costheta_max))));
                if (veto.active) {
                    auto vetoed = keep;
                    if (veto.with_s)
                        vetoed = hn::And(vetoed, hn::And(hn::Ge(s2, hn::Set(d, veto.s2_min)), hn::Le(s2, hn::Set(d, veto.s2_max))));
                    if (veto.with_theta)
                        vetoed = hn::And(vetoed, hn::And(hn::Ge(costheta, hn::Set(d, veto.costheta_min)), hn::Le(costheta, hn::Set(d, veto.costheta_max))));
                    keep = hn::AndNot(vetoed, keep);
                }
                if (hn::AllFalse(d, keep)) continue;
                const auto weight = hn::LoadN(d, &mesh.weight[j], n) * weight1_vector;
                if (binned_in_theta) {
                    auto alive = keep, sure = keep;
                    auto flat = hn::Zero(d);
                    BinAxis(d, leg.axis, Theta(d, costheta), alive, sure, flat);
                    keep = alive;
                    if (hn::AllFalse(d, keep)) continue;
                    const auto ibin = hn::IfThenElse(hn::RebindMask(di, sure), hn::ConvertTo(di, hn::IfThenElseZero(sure, flat)),
                                                     hn::Set(di, kRecheckBin));
                    // CompressStore may write a whole vector.
                    HWY_ALIGN int64_t lane_bin[HWY_MAX_BYTES / sizeof(int64_t)], lane_split_bin[HWY_MAX_BYTES / sizeof(int64_t)] = {};
                    HWY_ALIGN double lane_weight[HWY_MAX_BYTES / sizeof(double)], lane_costheta[HWY_MAX_BYTES / sizeof(double)];
                    const size_t nkept = hn::CompressStore(ibin, hn::RebindMask(di, keep), di, lane_bin);
                    hn::CompressStore(weight, keep, d, lane_weight);
                    hn::CompressStore(costheta, keep, d, lane_costheta);
                    if (with_splits) hn::CompressStore(hn::LoadN(di, &leg.split_bin[j], n), hn::RebindMask(di, keep), di, lane_split_bin);
                    for (size_t ikept = 0; ikept < nkept; ikept++) {
                        int64_t bin = lane_bin[ikept];
                        if (bin == kRecheckBin) {
                            const double theta = std::acos(pairmath::clamp_unit(lane_costheta[ikept])) / DTORAD;
                            bin = pairmath::get_sep_bin_index(theta, leg.edges, static_cast<int>(leg.nbins), leg.bin, true);
                        }
                        if (bin >= 0) scratch.bin_weight[static_cast<size_t>(lane_split_bin[ikept] + bin)] += lane_weight[ikept];
                    }
                    continue;
                }
                // CompressStore may write a whole vector.
                if (npairs + lanes > scratch.dx.size()) {
                    const size_t size = 2 * (npairs + lanes);
                    for (auto* buffer : {&scratch.dx, &scratch.dy, &scratch.dz, &scratch.separation, &scratch.weight}) buffer->resize(size);
                    scratch.bin.resize(size);
                    scratch.split_bin.resize(size);
                }
                hn::CompressStore(dx, keep, d, &scratch.dx[npairs]);
                hn::CompressStore(dy, keep, d, &scratch.dy[npairs]);
                hn::CompressStore(dz, keep, d, &scratch.dz[npairs]);
                hn::CompressStore(s2, keep, d, &scratch.separation[npairs]);
                if (with_splits) hn::CompressStore(hn::LoadN(di, &leg.split_bin[j], n), hn::RebindMask(di, keep), di, &scratch.split_bin[npairs]);
                npairs += hn::CompressStore(weight, keep, d, &scratch.weight[npairs]);
            }
        }
    });
    // Binned in theta, one pair per bin, of its summed weight and zero
    // separation, projected as each of its pairs is.
    if (binned_in_theta) {
        if (scratch.dx.size() < nbins_total + lanes) {
            const size_t size = 2 * (nbins_total + lanes);
            for (auto* buffer : {&scratch.dx, &scratch.dy, &scratch.dz, &scratch.separation, &scratch.weight}) buffer->resize(size);
            scratch.bin.resize(size);
        }
        for (size_t ibin = 0; ibin < nbins_total; ibin++) {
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
    if (binned_in_theta) {}  // Binned in the sweep.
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
        // Log or irregular bins: the scalar code bins the separations within the guard of an edge.
        for (size_t ipair = 0; ipair < npairs; ipair += lanes) {
            const size_t n = std::min(lanes, npairs - ipair);
            const auto separation = hn::Sqrt(hn::LoadN(d, &scratch.separation[ipair], n));
            hn::StoreN(separation, d, &scratch.separation[ipair], n);
            auto alive = hn::FirstN(d, n), sure = alive;
            auto flat = hn::Zero(d);
            BinAxis(d, leg.axis, separation, alive, sure, flat);
            const auto binned = hn::And(alive, sure);
            hn::StoreN(hn::IfThenElse(hn::RebindMask(di, binned), hn::ConvertTo(di, hn::IfThenElseZero(binned, flat)), hn::Set(di, int64_t{-1})),
                       di, &scratch.bin[ipair], n);
            const auto ambiguous = hn::AndNot(sure, alive);
            if (hn::AllFalse(d, ambiguous)) continue;
            HWY_ALIGN int64_t lane_pair[HWY_MAX_BYTES / sizeof(int64_t)];
            const size_t nambiguous = hn::CompressStore(hn::Iota(di, static_cast<int64_t>(ipair)), hn::RebindMask(di, ambiguous), di, lane_pair);
            for (size_t iambiguous = 0; iambiguous < nambiguous; iambiguous++) {
                const size_t jpair = static_cast<size_t>(lane_pair[iambiguous]);
                scratch.bin[jpair] = pairmath::get_sep_bin_index(scratch.separation[jpair], leg.edges, static_cast<int>(leg.nbins), leg.bin, true);
            }
        }
    }

    // From the bins of the separation to those of the label.
    if (with_splits && !binned_in_theta) {
        for (size_t ipair = 0; ipair < npairs; ipair += lanes) {
            const size_t n = std::min(lanes, npairs - ipair);
            const auto ibin = hn::LoadN(di, &scratch.bin[ipair], n);
            const auto split_bin = hn::LoadN(di, &scratch.split_bin[ipair], n);
            hn::StoreN(hn::IfThenElse(hn::Ge(ibin, hn::Zero(di)), ibin + split_bin, ibin), di, &scratch.bin[ipair], n);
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
    scratch.bin_start.assign(nbins_total + 1, 0);
    for (size_t ipair = 0; ipair < npairs; ipair++)
        if (scratch.bin[ipair] >= 0) scratch.bin_start[static_cast<size_t>(scratch.bin[ipair]) + 1]++;
    for (size_t ibin = 0; ibin < nbins_total; ibin++) scratch.bin_start[ibin + 1] += scratch.bin_start[ibin];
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
    for (size_t ibin = 0; ibin < nbins_total; ibin++) {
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

// Columns of C in the register tile: two vectors.
size_t Count3GemmTileCols() {
    const hn::ScalableTag<double> tag;
    return 2 * hn::Lanes(tag);
}

// c (leading dimension ldc; rows x cols, at most ntile_rows x ntile_cols
// tiles) += the products of the packed tiles of A (ntile_rows,
// kCount3GemmTileRows values per depth) and of B (ntile_cols,
// Count3GemmTileCols() values per depth), ndepth deep.
void Count3GemmPanel(const double* packed_a, const double* packed_b, size_t ndepth, size_t ntile_rows, size_t ntile_cols,
                     size_t rows, size_t cols, double* c, size_t ldc) {
    const hn::ScalableTag<double> tag;
    const size_t lanes = hn::Lanes(tag);
    const size_t tile_cols = 2 * lanes;
    // A tile across an edge of C goes through this one, and only its entries inside C are added.
    HWY_ALIGN double edge[kCount3GemmTileRows * 2 * HWY_MAX_LANES_D(decltype(tag))];

    for (size_t jtile = 0; jtile < ntile_cols; jtile++) {
        const double* tile_b = packed_b + jtile * tile_cols * ndepth;
        for (size_t itile = 0; itile < ntile_rows; itile++) {
            const double* tile_a = packed_a + itile * kCount3GemmTileRows * ndepth;
            auto sum00 = hn::Zero(tag), sum01 = hn::Zero(tag), sum10 = hn::Zero(tag), sum11 = hn::Zero(tag);
            auto sum20 = hn::Zero(tag), sum21 = hn::Zero(tag), sum30 = hn::Zero(tag), sum31 = hn::Zero(tag);
            auto sum40 = hn::Zero(tag), sum41 = hn::Zero(tag), sum50 = hn::Zero(tag), sum51 = hn::Zero(tag);
            for (size_t idepth = 0; idepth < ndepth; idepth++) {
                const auto b_vector0 = hn::Load(tag, tile_b + idepth * tile_cols);
                const auto b_vector1 = hn::Load(tag, tile_b + idepth * tile_cols + lanes);
                const double* a_values = tile_a + idepth * kCount3GemmTileRows;
                auto a_value = hn::Set(tag, a_values[0]);
                sum00 = hn::MulAdd(a_value, b_vector0, sum00); sum01 = hn::MulAdd(a_value, b_vector1, sum01);
                a_value = hn::Set(tag, a_values[1]);
                sum10 = hn::MulAdd(a_value, b_vector0, sum10); sum11 = hn::MulAdd(a_value, b_vector1, sum11);
                a_value = hn::Set(tag, a_values[2]);
                sum20 = hn::MulAdd(a_value, b_vector0, sum20); sum21 = hn::MulAdd(a_value, b_vector1, sum21);
                a_value = hn::Set(tag, a_values[3]);
                sum30 = hn::MulAdd(a_value, b_vector0, sum30); sum31 = hn::MulAdd(a_value, b_vector1, sum31);
                a_value = hn::Set(tag, a_values[4]);
                sum40 = hn::MulAdd(a_value, b_vector0, sum40); sum41 = hn::MulAdd(a_value, b_vector1, sum41);
                a_value = hn::Set(tag, a_values[5]);
                sum50 = hn::MulAdd(a_value, b_vector0, sum50); sum51 = hn::MulAdd(a_value, b_vector1, sum51);
            }
            const size_t first_row = itile * kCount3GemmTileRows, first_col = jtile * tile_cols;
            const bool inside = (first_row + kCount3GemmTileRows <= rows) && (first_col + tile_cols <= cols);
            double* out = inside ? c + first_row * ldc + first_col : edge;
            const size_t out_ld = inside ? ldc : tile_cols;
            if (!inside) std::fill(edge, edge + kCount3GemmTileRows * tile_cols, 0.);
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum00), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum01), tag, out + lanes);
            out += out_ld;
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum10), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum11), tag, out + lanes);
            out += out_ld;
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum20), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum21), tag, out + lanes);
            out += out_ld;
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum30), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum31), tag, out + lanes);
            out += out_ld;
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum40), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum41), tag, out + lanes);
            out += out_ld;
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum50), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum51), tag, out + lanes);
            if (!inside) {
                const size_t count_rows = std::min(kCount3GemmTileRows, rows - first_row), count_cols = std::min(tile_cols, cols - first_col);
                for (size_t row = 0; row < count_rows; row++)
                    for (size_t col = 0; col < count_cols; col++) c[(first_row + row) * ldc + first_col + col] += edge[row * tile_cols + col];
            }
        }
    }
}

// Copies the rows [depth_begin, depth_end) of a depth chunk (depth0, ndepth
// deep) into the tiles of every panel, each tile depth-major. The tiles of A
// are kCount3GemmTileRows wide, those of B two vectors.
void Count3GemmPack(const Count3GemmPanelSource* panels, size_t npanels, size_t depth0, size_t depth_begin, size_t depth_end,
                    size_t ndepth, double* packed) {
    const hn::ScalableTag<double> tag;
    const size_t lanes = hn::Lanes(tag);
    for (size_t idepth = depth_begin; idepth < depth_end; idepth++) {
        for (size_t ipanel = 0; ipanel < npanels; ipanel++) {
            const Count3GemmPanelSource& panel = panels[ipanel];
            const double* source = panel.source + (depth0 + idepth) * panel.ld;
            double* tiles = packed + panel.offset + idepth * panel.width;
            const size_t nfull = panel.count / panel.width, tile_stride = panel.width * ndepth;
            if (panel.width == kCount3GemmTileRows) {
                for (size_t itile = 0; itile < nfull; itile++) {
                    const double* from = source + itile * kCount3GemmTileRows;
                    double* to = tiles + itile * tile_stride;
                    for (size_t irow = 0; irow < kCount3GemmTileRows; irow++) to[irow] = from[irow];
                }
            }
            else {
                for (size_t itile = 0; itile < nfull; itile++) {
                    const double* from = source + itile * panel.width;
                    double* to = tiles + itile * tile_stride;
                    for (size_t icol = 0; icol < panel.width; icol += lanes) hn::Store(hn::LoadU(tag, from + icol), tag, to + icol);
                }
            }
            if (nfull * panel.width < panel.count) {
                double* to = tiles + nfull * tile_stride;
                const size_t remainder = panel.count - nfull * panel.width;
                for (size_t icol = 0; icol < panel.width; icol++) to[icol] = (icol < remainder) ? source[nfull * panel.width + icol] : 0.;
            }
        }
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace cucount {
namespace cpu {

HWY_EXPORT(SweepLeg);

void sweep_leg(const Count3Leg& leg, const double* position1, const double* sposition1,
               const double (*local_frame)[3], double weight1, double* row, Count3Scratch& scratch) {
    HWY_DYNAMIC_DISPATCH(SweepLeg)(leg, position1, sposition1, local_frame, weight1, row, scratch);
}


HWY_EXPORT(Count3GemmTileCols);
HWY_EXPORT(Count3GemmPanel);
HWY_EXPORT(Count3GemmPack);

void count3_gemm(const Count3Product* problems, size_t nproblems, const double* hist2, size_t ncols2,
                 const double* hist3, size_t ncols3, size_t depth, double* out, int nthreads,
                 Count3GemmWorkspace& workspace) {
    if (depth == 0 || nproblems == 0) return;
    nthreads = std::max(nthreads, 1);
    const size_t tile_cols = HWY_DYNAMIC_DISPATCH(Count3GemmTileCols)();
    // A block of C, one task: block_tile_rows x block_tile_cols tiles.
    const size_t block_tile_rows = 8, block_tile_cols = 16;
    const size_t depth_chunk = 256;

    // The panels to pack: the columns of A or B that a product reads, each
    // panel once however many products read it, cut in tiles of width
    // columns, and where its tiles start for a chunk depth_chunk deep.
    std::vector<Count3GemmPanelSource> panels;
    size_t packed_size = 0;
    const auto panel_index = [&](const double* source, size_t ld, size_t count, size_t width) {
        for (size_t ipanel = 0; ipanel < panels.size(); ipanel++) {
            const Count3GemmPanelSource& panel = panels[ipanel];
            if (panel.source == source && panel.ld == ld && panel.count == count && panel.width == width) return ipanel;
        }
        panels.push_back({source, ld, count, width, packed_size});
        packed_size += (count + width - 1) / width * width * depth_chunk;
        return panels.size() - 1;
    };
    std::vector<size_t> panel_a(nproblems), panel_b(nproblems);
    for (size_t iproblem = 0; iproblem < nproblems; iproblem++) {
        const Count3Product& problem = problems[iproblem];
        panel_a[iproblem] = panel_index(hist2 + problem.a_offset, ncols2, problem.rows, kCount3GemmTileRows);
        panel_b[iproblem] = panel_index(hist3 + problem.b_offset, ncols3, problem.cols, tile_cols);
    }

    // The blocks of C, column panel by column panel, so that the threads
    // given neighbouring blocks share the tiles of B.
    struct Block {
        size_t problem, tile_row0, ntile_rows, tile_col0, ntile_cols;
    };
    std::vector<Block> blocks;
    for (size_t iproblem = 0; iproblem < nproblems; iproblem++) {
        const Count3Product& problem = problems[iproblem];
        const size_t ntile_rows = (problem.rows + kCount3GemmTileRows - 1) / kCount3GemmTileRows;
        const size_t ntile_cols = (problem.cols + tile_cols - 1) / tile_cols;
        for (size_t tile_col0 = 0; tile_col0 < ntile_cols; tile_col0 += block_tile_cols) {
            const size_t nblock_tile_cols = std::min(block_tile_cols, ntile_cols - tile_col0);
            for (size_t tile_row0 = 0; tile_row0 < ntile_rows; tile_row0 += block_tile_rows) {
                if (problem.symmetric && tile_row0 * kCount3GemmTileRows >= std::min(problem.cols, (tile_col0 + nblock_tile_cols) * tile_cols)) continue;
                blocks.push_back({iproblem, tile_row0, std::min(block_tile_rows, ntile_rows - tile_row0), tile_col0, nblock_tile_cols});
            }
        }
    }
    if (blocks.empty()) return;

    if (workspace.size < packed_size) {
        workspace.packed = hwy::AllocateAligned<double>(packed_size);
        workspace.size = packed_size;
    }
    double* packed = workspace.packed.get();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    for (size_t depth0 = 0; depth0 < depth; depth0 += depth_chunk) {
        const size_t ndepth = std::min(depth_chunk, depth - depth0);

        // The rows of the chunk shared out among the threads, each copied
        // into the tiles of every panel (the tiles of one chunk are ndepth deep).
#ifdef _OPENMP
        const size_t nparts = static_cast<size_t>(omp_get_num_threads()), part = static_cast<size_t>(omp_get_thread_num());
#else
        const size_t nparts = 1, part = 0;
#endif
        const size_t part_depth = (ndepth + nparts - 1) / nparts;
        const size_t depth_begin = std::min(ndepth, part * part_depth), depth_end = std::min(ndepth, depth_begin + part_depth);
        if (depth_begin < depth_end)
            HWY_DYNAMIC_DISPATCH(Count3GemmPack)(panels.data(), panels.size(), depth0, depth_begin, depth_end, ndepth, packed);
#ifdef _OPENMP
#pragma omp barrier
#endif

        // The blocks of C, each to the same thread at every chunk.
#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
        for (long iblock = 0; iblock < static_cast<long>(blocks.size()); iblock++) {
            const Block& block = blocks[static_cast<size_t>(iblock)];
            const Count3Product& problem = problems[block.problem];
            const size_t row0 = block.tile_row0 * kCount3GemmTileRows, col0 = block.tile_col0 * tile_cols;
            HWY_DYNAMIC_DISPATCH(Count3GemmPanel)(packed + panels[panel_a[block.problem]].offset + block.tile_row0 * kCount3GemmTileRows * ndepth,
                                            packed + panels[panel_b[block.problem]].offset + block.tile_col0 * tile_cols * ndepth,
                                            ndepth, block.ntile_rows, block.ntile_cols,
                                            std::min(block.ntile_rows * kCount3GemmTileRows, problem.rows - row0),
                                            std::min(block.ntile_cols * tile_cols, problem.cols - col0),
                                            out + problem.c_offset + row0 * problem.cols + col0, problem.cols);
        }
    }
}


namespace {

// The leg (0 for (1, 2), 1 for (1, 3)) as the vectorised fill sweeps it, but
// for its mesh.
Count3Leg make_leg(const MeshAttrs& mattrs, const BinAttrs& battrs, const SelectionAttrs& sattrs, const SelectionAttrs& veto,
                   const Count3Batch& batch, int ileg, size_t nprojs, int ellmax) {
    Count3Leg leg;
    if (battrs.ndim == 0) return leg;
    leg.var = battrs.var[0];
    if (leg.var != VAR_S && leg.var != VAR_POLE && leg.var != VAR_THETA) return leg;
    leg.mattrs = mattrs;
    leg.bin = battrs.bin[0];
    leg.edges = battrs.array[0];
    leg.nbins = battrs.shape[0];
    leg.nsplits = batch.nsplits;
    double cull_s2 = INFINITY;
    if (leg.var == VAR_THETA) {
        leg.axis = make_generic_axis(VAR_THETA, leg.bin, leg.edges, leg.nbins);
    }
    else {
        leg.axis = make_generic_axis(VAR_S, leg.bin, leg.edges, leg.nbins);
        // Most candidates of the cells within reach are out of the bins: those
        // that no rounding can bring into them are left before the square root.
        const double smin = leg.edges[0], smax = leg.edges[leg.nbins];
        leg.s2_min = smin * smin * (1. - 1e-12);
        leg.s2_max = smax * smax * (1. + 1e-12);
        leg.with_s = true;
        cull_s2 = smax * smax;
    }
    leg.selection = get_selection_ranges(sattrs);
    leg.veto = get_selection_ranges(veto);
    for (const SelectionRanges* ranges : {&leg.selection, &leg.veto}) {
        leg.with_s |= ranges->with_s;
        leg.with_theta |= ranges->with_theta;
    }
    leg.with_theta |= (leg.var == VAR_THETA);
    if (leg.selection.with_s) cull_s2 = std::min(cull_s2, leg.selection.s2_max);
    leg.cull_s2 = cull_s2 * (1. + 1e-5);
    leg.norders = (nprojs == 0) ? 1 : batch.norders;
    leg.ellmax = (nprojs == 0) ? 0 : ellmax;
    for (int ell = 0; ell < MMAX_SIZE; ell++)
        for (int m = 0; m < MMAX_SIZE; m++)
            for (int part = 0; part < 2; part++) {
                leg.slot[ell][m][part] = -1;
                if (m >= leg.norders || ell > leg.ellmax || (part == 1 && m == 0)) continue;
                const int column = batch.column[ileg][ell][m][part];
                if (column < 0) continue;
                leg.slot[ell][m][part] = static_cast<int>(leg.slot_column.size());
                leg.slot_column.push_back(static_cast<size_t>(column));
                leg.slot_stride.push_back(batch.bin_stride[ileg][m]);
            }
    leg.pbar_recursion = make_count3_pbar_recursion();
    return leg;
}

// The first bin of the label of each particle of the mesh (Count3Leg::split_bin).
std::vector<int64_t> get_split_bin(const Mesh& mesh, size_t nbins) {
    std::vector<int64_t> split_bin(mesh.total_nparticles);
    for (size_t i = 0; i < mesh.total_nparticles; i++)
        split_bin[i] = pairmath::get_split_label(mesh_value(mesh, i), mesh.index_value) * static_cast<int64_t>(nbins);
    return split_bin;
}

}  // namespace

void count3(const Count3Args& args) {
    CountTimer timer;

    // Catalogues 2 and 3 the same particles (attrs.symmetric) on the same mesh:
    // one mesh serves both legs.
    const bool same_mesh23 = args.attrs.symmetric && same_mesh_attrs(args.attrs.mattrs2, args.attrs.mattrs3);
    Mesh mesh1{}, mesh2{}, mesh3{};
    const FreeMeshesAtExit free_meshes{&mesh1, &mesh2, &mesh3};
    mesh1 = set_mesh(args.particles1, args.attrs.mattrs1, args.nthreads);
    mesh2 = set_mesh(args.particles2, args.attrs.mattrs2, args.nthreads);
    if (!same_mesh23) mesh3 = set_mesh(args.particles3, args.attrs.mattrs3, args.nthreads);

    timer.meshed();

    BinAttrs battrs23{};
    const bool with_splits = args.attrs.spattrs.mode == SPLIT_MATRIX;
    const size_t nsplits = with_splits ? args.attrs.spattrs.nsplits : 1;
    const Count3PoleLayout layout =
        make_count3_pole_layout(args.attrs.battrs12, args.attrs.battrs13, battrs23, args.attrs.ells);
    const Count3Batch batch = make_count3_batch(layout, args.attrs.battrs12, args.attrs.battrs13, count3_same_legs(args.attrs), nsplits);
    const Count3Plan plan = make_count3_plan(batch, layout);
    const LOS_TYPE los = pairmath::get_count3_los(args.attrs.battrs12, args.attrs.battrs13);

    // The primaries that count: those of nonzero weight (a subset of the
    // randoms is often passed as the rest at zero weight), label by label with
    // splits, those of label isplit from split_start[isplit].
    std::vector<size_t> primaries;
    std::vector<double> weights1;
    std::vector<size_t> split_start = {0};
    for (size_t i1 = 0; i1 < mesh1.total_nparticles; i1++) {
        const double weight1 = pairmath::get_particle_weight(mesh_value(mesh1, i1), mesh1.index_value);
        if (weight1 == 0.) continue;
        primaries.push_back(i1);
        weights1.push_back(weight1);
    }
    if (with_splits) {
        std::vector<size_t> labels(primaries.size());
        split_start.assign(nsplits + 1, 0);
        for (size_t irow = 0; irow < primaries.size(); irow++) {
            labels[irow] = static_cast<size_t>(pairmath::get_split_label(mesh_value(mesh1, primaries[irow]), mesh1.index_value));
            split_start[labels[irow] + 1]++;
        }
        for (size_t isplit = 0; isplit < nsplits; isplit++) split_start[isplit + 1] += split_start[isplit];
        std::vector<size_t> fill(split_start.begin(), split_start.end() - 1), sorted_primaries(primaries.size());
        std::vector<double> sorted_weights1(primaries.size());
        for (size_t irow = 0; irow < primaries.size(); irow++) {
            const size_t isorted = fill[labels[irow]]++;
            sorted_primaries[isorted] = primaries[irow];
            sorted_weights1[isorted] = weights1[irow];
        }
        primaries = std::move(sorted_primaries);
        weights1 = std::move(sorted_weights1);
    }
    else split_start.push_back(primaries.size());

    if (batch.norders > 0 && !primaries.empty()) {
        const size_t nrows = count3_batch_rows(batch, primaries.size());
        const size_t ncols2 = batch.ncols[0], ncols3 = batch.ncols[1];
        std::vector<double> hist2(nrows * ncols2), hist3(nrows * ncols3);
        std::vector<double> products(plan.size, 0.);

        // The leg (1, 2) is not swept with the same legs.
        Count3Leg leg12;
        if (!batch.same_legs)
            leg12 = make_leg(args.attrs.mattrs2, args.attrs.battrs12, args.attrs.sattrs12, args.attrs.veto12, batch, 0, layout.nprojs1, layout.ellmax1);
        Count3Leg leg13 = make_leg(args.attrs.mattrs3, args.attrs.battrs13, args.attrs.sattrs13, args.attrs.veto13, batch, 1, layout.nprojs2, layout.ellmax2);
        // The SoA copies of the meshes the legs sweep, one for both on the same
        // mesh, with the positions on the sphere if either sweeps theta.
        const bool swept12 = !leg12.slot_column.empty(), swept13 = !leg13.slot_column.empty();
        if (same_mesh23 && swept12 && swept13) {
            leg12.mesh = leg13.mesh = std::make_shared<const VectorMesh<double>>(
                vector_mesh(mesh2, leg12.with_theta || leg13.with_theta, args.nthreads));
        }
        else {
            if (swept12) leg12.mesh = std::make_shared<const VectorMesh<double>>(vector_mesh(mesh2, leg12.with_theta, args.nthreads));
            if (swept13) leg13.mesh = std::make_shared<const VectorMesh<double>>(vector_mesh(same_mesh23 ? mesh2 : mesh3, leg13.with_theta, args.nthreads));
        }
        if (with_splits) {
            if (swept12) leg12.split_bin = get_split_bin(mesh2, leg12.nbins);
            if (swept13) leg13.split_bin = get_split_bin(same_mesh23 ? mesh2 : mesh3, leg13.nbins);
        }
        std::vector<Count3Scratch> scratches(static_cast<size_t>(std::max(args.nthreads, 1)));
        Count3GemmWorkspace workspace;

        // The counts of one label of the primaries.
        size_t split_size = nsplits * nsplits * args.attrs.battrs12.shape[0] * args.attrs.battrs13.shape[0];
        if (layout.nprojs) split_size *= layout.nprojs;
        for (size_t isplit = 0; isplit + 1 < split_start.size(); isplit++) {
            if (split_start[isplit] == split_start[isplit + 1]) continue;
            std::fill(products.begin(), products.end(), 0.);
            for (size_t start = split_start[isplit]; start < split_start[isplit + 1]; start += nrows) {
                const long nbatch = static_cast<long>(std::min(nrows, split_start[isplit + 1] - start));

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
                    const double weight1 = weights1[start + static_cast<size_t>(irow)];
                    const double* position1 = mesh_position(mesh1, i1);
                    const double* sposition1 = mesh_sposition(mesh1, i1);
                    double* row2 = hist2.data() + static_cast<size_t>(irow) * ncols2;
                    double* row3 = hist3.data() + static_cast<size_t>(irow) * ncols3;
                    std::fill(row2, row2 + ncols2, 0.);
                    std::fill(row3, row3 + ncols3, 0.);

                    double local_frame[3][3];
                    pairmath::build_los_frame(sposition1, los, local_frame);

                    if (!batch.same_legs) sweep_leg(leg12, position1, sposition1, local_frame, weight1, row2, scratch);
                    sweep_leg(leg13, position1, sposition1, local_frame, 1., row3, scratch);
                    if (batch.same_legs)
                        for (size_t icol = 0; icol < ncols3; icol++) row2[icol] = weight1 * row3[icol];
                }

                count3_gemm(plan.products.data(), plan.products.size(), hist2.data(), ncols2, hist3.data(), ncols3,
                            static_cast<size_t>(nbatch), products.data(), args.nthreads, workspace);
            }

            count3_contract(batch, layout, plan, products.data(), args.out + isplit * split_size);
        }
    }

    timer.write(args.timings);
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
