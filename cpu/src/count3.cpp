// Factorized triplet counts: see cpu/include/count3.h.
//
// The per-pair math (the frame of the primary, the projections onto its real
// spherical harmonics) is that of cuda/src/count3.cu, from the shared
// include/cmath.h and include/count3_batch.h. The outer products of the two
// legs' histograms are accumulated as matrix products over batches of
// primaries, and contracted into the counts once, at the end. Phase 1 fills
// the histograms of a batch, one primary per thread at a time; phase 2
// multiplies them (gemm.h), the threads sharing the blocks of the products.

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

namespace cucount {
namespace cpu {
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

    const double costheta = clamp_unit(dot3(sposition1, sposition2));

    double diff[NDIM];
    double r = 0.;
    double value;

    const VAR_TYPE var = battrs.var[0];

    if (var == VAR_S || var == VAR_POLE) {
        difference(diff, position2, position1, mattrs);
        r = std::sqrt(dot3(diff, diff));
        value = r;
    }
    else if (var == VAR_THETA) {
        value = std::acos(costheta) / DTORAD;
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

        for (size_t start = 0; start < primaries.size(); start += nrows) {
            const long nbatch = static_cast<long>(std::min(nrows, primaries.size() - start));

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(args.nthreads)
#endif
            for (long irow = 0; irow < nbatch; irow++) {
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

                if (!batch.same_legs)
                    sweep_leg(args.attrs.mattrs2, m2, position1, sposition1, args.attrs.sattrs12, args.attrs.veto12,
                              [&](size_t, const double* position, const double* sposition, const double* value) {
                                  add_pair_weight(row2, w1, 0, batch, pbar_recursion, local_frame, sposition1, sposition, position1, position,
                                                  value, m2.iv, args.attrs.battrs12, layout.nprojs1, layout.ellmax1, args.attrs.mattrs2);
                              });

                sweep_leg(args.attrs.mattrs3, m3, position1, sposition1, args.attrs.sattrs13, args.attrs.veto13,
                          [&](size_t, const double* position, const double* sposition, const double* value) {
                              add_pair_weight(row3, 1., 1, batch, pbar_recursion, local_frame, sposition1, sposition, position1, position,
                                              value, m3.iv, args.attrs.battrs13, layout.nprojs2, layout.ellmax2, args.attrs.mattrs3);
                          });
                if (batch.same_legs)
                    for (size_t icol = 0; icol < ncols3; icol++) row2[icol] = w1 * row3[icol];
            }

            GemmTnAccumulate(problems.data(), problems.size(), static_cast<size_t>(nbatch), args.nthreads);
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
