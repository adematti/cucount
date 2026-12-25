// Generic count2: see cpu/include/count2_kernel.h for why this lives beside the
// Highway kernel rather than inside it, and cpu/include/count2_generic.h for how its
// vectorised sweep and its scalar code share the work.
//
// The scalar weighting and accumulation of a pair is that of the CUDA backend,
// from the shared include/weight2.h; so are the cells and their walk
// (include/mesh_math.h).
//
// Multi-ISA translation unit, as count3_kernel.cpp: foreach_target.h re-includes this
// file once per SIMD target for the sweep of a primary's candidates
// (Count2GenericRow), and HWY_DYNAMIC_DISPATCH picks the best target the
// machine supports. The rest, in the HWY_ONCE part, is compiled once: the
// scalar add_weight2, the accumulation of the binned pairs, and the driver.
// Built with -ffp-contract=off, so that neither part fuses a multiply and an
// add the other does not: the sweep then computes s, mu, rp, pi and cos(theta)
// bit for bit as add_weight2 does.

#include "count2_generic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/count2_generic.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h

#include "hwy/highway.h"
// Theta and BinAxis.
#include "bin_axis-inl.h"

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;
using D = hn::ScalableTag<double>;
using V = hn::Vec<D>;
using M = hn::Mask<D>;

// The nearest periodic image of a separation, as wrap_periodic_float computes
// it. Its fmod is exact, and for delta + boxsize / 2 in [-boxsize, 2 boxsize)
// amounts to subtracting boxsize or nothing; outside, which separations of
// positions inside the box never reach, a lane is flagged in outside.
HWY_INLINE V WrapPeriodic(D d, V delta, double boxsize, M& outside) {
    const V box = hn::Set(d, boxsize), half = hn::Set(d, 0.5 * boxsize);
    V shifted = delta + half;
    outside = hn::Or(outside, hn::Or(hn::Ge(shifted, box + box), hn::Lt(shifted, hn::Neg(box))));
    shifted = hn::IfThenElse(hn::Ge(shifted, box), shifted - box, shifted);
    shifted = hn::IfThenElse(hn::Lt(shifted, hn::Zero(d)), shifted + box, shifted);
    return shifted - half;
}

// Sweeps the candidates of primary ii a vector at a time, and accumulates
// them into counts through flush_generic: see cpu/include/count2_generic.h.
void Count2GenericRow(const GenericPlan& plan, size_t ii, GenericScratch& scratch, double* counts) {
    const D d;
    const hn::RebindToSigned<D> di;
    const size_t lanes = hn::Lanes(d);
    const MeshAttrs& mattrs = plan.attrs->mattrs;
    const Count2PoleLayout& layout = plan.layout;
    const double* position1 = mesh_position(*plan.mesh1, ii);
    const double* sposition1 = mesh_sposition(*plan.mesh1, ii);
    const V x1 = hn::Set(d, position1[0]), y1 = hn::Set(d, position1[1]), z1 = hn::Set(d, position1[2]);
    const V sx1 = hn::Set(d, sposition1[0]), sy1 = hn::Set(d, sposition1[1]), sz1 = hn::Set(d, sposition1[2]);
    const V zero = hn::Zero(d), unset = hn::Set(d, -1000.);
    // The weight of the primary, as add_weight2 starts the product.
    const IndexValue& index_value1 = plan.mesh1->index_value;
    const V weight1 = hn::Set(d, index_value1.size_individual_weight ? mesh_value(*plan.mesh1, ii)[index_value1.start_individual_weight] : 1.);
    const V cull_s2 = hn::Set(d, plan.cull_s2);
    const V cull_ct_min = hn::Set(d, plan.cull_ct_min), cull_ct_max = hn::Set(d, plan.cull_ct_max);

    scratch.ranges.clear();
    for_each_candidate_range(mattrs, *plan.mesh2, position1, sposition1,
                             [&](size_t begin, size_t end) { scratch.ranges.emplace_back(begin, end); });
    // CompressStore may write a whole vector.
    const size_t size = GenericScratch::kCapacity + lanes;
    if (scratch.index.size() < size) {
        scratch.index.resize(size);
        scratch.ambiguous.resize(size);
        for (auto* buffer : {&scratch.bin, &scratch.weight, &scratch.s, &scratch.mu, &scratch.mu2}) buffer->resize(size);
    }

    size_t nbinned = 0, nambiguous = 0;
    for (const auto& range : scratch.ranges) {
        for (size_t j = range.first; j < range.second; j += lanes) {
            if (nbinned + lanes > GenericScratch::kCapacity || nambiguous + lanes > GenericScratch::kCapacity) {
                flush_generic(plan, ii, scratch, nbinned, nambiguous, counts);
                nbinned = nambiguous = 0;
            }
            const size_t n = std::min(lanes, range.second - j);
            const M valid = hn::FirstN(d, n);
            const auto index = hn::Iota(di, static_cast<int64_t>(j));
            M alive = valid, sure = valid;

            V x2 = zero, y2 = zero, z2 = zero, dx = zero, dy = zero, dz = zero, s2 = zero;
            if (plan.with_positions) {
                x2 = hn::LoadN(d, &plan.x[j], n);
                y2 = hn::LoadN(d, &plan.y[j], n);
                z2 = hn::LoadN(d, &plan.z[j], n);
                dx = x2 - x1;
                dy = y2 - y1;
                dz = z2 - z1;
                if (mattrs.periodic) {
                    M outside = hn::MaskFalse(d);
                    dx = WrapPeriodic(d, dx, mattrs.boxsize[0], outside);
                    dy = WrapPeriodic(d, dy, mattrs.boxsize[1], outside);
                    dz = WrapPeriodic(d, dz, mattrs.boxsize[2], outside);
                    if (!hn::AllFalse(d, hn::And(outside, valid))) {
                        nambiguous += hn::CompressStore(index, hn::RebindMask(di, valid), di, &scratch.ambiguous[nambiguous]);
                        continue;
                    }
                }
                s2 = dx * dx + dy * dy + dz * dz;
                alive = hn::AndNot(hn::Gt(s2, cull_s2), alive);
                if (plan.select_s) {
                    const V guard = hn::Set(d, plan.s2_guard);
                    const V lower = hn::Set(d, plan.s2_min), upper = hn::Set(d, plan.s2_max);
                    alive = hn::AndNot(hn::Or(hn::Lt(s2, lower - guard), hn::Gt(s2, upper + guard)), alive);
                    sure = hn::And(sure, hn::And(hn::Ge(s2, lower + guard), hn::Le(s2, upper - guard)));
                }
            }
            V sx2 = zero, sy2 = zero, sz2 = zero, costheta = zero;
            if (plan.with_spositions) {
                sx2 = hn::LoadN(d, &plan.sx[j], n);
                sy2 = hn::LoadN(d, &plan.sy[j], n);
                sz2 = hn::LoadN(d, &plan.sz[j], n);
                costheta = sx1 * sx2 + sy1 * sy2 + sz1 * sz2;
                alive = hn::AndNot(hn::Or(hn::Lt(costheta, cull_ct_min), hn::Gt(costheta, cull_ct_max)), alive);
                if (plan.select_theta) {
                    const V guard = hn::Set(d, plan.ct_guard);
                    const V lower = hn::Set(d, plan.ct_min), upper = hn::Set(d, plan.ct_max);
                    alive = hn::AndNot(hn::Or(hn::Lt(costheta, lower - guard), hn::Gt(costheta, upper + guard)), alive);
                    sure = hn::And(sure, hn::And(hn::Ge(costheta, lower + guard), hn::Le(costheta, upper - guard)));
                }
            }
            if (hn::AllFalse(d, alive)) continue;

            // s, mu and mu2, as add_weight2 and compute_pair_mu compute them.
            V s = unset, mu = unset, mu2 = unset;
            if (layout.required_s) s = hn::Sqrt(s2);
            if (layout.required_mu || layout.required_mu2) {
                V dlos = zero;
                if (layout.los == LOS_FIRSTPOINT) dlos = dx * sx1 + dy * sy1 + dz * sz1;
                else if (layout.los == LOS_ENDPOINT) dlos = dx * sx2 + dy * sy2 + dz * sz2;
                else if (layout.los == LOS_X) dlos = dx;
                else if (layout.los == LOS_Y) dlos = dy;
                else if (layout.los == LOS_Z) dlos = dz;
                if (layout.los == LOS_MIDPOINT) {
                    const V vx = x1 + x2, vy = y1 + y2, vz = z1 + z2;
                    dlos = dx * vx + dy * vy + dz * vz;
                    const V norm2 = vx * vx + vy * vy + vz * vz;
                    if (layout.required_mu) mu = dlos / hn::Sqrt(norm2) / s;
                    else mu2 = dlos * dlos / norm2 / s2;
                }
                else {
                    if (layout.required_mu) mu = dlos / s;
                    else mu2 = (dlos * dlos) / s2;
                }
                if (layout.required_mu) mu2 = mu * mu;
            }

            V flat = zero;
            for (size_t iaxis = 0; iaxis < layout.nbinned; iaxis++) {
                const GenericAxis& axis = plan.axes[iaxis];
                V value = zero;
                if (axis.var == VAR_S) value = s;
                else if (axis.var == VAR_MU) value = mu;
                else if (axis.var == VAR_THETA) value = Theta(d, costheta);
                else if (axis.var == VAR_PI) value = mu * s;
                else if (axis.var == VAR_RP) value = hn::IfThenElse(hn::Le(s2, zero), zero, hn::Sqrt(s2 - s2 * mu2));
                BinAxis(d, axis, value, alive, sure, flat);
                if (hn::AllFalse(d, alive)) break;
            }
            if (hn::AllFalse(d, alive)) continue;

            const M ambiguous = hn::AndNot(sure, alive);
            if (!hn::AllFalse(d, ambiguous))
                nambiguous += hn::CompressStore(index, hn::RebindMask(di, ambiguous), di, &scratch.ambiguous[nambiguous]);
            const M binned = hn::And(alive, sure);
            if (!hn::AllFalse(d, binned)) {
                hn::CompressStore(flat, binned, d, &scratch.bin[nbinned]);
                if (plan.plain_weights) {
                    const V weight = plan.w.empty() ? weight1 : weight1 * hn::LoadN(d, &plan.w[j], n);
                    hn::CompressStore(weight, binned, d, &scratch.weight[nbinned]);
                }
                if (plan.tail_s) hn::CompressStore(s, binned, d, &scratch.s[nbinned]);
                if (plan.tail_mu) hn::CompressStore(mu, binned, d, &scratch.mu[nbinned]);
                if (plan.tail_mu2) hn::CompressStore(mu2, binned, d, &scratch.mu2[nbinned]);
                nbinned += hn::CompressStore(index, hn::RebindMask(di, binned), di, &scratch.index[nbinned]);
            }
        }
    }
    if (nbinned || nambiguous) flush_generic(plan, ii, scratch, nbinned, nambiguous, counts);
}

// get_bessel(ell, k[ik] * s) for ik < nk, a vector of k at a time: the same
// series below BESSEL_XMIN and closed forms above, with Highway's sine and
// cosine. Beyond their valid range, a vector is left to get_bessel.
void SphericalBessels(int ell, double s, const double* k, size_t nk, double* out) {
    const D d;
    const size_t lanes = hn::Lanes(d);
    const V one = hn::Set(d, 1.);
    for (size_t ik = 0; ik < nk; ik += lanes) {
        const size_t n = std::min(lanes, nk - ik);
        const V x = hn::LoadN(d, k + ik, n) * hn::Set(d, s);
        if (!hn::AllTrue(d, hn::Le(hn::Abs(x), hn::Set(d, 39000.))) || (ell != 0 && ell != 2 && ell != 4)) {
            for (size_t i = 0; i < n; i++) out[ik + i] = pairmath::get_bessel(ell, k[ik + i] * s);
            continue;
        }
        const V x2 = x * x;
        const V invx = one / x;
        const V invx2 = invx * invx;
        V sin = hn::Zero(d), cos = hn::Zero(d);
        hn::SinCos(d, x, sin, cos);
        V series, closed;
        if (ell == 0) {
            series = one - x2 / hn::Set(d, 6.) + x2 * x2 / hn::Set(d, 120.) - x2 * x2 * x2 / hn::Set(d, 5040.);
            closed = sin * invx;
        }
        else if (ell == 2) {
            series = x2 / hn::Set(d, 15.) - x2 * x2 / hn::Set(d, 210.) + x2 * x2 * x2 / hn::Set(d, 11340.);
            closed = (hn::Set(d, 3.) * invx2 - one) * sin * invx - hn::Set(d, 3.) * cos * invx2;
        }
        else {
            const V invx3 = invx2 * invx, invx4 = invx2 * invx2;
            series = x2 * x2 / hn::Set(d, 945.) - x2 * x2 * x2 / hn::Set(d, 10395.);
            closed = hn::Set(d, 5.) * (hn::Set(d, 2.) * invx2 - hn::Set(d, 21.) * invx4) * cos +
                     (invx - hn::Set(d, 45.) * invx3 + hn::Set(d, 105.) * invx2 * invx3) * sin;
        }
        hn::StoreN(hn::IfThenElse(hn::Lt(x, hn::Set(d, BESSEL_XMIN)), series, closed), d, out + ik, n);
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace cucount {
namespace cpu {

HWY_EXPORT(Count2GenericRow);
HWY_EXPORT(SphericalBessels);

namespace {

// The add of a pair into the thread's histogram.
struct PlainAdd {
    double* counts;
    void operator()(size_t index, double value) const { counts[index] += value; }
};

// The spherical Bessel functions of k s, for all k of the plan at once.
struct Bessel {
    const GenericPlan& plan;
    GenericScratch& scratch;
    void set(int ell, double s) {
        scratch.bessel.resize(plan.k.size());
        HWY_DYNAMIC_DISPATCH(SphericalBessels)(ell, s, plan.k.data(), plan.k.size(), scratch.bessel.data());
    }
    double operator()(size_t ik) const { return scratch.bessel[ik]; }
};

// add_weight2, with the meshes and attributes of the plan.
void add_weight2(double* counts,
                 const double* sposition1, const double* sposition2,
                 const double* position1, const double* position2,
                 const double* value1, const double* value2,
                 const GenericPlan& plan, GenericScratch& scratch) {
    const Count2Attrs& attrs = *plan.attrs;
    pairmath::add_weight2(PlainAdd{counts}, Bessel{plan, scratch}, sposition1, sposition2, position1, position2, value1, value2,
                          plan.mesh1->index_value, plan.mesh2->index_value, attrs.battrs, attrs.wattrs, attrs.mattrs,
                          attrs.spattrs, plan.layout);
}

}  // namespace


// ---------------------------------------------------------------------------
// The plan of the sweep, and the accumulation of what it sorted
// ---------------------------------------------------------------------------

GenericAxis make_generic_axis(VAR_TYPE var, BIN_TYPE bin, const double* edges, size_t nbins) {
    GenericAxis axis;
    axis.var = var;
    axis.bin = bin;
    axis.edges = edges;
    axis.nbins = nbins;
    if (nbins == 0) return axis;
    axis.min = edges[0];
    axis.max = edges[nbins];
    axis.guard = kGenericGuard * std::max(std::abs(axis.min), std::abs(axis.max));
    const double index_rounding = 1e-14 * static_cast<double>(nbins + 1);
    if (bin == BIN_LIN) {
        axis.step = edges[1] - edges[0];
        axis.inverse_step = 1. / axis.step;
        axis.guard_index = axis.guard / std::abs(axis.step) + index_rounding;
    }
    else if (bin == BIN_LOG && axis.min > 0.) {
        axis.logstep = std::log(edges[1] / edges[0]);
        axis.inverse_step = 1. / axis.logstep;
        const double log_rounding = 1e-15 * (1. + std::abs(std::log(axis.max / axis.min)));
        axis.guard_index = (axis.guard / axis.min + log_rounding) / std::abs(axis.logstep) + index_rounding;
    }
    else if (bin != BIN_CUSTOM) {
        axis.scalar_only = true;
    }
    return axis;
}

GenericPlan make_generic_plan(const Count2Attrs& attrs, const Mesh& mesh1, const Mesh& mesh2,
                              const Count2PoleLayout& layout) {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    constexpr double kGuard = kGenericGuard;
    // The margin of the culls, relative to the squared separation bounds.
    constexpr double kCullMargin = 1e-10;

    GenericPlan plan;
    plan.attrs = &attrs;
    plan.layout = layout;
    plan.mesh1 = &mesh1;
    plan.mesh2 = &mesh2;
    const BinAttrs& battrs = attrs.battrs;

    const bool with_poles = (layout.tail == Count2Tail::Pole || layout.tail == Count2Tail::KPole);
    plan.tail_s = (layout.tail == Count2Tail::KPole);
    plan.tail_mu = with_poles && layout.required_mu;
    plan.tail_mu2 = with_poles;
    const IndexValue& index_value1 = mesh1.index_value;
    const IndexValue& index_value2 = mesh2.index_value;
    const bool with_splits = index_value1.size_split && index_value2.size_split && attrs.spattrs.mode == SPLIT_JACKKNIFE;
    plan.plain_weights = (layout.tail == Count2Tail::Plain) && !with_splits &&
                         !(index_value1.size_bitwise_weight && index_value2.size_bitwise_weight) &&
                         !attrs.wattrs.angular.size &&
                         !(index_value1.size_negative_weight && index_value2.size_negative_weight) &&
                         !index_value1.size_spin && !index_value2.size_spin;
    if (plan.plain_weights && index_value2.size_individual_weight) {
        plan.w.resize(mesh2.total_nparticles);
        for (size_t j = 0; j < mesh2.total_nparticles; j++) plan.w[j] = mesh_value(mesh2, j)[index_value2.start_individual_weight];
    }
    if (layout.tail == Count2Tail::KPole) {
        const size_t ik_dim = layout.nbinned;
        plan.k.resize(layout.nk);
        for (size_t ik = 0; ik < plan.k.size(); ik++)
            plan.k[ik] = (battrs.asize[ik_dim] > 0) ? battrs.array[ik_dim][ik] : ik * battrs.step[ik_dim] + battrs.min[ik_dim];
    }

    // The binned axes, their guards, and the culls they allow.
    plan.cull_s2 = kInfinity;
    plan.cull_ct_min = -kInfinity;
    plan.cull_ct_max = kInfinity;
    double rp_max = -1., pi_max = -1.;
    bool with_theta = false;
    for (size_t i = 0; i < layout.nbinned; i++) {
        GenericAxis& axis = plan.axes[i];
        axis = make_generic_axis(battrs.var[i], battrs.bin[i], battrs.array[i], battrs.shape[i]);
        with_theta |= (axis.var == VAR_THETA);
        // No bins, no counts: count2_generic does not sweep.
        if (axis.nbins == 0 || axis.scalar_only) continue;
        if (axis.var == VAR_S && axis.max > 0.)
            plan.cull_s2 = std::min(plan.cull_s2, axis.max * axis.max * (1. + kCullMargin));
        if (axis.var == VAR_RP) rp_max = std::max(std::abs(axis.min), std::abs(axis.max));
        if (axis.var == VAR_PI) pi_max = std::max(std::abs(axis.min), std::abs(axis.max));
        // In cos(theta), the arccosine's slope is at least 1 in magnitude, so
        // a margin of 1e-12 there is one of at least 1e-12 rad in theta.
        if (axis.var == VAR_THETA && axis.min >= 0. && axis.min < axis.max && axis.max <= 180.) {
            plan.cull_ct_min = std::max(plan.cull_ct_min, std::cos(axis.max * DTORAD) - 1e-12);
            if (axis.min > 0.) plan.cull_ct_max = std::min(plan.cull_ct_max, std::cos(axis.min * DTORAD) + 1e-12);
        }
    }
    // rp^2 + pi^2 = s^2, to rounding.
    if (rp_max >= 0. && pi_max >= 0.)
        plan.cull_s2 = std::min(plan.cull_s2, (rp_max * rp_max + pi_max * pi_max) * (1. + kCullMargin));

    // The selections of is_selected_pair, intersected.
    const SelectionAttrs& sattrs = attrs.sattrs;
    plan.ct_min = plan.s2_min = -kInfinity;
    plan.ct_max = plan.s2_max = kInfinity;
    for (size_t i = 0; i < sattrs.ndim; i++) {
        if (sattrs.var[i] == VAR_THETA) {
            plan.select_theta = true;
            plan.ct_min = std::max(plan.ct_min, sattrs.smin[i]);
            plan.ct_max = std::min(plan.ct_max, sattrs.smax[i]);
        }
        if (sattrs.var[i] == VAR_S) {
            plan.select_s = true;
            plan.s2_min = std::max(plan.s2_min, sattrs.smin[i] * sattrs.smin[i]);
            plan.s2_max = std::min(plan.s2_max, sattrs.smax[i] * sattrs.smax[i]);
        }
    }
    plan.ct_guard = 1e-14;
    double s2_scale = 0.;
    for (const double bound : {plan.s2_min, plan.s2_max})
        if (std::isfinite(bound)) s2_scale = std::max(s2_scale, std::abs(bound));
    plan.s2_guard = kGuard * s2_scale;

    // The second catalogue's coordinates, SoA, as far as the sweep reads them.
    const bool with_mu = layout.required_mu || layout.required_mu2;
    plan.with_positions = layout.required_s || with_mu || plan.select_s;
    plan.with_spositions = with_theta || plan.select_theta || (with_mu && layout.los == LOS_ENDPOINT);
    if (plan.with_positions) {
        for (auto* coordinate : {&plan.x, &plan.y, &plan.z}) coordinate->resize(mesh2.total_nparticles);
        for (size_t j = 0; j < mesh2.total_nparticles; j++) {
            plan.x[j] = mesh_position(mesh2, j)[0];
            plan.y[j] = mesh_position(mesh2, j)[1];
            plan.z[j] = mesh_position(mesh2, j)[2];
        }
    }
    if (plan.with_spositions) {
        for (auto* coordinate : {&plan.sx, &plan.sy, &plan.sz}) coordinate->resize(mesh2.total_nparticles);
        for (size_t j = 0; j < mesh2.total_nparticles; j++) {
            plan.sx[j] = mesh_sposition(mesh2, j)[0];
            plan.sy[j] = mesh_sposition(mesh2, j)[1];
            plan.sz[j] = mesh_sposition(mesh2, j)[2];
        }
    }
    return plan;
}

void flush_generic(const GenericPlan& plan, size_t ii, GenericScratch& scratch, size_t nbinned,
                   size_t nambiguous, double* counts) {
    const Mesh& mesh1 = *plan.mesh1;
    const Mesh& mesh2 = *plan.mesh2;
    const Count2Attrs& attrs = *plan.attrs;
    const double* position1 = mesh_position(mesh1, ii);
    const double* sposition1 = mesh_sposition(mesh1, ii);
    const double* value1 = mesh_value(mesh1, ii);

    for (size_t ipair = 0; ipair < nambiguous; ipair++) {
        const size_t jj = static_cast<size_t>(scratch.ambiguous[ipair]);
        if (!is_selected_pair(sposition1, mesh_sposition(mesh2, jj), position1, mesh_position(mesh2, jj),
                              attrs.sattrs, attrs.mattrs))
            continue;
        add_weight2(counts, sposition1, mesh_sposition(mesh2, jj), position1, mesh_position(mesh2, jj),
                    value1, mesh_value(mesh2, jj), plan, scratch);
    }

    if (plan.plain_weights) {
        for (size_t ipair = 0; ipair < nbinned; ipair++)
            counts[static_cast<size_t>(scratch.bin[ipair])] += scratch.weight[ipair];
        return;
    }
    const double kDefault = -1000.;
    for (size_t ipair = 0; ipair < nbinned; ipair++) {
        const size_t jj = static_cast<size_t>(scratch.index[ipair]);
        pairmath::accumulate_pair(PlainAdd{counts}, Bessel{plan, scratch}, static_cast<size_t>(scratch.bin[ipair]),
                                  plan.tail_s ? scratch.s[ipair] : kDefault,
                                  plan.tail_mu ? scratch.mu[ipair] : kDefault,
                                  plan.tail_mu2 ? scratch.mu2[ipair] : kDefault,
                                  sposition1, mesh_sposition(mesh2, jj), value1, mesh_value(mesh2, jj),
                                  mesh1.index_value, mesh2.index_value, attrs.wattrs, attrs.spattrs, plan.layout);
    }
}


// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

void count2_generic(const Count2Args& args) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const MeshAttrs& mattrs = args.attrs.mattrs;
    Mesh mesh1{}, mesh2{};
    const FreeMeshesAtExit free_meshes{&mesh1, &mesh2};
    mesh1 = set_mesh(args.p1, mattrs, args.nthreads);
    mesh2 = set_mesh(args.p2, mattrs, args.nthreads);

    const Count2PoleLayout layout =
        make_count2_pole_layout(mesh1.index_value, mesh2.index_value, args.attrs.battrs, args.attrs.spattrs);
    char raw_names[MAX_NWEIGHT][SIZE_NAME];
    const size_t nweights = get_count2_weight_names(mesh1.index_value, mesh2.index_value, raw_names);
    const size_t csize = nweights * layout.split_size * layout.nbins;
    const GenericPlan plan = make_generic_plan(args.attrs, mesh1, mesh2, layout);

    const auto t1 = Clock::now();

    // add_weight2 accumulates nothing for axes it does not serve.
    if (csize && layout.tail != Count2Tail::None) {
        const long total1 = static_cast<long>(mesh1.total_nparticles);
#ifdef _OPENMP
#pragma omp parallel num_threads(args.nthreads)
#endif
        {
            std::vector<double> local(csize, 0.);
            GenericScratch scratch;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
            for (long ii = 0; ii < total1; ii++)
                HWY_DYNAMIC_DISPATCH(Count2GenericRow)(plan, static_cast<size_t>(ii), scratch, local.data());

#ifdef _OPENMP
#pragma omp critical
#endif
            for (size_t b = 0; b < csize; b++) args.out[b] += local[b];
        }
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
