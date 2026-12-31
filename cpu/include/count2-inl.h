// The vectorised binning of one axis (GenericAxis, cpu/include/count2.h),
// shared by the generic count2 sweep (cpu/src/count2.cpp) and the triplet fill
// (cpu/src/count3.cpp): theta from cos(theta), and the bin of a value, with the
// lanes near an edge flagged for the scalar code to decide. The nearest
// periodic image of every vector sweep. And the weights of a vector of pairs,
// as include/weight2.h gives them.
//
// Per-target code, included by a translation unit once per SIMD target after
// hwy/highway.h, hence the toggling include guard of Highway's -inl.h headers.

#if defined(CUCOUNT_CPU_COUNT2_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CUCOUNT_CPU_COUNT2_INL_H_
#undef CUCOUNT_CPU_COUNT2_INL_H_
#else
#define CUCOUNT_CPU_COUNT2_INL_H_
#endif

#include "count2.h"

#include "hwy/highway.h"
// Acos and Log, for theta and log bins.
#include "hwy/contrib/math/math-inl.h"

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// The angle in degrees, as the scalar code computes it: the arccosine of
// clamp_unit(cos(theta)), whose ternaries let NaN through. The guards of
// GenericAxis cover the last bits by which Acos, and the product with
// 1 / DTORAD, differ from libm's acos and the division.
template <class D>
HWY_INLINE hn::Vec<D> Theta(D d, hn::Vec<D> costheta) {
    const auto one = hn::Set(d, 1.), minus_one = hn::Set(d, -1.);
    auto clamped = hn::IfThenElse(hn::Lt(costheta, minus_one), minus_one, costheta);
    clamped = hn::IfThenElse(hn::Lt(one, clamped), one, clamped);
    const auto theta = hn::Acos(d, clamped) * hn::Set(d, 1. / DTORAD);
    return hn::IfThenElse(hn::IsNaN(costheta), costheta, theta);
}

// The nearest periodic image of a separation, dx - boxsize Round(dx / boxsize),
// lane by lane as wrap_periodic_float (include/mesh_math.h) computes it.
template <class D>
HWY_INLINE hn::Vec<D> NearestImage(D d, hn::Vec<D> dx, hn::TFromD<D> boxsize) {
    const auto box = hn::Set(d, boxsize);
    return hn::Sub(dx, hn::Mul(box, hn::Round(hn::Div(dx, box))));
}

// Bins value along axis, as get_sep_bin_index does, into flat, the index
// over the binned axes so far. Lanes out of the bins for certain leave alive;
// lanes in a bin for certain, more than the guard away from its edges, stay
// in sure. The others, alive but not sure, are the scalar code's to bin.
template <class D>
HWY_INLINE void BinAxis(D d, const GenericAxis& axis, hn::Vec<D> value, hn::Mask<D>& alive, hn::Mask<D>& sure, hn::Vec<D>& flat) {
    const hn::RebindToSigned<D> di;
    if (axis.scalar_only) {
        sure = hn::MaskFalse(d);
        return;
    }
    const auto guard = hn::Set(d, axis.guard);
    const auto edge_min = hn::Set(d, axis.min), edge_max = hn::Set(d, axis.max);
    const auto nbins = hn::Set(d, static_cast<double>(axis.nbins));
    alive = hn::AndNot(hn::Or(hn::Lt(value, edge_min - guard), hn::Ge(value, edge_max + guard)), alive);
    auto inside = hn::And(hn::Ge(value, edge_min + guard), hn::Lt(value, edge_max - guard));
    hn::Vec<D> ibin;
    if (axis.bin == BIN_CUSTOM) {
        // The bisection of search_bin_index, lane by lane.
        const auto one = hn::Set(di, int64_t{1});
        auto lower = hn::Zero(di), upper = hn::Set(di, static_cast<int64_t>(axis.nbins));
        for (;;) {
            const auto active = hn::Lt(lower + one, upper);
            if (hn::AllFalse(di, active)) break;
            const auto middle = lower + hn::ShiftRight<1>(upper - lower);
            const auto above = hn::And(active, hn::RebindMask(di, hn::Ge(value, hn::GatherIndex(d, axis.edges, middle))));
            lower = hn::IfThenElse(above, middle, lower);
            upper = hn::IfThenElse(hn::AndNot(above, active), middle, upper);
        }
        const auto edge_lower = hn::GatherIndex(d, axis.edges, lower);
        const auto edge_upper = hn::GatherIndex(d, axis.edges, upper);
        inside = hn::And(inside, hn::And(hn::Ge(value - edge_lower, guard), hn::Gt(edge_upper - value, guard)));
        sure = hn::And(sure, inside);
        ibin = hn::ConvertTo(d, lower);
    }
    else {
        const auto index = (axis.bin == BIN_LIN) ? (value - edge_min) * hn::Set(d, axis.inverse_step)
                                                 : hn::Log(d, value / edge_min) * hn::Set(d, axis.inverse_step);
        ibin = hn::Floor(index);
        const auto fraction = index - ibin;
        const auto guard_index = hn::Set(d, axis.guard_index);
        inside = hn::And(inside, hn::And(hn::Gt(fraction, guard_index), hn::Lt(fraction, hn::Set(d, 1.) - guard_index)));
        const auto in_bins = hn::And(hn::Ge(ibin, hn::Zero(d)), hn::Lt(ibin, nbins));
        alive = hn::AndNot(hn::AndNot(in_bins, inside), alive);
        sure = hn::And(sure, hn::And(inside, in_bins));
    }
    flat = flat * nbins + ibin;
}


// ---------------------------------------------------------------------------
// The weights of a vector of pairs, for the two paths of cpu/src/count2.cpp
// ---------------------------------------------------------------------------

// The lanes from pointer: a full vector, or the first nactive ones, zero
// after. LoadN: MaskedLoad may fault past the tail on HWY_MEM_OPS_MIGHT_FAULT targets.
template <bool Partial, class D>
HWY_INLINE hn::Vec<D> LoadActive(D d, const hn::TFromD<D>* pointer, size_t nactive) {
    if constexpr (Partial) return hn::LoadN(d, pointer, nactive);
    else return hn::LoadU(d, pointer);
}

// set_legendre on a vector of mu, and of its square mu2: P_ell(mu) into
// legendre[ell * lanes], for the orders set_legendre fills (from ellmin by
// ellstep with even orders only, else every order up to ellmax).
template <class D>
HWY_INLINE void SetLegendre(D d, hn::TFromD<D>* legendre, int ellmin, int ellmax, int ellstep, hn::Vec<D> mu, hn::Vec<D> mu2) {
    using Float = hn::TFromD<D>;
    const size_t lanes = hn::Lanes(d);
    const auto one = hn::Set(d, Float(1));
    if ((ellmin % 2 == 0) && (ellstep % 2 == 0)) {
        const auto mu4 = mu2 * mu2, mu6 = mu4 * mu2, mu8 = mu4 * mu4;
        for (int ell = ellmin; ell <= ellmax; ell += ellstep) {
            auto value = hn::Zero(d);
            if (ell == 0) value = one;
            else if (ell == 2) value = (hn::Set(d, Float(3)) * mu2 - one) * hn::Set(d, Float(0.5));
            else if (ell == 4) value = (hn::Set(d, Float(35)) * mu4 - hn::Set(d, Float(30)) * mu2 + hn::Set(d, Float(3))) * hn::Set(d, Float(0.125));
            else if (ell == 6)
                value = (hn::Set(d, Float(231)) * mu6 - hn::Set(d, Float(315)) * mu4 + hn::Set(d, Float(105)) * mu2 - hn::Set(d, Float(5))) * hn::Set(d, Float(0.0625));
            else if (ell == 8)
                value = (hn::Set(d, Float(6435)) * mu8 - hn::Set(d, Float(12012)) * mu6 + hn::Set(d, Float(6930)) * mu4 - hn::Set(d, Float(1260)) * mu2
                         + hn::Set(d, Float(35))) * hn::Set(d, Float(1. / 128.));
            hn::Store(value, d, legendre + static_cast<size_t>(ell) * lanes);
        }
    }
    else {
        hn::Store(one, d, legendre);
        if (ellmax >= 1) hn::Store(mu, d, legendre + lanes);
        for (int ell = 2; ell <= ellmax; ell++) {
            const auto previous = hn::Load(d, legendre + static_cast<size_t>(ell - 1) * lanes);
            const auto before = hn::Load(d, legendre + static_cast<size_t>(ell - 2) * lanes);
            const auto value = (hn::Set(d, Float(2 * ell - 1)) * mu * previous - hn::Set(d, Float(ell - 1)) * before) / hn::Set(d, Float(ell));
            hn::Store(value, d, legendre + static_cast<size_t>(ell) * lanes);
        }
    }
}

// pair_bitwise_weight (include/cmath.h) of particle i1 of mesh1 with the
// particles of mesh2 from i2.
template <bool Partial, class D>
HWY_INLINE hn::Vec<D> BitwiseFactor(D d, const BitwiseTable<hn::TFromD<D>>& table, const VectorMesh<hn::TFromD<D>>& mesh1, size_t i1,
                                    const VectorMesh<hn::TFromD<D>>& mesh2, size_t i2, size_t nactive) {
    const hn::RebindToUnsigned<D> du;
    const hn::RebindToSigned<D> di;
    const size_t size1 = mesh1.nbits.size(), size2 = mesh2.nbits.size();
    const size_t nwords = mesh2.bitwise_weight.size() / size2;
    auto nshared = hn::Zero(du);
    for (size_t iword = 0; iword < nwords; ++iword) {
        const auto bits2 = LoadActive<Partial>(du, &mesh2.bitwise_weight[iword * size2 + i2], nactive);
        nshared = nshared + hn::PopulationCount(hn::And(bits2, hn::Set(du, mesh1.bitwise_weight[iword * size1 + i1])));
    }
    const auto factor = hn::GatherIndex(d, table.weight.data(), hn::BitCast(di, nshared));
    if (!table.ncorrection) return factor;
    const auto* inverse_correction = &table.inverse_correction[static_cast<size_t>(mesh1.nbits[i1]) * table.ncorrection];
    const auto by_default = hn::Eq(hn::BitCast(di, nshared), hn::Set(di, static_cast<hn::TFromD<decltype(di)>>(table.ndefault)));
    return hn::IfThenElse(hn::RebindMask(d, by_default), factor,
                          factor * hn::GatherIndex(d, inverse_correction, LoadActive<Partial>(di, &mesh2.nbits[i2], nactive)));
}

// The cells of EdgeCells (cpu/include/count2.h) of a vector of x.
template <class D>
HWY_INLINE hn::Vec<hn::RebindToSigned<D>> GetEdgeCell(D d, const EdgeCells<hn::TFromD<D>>& cells, hn::Vec<D> x) {
    const hn::RebindToUnsigned<D> du;
    const hn::RebindToSigned<D> di;
    const auto bits = hn::BitCast(du, hn::Max(x, hn::Set(d, cells.x_min)));
    return hn::Min(hn::BitCast(di, hn::ShiftRightSame(bits - hn::Set(du, cells.bits_min), cells.shift)),
                   hn::Set(di, static_cast<hn::TFromD<decltype(di)>>(cells.npassed.size() - 1)));
}

// lookup_angular_weight (include/cmath.h) at costheta, less kCosThetaOrigin,
// for the lanes of counted: 1 for the others, and outside the table.
template <class D>
HWY_INLINE hn::Vec<D> AngularFactor(D d, const AngularTable<hn::TFromD<D>>& table, hn::Vec<D> costheta, hn::Mask<D> counted) {
    using Float = hn::TFromD<D>;
    const hn::RebindToSigned<D> di;
    const auto one = hn::Set(d, Float(1));
    const auto tabulated = hn::And(counted, hn::And(hn::Ge(costheta, hn::Set(d, table.lo)), hn::Le(costheta, hn::Set(d, table.hi))));
    if (hn::AllFalse(d, tabulated)) return one;
    auto bin = hn::GatherIndex(di, table.cells.npassed.data(), GetEdgeCell(d, table.cells, hn::Set(d, AngularTable<Float>::x_origin) - costheta));
    // A true lane is all ones, -1 as an integer.
    for (size_t iedge = 0; iedge < table.cells.ncompared; ++iedge)
        bin = bin - hn::BitCast(di, hn::VecFromMask(d, hn::Ge(costheta, hn::GatherIndex(d, table.edges.data() + 1, bin))));
    const auto factor = hn::GatherIndex(d, table.weight.data(), bin)
                        + hn::GatherIndex(d, table.slope.data(), bin) * (costheta - hn::GatherIndex(d, table.edges.data(), bin));
    return hn::IfThenElse(tabulated, factor, one);
}

// The spins of a vector of particles: their positions on the unit sphere, their
// components, and the order of the spin, 0 for particles without.
template <class D>
struct SpinParticles {
    hn::Vec<D> x, y, z, e1, e2;
    int spin = 0;
};

// Those of the vector of particles from i, and lanes times that of particle i.
template <bool Partial, class D>
HWY_INLINE SpinParticles<D> LoadSpins(D d, const VectorMesh<hn::TFromD<D>>& mesh, size_t i, int spin, size_t nactive) {
    if (mesh.e1.empty()) return {hn::Zero(d), hn::Zero(d), hn::Zero(d), hn::Zero(d), hn::Zero(d), 0};
    const auto load = [&](const auto& column) HWY_ATTR { return LoadActive<Partial>(d, &column[i], nactive); };
    return {load(mesh.sx), load(mesh.sy), load(mesh.sz), load(mesh.e1), load(mesh.e2), spin};
}

template <class D>
HWY_INLINE SpinParticles<D> SetSpin(D d, const VectorMesh<hn::TFromD<D>>& mesh, size_t i, int spin) {
    if (mesh.e1.empty()) return {hn::Zero(d), hn::Zero(d), hn::Zero(d), hn::Zero(d), hn::Zero(d), 0};
    return {hn::Set(d, mesh.sx[i]), hn::Set(d, mesh.sy[i]), hn::Set(d, mesh.sz[i]), hn::Set(d, mesh.e1[i]), hn::Set(d, mesh.e2[i]), spin};
}

// project_spin (include/cmath.h) for a vector of particles, on the directions (dx, dy, dz): plus and
// cross times the norm returned, for one division to serve both particles of a pair.
template <class D>
HWY_INLINE hn::Vec<D> ProjectSpin(D d, const SpinParticles<D>& particles, hn::Vec<D> dx, hn::Vec<D> dy, hn::Vec<D> dz, hn::Vec<D>& plus, hn::Vec<D>& cross) {
    const auto one = hn::Set(d, hn::TFromD<D>(1));
    const auto rho2 = particles.x * particles.x + particles.y * particles.y;
    const auto east = particles.x * dy - particles.y * dx;
    const auto north = rho2 * dz - particles.z * (particles.x * dx + particles.y * dy);
    const auto north2 = north * north, east2 = east * east;
    // Without position angle: 0.
    const auto undefined = hn::And(hn::Eq(north2 + east2, hn::Zero(d)), hn::Gt(rho2, hn::Zero(d)));
    const auto norm2 = hn::IfThenElse(undefined, one, north2 + east2);
    // The cosine and sine of twice the angle, times norm2: those of a spin 2, that of shears.
    auto cos_spin = hn::IfThenElse(undefined, one, north2 - east2);
    auto sin_spin = (north + north) * east;
    auto norm = norm2;
    if (HWY_UNLIKELY(particles.spin != 2)) {
        const bool even = (particles.spin % 2 == 0);
        const auto inverse_norm = one / (even ? norm2 : hn::Sqrt(norm2));
        const auto cos_step = (even ? cos_spin : hn::IfThenElse(undefined, one, north)) * inverse_norm;
        const auto sin_step = (even ? sin_spin : east) * inverse_norm;
        cos_spin = norm = one;
        sin_spin = hn::Zero(d);
        for (int istep = 0; istep < (even ? particles.spin / 2 : particles.spin); ++istep) {
            const auto cos_next = cos_spin * cos_step - sin_spin * sin_step;
            sin_spin = sin_spin * cos_step + cos_spin * sin_step;
            cos_spin = cos_next;
        }
    }
    plus = hn::Neg(particles.e1 * cos_spin + particles.e2 * sin_spin);
    cross = particles.e1 * sin_spin - particles.e2 * cos_spin;
    return norm;
}

// set_spin_weights (include/cmath.h) for a vector of pairs, of directions (dx, dy, dz) on the unit
// sphere: the weights of the MAX_NWEIGHT channels, zero for those beyond the number of
// channels, returned. weights_swapped are those of the same pairs with their particles
// swapped, for two spins of the same order.
template <class D>
HWY_INLINE size_t SetSpinWeights(D d, hn::Vec<D> pair_weight, const SpinParticles<D>& particles1, const SpinParticles<D>& particles2,
                                 hn::Vec<D> dx, hn::Vec<D> dy, hn::Vec<D> dz, hn::Vec<D> (&weights)[MAX_NWEIGHT], hn::Vec<D> (&weights_swapped)[MAX_NWEIGHT]) {
    size_t nchannels = 1;
    weights[0] = pair_weight;
    weights[1] = weights[2] = weights[3] = hn::Zero(d);
    if (particles1.spin && particles2.spin) {
        hn::Vec<D> plus1, cross1, plus2, cross2;
        const auto norm1 = ProjectSpin(d, particles1, dx, dy, dz, plus1, cross1);
        const auto norm2 = ProjectSpin(d, particles2, dx, dy, dz, plus2, cross2);
        // In single precision, the product of the norms of the closest pairs could underflow.
        const auto weight = (sizeof(hn::TFromD<D>) == sizeof(double)) ? pair_weight / (norm1 * norm2) : pair_weight / norm1 / norm2;
        const auto weighted_cross1 = weight * cross1;
        weights[0] = weight * plus1 * plus2;
        weights[1] = weighted_cross1 * plus2;
        weights[2] = weighted_cross1 * cross2;
        weights[3] = pair_weight;
        weights_swapped[0] = weights[0];
        weights_swapped[1] = weight * plus1 * cross2;
        weights_swapped[2] = weights[2];
        weights_swapped[3] = pair_weight;
        return 4;
    }
    if (particles1.spin || particles2.spin) {
        hn::Vec<D> plus, cross;
        const auto weight = pair_weight / ProjectSpin(d, particles1.spin ? particles1 : particles2, dx, dy, dz, plus, cross);
        weights[0] = weight * plus;
        weights[1] = weight * cross;
        weights[2] = pair_weight;
        nchannels = 3;
    }
    for (size_t ichannel = 0; ichannel < MAX_NWEIGHT; ++ichannel) weights_swapped[ichannel] = weights[ichannel];
    return nchannels;
}

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#endif  // CUCOUNT_CPU_COUNT2_INL_H_
