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

// lookup_angular_weight (include/cmath.h) at costheta, less kCosThetaOrigin,
// for the lanes of counted: 1 for the others, and outside the table.
template <class D>
HWY_INLINE hn::Vec<D> AngularFactor(D d, const AngularTable<hn::TFromD<D>>& table, hn::Vec<D> costheta, hn::Mask<D> counted) {
    using Float = hn::TFromD<D>;
    const hn::RebindToUnsigned<D> du;
    const hn::RebindToSigned<D> di;
    using SignedIndex = hn::TFromD<decltype(di)>;
    const auto one = hn::Set(d, Float(1));
    const auto tabulated = hn::And(counted, hn::And(hn::Ge(costheta, hn::Set(d, table.lo)), hn::Le(costheta, hn::Set(d, table.hi))));
    if (hn::AllFalse(d, tabulated)) return one;
    const auto x = hn::Max(hn::Set(d, AngularTable<Float>::x_origin) - costheta, hn::Set(d, table.x_min));
    const auto cell = hn::Min(hn::BitCast(di, hn::ShiftRightSame(hn::BitCast(du, x) - hn::Set(du, table.bits_min), table.shift)),
                              hn::Set(di, static_cast<SignedIndex>(table.first_bin.size() - 1)));
    auto bin = hn::GatherIndex(di, table.first_bin.data(), cell);
    // A true lane is all ones, -1 as an integer.
    for (size_t iedge = 0; iedge < table.ncompared; ++iedge)
        bin = bin - hn::BitCast(di, hn::VecFromMask(d, hn::Ge(costheta, hn::GatherIndex(d, table.edges.data() + 1, bin))));
    const auto factor = hn::GatherIndex(d, table.weight.data(), bin)
                        + hn::GatherIndex(d, table.slope.data(), bin) * (costheta - hn::GatherIndex(d, table.edges.data(), bin));
    return hn::IfThenElse(tabulated, factor, one);
}

// The position angle phi of the particles at (sx2, sy2, sz2) on the unit
// sphere seen from particle 1, as compute_spin_projection_cartesian
// (include/cmath.h) defines it: its cosine and sine, without the arctangent.
// Particles at the same position take phi = 0, and a pole gives NaN, as there.
template <class D>
HWY_INLINE void PositionAngle(D d, const SpinFrame<hn::TFromD<D>>& frame, hn::Vec<D> sx2, hn::Vec<D> sy2, hn::Vec<D> sz2,
                              hn::Vec<D>& cos_phi, hn::Vec<D>& sin_phi) {
    const auto rx = hn::Set(d, frame.origin[0]), ry = hn::Set(d, frame.origin[1]), rz = hn::Set(d, frame.origin[2]);
    const auto dot12 = rx * sx2 + ry * sy2 + rz * sz2;
    const auto tangent_x = sx2 - dot12 * rx, tangent_y = sy2 - dot12 * ry, tangent_z = sz2 - dot12 * rz;
    const auto tangent_east = tangent_x * hn::Set(d, frame.east[0]) + tangent_y * hn::Set(d, frame.east[1]) + tangent_z * hn::Set(d, frame.east[2]);
    const auto tangent_north = tangent_x * hn::Set(d, frame.north[0]) + tangent_y * hn::Set(d, frame.north[1]) + tangent_z * hn::Set(d, frame.north[2]);
    const auto norm = hn::Sqrt(tangent_east * tangent_east + tangent_north * tangent_north);
    const auto coincident = hn::Or(hn::Eq(norm, hn::Zero(d)), hn::And(hn::Eq(sx2, rx), hn::And(hn::Eq(sy2, ry), hn::Eq(sz2, rz))));
    const auto one = hn::Set(d, hn::TFromD<D>(1));
    const auto inverse_norm = one / hn::IfThenElse(coincident, one, norm);
    cos_phi = hn::IfThenElse(coincident, one, tangent_north * inverse_norm);
    sin_phi = hn::IfThenZeroElse(coincident, tangent_east * inverse_norm);
}

// The components (e1, e2) of a spin on the frame of the pair, from the cosine
// and sine of its position angle: compute_spin_projection_cartesian (include/cmath.h).
template <class D>
HWY_INLINE void ProjectSpin(D d, hn::Vec<D> cos_phi, hn::Vec<D> sin_phi, int spin, hn::Vec<D> e1, hn::Vec<D> e2, hn::Vec<D>& plus, hn::Vec<D>& cross) {
    // cos(m phi) and sin(m phi), by angle addition.
    auto cos_m = hn::Set(d, hn::TFromD<D>(1)), sin_m = hn::Zero(d);
    for (int m = 0; m < std::abs(spin); ++m) {
        const auto cos_next = cos_m * cos_phi - sin_m * sin_phi;
        sin_m = sin_m * cos_phi + cos_m * sin_phi;
        cos_m = cos_next;
    }
    if (spin < 0) sin_m = hn::Neg(sin_m);
    plus = hn::Neg(e1 * cos_m + e2 * sin_m);
    cross = e1 * sin_m - e2 * cos_m;
}

// set_spin_weights (include/cmath.h) for particle i1 of mesh1, whose frame is
// frame, with the particles of mesh2 from i2: the weights of the channels, of
// lanes each, one after the other. Returns their number, 1 without spin.
template <bool Partial, class D>
HWY_INLINE size_t SetSpinWeights(D d, hn::Vec<D> pair_weight, const SpinFrame<hn::TFromD<D>>& frame, const VectorMesh<hn::TFromD<D>>& mesh1, size_t i1, int spin_order1,
                                 const VectorMesh<hn::TFromD<D>>& mesh2, size_t i2, int spin_order2, size_t nactive, hn::TFromD<D>* channels) {
    const size_t lanes = hn::Lanes(d);
    const bool with_spin1 = !mesh1.e1.empty(), with_spin2 = !mesh2.e1.empty();
    if (!with_spin1 && !with_spin2) {
        hn::Store(pair_weight, d, channels);
        return 1;
    }
    auto cos_phi = hn::Zero(d), sin_phi = hn::Zero(d), plus1 = hn::Zero(d), cross1 = hn::Zero(d), plus2 = hn::Zero(d), cross2 = hn::Zero(d);
    PositionAngle(d, frame, LoadActive<Partial>(d, &mesh2.sx[i2], nactive), LoadActive<Partial>(d, &mesh2.sy[i2], nactive),
                  LoadActive<Partial>(d, &mesh2.sz[i2], nactive), cos_phi, sin_phi);
    if (with_spin1) ProjectSpin(d, cos_phi, sin_phi, spin_order1, hn::Set(d, mesh1.e1[i1]), hn::Set(d, mesh1.e2[i1]), plus1, cross1);
    if (with_spin2)
        ProjectSpin(d, cos_phi, sin_phi, spin_order2, LoadActive<Partial>(d, &mesh2.e1[i2], nactive), LoadActive<Partial>(d, &mesh2.e2[i2], nactive), plus2, cross2);
    if (with_spin1 && with_spin2) {
        hn::Store(pair_weight * plus1 * plus2, d, channels);
        hn::Store(pair_weight * cross1 * plus2, d, channels + lanes);
        hn::Store(pair_weight * cross1 * cross2, d, channels + 2 * lanes);
        return 3;
    }
    hn::Store(pair_weight * (with_spin1 ? plus1 : plus2), d, channels);
    hn::Store(pair_weight * (with_spin1 ? cross1 : cross2), d, channels + lanes);
    return 2;
}

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#endif  // CUCOUNT_CPU_COUNT2_INL_H_
