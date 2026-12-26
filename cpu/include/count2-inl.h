// The vectorised binning of one axis (GenericAxis, cpu/include/count2.h),
// shared by the generic count2 sweep (cpu/src/count2.cpp) and the triplet fill
// (cpu/src/count3.cpp): theta from cos(theta), and the bin of a value, with the
// lanes near an edge flagged for the scalar code to decide. And the nearest
// periodic image of the triplet sweeps (cpu/src/count3.cpp, count3close.cpp).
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

// The nearest periodic image of a separation, dx - boxsize Round(dx / boxsize).
// At exactly half a box, dx keeps its sign, where the scalar
// wrap_periodic_float of the CUDA kernels flips it to -boxsize / 2.
template <class D>
HWY_INLINE hn::Vec<D> NearestImage(D d, hn::Vec<D> dx, double boxsize) {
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

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#endif  // CUCOUNT_CPU_COUNT2_INL_H_
