// Per-target kernel. foreach_target.h re-includes this file once per SIMD
// target, so it uses the toggle-style include guard rather than #pragma once.
#if defined(CUCOUNT_CPU_KERNEL_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CUCOUNT_CPU_KERNEL_INL_H_
#undef CUCOUNT_CPU_KERNEL_INL_H_
#else
#define CUCOUNT_CPU_KERNEL_INL_H_
#endif

#include <chrono>
#include <type_traits>

#include "mesh.h"
#include "count2.h"
// Scalar per-pair math shared with the CUDA backend (plain inline templates,
// no SIMD attributes, so a single definition per program is fine even though
// this file is re-included per target).
#include "cmath.h"
#include "hwy/aligned_allocator.h"
#include "hwy/highway.h"
// Log() for the BIN_LOG policy; must be included per-target, like this file.
#include "hwy/contrib/math/math-inl.h"

#ifdef _OPENMP
#include <omp.h>
#endif

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Arithmetic uses operators; comparisons and masks use named functions, which
// is what keeps this source compilable on SVE/RVV where Highway cannot define
// operators (vectors there are compiler built-in sizeless types).

// Bin indices stay in double precision when that is the working precision:
// exact below 2^53, they need no conversion, and the indices and the weights
// of the pairs in range are then compressed with one permutation. AVX2 has no
// conversion from double to int64, which Highway emulates at a cost, and the
// one to int32 also narrows the mask (a fifth of the (s, mu) counts, either
// way). In single precision, whose 24-bit mantissa cannot hold every index,
// they are int32, of the same width.
template <class D>
using IndexTag = std::conditional_t<sizeof(hn::TFromD<D>) == sizeof(double), D, hn::Rebind<int32_t, D>>;

// A mask of a vector of the working precision as a mask of its indices.
template <class D>
static HWY_INLINE hn::MFromD<IndexTag<D>> IndexMask(D /*d*/, hn::MFromD<D> mask) {
    if constexpr (std::is_same_v<IndexTag<D>, D>) return mask;
    else return hn::RebindMask(IndexTag<D>(), mask);
}

// Indices in the working precision (exactly), to compare them with its masks.
template <class D>
static HWY_INLINE hn::VFromD<D> IndexToValue(D d, hn::VFromD<IndexTag<D>> index) {
    if constexpr (std::is_same_v<IndexTag<D>, D>) return index;
    else return hn::ConvertTo(d, index);
}

template <class D>
struct Binned {
    hn::VFromD<IndexTag<D>> idx;
    hn::MFromD<D> ok;
};

// The range mask and the index arithmetic are computed by different routes
// (a direct comparison vs. a multiply, log or ladder), so rounding can hand a
// lane that passed the mask an index of exactly nbins. Clamping is cheaper
// than making the two agree exactly, and an unclamped index is an
// out-of-bounds store into the histogram. The floored bin coordinate is
// clamped in the working precision (NaN goes to 0) to the last index, then
// converted exactly.
template <class D>
static HWY_INLINE hn::VFromD<IndexTag<D>> ClampIndex(D d, hn::VFromD<D> floored,
                                                     hn::TFromD<D> last) {
    const auto clamped = hn::Min(hn::Max(floored, hn::Zero(d)), hn::Set(d, last));
    if constexpr (std::is_same_v<IndexTag<D>, D>) return clamped;
    else return hn::ConvertTo(IndexTag<D>(), clamped);
}

// Bin policies. Only Linear needs s itself; Log and Edges are evaluated
// against s^2, which lets the kernel skip the square root when ndim == 1.

struct BinLinear {
    static constexpr bool needs_s = true;

    template <class D, class Float>
    static HWY_INLINE Binned<D> Index(D d, hn::VFromD<D> s, hn::VFromD<D> /*s2*/,
                           const BinSpec<Float>& b) {
        const auto t = (s - hn::Set(d, b.lo)) * hn::Set(d, b.inv_step);
        const auto ok = hn::And(hn::Ge(s, hn::Set(d, b.lo)),
                                hn::Lt(s, hn::Set(d, b.hi)));
        return {ClampIndex(d, hn::Floor(t), b.last), ok};
    }
};

struct BinLog {
    static constexpr bool needs_s = false;

    template <class D, class Float>
    static HWY_INLINE Binned<D> Index(D d, hn::VFromD<D> /*s*/, hn::VFromD<D> s2,
                           const BinSpec<Float>& b) {
        // inv_step already carries the factor 1/2 that turns log(s^2) into log(s).
        const auto t = (hn::Log(d, s2) - hn::Set(d, b.log_sq_lo)) *
                       hn::Set(d, b.inv_step);
        const auto ok = hn::And(hn::Ge(s2, hn::Set(d, b.sq_lo)),
                                hn::Lt(s2, hn::Set(d, b.sq_hi)));
        return {ClampIndex(d, hn::Floor(t), b.last), ok};
    }
};

// Branchless comparison ladder against squared edges. O(nbins) per vector of
// pairs, but fully vectorised and with no data-dependent control flow, which
// beats a vectorised binary search at the bin counts these codes actually use.
struct BinEdges {
    static constexpr bool needs_s = false;

    template <class D, class Float>
    static HWY_INLINE Binned<D> Index(D d, hn::VFromD<D> /*s*/, hn::VFromD<D> s2,
                           const BinSpec<Float>& b) {
        const auto one = hn::Set(d, Float(1));
        auto cnt = hn::Zero(d);
        for (size_t k = 1; k < b.nbins; ++k) {
            cnt = cnt + hn::IfThenElseZero(hn::Ge(s2, hn::Set(d, b.sq[k])), one);
        }
        const auto ok = hn::And(hn::Ge(s2, hn::Set(d, b.sq_lo)),
                                hn::Lt(s2, hn::Set(d, b.sq_hi)));
        return {ClampIndex(d, cnt, b.last), ok};
    }
};

// mu is always linearly binned: every catalogue code in practice uses uniform
// mu bins, and one non-uniform axis is enough to exercise the policy seam.
template <class D, class Float>
static HWY_INLINE Binned<D> MuIndex(D d, hn::VFromD<D> mu, const BinSpec<Float>& b) {
    const auto t = (mu - hn::Set(d, b.lo)) * hn::Set(d, b.inv_step);
    const auto ok = hn::And(hn::Ge(mu, hn::Set(d, b.lo)),
                            hn::Lt(mu, hn::Set(d, b.hi)));
    return {ClampIndex(d, hn::Floor(t), b.last), ok};
}

// Nearest-image convention. Valid because |dx| < 1.5 * boxsize always holds
// for points inside the box, which Round then folds to the [-L/2, L/2) branch.
template <class D>
static HWY_INLINE hn::VFromD<D> WrapPeriodic(D d, hn::VFromD<D> dx,
                                             hn::VFromD<D> box,
                                             hn::VFromD<D> inv_box) {
    return dx - box * hn::Round(dx * inv_box);
}

// Neighbour cell range along one axis, delta cells each way. A port of the
// CUDA set_cartesian_bounds, so the sweep adapts to whatever mesh MeshAttrs
// chose rather than requiring cells at least smax wide. A periodic axis that
// the window wraps all the way round is swept once instead, otherwise a cell
// would be visited twice.
struct AxisRange {
    int begin, end;  // inclusive; indices may be out of [0, n) and need wrapping
    bool wrap;
};

inline AxisRange axis_range(int i, int n, bool periodic, int delta) {
    if (!periodic) return {std::max(i - delta, 0), std::min(i + delta, n - 1), false};
    if (2 * delta + 1 >= n) return {0, n - 1, false};
    return {i - delta, i + delta, true};
}

// set_legendre on a vector of mu: P_ell(mu) into legendre[ell * lanes], for the
// orders set_legendre fills (from ellmin by ellstep with even orders only, else
// every order up to ellmax).
template <class D>
static HWY_INLINE void SetLegendre(D d, hn::TFromD<D>* legendre, int ellmin, int ellmax, int ellstep,
                                   hn::VFromD<D> mu) {
    using Float = hn::TFromD<D>;
    const size_t lanes = hn::Lanes(d);
    const auto one = hn::Set(d, Float(1));
    if ((ellmin % 2 == 0) && (ellstep % 2 == 0)) {
        const auto mu2 = mu * mu, mu4 = mu2 * mu2, mu6 = mu4 * mu2, mu8 = mu4 * mu4;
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

// Pairs in range, waiting to be added to the histograms. The geometry is
// vectorised and the histograms are not: packing the pairs in between takes
// the out-of-range lanes (more than half of them) out of the scalar loop, and
// leaves the choice of the histograms out of the vector one. The number of
// pairs is kept by the kernel, in a register: a member would be reloaded after
// every store into the buffer, which might have changed it.
template <class Float, class Index>
struct PairBuffer {
    static constexpr size_t capacity = 2048;
    HWY_ALIGN Index idx[capacity + HWY_MAX_LANES_D(hn::ScalableTag<Float>)];
    HWY_ALIGN Float w[capacity + HWY_MAX_LANES_D(hn::ScalableTag<Float>)];

    void add_to(double* histogram, size_t size) const {
        for (size_t k = 0; k < size; ++k)
            histogram[static_cast<size_t>(idx[k])] += static_cast<double>(w[k]);
    }
};

// ScalarTail is compile-time: when false (plain w1 * w2 weighting) the whole
// per-lane tail below is compiled OUT of the inner loop, keeping its codegen
// identical to the pre-spin kernel -- carrying the dead branch cost the plain
// path 2-8% in the A/B benchmark.
template <class Float, int NDim, bool Poles, class SBin, LOS_TYPE LOS,
          bool Periodic, ScatterKind SC, bool ScalarTail>
void Count2Impl(const Count2KernelArgs& a, const VectorMesh<Float>& m1,
                const VectorMesh<Float>& m2, const BinSpec<Float>& sb,
                const BinSpec<Float>& mb) {
    const hn::ScalableTag<Float> d;
    const IndexTag<decltype(d)> di;
    const size_t L = hn::Lanes(d);

    const size_t nmu = (NDim == 2) ? mb.nbins : 1;
    const size_t nbins_geom = sb.nbins * nmu;

    // Multipole axis (VAR_POLE): the fastest bin axis. mu is then computed
    // but never binned, and each pair adds (2 ell + 1) P_ell(mu) into nells
    // consecutive bins -- per channel, so poles and spin compose.
    const size_t nells = Poles ? a.nells : 1;
    const int* ells = a.ells;
    const int ellstep_legendre = a.ells_even ? 2 : 1;
    const int ellmin = (Poles && a.nells) ? ells[0] : 0;
    const int ellmax = (Poles && a.nells) ? ells[a.nells - 1] : 0;
    const size_t nbins_total = nbins_geom * nells;

    // The plain w1 * w2 weighting goes through the pair buffer, which serves
    // the jackknife splits and the pairs counted in both orders.
    constexpr bool Plain = (SC == ScatterKind::Scalar) && !ScalarTail;
    // Swapping the two particles turns mu into -mu, exactly, for these lines of
    // sight; the others point to one particle of the pair.
    constexpr bool SwapFlipsMu = (LOS == LOS_X) || (LOS == LOS_Y) ||
                                 (LOS == LOS_Z) || (LOS == LOS_MIDPOINT);
    const bool symmetric = Plain && SwapFlipsMu && a.symmetric;
    // Swapped, a pair is in the same bins with the same weights without mu, and
    // with even multipoles only (P_ell(-mu) = (-1)^ell P_ell(mu)).
    const bool swap_in_forward = (NDim == 1) && !(Poles && !a.ells_even);
    const size_t nsplits = Plain ? a.nsplits : 0;
    const size_t nhistograms = nsplits ? 3 * nsplits : 1;

    // mu is needed for the mu axis and for the multipoles alike.
    constexpr bool NeedMu = (NDim == 2) || Poles;

    // Spin channels replace the plain weight, matching the CUDA layout:
    // (plus, cross) for one spinning side, (plus*plus, cross*plus,
    // cross*cross) for two. The SIMD geometry cull is untouched; surviving
    // lanes take the shared scalar projection.
    const bool sp1 = !m1.e1.empty();
    const bool sp2 = !m2.e1.empty();
    const bool has_spin = sp1 || sp2;
    const size_t nw = 1 + (sp1 ? 1 : 0) + (sp2 ? 1 : 0);

    // PIP (bitwise) and negative weighting stop the pair weight factorizing
    // as w1 * w2, so like spin they ride the scalar tail; the application
    // order (individual, bitwise, negative subtraction, then spin channels)
    // mirrors the CUDA add_weight2. Both apply only when both sides carry
    // the columns, like the CUDA kernel.
    const size_t nbit = a.nbitwise;
    const bool has_bitwise = !m1.bw.empty() && !m2.bw.empty() && nbit;
    const bool has_negative = !m1.nw.empty() && !m2.nw.empty();
    const bool has_angular = a.angular_weight && a.angular_shape;
    // Pair selections veto a pair outright; they ride the tail so the plain
    // vector path needs no extra compare (and no extra instantiation).
    const bool sel_s = a.sel_s;
    const bool sel_theta = a.sel_theta;
    const double sel_s2_min = a.sel_s_min * a.sel_s_min;
    const double sel_s2_max = a.sel_s_max * a.sel_s_max;
    (void)(has_spin || has_bitwise || has_negative || has_angular ||
           sel_s || sel_theta);  // dispatch chose ScalarTail
    BitwiseWeight bitwise = {};
    IndexValue iv_bw = {};  // synthetic: columns at offset 0, stride nbit
    if (has_bitwise) {
        bitwise.default_value = a.bitwise_default;
        bitwise.nrealizations = a.bitwise_nrealizations;
        bitwise.noffset = a.bitwise_noffset;
        bitwise.p_nbits = a.bitwise_p_nbits;
        bitwise.p_correction_nbits = const_cast<double*>(a.bitwise_p_correction);
        iv_bw.size_bitwise_weight = nbit;
        iv_bw.size = nbit;
    }
    AngularWeight angular = {};
    if (has_angular) {
        angular.ndim = 1;
        angular.size = a.angular_shape;
        angular.weight = const_cast<double*>(a.angular_weight);
        angular.sep[0] = const_cast<double*>(a.angular_sep);
        angular.sep_is_edges[0] = a.angular_sep_is_edges;
        angular.bin[0] = static_cast<BIN_TYPE>(a.angular_bin);
        angular.shape[0] = a.angular_shape;
    }

    const double* boxsize = a.boxsize;
    double* out = a.out;
    const int nthreads = a.nthreads;

    const Float bx[3] = {static_cast<Float>(boxsize[0]),
                         static_cast<Float>(boxsize[1]),
                         static_cast<Float>(boxsize[2])};
    const Float ibx[3] = {Float(1) / bx[0], Float(1) / bx[1], Float(1) / bx[2]};

    // Pairs further apart than this are in no bin, or not selected; the margin
    // is for the rounding of the separation in the kernel.
    const double smax = sel_s ? std::min<double>(sb.hi, a.sel_s_max) : sb.hi;
    const Float s2_max = static_cast<Float>(smax * smax * (1. + 1e-5));

    const int nx = m2.dims[0], ny = m2.dims[1], nz = m2.dims[2];
    const long ncells1 = static_cast<long>(m1.ncells());

    // How many cells each way can hold a neighbour within smax, for the mesh
    // MeshAttrs chose -- the same object the CUDA backend is given.
    const int dcell[3] = {
        std::max(1, static_cast<int>(std::ceil(a.smax / bx[0] * nx))),
        std::max(1, static_cast<int>(std::ceil(a.smax / bx[1] * ny))),
        std::max(1, static_cast<int>(std::ceil(a.smax / bx[2] * nz)))};

    const size_t local_size = nw * nhistograms * nbins_total;
    std::vector<double*> locals(nthreads, nullptr);

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        std::vector<double> local(local_size, 0.0);
#ifdef _OPENMP
        locals[omp_get_thread_num()] = local.data();
#else
        locals[0] = local.data();
#endif
        using Index = hn::TFromD<decltype(di)>;
        PairBuffer<Float, Index> forward, swapped;
        size_t nforward = 0, nswapped = 0;
        // Replicated per-lane histogram for the BinMajor strategy. A flat
        // buffer rather than an array of vectors, because sizeless SVE/RVV
        // vector types cannot be stored in a container; and allocated through
        // Highway because aligned Load/Store need vector alignment, which
        // std::vector does not provide.
        hwy::AlignedFreeUniquePtr<Float[]> acc;
        if constexpr (SC == ScatterKind::BinMajor) {
            acc = hwy::AllocateAligned<Float>(nbins_geom * L);
            std::fill(acc.get(), acc.get() + nbins_geom * L, Float(0));
        }

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (long c1 = 0; c1 < ncells1; ++c1) {
            if (m1.start[c1] == m1.start[c1 + 1]) continue;

            const int iz = static_cast<int>(c1 % m1.dims[2]);
            const int iy = static_cast<int>((c1 / m1.dims[2]) % m1.dims[1]);
            const int ix = static_cast<int>(c1 / (m1.dims[2] * m1.dims[1]));

            const AxisRange rx = axis_range(ix, nx, Periodic, dcell[0]);
            const AxisRange ry = axis_range(iy, ny, Periodic, dcell[1]);
            const AxisRange rz = axis_range(iz, nz, Periodic, dcell[2]);

            for (size_t irun1 = m1.start[c1]; irun1 < m1.start[c1 + 1]; ++irun1) {
                const auto& run1 = m1.runs[irun1];
                for (int jx = rx.begin; jx <= rx.end; ++jx) {
                    const int wx = rx.wrap ? wrap_periodic_int(jx, nx) : jx;
                    for (int jy = ry.begin; jy <= ry.end; ++jy) {
                        const int wy = ry.wrap ? wrap_periodic_int(jy, ny) : jy;
                        for (int jz = rz.begin; jz <= rz.end; ++jz) {
                            const int wz = rz.wrap ? wrap_periodic_int(jz, nz) : jz;
                            const size_t c2 =
                                (static_cast<size_t>(wx) * ny + wy) * nz + wz;
                            // Pairs of cells visited from one side only, and
                            // counted in both orders; within a cell, each pair is
                            // visited in both orders.
                            if (symmetric && static_cast<long>(c2) < c1) continue;
                            const bool swap = symmetric && static_cast<long>(c2) != c1;

                            for (size_t irun2 = m2.start[c2]; irun2 < m2.start[c2 + 1]; ++irun2) {
                                const auto& run2 = m2.runs[irun2];
                                if (MinSquaredSeparation(run1.lo, run1.hi, run2.lo, run2.hi,
                                                         Periodic, bx) > s2_max) continue;
                                const size_t j0 = run2.begin, j1 = run2.end;

                                // Adds the pairs of the two runs to their histograms:
                                // that of the split they share, else those of (first
                                // particle in split1) and (second particle in split2).
                                const auto flush = [&]() HWY_ATTR {
                                    const auto add = [&](const PairBuffer<Float, Index>& pairs, size_t size,
                                                         size_t split1, size_t split2) HWY_ATTR {
                                        if (split1 == split2) {
                                            pairs.add_to(&local[split1 * nbins_total], size);
                                        } else {
                                            pairs.add_to(&local[(nsplits + split1) * nbins_total], size);
                                            pairs.add_to(&local[(2 * nsplits + split2) * nbins_total], size);
                                        }
                                    };
                                    add(forward, nforward, run1.split, run2.split);
                                    // Without mu, the swapped pairs are in the same bins.
                                    if (swap) {
                                        if (swap_in_forward) add(forward, nforward, run2.split, run1.split);
                                        else add(swapped, nswapped, run2.split, run1.split);
                                    }
                                    nforward = nswapped = 0;
                                };

                                for (size_t i = run1.begin; i < run1.end; ++i) {
                                    const Float position1[3] = {m1.x[i], m1.y[i], m1.z[i]};
                                    if (MinSquaredSeparation(position1, position1, run2.lo, run2.hi,
                                                             Periodic, bx) > s2_max) continue;
                                    const auto x1 = hn::Set(d, m1.x[i]);
                                    const auto y1 = hn::Set(d, m1.y[i]);
                                    const auto z1 = hn::Set(d, m1.z[i]);
                                    const auto w1 = hn::Set(d, m1.w[i]);


                                    // LOS_FIRSTPOINT: particle 1's unit-sphere
                                    // position is constant across the j vector.
                                    auto sx1 = hn::Zero(d), sy1 = hn::Zero(d),
                                         sz1 = hn::Zero(d);
                                    if constexpr (LOS == LOS_FIRSTPOINT) {
                                        sx1 = hn::Set(d, m1.sx[i]);
                                        sy1 = hn::Set(d, m1.sy[i]);
                                        sz1 = hn::Set(d, m1.sz[i]);
                                    }

                                    Float r1v[3] = {0, 0, 0};
                                    Float e1v[2] = {0, 0};
                                    if constexpr (ScalarTail) {
                                        if (has_spin || has_angular || sel_theta) {
                                            r1v[0] = m1.sx[i];
                                            r1v[1] = m1.sy[i];
                                            r1v[2] = m1.sz[i];
                                        }
                                        if (sp1) {
                                            e1v[0] = m1.e1[i];
                                            e1v[1] = m1.e2[i];
                                        }
                                    }

                                    // The pairs of particle i with the vector of particles
                                    // from j: the full vectors of the run, then the partial
                                    // last one, which alone needs a mask.
                                    const auto pairs_with = [&](size_t j, auto partial) HWY_ATTR {
                                        constexpr bool Partial = decltype(partial)::value;
                                        const size_t n = Partial ? j1 - j : L;
                                        const auto active = hn::FirstN(d, n);
                                        const auto in_run = [&](auto mask) HWY_ATTR {
                                            if constexpr (Partial) return hn::And(active, mask);
                                            else return mask;
                                        };
                                        // LoadN: MaskedLoad may fault past the tail
                                        // on HWY_MEM_OPS_MIGHT_FAULT targets.
                                        const auto load = [&](const Float* pointer) HWY_ATTR {
                                            if constexpr (Partial) return hn::LoadN(d, pointer, n);
                                            else return hn::LoadU(d, pointer);
                                        };
                                        const auto x2 = load(&m2.x[j]);
                                        const auto y2 = load(&m2.y[j]);
                                        const auto z2 = load(&m2.z[j]);
                                        const auto w2 = load(&m2.w[j]);
                                        auto dx = x2 - x1;
                                        auto dy = y2 - y1;
                                        auto dz = z2 - z1;

                                        if constexpr (Periodic) {
                                            dx = WrapPeriodic(d, dx, hn::Set(d, bx[0]),
                                                              hn::Set(d, ibx[0]));
                                            dy = WrapPeriodic(d, dy, hn::Set(d, bx[1]),
                                                              hn::Set(d, ibx[1]));
                                            dz = WrapPeriodic(d, dz, hn::Set(d, bx[2]),
                                                              hn::Set(d, ibx[2]));
                                        }

                                        const auto s2 = dx * dx + dy * dy + dz * dz;

                                        // Many vectors hold no pair in range, and the
                                        // square roots and divisions below are the
                                        // bulk of the work.
                                        if (hn::AllFalse(d, in_run(hn::Le(s2, hn::Set(d, s2_max))))) return;

                                        auto s = hn::Zero(d);
                                        if constexpr (SBin::needs_s || NeedMu)
                                            s = hn::Sqrt(s2);

                                        const auto sres = SBin::Index(d, s, s2, sb);
                                        auto ok = in_run(sres.ok);
                                        auto idx = sres.idx;
                                        auto ok_swapped = ok;
                                        auto idx_swapped = idx;

                                        // Declared unconditionally but written only
                                        // for poles; the compiler elides it entirely
                                        // otherwise. Hoisting `mu` itself out of this
                                        // block instead cost the 2D path 4-5%.
                                        HWY_ALIGN Float
                                            mubuf[HWY_MAX_LANES_D(decltype(d))];
                                        if constexpr (NeedMu) {
                                            hn::VFromD<decltype(d)> num;
                                            hn::VFromD<decltype(d)> den;
                                            if constexpr (LOS == LOS_Z) {
                                                num = dz;
                                                den = s;
                                            } else if constexpr (LOS == LOS_X) {
                                                num = dx;
                                                den = s;
                                            } else if constexpr (LOS == LOS_Y) {
                                                num = dy;
                                                den = s;
                                            } else if constexpr (LOS == LOS_FIRSTPOINT) {
                                                num = dx * sx1 + dy * sy1 + dz * sz1;
                                                den = s;
                                            } else if constexpr (LOS == LOS_ENDPOINT) {
                                                const auto sx2 =
                                                    load(&m2.sx[j]);
                                                const auto sy2 =
                                                    load(&m2.sy[j]);
                                                const auto sz2 =
                                                    load(&m2.sz[j]);
                                                num = dx * sx2 + dy * sy2 + dz * sz2;
                                                den = s;
                                            } else {
                                                // LOS_MIDPOINT: los = p1 + p2, so
                                                // mu = (dr . los) / (|los| |dr|).
                                                const auto lx = x2 + x1;
                                                const auto ly = y2 + y1;
                                                const auto lz = z2 + z1;
                                                num = dx * lx + dy * ly + dz * lz;
                                                den = s * hn::Sqrt(lx * lx + ly * ly +
                                                                   lz * lz);
                                            }
                                            // Coincident points (s2 == 0) take mu = 0,
                                            // matching the CUDA kernel; a zero
                                            // denominator with s > 0 stays out of range.
                                            const auto safe = hn::Gt(den, hn::Zero(d));
                                            auto mu = hn::IfThenElse(
                                                safe, num / hn::IfThenElse(
                                                                safe, den,
                                                                hn::Set(d, Float(1))),
                                                hn::Set(d, Float(-2)));
                                            mu = hn::IfThenElse(hn::Eq(s2, hn::Zero(d)),
                                                                hn::Zero(d), mu);

                                            if constexpr (NDim == 2) {
                                                if constexpr (Plain && SwapFlipsMu) {
                                                    if (swap) {
                                                        const auto mres = MuIndex(d, hn::Neg(mu), mb);
                                                        ok_swapped = hn::And(ok, mres.ok);
                                                        idx_swapped = idx * hn::Set(di, static_cast<Index>(
                                                                          mb.nbins)) + mres.idx;
                                                    }
                                                }
                                                const auto mres = MuIndex(d, mu, mb);
                                                ok = hn::And(ok, mres.ok);
                                                idx = idx * hn::Set(di, static_cast<
                                                                    hn::TFromD<decltype(di)>>(
                                                                    mb.nbins)) +
                                                      mres.idx;
                                            }
                                            if constexpr (Poles) hn::Store(mu, d, mubuf);
                                        }

                                        const auto wpair = w1 * w2;

                                        if constexpr (Plain) {
                                            const auto append = [&](PairBuffer<Float, Index>& pairs, size_t& size,
                                                                    auto mask, auto index, auto weight) HWY_ATTR {
                                                hn::CompressStore(index, IndexMask(d, mask), di, pairs.idx + size);
                                                size += hn::CompressStore(weight, mask, d, pairs.w + size);
                                            };
                                            if constexpr (Poles) {
                                                // (2 ell + 1) P_ell(mu) into the nells bins that
                                                // follow the separation bin; swapped, (-1)^ell as much.
                                                if (std::max(nforward, nswapped) + nells * L >
                                                    PairBuffer<Float, Index>::capacity) flush();
                                                HWY_ALIGN Float legendre[(MAX_POLE + 1) * HWY_MAX_LANES_D(decltype(d))];
                                                SetLegendre(d, legendre, ellmin, ellmax, ellstep_legendre,
                                                            hn::Load(d, mubuf));
                                                const auto first = idx * hn::Set(di, static_cast<Index>(nells));
                                                for (size_t ill = 0; ill < nells; ++ill) {
                                                    const int ell = ells[ill];
                                                    const auto weight = wpair * hn::Set(d, static_cast<Float>(2 * ell + 1)) *
                                                                        hn::Load(d, legendre + static_cast<size_t>(ell) * L);
                                                    const auto index = first + hn::Set(di, static_cast<Index>(ill));
                                                    append(forward, nforward, ok, index, weight);
                                                    if (swap && !swap_in_forward)
                                                        append(swapped, nswapped, ok, index, (ell % 2) ? hn::Neg(weight) : weight);
                                                }
                                            } else {
                                                append(forward, nforward, ok, idx, wpair);
                                                if (NDim == 2 && swap) append(swapped, nswapped, ok_swapped, idx_swapped, wpair);
                                                if (std::max(nforward, nswapped) >=
                                                    PairBuffer<Float, Index>::capacity) flush();
                                            }
                                        } else if constexpr (SC == ScatterKind::Scalar) {
                                            // Invalid lanes are steered to bin 0 with
                                            // zero weight, so the store loop needs no
                                            // unpredictable branch.
                                            HWY_ALIGN hn::TFromD<decltype(di)>
                                                ibuf[HWY_MAX_LANES_D(decltype(di))];
                                            HWY_ALIGN Float
                                                wbuf[HWY_MAX_LANES_D(decltype(d))];
                                            hn::Store(hn::IfThenElseZero(
                                                          IndexMask(d, ok), idx),
                                                      di, ibuf);
                                            hn::Store(hn::IfThenElseZero(ok, wpair), d,
                                                      wbuf);
                                            // Surviving lanes take the shared
                                            // scalar per-pair weighting. Masked
                                            // lanes must be skipped by MASK, not
                                            // weight: a zero weight would still
                                            // subtract the negative product, and
                                            // a NaN projection poisons bin 0.
                                            HWY_ALIGN Float
                                                mbuf[HWY_MAX_LANES_D(decltype(d))];
                                            hn::Store(hn::IfThenElseZero(
                                                          ok, hn::Set(d, Float(1))),
                                                      d, mbuf);
                                            HWY_ALIGN Float
                                                s2buf[HWY_MAX_LANES_D(decltype(d))];
                                            if (sel_s) hn::Store(s2, d, s2buf);
                                            for (size_t k = 0; k < n; ++k) {
                                                if (mbuf[k] == Float(0)) continue;
                                                const size_t jj = j + k;
                                                if (sel_s) {
                                                    const double s2k =
                                                        static_cast<double>(s2buf[k]);
                                                    if (s2k < sel_s2_min ||
                                                        s2k > sel_s2_max) continue;
                                                }
                                                if (sel_theta) {
                                                    const double ct =
                                                        double(r1v[0]) * m2.sx[jj] +
                                                        double(r1v[1]) * m2.sy[jj] +
                                                        double(r1v[2]) * m2.sz[jj];
                                                    if (ct < a.sel_ct_min ||
                                                        ct > a.sel_ct_max) continue;
                                                }
                                                const size_t b =
                                                    static_cast<size_t>(ibuf[k]);
                                                double w =
                                                    static_cast<double>(wbuf[k]);
                                                if (has_bitwise) {
                                                    w *= pairmath::pair_bitwise_weight(
                                                        &m1.bw[i * nbit],
                                                        &m2.bw[jj * nbit],
                                                        iv_bw, iv_bw, bitwise);
                                                }
                                                if (has_angular) {
                                                    const double ct[1] = {
                                                        double(r1v[0]) * m2.sx[jj] +
                                                        double(r1v[1]) * m2.sy[jj] +
                                                        double(r1v[2]) * m2.sz[jj]};
                                                    w *= pairmath::lookup_angular_weight<1>(
                                                        ct, angular);
                                                }
                                                if (has_negative) {
                                                    w -= static_cast<double>(m1.nw[i]) *
                                                         static_cast<double>(m2.nw[jj]);
                                                }
                                                // Per-channel pair weights, in
                                                // the CUDA add_weight2 order
                                                // (cross*plus included).
                                                double chan[3] = {w, 0., 0.};
                                                size_t nchan = 1;
                                                if (has_spin) {
                                                    const Float r2v[3] = {
                                                        m2.sx[jj], m2.sy[jj],
                                                        m2.sz[jj]};
                                                    Float splus1 = 0, scross1 = 0;
                                                    Float splus2 = 0, scross2 = 0;
                                                    if (sp1) {
                                                        pairmath::compute_spin_projection_cartesian(
                                                            r1v, r2v, e1v,
                                                            a.spin_order1,
                                                            &splus1, &scross1);
                                                    }
                                                    if (sp2) {
                                                        const Float e2v[2] = {
                                                            m2.e1[jj], m2.e2[jj]};
                                                        pairmath::compute_spin_projection_cartesian(
                                                            r1v, r2v, e2v,
                                                            a.spin_order2,
                                                            &splus2, &scross2);
                                                    }
                                                    if (sp1 && sp2) {
                                                        chan[0] = w * splus1 * splus2;
                                                        chan[1] = w * scross1 * splus2;
                                                        chan[2] = w * scross1 * scross2;
                                                        nchan = 3;
                                                    } else if (sp1) {
                                                        chan[0] = w * splus1;
                                                        chan[1] = w * scross1;
                                                        nchan = 2;
                                                    } else {
                                                        chan[0] = w * splus2;
                                                        chan[1] = w * scross2;
                                                        nchan = 2;
                                                    }
                                                }

                                                if constexpr (!Poles) {
                                                    for (size_t c = 0; c < nchan; ++c)
                                                        local[c * nbins_total + b] += chan[c];
                                                } else {
                                                    // (2 ell + 1) P_ell(mu) into
                                                    // the nells bins that follow b.
                                                    const double muk = mubuf[k];
                                                    double leg[MAX_POLE + 1];
                                                    pairmath::set_legendre(
                                                        leg, ellmin, ellmax,
                                                        ellstep_legendre, muk,
                                                        muk * muk);
                                                    for (size_t ill = 0; ill < nells; ++ill) {
                                                        const int ell = ells[ill];
                                                        const double f =
                                                            (2 * ell + 1) * leg[ell];
                                                        const size_t bl = b * nells + ill;
                                                        for (size_t c = 0; c < nchan; ++c)
                                                            local[c * nbins_total + bl] +=
                                                                chan[c] * f;
                                                    }
                                                }
                                            }
                                        } else {
                                            const auto wv = hn::IfThenElseZero(ok, wpair);
                                            const auto bin = IndexToValue(d, idx);
                                            for (size_t b = 0; b < nbins_geom; ++b) {
                                                const auto hit = hn::Eq(bin, hn::Set(d, static_cast<Float>(b)));
                                                auto a = hn::Load(d, &acc[b * L]);
                                                a = a + hn::IfThenElseZero(hit, wv);
                                                hn::Store(a, d, &acc[b * L]);
                                            }
                                        }
                                    };
                                    size_t j = j0;
                                    for (; j + L <= j1; j += L) pairs_with(j, std::false_type());
                                    if (j < j1) pairs_with(j, std::true_type());
                                }
                                if constexpr (Plain) flush();
                            }
                        }
                    }
                }
            }

            // Flush the replicated histogram once per primary cell: the values
            // accumulated there span one cell's pairs only, so Float precision
            // is ample before widening into the double accumulator.
            if constexpr (SC == ScatterKind::BinMajor) {
                for (size_t b = 0; b < nbins_geom; ++b) {
                    local[b] += static_cast<double>(
                        hn::ReduceSum(d, hn::Load(d, &acc[b * L])));
                    hn::Store(hn::Zero(d), d, &acc[b * L]);
                }
            }
        }

        // Sum over the threads, each on its range of bins: with jackknife
        // splits, the histograms are tens of MB per thread. The loop above
        // ends with a barrier, so all of them are complete.
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (long block = 0; block < static_cast<long>((local_size + 4095) / 4096); ++block) {
            const size_t end = std::min(local_size, static_cast<size_t>(block + 1) * 4096);
            for (const double* other : locals) {
                if (!other) continue;
                for (size_t b = static_cast<size_t>(block) * 4096; b < end; ++b) out[b] += other[b];
            }
        }
    }
}

// Dispatch helpers for the runtime config to compile-time template parameters.
// Highway does the SIMD dispatch at the outermost level; here, we're just dispatching
// on our own config parameters.

template <class Float, int NDim, bool Poles, class SBin, LOS_TYPE LOS,
          bool Periodic>
static void DispatchScatter(const Count2KernelArgs& a, const VectorMesh<Float>& m1,
                            const VectorMesh<Float>& m2, const BinSpec<Float>& sb,
                            const BinSpec<Float>& mb) {
    // Spin/bitwise/negative/angular accumulation is scalar per surviving lane,
    // so BinMajor's replicated histogram has nothing to offer; those requests
    // always take Scalar, with the per-lane tail compiled in (ScalarTail).
    // Multipoles with the plain weighting go through the pair buffer, nells
    // entries per pair; `if constexpr` keeps BinMajor out of the Poles build.
    const bool tail = a.spin1 || a.spin2 || (a.bw1 && a.bw2) ||
                      (a.nw1 && a.nw2) || a.angular_weight ||
                      a.sel_s || a.sel_theta;
    if constexpr (Poles) {
        if (tail) {
            Count2Impl<Float, NDim, true, SBin, LOS, Periodic, ScatterKind::Scalar,
                       true>(a, m1, m2, sb, mb);
        } else {
            Count2Impl<Float, NDim, true, SBin, LOS, Periodic, ScatterKind::Scalar,
                       false>(a, m1, m2, sb, mb);
        }
    } else {
        if (tail) {
            Count2Impl<Float, NDim, false, SBin, LOS, Periodic,
                       ScatterKind::Scalar, true>(a, m1, m2, sb, mb);
        } else if (a.cfg.scatter == ScatterKind::Scalar || a.nsplits) {
            Count2Impl<Float, NDim, false, SBin, LOS, Periodic,
                       ScatterKind::Scalar, false>(a, m1, m2, sb, mb);
        } else {
            Count2Impl<Float, NDim, false, SBin, LOS, Periodic,
                       ScatterKind::BinMajor, false>(a, m1, m2, sb, mb);
        }
    }
}

template <class Float, int NDim, bool Poles, class SBin, LOS_TYPE LOS>
static void DispatchPeriodic(const Count2KernelArgs& a, const VectorMesh<Float>& m1,
                             const VectorMesh<Float>& m2, const BinSpec<Float>& sb,
                             const BinSpec<Float>& mb) {
    if (a.cfg.periodic) {
        DispatchScatter<Float, NDim, Poles, SBin, LOS, true>(a, m1, m2, sb, mb);
    } else {
        DispatchScatter<Float, NDim, Poles, SBin, LOS, false>(a, m1, m2, sb, mb);
    }
}

template <class Float, int NDim, bool Poles, class SBin>
static void DispatchLos(const Count2KernelArgs& a, const VectorMesh<Float>& m1,
                        const VectorMesh<Float>& m2, const BinSpec<Float>& sb,
                        const BinSpec<Float>& mb) {
    // Without a mu axis and without multipoles there is no mu at all, so
    // LOS_Z stands in for every LOS.
    constexpr bool need_mu = (NDim == 2) || Poles;
    if (!need_mu || a.cfg.los == LOS_Z) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_Z>(a, m1, m2, sb, mb);
    } else if (a.cfg.los == LOS_X) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_X>(a, m1, m2, sb, mb);
    } else if (a.cfg.los == LOS_Y) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_Y>(a, m1, m2, sb, mb);
    } else if (a.cfg.los == LOS_FIRSTPOINT) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_FIRSTPOINT>(a, m1, m2, sb, mb);
    } else if (a.cfg.los == LOS_ENDPOINT) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_ENDPOINT>(a, m1, m2, sb, mb);
    } else {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_MIDPOINT>(a, m1, m2, sb, mb);
    }
}

template <class Float, int NDim, bool Poles>
static void DispatchSBin(const Count2KernelArgs& a, const VectorMesh<Float>& m1,
                         const VectorMesh<Float>& m2, const BinSpec<Float>& sb,
                         const BinSpec<Float>& mb) {
    switch (a.cfg.sbin) {
        case BIN_LIN:
            DispatchLos<Float, NDim, Poles, BinLinear>(a, m1, m2, sb, mb);
            break;
        case BIN_LOG:
            DispatchLos<Float, NDim, Poles, BinLog>(a, m1, m2, sb, mb);
            break;
        case BIN_CUSTOM:
            DispatchLos<Float, NDim, Poles, BinEdges>(a, m1, m2, sb, mb);
            break;
    }
}


// Multipoles ride the s axis only ((s, pole)); the binding declines any other
// combination, so Poles=true is never instantiated for NDim == 2.
template <class Float, int NDim>
static void DispatchPoles(const Count2KernelArgs& a, const VectorMesh<Float>& m1,
                          const VectorMesh<Float>& m2, const BinSpec<Float>& sb,
                          const BinSpec<Float>& mb) {
    if constexpr (NDim == 1) {
        if (a.nells) {
            DispatchSBin<Float, NDim, true>(a, m1, m2, sb, mb);
            return;
        }
    }
    DispatchSBin<Float, NDim, false>(a, m1, m2, sb, mb);
}

template <class Float>
static void DispatchNDim(const Count2KernelArgs& a) {
    BinSpec<Float> sb, mb;
    sb.set(a.sedges, a.nsbins, /*squared=*/true);
    if (a.cfg.sbin == BIN_LIN) {
        sb.inv_step = static_cast<Float>(1.0 / (a.sedges[1] - a.sedges[0]));
    } else if (a.cfg.sbin == BIN_LOG) {
        // Half, because the policy feeds log(s^2) rather than log(s).
        sb.inv_step =
            static_cast<Float>(0.5 / std::log(a.sedges[1] / a.sedges[0]));
        sb.log_sq_lo = static_cast<Float>(std::log(a.sedges[0] * a.sedges[0]));
    }

    if (a.cfg.ndim == 2) {
        mb.set(a.muedges, a.nmubins, /*squared=*/false);
        mb.inv_step = static_cast<Float>(1.0 / (a.muedges[1] - a.muedges[0]));
    }

    // One dims for both meshes: the kernel walks m1's cell coordinates on
    // m2's grid. Always the mesh MeshAttrs chose, the same object the CUDA
    // backend is given, so meshsize= and refine= mean the same on both.
    int dims[3];
    for (int axis = 0; axis < 3; ++axis)
        dims[axis] = static_cast<int>(a.meshsize[axis]);
    // Every resolution gives the same counts, so which one ran is invisible
    // in the result and only this says so.
    log_message(LOG_LEVEL_DEBUG, "cpu kernel: mesh %d x %d x %d.\n",
                dims[0], dims[1], dims[2]);

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const bool needs_mu = (a.cfg.ndim == 2) || a.nells;
    const bool with_spos =
        (a.spin1 != nullptr) || (a.spin2 != nullptr) ||
        (a.angular_weight != nullptr) || a.sel_theta ||
        (needs_mu && (a.cfg.los == LOS_FIRSTPOINT ||
                      a.cfg.los == LOS_ENDPOINT));
    const VectorMesh<Float> m1 = build_mesh<Float>(
        a.pos1, a.w1, a.n1, a.boxsize, a.origin, dims, a.spin1, with_spos,
        a.bw1, a.nbitwise, a.nw1, a.split1, a.nsplits, a.nthreads);
    const VectorMesh<Float> m2 = build_mesh<Float>(
        a.pos2, a.w2, a.n2, a.boxsize, a.origin, dims, a.spin2, with_spos,
        a.bw2, a.nbitwise, a.nw2, a.split2, a.nsplits, a.nthreads);
    const auto t1 = Clock::now();

    if (a.cfg.ndim == 1) {
        DispatchPoles<Float, 1>(a, m1, m2, sb, mb);
    } else {
        DispatchPoles<Float, 2>(a, m1, m2, sb, mb);
    }

    if (a.timings) {
        using Sec = std::chrono::duration<double>;
        a.timings[0] = Sec(t1 - t0).count();
        a.timings[1] = Sec(Clock::now() - t1).count();
    }
}

void Count2Dispatch(const Count2KernelArgs& a) {
    if (a.cfg.float32) {
        DispatchNDim<float>(a);
    } else {
        DispatchNDim<double>(a);
    }
}

// Reports which ISA the dispatcher actually selected.
const char* KernelTarget() { return hwy::TargetName(HWY_TARGET); }

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#endif  // include guard
