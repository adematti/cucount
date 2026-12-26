// The CPU pair counts: see cpu/include/count2.h, as cuda/src/count2.cu.
//
// Compiled in two roles (cpu/CMakeLists.txt). With CUCOUNT_COUNT2_PART, a part
// of the Highway kernel: Count2Entry for one precision, one shape and one s
// binning, which CUCOUNT_COUNT2_FLOAT32 (0 or 1), CUCOUNT_COUNT2_SHAPE (0: s,
// 1: (s, pole), 2: (s, mu)) and CUCOUNT_COUNT2_SBIN (BIN_LIN, BIN_LOG or
// BIN_CUSTOM) set. The kernel is instantiated for every combination of the
// other choices (line of sight, periodic box, scatter) and every SIMD target,
// thousands of functions in all: in parts, they compile in parallel. Without,
// the rest: the generic path, the choice of a part, and count2, the dispatch
// between the two paths and the lowering of the shared attrs to the kernel's
// flattened arguments.
//
// The generic path weights and accumulates a pair as the CUDA backend does,
// with the shared include/weight2.h, over the same cells and their walk
// (include/mesh_math.h). The sweep of a primary's candidates (Count2GenericRow)
// computes s, mu, rp, pi and cos(theta) bit for bit as add_weight2 does: that
// role is compiled with -ffp-contract=off, so that neither fuses a multiply and
// an add the other does not.
//
// Multi-ISA translation unit: foreach_target.h re-includes this file once per
// SIMD target, and HWY_DYNAMIC_DISPATCH picks the best target the machine
// supports.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "binning.h"
#include "count2.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/count2.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h

#include "hwy/highway.h"
#include "hwy/aligned_allocator.h"
// Theta and BinAxis, and Highway's Log for the BIN_LOG policy; per target, like this file.
#include "count2-inl.h"

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#ifdef CUCOUNT_COUNT2_PART

// Arithmetic uses operators; comparisons and masks use named functions, which
// is what keeps this source compilable on SVE/RVV where Highway cannot define
// operators (vectors there are compiler built-in sizeless types).

// Bin indices stay in double precision when that is the working precision:
// exact below 2^53, they need no conversion, and the indices and the weights
// of the pairs in range are then compressed with one permutation. AVX2 has no
// conversion from double to int64, which Highway emulates at a cost, and the
// one to int32 also narrows the mask. In single precision, whose 24-bit mantissa cannot hold every index,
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

// Nearest-image convention. Valid because |dx| < 1.5 * boxsize always holds
// for points inside the box, which Round then folds to the [-L/2, L/2) branch.
template <class D>
static HWY_INLINE hn::VFromD<D> WrapPeriodic(D d, hn::VFromD<D> dx,
                                             hn::VFromD<D> box,
                                             hn::VFromD<D> inv_box) {
    return dx - box * hn::Round(dx * inv_box);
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
// per-lane tail below is compiled out of the inner loop.
template <class Float, int NDim, bool Poles, class SBin, LOS_TYPE LOS,
          bool Periodic, ScatterKind SC, bool ScalarTail>
void Count2Impl(const Count2KernelArgs& a, const VectorMesh<Float>& mesh1,
                const VectorMesh<Float>& mesh2, const BinSpec<Float>& sb,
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
    const bool sp1 = !mesh1.e1.empty();
    const bool sp2 = !mesh2.e1.empty();
    [[maybe_unused]] const bool has_spin = sp1 || sp2;
    const size_t nw = 1 + (sp1 ? 1 : 0) + (sp2 ? 1 : 0);

    // PIP (bitwise) and negative weighting stop the pair weight factorizing
    // as w1 * w2, so like spin they ride the scalar tail; the application
    // order (individual, bitwise, negative subtraction, then spin channels)
    // mirrors the CUDA add_weight2. Both apply only when both sides carry
    // the columns, like the CUDA kernel.
    const size_t nbit = a.nbitwise;
    [[maybe_unused]] const bool has_bitwise = !mesh1.bw.empty() && !mesh2.bw.empty() && nbit;
    [[maybe_unused]] const bool has_negative = !mesh1.nw.empty() && !mesh2.nw.empty();
    [[maybe_unused]] const bool has_angular = a.angular_weight && a.angular_shape;
    // Pair selections veto a pair outright; they ride the tail so the plain
    // vector path needs no extra compare (and no extra instantiation).
    [[maybe_unused]] const bool sel_s = a.sel_s;
    [[maybe_unused]] const bool sel_theta = a.sel_theta;
    const double sel_s2_min = a.sel_s_min * a.sel_s_min;
    const double sel_s2_max = a.sel_s_max * a.sel_s_max;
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

    const MeshAttrs& mattrs = a.mattrs;
    double* out = a.out;
    const int nthreads = a.nthreads;

    const Float bx[3] = {static_cast<Float>(mattrs.boxsize[0]),
                         static_cast<Float>(mattrs.boxsize[1]),
                         static_cast<Float>(mattrs.boxsize[2])};
    const Float ibx[3] = {Float(1) / bx[0], Float(1) / bx[1], Float(1) / bx[2]};

    // Pairs further apart than this are in no bin, or not selected; the margin
    // is for the rounding of the separation in the kernel.
    const double smax = sel_s ? std::min<double>(sb.hi, a.sel_s_max) : sb.hi;
    const Float s2_max = static_cast<Float>(smax * smax * (1. + 1e-5));

    const long ncells1 = static_cast<long>(mesh_ncells(mattrs));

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
            if (mesh1.start[c1] == mesh1.start[c1 + 1]) continue;

            // The cells that can hold a neighbour of a particle of c1, those of the
            // other CPU paths and of the CUDA kernels.
            const CellWindow window = get_cell_window(mattrs, static_cast<size_t>(c1));

            for (size_t irun1 = mesh1.start[c1]; irun1 < mesh1.start[c1 + 1]; ++irun1) {
                const auto& run1 = mesh1.runs[irun1];
                for (int iwindow = 0; iwindow < window.ncells; ++iwindow) {
                    const size_t c2 = get_window_cell(mattrs, window, iwindow);
                    // Pairs of cells visited from one side only, and
                    // counted in both orders; within a cell, each pair is
                    // visited in both orders.
                    if (symmetric && static_cast<long>(c2) < c1) continue;
                    const bool swap = symmetric && static_cast<long>(c2) != c1;

                    for (size_t irun2 = mesh2.start[c2]; irun2 < mesh2.start[c2 + 1]; ++irun2) {
                        const auto& run2 = mesh2.runs[irun2];
                        if (min_squared_separation(run1.lo, run1.hi, run2.lo, run2.hi,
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
                            const Float position1[3] = {mesh1.x[i], mesh1.y[i], mesh1.z[i]};
                            if (min_squared_separation(position1, position1, run2.lo, run2.hi,
                                                     Periodic, bx) > s2_max) continue;
                            const auto x1 = hn::Set(d, mesh1.x[i]);
                            const auto y1 = hn::Set(d, mesh1.y[i]);
                            const auto z1 = hn::Set(d, mesh1.z[i]);
                            const auto w1 = hn::Set(d, mesh1.w[i]);


                            // LOS_FIRSTPOINT: particle 1's unit-sphere
                            // position is constant across the j vector.
                            auto sx1 = hn::Zero(d), sy1 = hn::Zero(d),
                                 sz1 = hn::Zero(d);
                            if constexpr (LOS == LOS_FIRSTPOINT) {
                                sx1 = hn::Set(d, mesh1.sx[i]);
                                sy1 = hn::Set(d, mesh1.sy[i]);
                                sz1 = hn::Set(d, mesh1.sz[i]);
                            }

                            Float r1v[3] = {0, 0, 0};
                            Float e1v[2] = {0, 0};
                            if constexpr (ScalarTail) {
                                if (has_spin || has_angular || sel_theta) {
                                    r1v[0] = mesh1.sx[i];
                                    r1v[1] = mesh1.sy[i];
                                    r1v[2] = mesh1.sz[i];
                                }
                                if (sp1) {
                                    e1v[0] = mesh1.e1[i];
                                    e1v[1] = mesh1.e2[i];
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
                                const auto x2 = load(&mesh2.x[j]);
                                const auto y2 = load(&mesh2.y[j]);
                                const auto z2 = load(&mesh2.z[j]);
                                const auto w2 = load(&mesh2.w[j]);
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
                                // otherwise. mu stays inside this block, which
                                // keeps the (s, mu) path fast.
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
                                            load(&mesh2.sx[j]);
                                        const auto sy2 =
                                            load(&mesh2.sy[j]);
                                        const auto sz2 =
                                            load(&mesh2.sz[j]);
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
                                                // mu is always linearly binned.
                                                const auto mres = BinLinear::Index(d, hn::Neg(mu), mu, mb);
                                                ok_swapped = hn::And(ok, mres.ok);
                                                idx_swapped = idx * hn::Set(di, static_cast<Index>(
                                                                  mb.nbins)) + mres.idx;
                                            }
                                        }
                                        const auto mres = BinLinear::Index(d, mu, mu, mb);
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
                                                double(r1v[0]) * mesh2.sx[jj] +
                                                double(r1v[1]) * mesh2.sy[jj] +
                                                double(r1v[2]) * mesh2.sz[jj];
                                            if (ct < a.sel_ct_min ||
                                                ct > a.sel_ct_max) continue;
                                        }
                                        const size_t b =
                                            static_cast<size_t>(ibuf[k]);
                                        double w =
                                            static_cast<double>(wbuf[k]);
                                        if (has_bitwise) {
                                            w *= pairmath::pair_bitwise_weight(
                                                &mesh1.bw[i * nbit],
                                                &mesh2.bw[jj * nbit],
                                                iv_bw, iv_bw, bitwise);
                                        }
                                        if (has_angular) {
                                            const double ct[1] = {
                                                double(r1v[0]) * mesh2.sx[jj] +
                                                double(r1v[1]) * mesh2.sy[jj] +
                                                double(r1v[2]) * mesh2.sz[jj]};
                                            w *= pairmath::lookup_angular_weight<1>(
                                                ct, angular);
                                        }
                                        if (has_negative) {
                                            w -= static_cast<double>(mesh1.nw[i]) *
                                                 static_cast<double>(mesh2.nw[jj]);
                                        }
                                        // The spin channels, as add_weight2
                                        // weights them (cmath.h).
                                        double chan[3] = {w, 0., 0.};
                                        size_t nchan = 1;
                                        if (has_spin) {
                                            const Float r2v[3] = {
                                                mesh2.sx[jj], mesh2.sy[jj],
                                                mesh2.sz[jj]};
                                            Float e2v[2] = {0, 0};
                                            if (sp2) {
                                                e2v[0] = mesh2.e1[jj];
                                                e2v[1] = mesh2.e2[jj];
                                            }
                                            nchan = pairmath::set_spin_weights(
                                                w, r1v, r2v,
                                                sp1 ? e1v : nullptr, a.spin_order1,
                                                sp2 ? e2v : nullptr, a.spin_order2,
                                                chan);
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

// These turn the runtime configuration into template parameters; Highway's
// own dispatch picks the SIMD target outside them.

template <class Float, int NDim, bool Poles, class SBin, LOS_TYPE LOS,
          bool Periodic>
static void DispatchScatter(const Count2KernelArgs& a, const VectorMesh<Float>& mesh1,
                            const VectorMesh<Float>& mesh2, const BinSpec<Float>& sb,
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
                       true>(a, mesh1, mesh2, sb, mb);
        } else {
            Count2Impl<Float, NDim, true, SBin, LOS, Periodic, ScatterKind::Scalar,
                       false>(a, mesh1, mesh2, sb, mb);
        }
    } else {
        if (tail) {
            Count2Impl<Float, NDim, false, SBin, LOS, Periodic,
                       ScatterKind::Scalar, true>(a, mesh1, mesh2, sb, mb);
        } else if (a.cfg.scatter == ScatterKind::Scalar || a.nsplits) {
            Count2Impl<Float, NDim, false, SBin, LOS, Periodic,
                       ScatterKind::Scalar, false>(a, mesh1, mesh2, sb, mb);
        } else {
            Count2Impl<Float, NDim, false, SBin, LOS, Periodic,
                       ScatterKind::BinMajor, false>(a, mesh1, mesh2, sb, mb);
        }
    }
}

template <class Float, int NDim, bool Poles, class SBin, LOS_TYPE LOS>
static void DispatchPeriodic(const Count2KernelArgs& a, const VectorMesh<Float>& mesh1,
                             const VectorMesh<Float>& mesh2, const BinSpec<Float>& sb,
                             const BinSpec<Float>& mb) {
    if (a.mattrs.periodic) {
        DispatchScatter<Float, NDim, Poles, SBin, LOS, true>(a, mesh1, mesh2, sb, mb);
    } else {
        DispatchScatter<Float, NDim, Poles, SBin, LOS, false>(a, mesh1, mesh2, sb, mb);
    }
}

template <class Float, int NDim, bool Poles, class SBin>
static void DispatchLos(const Count2KernelArgs& a, const VectorMesh<Float>& mesh1,
                        const VectorMesh<Float>& mesh2, const BinSpec<Float>& sb,
                        const BinSpec<Float>& mb) {
    // Without a mu axis and without multipoles there is no mu at all, so
    // LOS_Z stands in for every LOS.
    constexpr bool need_mu = (NDim == 2) || Poles;
    if (!need_mu || a.cfg.los == LOS_Z) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_Z>(a, mesh1, mesh2, sb, mb);
    } else if (a.cfg.los == LOS_X) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_X>(a, mesh1, mesh2, sb, mb);
    } else if (a.cfg.los == LOS_Y) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_Y>(a, mesh1, mesh2, sb, mb);
    } else if (a.cfg.los == LOS_FIRSTPOINT) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_FIRSTPOINT>(a, mesh1, mesh2, sb, mb);
    } else if (a.cfg.los == LOS_ENDPOINT) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_ENDPOINT>(a, mesh1, mesh2, sb, mb);
    } else {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_MIDPOINT>(a, mesh1, mesh2, sb, mb);
    }
}

// The kernel for one precision, one shape and one s binning: each is compiled
// in a part of its own, so that the parts compile in parallel. Multipoles ride
// the s axis only ((s, pole)); count2 sends any other combination to the
// generic path, so Poles=true is never instantiated for NDim == 2.
template <class Float, int NDim, bool Poles, class SBin>
void Count2Entry(const Count2KernelArgs& a) {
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

    // Every resolution gives the same counts, so which one ran is invisible
    // in the result and only this says so.
    log_message(LOG_LEVEL_DEBUG, "cpu kernel: mesh %zu x %zu x %zu.\n",
                a.mattrs.meshsize[0], a.mattrs.meshsize[1], a.mattrs.meshsize[2]);

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const bool needs_mu = (a.cfg.ndim == 2) || a.nells;
    const bool with_spos =
        (a.spin1 != nullptr) || (a.spin2 != nullptr) ||
        (a.angular_weight != nullptr) || a.sel_theta ||
        (needs_mu && (a.cfg.los == LOS_FIRSTPOINT ||
                      a.cfg.los == LOS_ENDPOINT));
    const VectorMesh<Float> mesh1 = set_vector_mesh<Float>(
        a.pos1, a.w1, a.n1, a.mattrs, a.spin1, with_spos,
        a.bw1, a.nbitwise, a.nw1, a.split1, a.nsplits, a.nthreads);
    const VectorMesh<Float> mesh2 = set_vector_mesh<Float>(
        a.pos2, a.w2, a.n2, a.mattrs, a.spin2, with_spos,
        a.bw2, a.nbitwise, a.nw2, a.split2, a.nsplits, a.nthreads);
    const auto t1 = Clock::now();

    DispatchLos<Float, NDim, Poles, SBin>(a, mesh1, mesh2, sb, mb);

    if (a.timings) {
        using Sec = std::chrono::duration<double>;
        a.timings[0] = Sec(t1 - t0).count();
        a.timings[1] = Sec(Clock::now() - t1).count();
    }
}

// Internal: every part defines its own.
namespace {

void Count2Part(const Count2KernelArgs& a) {
    using Float = std::conditional_t<CUCOUNT_COUNT2_FLOAT32 != 0, float, double>;
    constexpr int kNDim = (CUCOUNT_COUNT2_SHAPE == 2) ? 2 : 1;
    constexpr bool kPoles = (CUCOUNT_COUNT2_SHAPE == 1);
    using SBin = std::conditional_t<CUCOUNT_COUNT2_SBIN == BIN_LIN, BinLinear,
                                    std::conditional_t<CUCOUNT_COUNT2_SBIN == BIN_LOG, BinLog, BinEdges>>;
    Count2Entry<Float, kNDim, kPoles, SBin>(a);
}

}  // namespace

#else  // CUCOUNT_COUNT2_PART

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
// them into counts through flush_generic: see the generic path in cpu/include/count2.h.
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

#endif  // CUCOUNT_COUNT2_PART

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace cucount {
namespace cpu {

#ifdef CUCOUNT_COUNT2_PART

HWY_EXPORT(Count2Part);

template <>
void count2_kernel_part<CUCOUNT_COUNT2_FLOAT32 != 0, CUCOUNT_COUNT2_SHAPE, CUCOUNT_COUNT2_SBIN>(const Count2KernelArgs& args) {
    HWY_DYNAMIC_DISPATCH(Count2Part)(args);
}

#else  // CUCOUNT_COUNT2_PART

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
        const double step = edges[1] - edges[0];
        axis.inverse_step = 1. / step;
        axis.guard_index = axis.guard / std::abs(step) + index_rounding;
    }
    else if (bin == BIN_LOG && axis.min > 0.) {
        const double logstep = std::log(edges[1] / edges[0]);
        axis.inverse_step = 1. / logstep;
        const double log_rounding = 1e-15 * (1. + std::abs(std::log(axis.max / axis.min)));
        axis.guard_index = (axis.guard / axis.min + log_rounding) / std::abs(logstep) + index_rounding;
    }
    else if (bin != BIN_CUSTOM) {
        axis.scalar_only = true;
    }
    return axis;
}

GenericPlan make_generic_plan(const Count2Attrs& attrs, const Mesh& mesh1, const Mesh& mesh2,
                              const Count2PoleLayout& layout) {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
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
    plan.s2_guard = kGenericGuard * s2_scale;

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
        pairmath::add_weight2(PlainAdd{counts}, Bessel{plan, scratch}, sposition1, mesh_sposition(mesh2, jj),
                              position1, mesh_position(mesh2, jj), value1, mesh_value(mesh2, jj),
                              mesh1.index_value, mesh2.index_value, attrs.battrs, attrs.wattrs, attrs.mattrs,
                              attrs.spattrs, plan.layout);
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
    const size_t csize = layout.csize;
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



// ---------------------------------------------------------------------------
// The choice of a part of the Highway kernel
// ---------------------------------------------------------------------------

// The parts, each defined by a compilation of this file with CUCOUNT_COUNT2_PART.
template <> void count2_kernel_part<false, 0, BIN_LIN>(const Count2KernelArgs&);
template <> void count2_kernel_part<false, 0, BIN_LOG>(const Count2KernelArgs&);
template <> void count2_kernel_part<false, 0, BIN_CUSTOM>(const Count2KernelArgs&);
template <> void count2_kernel_part<false, 1, BIN_LIN>(const Count2KernelArgs&);
template <> void count2_kernel_part<false, 1, BIN_LOG>(const Count2KernelArgs&);
template <> void count2_kernel_part<false, 1, BIN_CUSTOM>(const Count2KernelArgs&);
template <> void count2_kernel_part<false, 2, BIN_LIN>(const Count2KernelArgs&);
template <> void count2_kernel_part<false, 2, BIN_LOG>(const Count2KernelArgs&);
template <> void count2_kernel_part<false, 2, BIN_CUSTOM>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 0, BIN_LIN>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 0, BIN_LOG>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 0, BIN_CUSTOM>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 1, BIN_LIN>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 1, BIN_LOG>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 1, BIN_CUSTOM>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 2, BIN_LIN>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 2, BIN_LOG>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 2, BIN_CUSTOM>(const Count2KernelArgs&);

namespace {

template <bool Float32, int Shape>
void count2_kernel_sbin(const Count2KernelArgs& args) {
    switch (args.cfg.sbin) {
        case BIN_LIN: count2_kernel_part<Float32, Shape, BIN_LIN>(args); break;
        case BIN_LOG: count2_kernel_part<Float32, Shape, BIN_LOG>(args); break;
        case BIN_CUSTOM: count2_kernel_part<Float32, Shape, BIN_CUSTOM>(args); break;
    }
}

// (s, pole) has ndim 1, as s alone.
template <bool Float32>
void count2_kernel_shape(const Count2KernelArgs& args) {
    if (args.cfg.ndim == 2) count2_kernel_sbin<Float32, 2>(args);
    else if (args.nells) count2_kernel_sbin<Float32, 1>(args);
    else count2_kernel_sbin<Float32, 0>(args);
}

}  // namespace

void count2_kernel(const Count2KernelArgs& args) {
    if (args.cfg.float32) count2_kernel_shape<true>(args);
    else count2_kernel_shape<false>(args);
}


// ---------------------------------------------------------------------------
// count2
// ---------------------------------------------------------------------------

namespace {

// Contiguous copies of the packed-value columns the kernel consumes; O(n)
// doubles, trivial next to the pair loop.
struct Columns {
    std::vector<double> weight, spin, bitwise_weight, negative_weight;
    std::vector<size_t> split;

    explicit Columns(const Particles& particles) {
        const IndexValue& index_value = particles.index_value;
        // The jackknife labels ride the packed double values as 64-bit integers.
        if (index_value.size_split) {
            split.resize(particles.size);
            for (size_t i = 0; i < particles.size; i++)
                split[i] = static_cast<size_t>(pairmath::get_split_label(&particles.values[i * index_value.size], index_value));
        }
        auto column = [&](size_t iparticle, size_t start) {
            return particles.values[iparticle * index_value.size + start];
        };
        if (index_value.size_individual_weight) {
            weight.resize(particles.size);
            for (size_t i = 0; i < particles.size; i++)
                weight[i] = column(i, index_value.start_individual_weight);
        }
        if (index_value.size_spin) {
            spin.resize(2 * particles.size);
            for (size_t i = 0; i < particles.size; i++) {
                spin[2 * i + 0] = column(i, index_value.start_spin + 0);
                spin[2 * i + 1] = column(i, index_value.start_spin + 1);
            }
        }
        if (index_value.size_bitwise_weight) {
            // Bit patterns riding double storage, copied verbatim.
            const size_t nbitwise = index_value.size_bitwise_weight;
            bitwise_weight.resize(particles.size * nbitwise);
            for (size_t i = 0; i < particles.size; i++)
                for (size_t ibitwise = 0; ibitwise < nbitwise; ibitwise++)
                    bitwise_weight[i * nbitwise + ibitwise] = column(i, index_value.start_bitwise_weight + ibitwise);
        }
        if (index_value.size_negative_weight) {
            negative_weight.resize(particles.size);
            for (size_t i = 0; i < particles.size; i++)
                negative_weight[i] = column(i, index_value.start_negative_weight);
        }
    }
};

}  // namespace

void count2(const Count2Args& args, const Count2Tuning& tuning) {
    const Particles &p1 = args.p1, &p2 = args.p2;
    const MeshAttrs& mattrs = args.attrs.mattrs;
    const BinAttrs& battrs = args.attrs.battrs;
    const WeightAttrs& wattrs = args.attrs.wattrs;
    const SelectionAttrs& sattrs = args.attrs.sattrs;
    const SplitAttrs& spattrs = args.attrs.spattrs;

    // The vectorised kernel serves s, (s, mu) with linear mu bins and (s, pole)
    // on a cartesian mesh. Which second axis: mu bins, or the multipoles.
    // ndim == 2 alone is ambiguous, as (s, pole) has ndim 2 as well.
    const bool with_s = (battrs.ndim == 1 && battrs.var[0] == VAR_S);
    const bool with_mu = (battrs.ndim == 2 && battrs.var[0] == VAR_S && battrs.var[1] == VAR_MU && battrs.bin[1] == BIN_LIN);
    const bool with_poles = (battrs.ndim == 2 && battrs.var[0] == VAR_S && battrs.var[1] == VAR_POLE);
    bool vectorized = (mattrs.type == MESH_CARTESIAN) && (with_s || with_mu || with_poles);
    if (spattrs.nsplits || p1.index_value.size_split || p2.index_value.size_split) {
        // Jackknife splits choose the histogram of a pair, which the kernel
        // does for the w1 * w2 weighting, without selections or multipoles.
        const IndexValue &index_value1 = p1.index_value, &index_value2 = p2.index_value;
        const bool with_splits = spattrs.mode == SPLIT_JACKKNIFE && spattrs.nsplits &&
                                 index_value1.size_split && index_value2.size_split;
        const bool plain = !(index_value1.size_spin || index_value2.size_spin ||
                             (index_value1.size_bitwise_weight && index_value2.size_bitwise_weight) ||
                             (index_value1.size_negative_weight && index_value2.size_negative_weight) ||
                             wattrs.angular.size || sattrs.ndim);
        vectorized = vectorized && with_splits && plain && !with_poles;
    }
    // Anything the vectorised kernel does not cover (theta, rp, pi or k axes,
    // the angular mesh) goes to the generic path, which is slower but complete;
    // the tuning has no effect there.
    if (!vectorized) {
        count2_generic(args);
        return;
    }

    Count2KernelArgs a;
    a.pos1 = p1.positions;
    a.n1 = p1.size;
    a.pos2 = p2.positions;
    a.n2 = p2.size;

    Columns columns1(p1), columns2(p2);
    a.w1 = columns1.weight.empty() ? nullptr : columns1.weight.data();
    a.w2 = columns2.weight.empty() ? nullptr : columns2.weight.data();
    if (!columns1.spin.empty()) {
        a.spin1 = columns1.spin.data();
        a.spin_order1 = static_cast<int>(wattrs.spin[0]);
    }
    if (!columns2.spin.empty()) {
        a.spin2 = columns2.spin.data();
        a.spin_order2 = static_cast<int>(wattrs.spin[1]);
    }
    if (!columns1.bitwise_weight.empty() && !columns2.bitwise_weight.empty()) {
        a.bw1 = columns1.bitwise_weight.data();
        a.bw2 = columns2.bitwise_weight.data();
        a.nbitwise = p1.index_value.size_bitwise_weight;
        a.bitwise_default = wattrs.bitwise.default_value;
        a.bitwise_nrealizations = wattrs.bitwise.nrealizations;
        a.bitwise_noffset = wattrs.bitwise.noffset;
        a.bitwise_p_nbits = wattrs.bitwise.p_nbits;
        // Points into arrays the caller keeps alive for the call.
        a.bitwise_p_correction = wattrs.bitwise.p_correction_nbits;
    }
    if (!columns1.negative_weight.empty() && !columns2.negative_weight.empty()) {
        a.nw1 = columns1.negative_weight.data();
        a.nw2 = columns2.negative_weight.data();
    }
    for (size_t i = 0; i < sattrs.ndim; i++) {
        // smin and smax are already the comparison bounds: s for VAR_S, and
        // cos(theta) (max and min swapped) for VAR_THETA, per SelectionAttrs::data.
        if (sattrs.var[i] == VAR_S) {
            a.sel_s = true;
            a.sel_s_min = sattrs.smin[i];
            a.sel_s_max = sattrs.smax[i];
        } else {
            a.sel_theta = true;
            a.sel_ct_min = sattrs.smin[i];
            a.sel_ct_max = sattrs.smax[i];
        }
    }
    if (wattrs.angular.size) {
        // 1D only (validate_count2); the axes are already ascending cos(theta).
        a.angular_sep = wattrs.angular.sep[0];
        a.angular_weight = wattrs.angular.weight;
        a.angular_shape = wattrs.angular.shape[0];
        a.angular_bin = static_cast<int>(wattrs.angular.bin[0]);
        a.angular_sep_is_edges = wattrs.angular.sep_is_edges[0];
    }

    a.sedges = battrs.array[0];
    a.nsbins = battrs.shape[0];
    if (with_mu) {
        a.muedges = battrs.array[1];
        a.nmubins = battrs.shape[1];
    }
    // Multipoles: the array holds the ell values (not edges), and they are the
    // fastest output axis. ells_even picks set_legendre's even-only closed
    // forms; anything else takes the full recursion, as on the GPU.
    std::vector<int> ells;
    if (with_poles) {
        for (size_t ill = 0; ill < battrs.shape[1]; ill++)
            ells.push_back(static_cast<int>(battrs.array[1][ill]));
        a.ells = ells.data();
        a.nells = ells.size();
        a.ells_even = true;
        for (int ell : ells) if (ell % 2) a.ells_even = false;
    }

    // The s-bin policy from the shared classification: data() marks BIN_LIN
    // via is_linear, but flags BIN_LOG only above 1000 bins; smaller grids are
    // re-checked here so that they keep the log fast path.
    if (battrs.bin[0] == BIN_LIN) {
        a.cfg.sbin = BIN_LIN;
    } else if (battrs.bin[0] == BIN_LOG || (battrs.asize[0] > 2 && is_log(battrs.array[0], battrs.asize[0]))) {
        a.cfg.sbin = BIN_LOG;
    } else {
        a.cfg.sbin = BIN_CUSTOM;
    }

    a.cfg.ndim = with_mu ? 2 : 1;
    if (with_mu || with_poles) a.cfg.los = battrs.los[1];
    if (spattrs.nsplits) {
        a.split1 = columns1.split.data();
        a.split2 = columns2.split.data();
        a.nsplits = spattrs.nsplits;
    }
    a.symmetric = tuning.symmetric;
    a.cfg.float32 = tuning.float32;
    a.cfg.scatter = tuning.scatter;
    a.nthreads = args.nthreads;

    // The mesh of the CUDA backend, so meshsize= and refine= mean the same
    // thing on both backends.
    a.mattrs = mattrs;

    a.out = args.out;
    a.timings = args.timings;
    count2_kernel(a);
}

#endif  // CUCOUNT_COUNT2_PART

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
