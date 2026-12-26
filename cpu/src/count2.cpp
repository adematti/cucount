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
    hn::VFromD<IndexTag<D>> ibin;
    hn::MFromD<D> in_bins;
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
                           const BinSpec<Float>& bins) {
        const auto index = (s - hn::Set(d, bins.lo)) * hn::Set(d, bins.inv_step);
        const auto in_bins = hn::And(hn::Ge(s, hn::Set(d, bins.lo)),
                                hn::Lt(s, hn::Set(d, bins.hi)));
        return {ClampIndex(d, hn::Floor(index), bins.last), in_bins};
    }
};

struct BinLog {
    static constexpr bool needs_s = false;

    template <class D, class Float>
    static HWY_INLINE Binned<D> Index(D d, hn::VFromD<D> /*s*/, hn::VFromD<D> s2,
                           const BinSpec<Float>& bins) {
        // inv_step already carries the factor 1/2 that turns log(s^2) into log(s).
        const auto index = (hn::Log(d, s2) - hn::Set(d, bins.log_sq_lo)) *
                       hn::Set(d, bins.inv_step);
        const auto in_bins = hn::And(hn::Ge(s2, hn::Set(d, bins.sq_lo)),
                                hn::Lt(s2, hn::Set(d, bins.sq_hi)));
        return {ClampIndex(d, hn::Floor(index), bins.last), in_bins};
    }
};

// Branchless comparison ladder against squared edges. O(nbins) per vector of
// pairs, but fully vectorised and with no data-dependent control flow, which
// beats a vectorised binary search at the bin counts these codes actually use.
struct BinEdges {
    static constexpr bool needs_s = false;

    template <class D, class Float>
    static HWY_INLINE Binned<D> Index(D d, hn::VFromD<D> /*s*/, hn::VFromD<D> s2,
                           const BinSpec<Float>& bins) {
        const auto one = hn::Set(d, Float(1));
        auto count = hn::Zero(d);
        for (size_t iedge = 1; iedge < bins.nbins; ++iedge) {
            count = count + hn::IfThenElseZero(hn::Ge(s2, hn::Set(d, bins.sq[iedge])), one);
        }
        const auto in_bins = hn::And(hn::Ge(s2, hn::Set(d, bins.sq_lo)),
                                hn::Lt(s2, hn::Set(d, bins.sq_hi)));
        return {ClampIndex(d, count, bins.last), in_bins};
    }
};

// Nearest-image convention. Valid because |dx| < 1.5 * boxsize always holds
// for points inside the box, which Round then folds to the [-boxsize/2, boxsize/2) branch.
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
    HWY_ALIGN Index ibin[capacity + HWY_MAX_LANES_D(hn::ScalableTag<Float>)];
    HWY_ALIGN Float weight[capacity + HWY_MAX_LANES_D(hn::ScalableTag<Float>)];

    void add_to(double* histogram, size_t size) const {
        for (size_t ipair = 0; ipair < size; ++ipair)
            histogram[static_cast<size_t>(ibin[ipair])] += static_cast<double>(weight[ipair]);
    }
};

// ScalarTail is compile-time: when false (plain w1 * w2 weighting) the whole
// per-lane tail below is compiled out of the inner loop.
template <class Float, int NDim, bool Poles, class SBin, LOS_TYPE LOS,
          bool Periodic, ScatterKind SC, bool ScalarTail>
void Count2Impl(const Count2KernelArgs& args, const VectorMesh<Float>& mesh1,
                const VectorMesh<Float>& mesh2, const BinSpec<Float>& sbins,
                const BinSpec<Float>& mubins) {
    const hn::ScalableTag<Float> d;
    const IndexTag<decltype(d)> di;
    const size_t lanes = hn::Lanes(d);

    const size_t nmubins = (NDim == 2) ? mubins.nbins : 1;
    const size_t nbins_geom = sbins.nbins * nmubins;

    // Multipole axis (VAR_POLE): the fastest bin axis. mu is then computed
    // but never binned, and each pair adds (2 ell + 1) P_ell(mu) into nells
    // consecutive bins -- per channel, so poles and spin compose.
    const size_t nells = Poles ? args.nells : 1;
    const int* ells = args.ells;
    const int ellstep_legendre = args.ells_even ? 2 : 1;
    const int ellmin = (Poles && args.nells) ? ells[0] : 0;
    const int ellmax = (Poles && args.nells) ? ells[args.nells - 1] : 0;
    const size_t nbins_total = nbins_geom * nells;

    // The plain w1 * w2 weighting goes through the pair buffer, which serves
    // the jackknife splits and the pairs counted in both orders.
    constexpr bool Plain = (SC == ScatterKind::Scalar) && !ScalarTail;
    // Swapping the two particles turns mu into -mu, exactly, for these lines of
    // sight; the others point to one particle of the pair.
    constexpr bool SwapFlipsMu = (LOS == LOS_X) || (LOS == LOS_Y) ||
                                 (LOS == LOS_Z) || (LOS == LOS_MIDPOINT);
    const bool symmetric = Plain && SwapFlipsMu && args.symmetric;
    // Swapped, a pair is in the same bins with the same weights without mu, and
    // with even multipoles only (P_ell(-mu) = (-1)^ell P_ell(mu)).
    const bool swap_in_forward = (NDim == 1) && !(Poles && !args.ells_even);
    const size_t nsplits = Plain ? args.nsplits : 0;
    const size_t nhistograms = nsplits ? 3 * nsplits : 1;

    // mu is needed for the mu axis and for the multipoles alike.
    constexpr bool NeedMu = (NDim == 2) || Poles;

    // Spin channels replace the plain weight, matching the CUDA layout:
    // (plus, cross) for one spinning side, (plus*plus, cross*plus,
    // cross*cross) for two. The SIMD geometry cull is untouched; surviving
    // lanes take the shared scalar projection.
    const bool with_spin1 = !mesh1.e1.empty();
    const bool with_spin2 = !mesh2.e1.empty();
    [[maybe_unused]] const bool has_spin = with_spin1 || with_spin2;
    const size_t nweights = 1 + (with_spin1 ? 1 : 0) + (with_spin2 ? 1 : 0);

    // PIP (bitwise) and negative weighting stop the pair weight factorizing
    // as w1 * w2, so like spin they ride the scalar tail; the application
    // order (individual, bitwise, negative subtraction, then spin channels)
    // mirrors the CUDA add_weight2. Both apply only when both sides carry
    // the columns, like the CUDA kernel.
    const size_t nbitwise = args.nbitwise;
    [[maybe_unused]] const bool has_bitwise = !mesh1.bitwise_weight.empty() && !mesh2.bitwise_weight.empty() && nbitwise;
    [[maybe_unused]] const bool has_negative = !mesh1.negative_weight.empty() && !mesh2.negative_weight.empty();
    [[maybe_unused]] const bool has_angular = args.angular_weight && args.angular_shape;
    // Pair selections veto a pair outright; they ride the tail so the plain
    // vector path needs no extra compare (and no extra instantiation).
    [[maybe_unused]] const bool select_s = args.select_s;
    [[maybe_unused]] const bool select_theta = args.select_theta;
    const double select_s2_min = args.select_s_min * args.select_s_min;
    const double select_s2_max = args.select_s_max * args.select_s_max;
    BitwiseWeight bitwise = {};
    IndexValue index_value_bitwise = {};  // synthetic: columns at offset 0, stride nbitwise
    if (has_bitwise) {
        bitwise.default_value = args.bitwise_default;
        bitwise.nrealizations = args.bitwise_nrealizations;
        bitwise.noffset = args.bitwise_noffset;
        bitwise.p_nbits = args.bitwise_p_nbits;
        bitwise.p_correction_nbits = const_cast<double*>(args.bitwise_p_correction);
        index_value_bitwise.size_bitwise_weight = nbitwise;
        index_value_bitwise.size = nbitwise;
    }
    AngularWeight angular = {};
    if (has_angular) {
        angular.ndim = 1;
        angular.size = args.angular_shape;
        angular.weight = const_cast<double*>(args.angular_weight);
        angular.sep[0] = const_cast<double*>(args.angular_sep);
        angular.sep_is_edges[0] = args.angular_sep_is_edges;
        angular.bin[0] = static_cast<BIN_TYPE>(args.angular_bin);
        angular.shape[0] = args.angular_shape;
    }

    const MeshAttrs& mattrs = args.mattrs;
    double* out = args.out;
    const int nthreads = args.nthreads;

    const Float boxsize[3] = {static_cast<Float>(mattrs.boxsize[0]),
                         static_cast<Float>(mattrs.boxsize[1]),
                         static_cast<Float>(mattrs.boxsize[2])};
    const Float inv_boxsize[3] = {Float(1) / boxsize[0], Float(1) / boxsize[1], Float(1) / boxsize[2]};

    // Pairs further apart than this are in no bin, or not selected; the margin
    // is for the rounding of the separation in the kernel.
    const double smax = select_s ? std::min<double>(sbins.hi, args.select_s_max) : sbins.hi;
    const Float s2_max = static_cast<Float>(smax * smax * (1. + 1e-5));

    const long ncells1 = static_cast<long>(mesh_ncells(mattrs));

    const size_t local_size = nweights * nhistograms * nbins_total;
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
        hwy::AlignedFreeUniquePtr<Float[]> lane_histogram;
        if constexpr (SC == ScatterKind::BinMajor) {
            lane_histogram = hwy::AllocateAligned<Float>(nbins_geom * lanes);
            std::fill(lane_histogram.get(), lane_histogram.get() + nbins_geom * lanes, Float(0));
        }

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (long icell1 = 0; icell1 < ncells1; ++icell1) {
            if (mesh1.start[icell1] == mesh1.start[icell1 + 1]) continue;

            // The cells that can hold a neighbour of a particle of icell1, those of the
            // other CPU paths and of the CUDA kernels.
            const CellWindow window = get_cell_window(mattrs, static_cast<size_t>(icell1));

            for (size_t irun1 = mesh1.start[icell1]; irun1 < mesh1.start[icell1 + 1]; ++irun1) {
                const auto& run1 = mesh1.runs[irun1];
                for (int iwindow = 0; iwindow < window.ncells; ++iwindow) {
                    const size_t icell2 = get_window_cell(mattrs, window, iwindow);
                    // Pairs of cells visited from one side only, and
                    // counted in both orders; within a cell, each pair is
                    // visited in both orders.
                    if (symmetric && static_cast<long>(icell2) < icell1) continue;
                    const bool swap = symmetric && static_cast<long>(icell2) != icell1;

                    for (size_t irun2 = mesh2.start[icell2]; irun2 < mesh2.start[icell2 + 1]; ++irun2) {
                        const auto& run2 = mesh2.runs[irun2];
                        if (min_squared_separation(run1.lo, run1.hi, run2.lo, run2.hi,
                                                 Periodic, boxsize) > s2_max) continue;
                        const size_t begin2 = run2.begin, end2 = run2.end;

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
                                                     Periodic, boxsize) > s2_max) continue;
                            const auto x1 = hn::Set(d, mesh1.x[i]);
                            const auto y1 = hn::Set(d, mesh1.y[i]);
                            const auto z1 = hn::Set(d, mesh1.z[i]);
                            const auto weight1 = hn::Set(d, mesh1.weight[i]);


                            // LOS_FIRSTPOINT: particle 1's unit-sphere
                            // position is constant across the j vector.
                            auto sx1 = hn::Zero(d), sy1 = hn::Zero(d),
                                 sz1 = hn::Zero(d);
                            if constexpr (LOS == LOS_FIRSTPOINT) {
                                sx1 = hn::Set(d, mesh1.sx[i]);
                                sy1 = hn::Set(d, mesh1.sy[i]);
                                sz1 = hn::Set(d, mesh1.sz[i]);
                            }

                            Float sposition1[3] = {0, 0, 0};
                            Float spin1[2] = {0, 0};
                            if constexpr (ScalarTail) {
                                if (has_spin || has_angular || select_theta) {
                                    sposition1[0] = mesh1.sx[i];
                                    sposition1[1] = mesh1.sy[i];
                                    sposition1[2] = mesh1.sz[i];
                                }
                                if (with_spin1) {
                                    spin1[0] = mesh1.e1[i];
                                    spin1[1] = mesh1.e2[i];
                                }
                            }

                            // The pairs of particle i with the vector of particles
                            // from j: the full vectors of the run, then the partial
                            // last one, which alone needs a mask.
                            const auto pairs_with = [&](size_t j, auto partial) HWY_ATTR {
                                constexpr bool Partial = decltype(partial)::value;
                                const size_t nactive = Partial ? end2 - j : lanes;
                                const auto active = hn::FirstN(d, nactive);
                                const auto in_run = [&](auto mask) HWY_ATTR {
                                    if constexpr (Partial) return hn::And(active, mask);
                                    else return mask;
                                };
                                // LoadN: MaskedLoad may fault past the tail
                                // on HWY_MEM_OPS_MIGHT_FAULT targets.
                                const auto load = [&](const Float* pointer) HWY_ATTR {
                                    if constexpr (Partial) return hn::LoadN(d, pointer, nactive);
                                    else return hn::LoadU(d, pointer);
                                };
                                const auto x2 = load(&mesh2.x[j]);
                                const auto y2 = load(&mesh2.y[j]);
                                const auto z2 = load(&mesh2.z[j]);
                                const auto weight2 = load(&mesh2.weight[j]);
                                auto dx = x2 - x1;
                                auto dy = y2 - y1;
                                auto dz = z2 - z1;

                                if constexpr (Periodic) {
                                    dx = WrapPeriodic(d, dx, hn::Set(d, boxsize[0]),
                                                      hn::Set(d, inv_boxsize[0]));
                                    dy = WrapPeriodic(d, dy, hn::Set(d, boxsize[1]),
                                                      hn::Set(d, inv_boxsize[1]));
                                    dz = WrapPeriodic(d, dz, hn::Set(d, boxsize[2]),
                                                      hn::Set(d, inv_boxsize[2]));
                                }

                                const auto s2 = dx * dx + dy * dy + dz * dz;

                                // Many vectors hold no pair in range, and the
                                // square roots and divisions below are the
                                // bulk of the work.
                                if (hn::AllFalse(d, in_run(hn::Le(s2, hn::Set(d, s2_max))))) return;

                                auto s = hn::Zero(d);
                                if constexpr (SBin::needs_s || NeedMu)
                                    s = hn::Sqrt(s2);

                                const auto sbinned = SBin::Index(d, s, s2, sbins);
                                auto in_bins = in_run(sbinned.in_bins);
                                auto ibin = sbinned.ibin;
                                auto in_bins_swapped = in_bins;
                                auto ibin_swapped = ibin;

                                // Declared unconditionally but written only
                                // for poles; the compiler elides it entirely
                                // otherwise. mu stays inside this block, which
                                // keeps the (s, mu) path fast.
                                HWY_ALIGN Float
                                    lane_mu[HWY_MAX_LANES_D(decltype(d))];
                                if constexpr (NeedMu) {
                                    hn::VFromD<decltype(d)> numerator;
                                    hn::VFromD<decltype(d)> denominator;
                                    if constexpr (LOS == LOS_Z) {
                                        numerator = dz;
                                        denominator = s;
                                    } else if constexpr (LOS == LOS_X) {
                                        numerator = dx;
                                        denominator = s;
                                    } else if constexpr (LOS == LOS_Y) {
                                        numerator = dy;
                                        denominator = s;
                                    } else if constexpr (LOS == LOS_FIRSTPOINT) {
                                        numerator = dx * sx1 + dy * sy1 + dz * sz1;
                                        denominator = s;
                                    } else if constexpr (LOS == LOS_ENDPOINT) {
                                        const auto sx2 =
                                            load(&mesh2.sx[j]);
                                        const auto sy2 =
                                            load(&mesh2.sy[j]);
                                        const auto sz2 =
                                            load(&mesh2.sz[j]);
                                        numerator = dx * sx2 + dy * sy2 + dz * sz2;
                                        denominator = s;
                                    } else {
                                        // LOS_MIDPOINT: los = p1 + p2, so
                                        // mu = (dr . los) / (|los| |dr|).
                                        const auto lx = x2 + x1;
                                        const auto ly = y2 + y1;
                                        const auto lz = z2 + z1;
                                        numerator = dx * lx + dy * ly + dz * lz;
                                        denominator = s * hn::Sqrt(lx * lx + ly * ly +
                                                           lz * lz);
                                    }
                                    // Coincident points (s2 == 0) take mu = 0,
                                    // matching the CUDA kernel; a zero
                                    // denominator with s > 0 stays out of range.
                                    const auto safe = hn::Gt(denominator, hn::Zero(d));
                                    auto mu = hn::IfThenElse(
                                        safe, numerator / hn::IfThenElse(
                                                        safe, denominator,
                                                        hn::Set(d, Float(1))),
                                        hn::Set(d, Float(-2)));
                                    mu = hn::IfThenElse(hn::Eq(s2, hn::Zero(d)),
                                                        hn::Zero(d), mu);

                                    if constexpr (NDim == 2) {
                                        if constexpr (Plain && SwapFlipsMu) {
                                            if (swap) {
                                                // mu is always linearly binned.
                                                const auto mubinned = BinLinear::Index(d, hn::Neg(mu), mu, mubins);
                                                in_bins_swapped = hn::And(in_bins, mubinned.in_bins);
                                                ibin_swapped = ibin * hn::Set(di, static_cast<Index>(
                                                                  mubins.nbins)) + mubinned.ibin;
                                            }
                                        }
                                        const auto mubinned = BinLinear::Index(d, mu, mu, mubins);
                                        in_bins = hn::And(in_bins, mubinned.in_bins);
                                        ibin = ibin * hn::Set(di, static_cast<
                                                            hn::TFromD<decltype(di)>>(
                                                            mubins.nbins)) +
                                              mubinned.ibin;
                                    }
                                    if constexpr (Poles) hn::Store(mu, d, lane_mu);
                                }

                                const auto pair_weight = weight1 * weight2;

                                if constexpr (Plain) {
                                    const auto append = [&](PairBuffer<Float, Index>& pairs, size_t& size,
                                                            auto mask, auto index, auto weight) HWY_ATTR {
                                        hn::CompressStore(index, IndexMask(d, mask), di, pairs.ibin + size);
                                        size += hn::CompressStore(weight, mask, d, pairs.weight + size);
                                    };
                                    if constexpr (Poles) {
                                        // (2 ell + 1) P_ell(mu) into the nells bins that
                                        // follow the separation bin; swapped, (-1)^ell as much.
                                        if (std::max(nforward, nswapped) + nells * lanes >
                                            PairBuffer<Float, Index>::capacity) flush();
                                        HWY_ALIGN Float legendre[(MAX_POLE + 1) * HWY_MAX_LANES_D(decltype(d))];
                                        SetLegendre(d, legendre, ellmin, ellmax, ellstep_legendre,
                                                    hn::Load(d, lane_mu));
                                        const auto first = ibin * hn::Set(di, static_cast<Index>(nells));
                                        for (size_t ill = 0; ill < nells; ++ill) {
                                            const int ell = ells[ill];
                                            const auto weight = pair_weight * hn::Set(d, static_cast<Float>(2 * ell + 1)) *
                                                                hn::Load(d, legendre + static_cast<size_t>(ell) * lanes);
                                            const auto index = first + hn::Set(di, static_cast<Index>(ill));
                                            append(forward, nforward, in_bins, index, weight);
                                            if (swap && !swap_in_forward)
                                                append(swapped, nswapped, in_bins, index, (ell % 2) ? hn::Neg(weight) : weight);
                                        }
                                    } else {
                                        append(forward, nforward, in_bins, ibin, pair_weight);
                                        if (NDim == 2 && swap) append(swapped, nswapped, in_bins_swapped, ibin_swapped, pair_weight);
                                        if (std::max(nforward, nswapped) >=
                                            PairBuffer<Float, Index>::capacity) flush();
                                    }
                                } else if constexpr (SC == ScatterKind::Scalar) {
                                    // Invalid lanes are steered to bin 0 with
                                    // zero weight, so the store loop needs no
                                    // unpredictable branch.
                                    HWY_ALIGN hn::TFromD<decltype(di)>
                                        lane_bin[HWY_MAX_LANES_D(decltype(di))];
                                    HWY_ALIGN Float
                                        lane_weight[HWY_MAX_LANES_D(decltype(d))];
                                    hn::Store(hn::IfThenElseZero(
                                                  IndexMask(d, in_bins), ibin),
                                              di, lane_bin);
                                    hn::Store(hn::IfThenElseZero(in_bins, pair_weight), d,
                                              lane_weight);
                                    // Surviving lanes take the shared
                                    // scalar per-pair weighting. Masked
                                    // lanes must be skipped by MASK, not
                                    // weight: a zero weight would still
                                    // subtract the negative product, and
                                    // a NaN projection poisons bin 0.
                                    HWY_ALIGN Float
                                        lane_mask[HWY_MAX_LANES_D(decltype(d))];
                                    hn::Store(hn::IfThenElseZero(
                                                  in_bins, hn::Set(d, Float(1))),
                                              d, lane_mask);
                                    HWY_ALIGN Float
                                        lane_s2[HWY_MAX_LANES_D(decltype(d))];
                                    if (select_s) hn::Store(s2, d, lane_s2);
                                    for (size_t ilane = 0; ilane < nactive; ++ilane) {
                                        if (lane_mask[ilane] == Float(0)) continue;
                                        const size_t i2 = j + ilane;
                                        if (select_s) {
                                            const double pair_s2 =
                                                static_cast<double>(lane_s2[ilane]);
                                            if (pair_s2 < select_s2_min ||
                                                pair_s2 > select_s2_max) continue;
                                        }
                                        if (select_theta) {
                                            const double costheta =
                                                double(sposition1[0]) * mesh2.sx[i2] +
                                                double(sposition1[1]) * mesh2.sy[i2] +
                                                double(sposition1[2]) * mesh2.sz[i2];
                                            if (costheta < args.costheta_min ||
                                                costheta > args.costheta_max) continue;
                                        }
                                        const size_t pair_bin =
                                            static_cast<size_t>(lane_bin[ilane]);
                                        double weight =
                                            static_cast<double>(lane_weight[ilane]);
                                        if (has_bitwise) {
                                            weight *= pairmath::pair_bitwise_weight(
                                                &mesh1.bitwise_weight[i * nbitwise],
                                                &mesh2.bitwise_weight[i2 * nbitwise],
                                                index_value_bitwise, index_value_bitwise, bitwise);
                                        }
                                        if (has_angular) {
                                            const double costheta[1] = {
                                                double(sposition1[0]) * mesh2.sx[i2] +
                                                double(sposition1[1]) * mesh2.sy[i2] +
                                                double(sposition1[2]) * mesh2.sz[i2]};
                                            weight *= pairmath::lookup_angular_weight<1>(
                                                costheta, angular);
                                        }
                                        if (has_negative) {
                                            weight -= static_cast<double>(mesh1.negative_weight[i]) *
                                                      static_cast<double>(mesh2.negative_weight[i2]);
                                        }
                                        // The spin channels, as add_weight2
                                        // weights them (cmath.h).
                                        double channels[3] = {weight, 0., 0.};
                                        size_t nchannels = 1;
                                        if (has_spin) {
                                            const Float sposition2[3] = {
                                                mesh2.sx[i2], mesh2.sy[i2],
                                                mesh2.sz[i2]};
                                            Float spin2[2] = {0, 0};
                                            if (with_spin2) {
                                                spin2[0] = mesh2.e1[i2];
                                                spin2[1] = mesh2.e2[i2];
                                            }
                                            nchannels = pairmath::set_spin_weights(
                                                weight, sposition1, sposition2,
                                                with_spin1 ? spin1 : nullptr, args.spin_order1,
                                                with_spin2 ? spin2 : nullptr, args.spin_order2,
                                                channels);
                                        }

                                        if constexpr (!Poles) {
                                            for (size_t ichannel = 0; ichannel < nchannels; ++ichannel)
                                                local[ichannel * nbins_total + pair_bin] += channels[ichannel];
                                        } else {
                                            // (2 ell + 1) P_ell(mu) into
                                            // the nells bins that follow pair_bin.
                                            const double pair_mu = lane_mu[ilane];
                                            double legendre[MAX_POLE + 1];
                                            pairmath::set_legendre(
                                                legendre, ellmin, ellmax,
                                                ellstep_legendre, pair_mu,
                                                pair_mu * pair_mu);
                                            for (size_t ill = 0; ill < nells; ++ill) {
                                                const int ell = ells[ill];
                                                const double factor =
                                                    (2 * ell + 1) * legendre[ell];
                                                const size_t pole_bin = pair_bin * nells + ill;
                                                for (size_t ichannel = 0; ichannel < nchannels; ++ichannel)
                                                    local[ichannel * nbins_total + pole_bin] +=
                                                        channels[ichannel] * factor;
                                            }
                                        }
                                    }
                                } else {
                                    const auto weight = hn::IfThenElseZero(in_bins, pair_weight);
                                    const auto lane_bin_value = IndexToValue(d, ibin);
                                    for (size_t ibin_geom = 0; ibin_geom < nbins_geom; ++ibin_geom) {
                                        const auto hit = hn::Eq(lane_bin_value, hn::Set(d, static_cast<Float>(ibin_geom)));
                                        auto sum = hn::Load(d, &lane_histogram[ibin_geom * lanes]);
                                        sum = sum + hn::IfThenElseZero(hit, weight);
                                        hn::Store(sum, d, &lane_histogram[ibin_geom * lanes]);
                                    }
                                }
                            };
                            size_t j = begin2;
                            for (; j + lanes <= end2; j += lanes) pairs_with(j, std::false_type());
                            if (j < end2) pairs_with(j, std::true_type());
                        }
                        if constexpr (Plain) flush();
                    }
                }
            }

            // Flush the replicated histogram once per primary cell: the values
            // accumulated there span one cell's pairs only, so Float precision
            // is ample before widening into the double accumulator.
            if constexpr (SC == ScatterKind::BinMajor) {
                for (size_t ibin = 0; ibin < nbins_geom; ++ibin) {
                    local[ibin] += static_cast<double>(
                        hn::ReduceSum(d, hn::Load(d, &lane_histogram[ibin * lanes])));
                    hn::Store(hn::Zero(d), d, &lane_histogram[ibin * lanes]);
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
                for (size_t ibin = static_cast<size_t>(block) * 4096; ibin < end; ++ibin) out[ibin] += other[ibin];
            }
        }
    }
}

// These turn the runtime configuration into template parameters; Highway's
// own dispatch picks the SIMD target outside them.

template <class Float, int NDim, bool Poles, class SBin, LOS_TYPE LOS,
          bool Periodic>
static void DispatchScatter(const Count2KernelArgs& args, const VectorMesh<Float>& mesh1,
                            const VectorMesh<Float>& mesh2, const BinSpec<Float>& sbins,
                            const BinSpec<Float>& mubins) {
    // Spin/bitwise/negative/angular accumulation is scalar per surviving lane,
    // so BinMajor's replicated histogram has nothing to offer; those requests
    // always take Scalar, with the per-lane tail compiled in (ScalarTail).
    // Multipoles with the plain weighting go through the pair buffer, nells
    // entries per pair; `if constexpr` keeps BinMajor out of the Poles build.
    const bool tail = args.spin1 || args.spin2 || (args.bitwise_weights1 && args.bitwise_weights2) ||
                      (args.negative_weights1 && args.negative_weights2) || args.angular_weight ||
                      args.select_s || args.select_theta;
    if constexpr (Poles) {
        if (tail) {
            Count2Impl<Float, NDim, true, SBin, LOS, Periodic, ScatterKind::Scalar,
                       true>(args, mesh1, mesh2, sbins, mubins);
        } else {
            Count2Impl<Float, NDim, true, SBin, LOS, Periodic, ScatterKind::Scalar,
                       false>(args, mesh1, mesh2, sbins, mubins);
        }
    } else {
        if (tail) {
            Count2Impl<Float, NDim, false, SBin, LOS, Periodic,
                       ScatterKind::Scalar, true>(args, mesh1, mesh2, sbins, mubins);
        } else if (args.config.scatter == ScatterKind::Scalar || args.nsplits) {
            Count2Impl<Float, NDim, false, SBin, LOS, Periodic,
                       ScatterKind::Scalar, false>(args, mesh1, mesh2, sbins, mubins);
        } else {
            Count2Impl<Float, NDim, false, SBin, LOS, Periodic,
                       ScatterKind::BinMajor, false>(args, mesh1, mesh2, sbins, mubins);
        }
    }
}

template <class Float, int NDim, bool Poles, class SBin, LOS_TYPE LOS>
static void DispatchPeriodic(const Count2KernelArgs& args, const VectorMesh<Float>& mesh1,
                             const VectorMesh<Float>& mesh2, const BinSpec<Float>& sbins,
                             const BinSpec<Float>& mubins) {
    if (args.mattrs.periodic) {
        DispatchScatter<Float, NDim, Poles, SBin, LOS, true>(args, mesh1, mesh2, sbins, mubins);
    } else {
        DispatchScatter<Float, NDim, Poles, SBin, LOS, false>(args, mesh1, mesh2, sbins, mubins);
    }
}

template <class Float, int NDim, bool Poles, class SBin>
static void DispatchLos(const Count2KernelArgs& args, const VectorMesh<Float>& mesh1,
                        const VectorMesh<Float>& mesh2, const BinSpec<Float>& sbins,
                        const BinSpec<Float>& mubins) {
    // Without a mu axis and without multipoles there is no mu at all, so
    // LOS_Z stands in for every LOS.
    constexpr bool need_mu = (NDim == 2) || Poles;
    if (!need_mu || args.config.los == LOS_Z) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_Z>(args, mesh1, mesh2, sbins, mubins);
    } else if (args.config.los == LOS_X) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_X>(args, mesh1, mesh2, sbins, mubins);
    } else if (args.config.los == LOS_Y) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_Y>(args, mesh1, mesh2, sbins, mubins);
    } else if (args.config.los == LOS_FIRSTPOINT) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_FIRSTPOINT>(args, mesh1, mesh2, sbins, mubins);
    } else if (args.config.los == LOS_ENDPOINT) {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_ENDPOINT>(args, mesh1, mesh2, sbins, mubins);
    } else {
        DispatchPeriodic<Float, NDim, Poles, SBin, LOS_MIDPOINT>(args, mesh1, mesh2, sbins, mubins);
    }
}

// The kernel for one precision, one shape and one s binning: each is compiled
// in a part of its own, so that the parts compile in parallel. Multipoles ride
// the s axis only ((s, pole)); count2 sends any other combination to the
// generic path, so Poles=true is never instantiated for NDim == 2.
template <class Float, int NDim, bool Poles, class SBin>
void Count2Entry(const Count2KernelArgs& args) {
    BinSpec<Float> sbins, mubins;
    sbins.set(args.sedges, args.nsbins, /*squared=*/true);
    if (args.config.sbin == BIN_LIN) {
        sbins.inv_step = static_cast<Float>(1.0 / (args.sedges[1] - args.sedges[0]));
    } else if (args.config.sbin == BIN_LOG) {
        // Half, because the policy feeds log(s^2) rather than log(s).
        sbins.inv_step =
            static_cast<Float>(0.5 / std::log(args.sedges[1] / args.sedges[0]));
        sbins.log_sq_lo = static_cast<Float>(std::log(args.sedges[0] * args.sedges[0]));
    }

    if (args.config.ndim == 2) {
        mubins.set(args.muedges, args.nmubins, /*squared=*/false);
        mubins.inv_step = static_cast<Float>(1.0 / (args.muedges[1] - args.muedges[0]));
    }

    // Every resolution gives the same counts, so which one ran is invisible
    // in the result and only this says so.
    log_message(LOG_LEVEL_DEBUG, "cpu kernel: mesh %zu x %zu x %zu.\n",
                args.mattrs.meshsize[0], args.mattrs.meshsize[1], args.mattrs.meshsize[2]);

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const bool needs_mu = (args.config.ndim == 2) || args.nells;
    const bool with_spos =
        (args.spin1 != nullptr) || (args.spin2 != nullptr) ||
        (args.angular_weight != nullptr) || args.select_theta ||
        (needs_mu && (args.config.los == LOS_FIRSTPOINT ||
                      args.config.los == LOS_ENDPOINT));
    const VectorMesh<Float> mesh1 = set_vector_mesh<Float>(
        args.positions1, args.weights1, args.nparticles1, args.mattrs, args.spin1, with_spos,
        args.bitwise_weights1, args.nbitwise, args.negative_weights1, args.split1, args.nsplits, args.nthreads);
    const VectorMesh<Float> mesh2 = set_vector_mesh<Float>(
        args.positions2, args.weights2, args.nparticles2, args.mattrs, args.spin2, with_spos,
        args.bitwise_weights2, args.nbitwise, args.negative_weights2, args.split2, args.nsplits, args.nthreads);
    const auto t1 = Clock::now();

    DispatchLos<Float, NDim, Poles, SBin>(args, mesh1, mesh2, sbins, mubins);

    if (args.timings) {
        using Sec = std::chrono::duration<double>;
        args.timings[0] = Sec(t1 - t0).count();
        args.timings[1] = Sec(Clock::now() - t1).count();
    }
}

// Internal: every part defines its own.
namespace {

void Count2Part(const Count2KernelArgs& args) {
    using Float = std::conditional_t<CUCOUNT_COUNT2_FLOAT32 != 0, float, double>;
    constexpr int kNDim = (CUCOUNT_COUNT2_SHAPE == 2) ? 2 : 1;
    constexpr bool kPoles = (CUCOUNT_COUNT2_SHAPE == 1);
    using SBin = std::conditional_t<CUCOUNT_COUNT2_SBIN == BIN_LIN, BinLinear,
                                    std::conditional_t<CUCOUNT_COUNT2_SBIN == BIN_LOG, BinLog, BinEdges>>;
    Count2Entry<Float, kNDim, kPoles, SBin>(args);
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

// Sweeps the candidates of primary i1 a vector at a time, and accumulates
// them into counts through flush_generic: see the generic path in cpu/include/count2.h.
void Count2GenericRow(const GenericPlan& plan, size_t i1, GenericScratch& scratch, double* counts) {
    const D d;
    const hn::RebindToSigned<D> di;
    const size_t lanes = hn::Lanes(d);
    const MeshAttrs& mattrs = plan.attrs->mattrs;
    const Count2PoleLayout& layout = plan.layout;
    const double* position1 = mesh_position(*plan.mesh1, i1);
    const double* sposition1 = mesh_sposition(*plan.mesh1, i1);
    const V x1 = hn::Set(d, position1[0]), y1 = hn::Set(d, position1[1]), z1 = hn::Set(d, position1[2]);
    const V sx1 = hn::Set(d, sposition1[0]), sy1 = hn::Set(d, sposition1[1]), sz1 = hn::Set(d, sposition1[2]);
    const V zero = hn::Zero(d), unset = hn::Set(d, -1000.);
    // The weight of the primary, as add_weight2 starts the product.
    const IndexValue& index_value1 = plan.mesh1->index_value;
    const V weight1 = hn::Set(d, index_value1.size_individual_weight ? mesh_value(*plan.mesh1, i1)[index_value1.start_individual_weight] : 1.);
    const V cull_s2 = hn::Set(d, plan.cull_s2);
    const V cull_costheta_min = hn::Set(d, plan.cull_costheta_min), cull_costheta_max = hn::Set(d, plan.cull_costheta_max);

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
                flush_generic(plan, i1, scratch, nbinned, nambiguous, counts);
                nbinned = nambiguous = 0;
            }
            const size_t nactive = std::min(lanes, range.second - j);
            const M valid = hn::FirstN(d, nactive);
            const auto index = hn::Iota(di, static_cast<int64_t>(j));
            M alive = valid, sure = valid;

            V x2 = zero, y2 = zero, z2 = zero, dx = zero, dy = zero, dz = zero, s2 = zero;
            if (plan.with_positions) {
                x2 = hn::LoadN(d, &plan.x[j], nactive);
                y2 = hn::LoadN(d, &plan.y[j], nactive);
                z2 = hn::LoadN(d, &plan.z[j], nactive);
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
                sx2 = hn::LoadN(d, &plan.sx[j], nactive);
                sy2 = hn::LoadN(d, &plan.sy[j], nactive);
                sz2 = hn::LoadN(d, &plan.sz[j], nactive);
                costheta = sx1 * sx2 + sy1 * sy2 + sz1 * sz2;
                alive = hn::AndNot(hn::Or(hn::Lt(costheta, cull_costheta_min), hn::Gt(costheta, cull_costheta_max)), alive);
                if (plan.select_theta) {
                    const V guard = hn::Set(d, plan.costheta_guard);
                    const V lower = hn::Set(d, plan.costheta_min), upper = hn::Set(d, plan.costheta_max);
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
                    const V weight = plan.weight2.empty() ? weight1 : weight1 * hn::LoadN(d, &plan.weight2[j], nactive);
                    hn::CompressStore(weight, binned, d, &scratch.weight[nbinned]);
                }
                if (plan.tail_s) hn::CompressStore(s, binned, d, &scratch.s[nbinned]);
                if (plan.tail_mu) hn::CompressStore(mu, binned, d, &scratch.mu[nbinned]);
                if (plan.tail_mu2) hn::CompressStore(mu2, binned, d, &scratch.mu2[nbinned]);
                nbinned += hn::CompressStore(index, hn::RebindMask(di, binned), di, &scratch.index[nbinned]);
            }
        }
    }
    if (nbinned || nambiguous) flush_generic(plan, i1, scratch, nbinned, nambiguous, counts);
}

// get_bessel(ell, k[ik] * s) for ik < nk, a vector of k at a time: the same
// series below BESSEL_XMIN and closed forms above, with Highway's sine and
// cosine. Beyond their valid range, a vector is left to get_bessel.
void SphericalBessels(int ell, double s, const double* k, size_t nk, double* out) {
    const D d;
    const size_t lanes = hn::Lanes(d);
    const V one = hn::Set(d, 1.);
    for (size_t ik = 0; ik < nk; ik += lanes) {
        const size_t nactive = std::min(lanes, nk - ik);
        const V x = hn::LoadN(d, k + ik, nactive) * hn::Set(d, s);
        if (!hn::AllTrue(d, hn::Le(hn::Abs(x), hn::Set(d, 39000.))) || (ell != 0 && ell != 2 && ell != 4)) {
            for (size_t i = 0; i < nactive; i++) out[ik + i] = pairmath::get_bessel(ell, k[ik + i] * s);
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
        hn::StoreN(hn::IfThenElse(hn::Lt(x, hn::Set(d, BESSEL_XMIN)), series, closed), d, out + ik, nactive);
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
        plan.weight2.resize(mesh2.total_nparticles);
        for (size_t j = 0; j < mesh2.total_nparticles; j++) plan.weight2[j] = mesh_value(mesh2, j)[index_value2.start_individual_weight];
    }
    if (layout.tail == Count2Tail::KPole) {
        const size_t ik_dim = layout.nbinned;
        plan.k.resize(layout.nk);
        for (size_t ik = 0; ik < plan.k.size(); ik++)
            plan.k[ik] = (battrs.asize[ik_dim] > 0) ? battrs.array[ik_dim][ik] : ik * battrs.step[ik_dim] + battrs.min[ik_dim];
    }

    // The binned axes, their guards, and the culls they allow.
    plan.cull_s2 = kInfinity;
    plan.cull_costheta_min = -kInfinity;
    plan.cull_costheta_max = kInfinity;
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
            plan.cull_costheta_min = std::max(plan.cull_costheta_min, std::cos(axis.max * DTORAD) - 1e-12);
            if (axis.min > 0.) plan.cull_costheta_max = std::min(plan.cull_costheta_max, std::cos(axis.min * DTORAD) + 1e-12);
        }
    }
    // rp^2 + pi^2 = s^2, to rounding.
    if (rp_max >= 0. && pi_max >= 0.)
        plan.cull_s2 = std::min(plan.cull_s2, (rp_max * rp_max + pi_max * pi_max) * (1. + kCullMargin));

    // The selections of is_selected_pair, intersected.
    const SelectionAttrs& sattrs = attrs.sattrs;
    plan.costheta_min = plan.s2_min = -kInfinity;
    plan.costheta_max = plan.s2_max = kInfinity;
    for (size_t i = 0; i < sattrs.ndim; i++) {
        if (sattrs.var[i] == VAR_THETA) {
            plan.select_theta = true;
            plan.costheta_min = std::max(plan.costheta_min, sattrs.smin[i]);
            plan.costheta_max = std::min(plan.costheta_max, sattrs.smax[i]);
        }
        if (sattrs.var[i] == VAR_S) {
            plan.select_s = true;
            plan.s2_min = std::max(plan.s2_min, sattrs.smin[i] * sattrs.smin[i]);
            plan.s2_max = std::min(plan.s2_max, sattrs.smax[i] * sattrs.smax[i]);
        }
    }
    plan.costheta_guard = 1e-14;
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

void flush_generic(const GenericPlan& plan, size_t i1, GenericScratch& scratch, size_t nbinned,
                   size_t nambiguous, double* counts) {
    const Mesh& mesh1 = *plan.mesh1;
    const Mesh& mesh2 = *plan.mesh2;
    const Count2Attrs& attrs = *plan.attrs;
    const double* position1 = mesh_position(mesh1, i1);
    const double* sposition1 = mesh_sposition(mesh1, i1);
    const double* value1 = mesh_value(mesh1, i1);

    for (size_t ipair = 0; ipair < nambiguous; ipair++) {
        const size_t i2 = static_cast<size_t>(scratch.ambiguous[ipair]);
        if (!is_selected_pair(sposition1, mesh_sposition(mesh2, i2), position1, mesh_position(mesh2, i2),
                              attrs.sattrs, attrs.mattrs))
            continue;
        pairmath::add_weight2(PlainAdd{counts}, Bessel{plan, scratch}, sposition1, mesh_sposition(mesh2, i2),
                              position1, mesh_position(mesh2, i2), value1, mesh_value(mesh2, i2),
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
        const size_t i2 = static_cast<size_t>(scratch.index[ipair]);
        pairmath::accumulate_pair(PlainAdd{counts}, Bessel{plan, scratch}, static_cast<size_t>(scratch.bin[ipair]),
                                  plan.tail_s ? scratch.s[ipair] : kDefault,
                                  plan.tail_mu ? scratch.mu[ipair] : kDefault,
                                  plan.tail_mu2 ? scratch.mu2[ipair] : kDefault,
                                  sposition1, mesh_sposition(mesh2, i2), value1, mesh_value(mesh2, i2),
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
    mesh1 = set_mesh(args.particles1, mattrs, args.nthreads);
    mesh2 = set_mesh(args.particles2, mattrs, args.nthreads);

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
            for (long i1 = 0; i1 < total1; i1++)
                HWY_DYNAMIC_DISPATCH(Count2GenericRow)(plan, static_cast<size_t>(i1), scratch, local.data());

#ifdef _OPENMP
#pragma omp critical
#endif
            for (size_t ibin = 0; ibin < csize; ibin++) args.out[ibin] += local[ibin];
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
    switch (args.config.sbin) {
        case BIN_LIN: count2_kernel_part<Float32, Shape, BIN_LIN>(args); break;
        case BIN_LOG: count2_kernel_part<Float32, Shape, BIN_LOG>(args); break;
        case BIN_CUSTOM: count2_kernel_part<Float32, Shape, BIN_CUSTOM>(args); break;
    }
}

// (s, pole) has ndim 1, as s alone.
template <bool Float32>
void count2_kernel_shape(const Count2KernelArgs& args) {
    if (args.config.ndim == 2) count2_kernel_sbin<Float32, 2>(args);
    else if (args.nells) count2_kernel_sbin<Float32, 1>(args);
    else count2_kernel_sbin<Float32, 0>(args);
}

}  // namespace

void count2_kernel(const Count2KernelArgs& args) {
    if (args.config.float32) count2_kernel_shape<true>(args);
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
    const Particles &particles1 = args.particles1, &particles2 = args.particles2;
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
    if (spattrs.nsplits || particles1.index_value.size_split || particles2.index_value.size_split) {
        // Jackknife splits choose the histogram of a pair, which the kernel
        // does for the w1 * w2 weighting, without selections or multipoles.
        const IndexValue &index_value1 = particles1.index_value, &index_value2 = particles2.index_value;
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

    Count2KernelArgs kernel_args;
    kernel_args.positions1 = particles1.positions;
    kernel_args.nparticles1 = particles1.size;
    kernel_args.positions2 = particles2.positions;
    kernel_args.nparticles2 = particles2.size;

    Columns columns1(particles1), columns2(particles2);
    kernel_args.weights1 = columns1.weight.empty() ? nullptr : columns1.weight.data();
    kernel_args.weights2 = columns2.weight.empty() ? nullptr : columns2.weight.data();
    if (!columns1.spin.empty()) {
        kernel_args.spin1 = columns1.spin.data();
        kernel_args.spin_order1 = static_cast<int>(wattrs.spin[0]);
    }
    if (!columns2.spin.empty()) {
        kernel_args.spin2 = columns2.spin.data();
        kernel_args.spin_order2 = static_cast<int>(wattrs.spin[1]);
    }
    if (!columns1.bitwise_weight.empty() && !columns2.bitwise_weight.empty()) {
        kernel_args.bitwise_weights1 = columns1.bitwise_weight.data();
        kernel_args.bitwise_weights2 = columns2.bitwise_weight.data();
        kernel_args.nbitwise = particles1.index_value.size_bitwise_weight;
        kernel_args.bitwise_default = wattrs.bitwise.default_value;
        kernel_args.bitwise_nrealizations = wattrs.bitwise.nrealizations;
        kernel_args.bitwise_noffset = wattrs.bitwise.noffset;
        kernel_args.bitwise_p_nbits = wattrs.bitwise.p_nbits;
        // Points into arrays the caller keeps alive for the call.
        kernel_args.bitwise_p_correction = wattrs.bitwise.p_correction_nbits;
    }
    if (!columns1.negative_weight.empty() && !columns2.negative_weight.empty()) {
        kernel_args.negative_weights1 = columns1.negative_weight.data();
        kernel_args.negative_weights2 = columns2.negative_weight.data();
    }
    for (size_t i = 0; i < sattrs.ndim; i++) {
        // smin and smax are already the comparison bounds: s for VAR_S, and
        // cos(theta) (max and min swapped) for VAR_THETA, per SelectionAttrs::data.
        if (sattrs.var[i] == VAR_S) {
            kernel_args.select_s = true;
            kernel_args.select_s_min = sattrs.smin[i];
            kernel_args.select_s_max = sattrs.smax[i];
        } else {
            kernel_args.select_theta = true;
            kernel_args.costheta_min = sattrs.smin[i];
            kernel_args.costheta_max = sattrs.smax[i];
        }
    }
    if (wattrs.angular.size) {
        // 1D only (validate_count2); the axes are already ascending cos(theta).
        kernel_args.angular_sep = wattrs.angular.sep[0];
        kernel_args.angular_weight = wattrs.angular.weight;
        kernel_args.angular_shape = wattrs.angular.shape[0];
        kernel_args.angular_bin = static_cast<int>(wattrs.angular.bin[0]);
        kernel_args.angular_sep_is_edges = wattrs.angular.sep_is_edges[0];
    }

    kernel_args.sedges = battrs.array[0];
    kernel_args.nsbins = battrs.shape[0];
    if (with_mu) {
        kernel_args.muedges = battrs.array[1];
        kernel_args.nmubins = battrs.shape[1];
    }
    // Multipoles: the array holds the ell values (not edges), and they are the
    // fastest output axis. ells_even picks set_legendre's even-only closed
    // forms; anything else takes the full recursion, as on the GPU.
    std::vector<int> ells;
    if (with_poles) {
        for (size_t ill = 0; ill < battrs.shape[1]; ill++)
            ells.push_back(static_cast<int>(battrs.array[1][ill]));
        kernel_args.ells = ells.data();
        kernel_args.nells = ells.size();
        kernel_args.ells_even = true;
        for (int ell : ells) if (ell % 2) kernel_args.ells_even = false;
    }

    // The s-bin policy from the shared classification: data() marks BIN_LIN
    // via is_linear, but flags BIN_LOG only above 1000 bins; smaller grids are
    // re-checked here so that they keep the log fast path.
    if (battrs.bin[0] == BIN_LIN) {
        kernel_args.config.sbin = BIN_LIN;
    } else if (battrs.bin[0] == BIN_LOG || (battrs.asize[0] > 2 && is_log(battrs.array[0], battrs.asize[0]))) {
        kernel_args.config.sbin = BIN_LOG;
    } else {
        kernel_args.config.sbin = BIN_CUSTOM;
    }

    kernel_args.config.ndim = with_mu ? 2 : 1;
    if (with_mu || with_poles) kernel_args.config.los = battrs.los[1];
    if (spattrs.nsplits) {
        kernel_args.split1 = columns1.split.data();
        kernel_args.split2 = columns2.split.data();
        kernel_args.nsplits = spattrs.nsplits;
    }
    kernel_args.symmetric = tuning.symmetric;
    kernel_args.config.float32 = tuning.float32;
    kernel_args.config.scatter = tuning.scatter;
    kernel_args.nthreads = args.nthreads;

    // The mesh of the CUDA backend, so meshsize= and refine= mean the same
    // thing on both backends.
    kernel_args.mattrs = mattrs;

    kernel_args.out = args.out;
    kernel_args.timings = args.timings;
    count2_kernel(kernel_args);
}

#endif  // CUCOUNT_COUNT2_PART

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
