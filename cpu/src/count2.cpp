// The CPU pair counts: see cpu/include/count2.h, as cuda/src/count2.cu.
//
// Compiled in two roles (cpu/CMakeLists.txt). With CUCOUNT_COUNT2_PART, a part
// of the Highway kernel: Count2Part for one precision, one shape and one s (or rp)
// binning, which CUCOUNT_COUNT2_FLOAT32 (0 or 1), CUCOUNT_COUNT2_SHAPE (0: s,
// 1: (s, pole), 2: (s, mu), 3: (rp, pi)) and CUCOUNT_COUNT2_SBIN (BIN_LIN, BIN_LOG or
// BIN_CUSTOM) set. The kernel is instantiated for every combination of the
// other choices (line of sight, periodic box, scatter) and every SIMD target,
// thousands of functions in all: in parts, they compile in parallel. Without,
// the rest: the generic path, the choice of a part, and count2, the dispatch
// between the two paths and the lowering of the shared attrs to the kernel's
// flattened arguments.
//
// The generic path walks the same cells as the CUDA backend
// (include/mesh_math.h), and leaves the pairs near the edge of a bin to the shared
// include/weight2.h. The sweep of a primary's candidates (Count2GenericRow)
// computes s, mu, rp, pi and cos(theta) bit for bit as add_weight2 does: that
// role is compiled with -ffp-contract=off, so that neither fuses a multiply and
// an add the other does not.
//
// Multi-ISA translation unit: foreach_target.h re-includes this file once per
// SIMD target, and HWY_DYNAMIC_DISPATCH picks the best target the machine
// supports.

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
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

// Bins along squared edges: a comparison ladder up to kMaxLadder bins, beyond
// which the cells of the edges are faster.
struct BinEdges {
    static constexpr bool needs_s = false;

    template <class D, class Float>
    static HWY_INLINE Binned<D> Index(D d, hn::VFromD<D> /*s*/, hn::VFromD<D> s2,
                           const BinSpec<Float>& bins) {
        if (bins.nbins <= BinSpec<Float>::kMaxLadder) return Ladder(d, s2, bins, bins.sq.data(), bins.sq_lo, bins.sq_hi);
        const hn::RebindToSigned<D> di;
        auto bin = hn::GatherIndex(di, bins.cells.npassed.data(), GetEdgeCell(d, bins.cells, s2));
        // A true lane is all ones, -1 as an integer.
        for (size_t iedge = 0; iedge < bins.cells.ncompared; ++iedge)
            bin = bin - hn::BitCast(di, hn::VecFromMask(d, hn::Ge(s2, hn::GatherIndex(d, bins.sq.data() + 1, bin))));
        const auto in_bins = hn::And(hn::Ge(s2, hn::Set(d, bins.sq_lo)), hn::Lt(s2, hn::Set(d, bins.sq_hi)));
        return {ClampIndex(d, hn::ConvertTo(d, bin), bins.last), in_bins};
    }

    // The bins of value between lo and hi, edges being those of bins. From the last edge, a few at a time,
    // to the first ones that every value has passed: most pairs are in the last bins, and the pairs of a
    // vector, neighbours of each other, at similar separations.
    template <class D, class Float>
    static HWY_INLINE Binned<D> Ladder(D d, hn::VFromD<D> value, const BinSpec<Float>& bins, const Float* edges, Float lo, Float hi) {
        const auto one = hn::Set(d, Float(1));
        auto count = hn::Set(d, bins.last);
        for (size_t iedge = static_cast<size_t>(bins.last); iedge > 0;) {
            auto below = hn::MaskFalse(d);
            for (const size_t stop = (iedge > 4) ? iedge - 4 : 0; iedge > stop; --iedge) {
                below = hn::Lt(value, hn::Set(d, edges[iedge]));
                count = count - hn::IfThenElseZero(below, one);
            }
            if (hn::AllFalse(d, below)) break;
        }
        const auto in_bins = hn::And(hn::Ge(value, hn::Set(d, lo)), hn::Lt(value, hn::Set(d, hi)));
        return {ClampIndex(d, count, bins.last), in_bins};
    }
};

// Pairs in range, waiting to be added to the histograms, with one weight per
// channel. The geometry is vectorised and the histograms are not: packing the
// pairs in between takes the out-of-range lanes (more than half of them) out of
// the scalar loop. The number of pairs is kept by the kernel, in a register: a
// member would be reloaded after every store into the buffer, which might have
// changed it.
template <class Float, class Index, size_t NChannels>
struct PairBuffer {
    static constexpr size_t capacity = 2048 / NChannels;
    // Neighbouring pairs, often in the same bin, are added to different copies of small
    // histograms: an addition does not wait for the previous one.
    static constexpr size_t ncopies = 4;
    static constexpr size_t size_channel = capacity + HWY_MAX_LANES_D(hn::ScalableTag<Float>) + ncopies;
    HWY_ALIGN Index ibin[size_channel];
    HWY_ALIGN Float weight[NChannels * size_channel];

    // Adds the pairs to the copies of the histograms, whose bins hold the NChannels channels.
    void add_to(double* const (&histograms)[ncopies], size_t size) {
        // The pairs are added ncopies at a time, those past size with a weight of zero.
        for (size_t ipair = size; ipair % ncopies; ++ipair) {
            ibin[ipair] = 0;
            for (size_t ichannel = 0; ichannel < NChannels; ++ichannel) weight[ichannel * size_channel + ipair] = 0;
        }
        if constexpr (NChannels == 1) {
            for (size_t ipair = 0; ipair < size; ipair += ncopies)
                for (size_t icopy = 0; icopy < ncopies; ++icopy)
                    histograms[icopy][static_cast<size_t>(ibin[ipair + icopy])] += static_cast<double>(weight[ipair + icopy]);
        } else {
            static_assert(NChannels == 4);
            const hn::CappedTag<double, NChannels> d;
            const hn::Rebind<Float, decltype(d)> dweight;
            const size_t lanes = hn::Lanes(d);
            HWY_ALIGN Float interleaved[NChannels * HWY_MAX_LANES_D(decltype(d))];
            for (size_t ipair = 0; ipair < size; ipair += lanes) {
                const Float* first = weight + ipair;
                hn::StoreInterleaved4(hn::LoadU(dweight, first), hn::LoadU(dweight, first + size_channel), hn::LoadU(dweight, first + 2 * size_channel),
                                      hn::LoadU(dweight, first + 3 * size_channel), dweight, interleaved);
                for (size_t lane = 0; lane < lanes; ++lane) {
                    double* bin = histograms[(ipair + lane) % ncopies] + NChannels * static_cast<size_t>(ibin[ipair + lane]);
                    for (size_t ichannel = 0; ichannel < NChannels; ichannel += lanes) {
                        const auto weights = hn::Load(dweight, interleaved + NChannels * lane + ichannel);
                        if constexpr (std::is_same_v<Float, double>) hn::Store(hn::Load(d, bin + ichannel) + weights, d, bin + ichannel);
                        else hn::Store(hn::Load(d, bin + ichannel) + hn::PromoteTo(d, weights), d, bin + ichannel);
                    }
                }
            }
        }
    }
};

// How a pair is weighted, at compile time, so that each kind leaves nothing of the
// others in the inner loop. Product: w1 * w2. Factors: with any of the
// selections, bitwise, angular and negative weights. Spin: the same, then the
// spin projections, one weight per channel. All are computed in vectors.
enum class PairWeighting { Product, Factors, Spin };

// With RpPi, the two axes are rp and pi in place of s and mu. With LOS_NONE, the
// line of sight is that of args, chosen for each vector of pairs.
template <class Float, int NDim, bool Poles, bool RpPi, class SBin, LOS_TYPE LOS,
          bool Periodic, ScatterKind SC, PairWeighting Weighting>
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

    // The pairs go through the pair buffer, which serves the splits and the
    // pairs counted in both orders.
    constexpr bool Buffered = (SC == ScatterKind::Scalar);
    // Swapping the two particles turns mu into -mu, and pi into -pi, exactly, for these lines of
    // sight; the others point to one particle of the pair.
    const LOS_TYPE los = (LOS == LOS_NONE) ? args.config.los : LOS;
    const bool axis_los = (los == LOS_X) || (los == LOS_Y) || (los == LOS_Z);
    const bool swap_flips_mu = axis_los || (los == LOS_MIDPOINT);
    // The projections of two spins of the same order are exchanged, up to a sign that their product does not see.
    const bool swap_exchanges_spins = Weighting != PairWeighting::Spin || (args.spin1 && args.spin2 && args.spin_order1 == args.spin_order2);
    bool symmetric = Buffered && swap_flips_mu && swap_exchanges_spins && args.symmetric;
    const size_t nsplits = Buffered ? args.nsplits : 0;
    const size_t nhistograms = nsplits ? (args.split_matrix ? nsplits : 3) * nsplits : 1;

    // mu is needed for the mu axis and for the multipoles alike.
    constexpr bool NeedMu = ((NDim == 2) && !RpPi) || Poles;

    // The channels of the weights in a bin; with spin, one is not used when a single side has one.
    constexpr size_t NChannels = (Weighting == PairWeighting::Spin) ? MAX_NWEIGHT : 1;
    static_assert(MAX_NWEIGHT == 4);
    using Vector = hn::VFromD<decltype(d)>;

    // The factors of the pair weight, in the order of get_pair_weight
    // (include/weight2.h): bitwise, angular, then minus the negative weights.
    // Bitwise and negative weights apply only when both sides carry them.
    [[maybe_unused]] const bool has_bitwise = !mesh1.bitwise_weight.empty() && !mesh2.bitwise_weight.empty();
    [[maybe_unused]] const bool has_negative = !mesh1.negative_weight.empty() && !mesh2.negative_weight.empty();
    [[maybe_unused]] const bool has_angular = args.angular_weight && args.angular_shape + args.angular_sep_is_edges >= 2;
    [[maybe_unused]] const bool with_costheta = has_angular || args.select_theta;
    const Float costheta_min = static_cast<Float>(args.costheta_min - kCosThetaOrigin<Float>);
    const Float costheta_max = static_cast<Float>(args.costheta_max - kCosThetaOrigin<Float>);
    const Float select_s2_min = static_cast<Float>(args.select_s_min * args.select_s_min);
    const Float select_s2_max = static_cast<Float>(args.select_s_max * args.select_s_max);
    BitwiseTable<Float> bitwise;
    AngularTable<Float> angular;
    if constexpr (Weighting != PairWeighting::Product) {
        if (has_bitwise) {
            bitwise.set(args.nbitwise, args.bitwise_default, args.bitwise_nrealizations, args.bitwise_noffset,
                        args.bitwise_p_nbits, args.bitwise_p_correction);
            symmetric = symmetric && bitwise.symmetric;
        }
        if (has_angular) angular.set(args.angular_sep, args.angular_weight, args.angular_shape, args.angular_sep_is_edges);
    }

    const MeshAttrs& mattrs = args.mattrs;
    double* out = args.out;
    const int nthreads = args.nthreads;

    const Float boxsize[3] = {static_cast<Float>(mattrs.boxsize[0]),
                         static_cast<Float>(mattrs.boxsize[1]),
                         static_cast<Float>(mattrs.boxsize[2])};

    // Pairs further apart than this are in no bin, or not selected; the margin
    // is for the rounding of the separation in the kernel.
    const double pi_max = RpPi ? std::max(std::fabs(static_cast<double>(mubins.lo)), std::fabs(static_cast<double>(mubins.hi))) : 0.;
    const double sbins_max = std::sqrt(static_cast<double>(sbins.hi) * sbins.hi + pi_max * pi_max);
    const double smax = args.select_s ? std::min<double>(sbins_max, args.select_s_max) : sbins_max;
    const Float s2_max = static_cast<Float>(smax * smax * (1. + 1e-5));
    [[maybe_unused]] const Float rp2_max = static_cast<Float>(static_cast<double>(sbins.hi) * sbins.hi * (1. + 1e-5));
    [[maybe_unused]] const Float pi2_max = static_cast<Float>(pi_max * pi_max * (1. + 1e-5));

    // Whether no pair of two boxes can be in a bin.
    const auto out_of_reach = [&](const Float lo1[3], const Float hi1[3], const Float lo2[3], const Float hi2[3]) {
        if (RpPi && axis_los) {
            Float gaps2[3];
            for (int axis = 0; axis < 3; ++axis) {
                const Float gap = min_axis_separation(lo1, hi1, lo2, hi2, Periodic, boxsize, axis);
                gaps2[axis] = gap * gap;
            }
            const Float parallel2 = gaps2[(los == LOS_X) ? 0 : (los == LOS_Y) ? 1 : 2];
            return parallel2 > pi2_max || gaps2[0] + gaps2[1] + gaps2[2] - parallel2 > rp2_max;
        } else {
            return min_squared_separation(lo1, hi1, lo2, hi2, Periodic, boxsize) > s2_max;
        }
    };

    // The cells that hold particles, few of those of an angular mesh when the catalogue covers a patch of the sky.
    std::vector<size_t> cells1;
    for (size_t icell = 0; icell < mesh_ncells(mattrs); ++icell)
        if (mesh1.start[icell] < mesh1.start[icell + 1]) cells1.push_back(icell);

    // The counts of a thread, over (copy, histogram, bin, channel).
    using Index = hn::TFromD<decltype(di)>;
    using Pairs = PairBuffer<Float, Index, NChannels>;
    const size_t local_nbins = nhistograms * nbins_total;
    const size_t ncopies = (NChannels * local_nbins <= 1024) ? Pairs::ncopies : 1;
    const size_t local_size = ncopies * local_nbins * NChannels;
    std::vector<double*> locals(nthreads, nullptr);

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        const hwy::AlignedFreeUniquePtr<double[]> local = hwy::AllocateAligned<double>(local_size);
        std::fill(local.get(), local.get() + local_size, 0.);
#ifdef _OPENMP
        locals[omp_get_thread_num()] = local.get();
#else
        locals[0] = local.get();
#endif
        double* copies[Pairs::ncopies];
        for (size_t icopy = 0; icopy < Pairs::ncopies; ++icopy) copies[icopy] = local.get() + (icopy % ncopies) * local_nbins * NChannels;
        // The pairs, and the same swapped: one buffer for both is slower.
        Pairs forward, swapped;
        size_t nforward = 0, nswapped = 0;
        // Adds pairs to a buffer, given their bins over all histograms.
        [[maybe_unused]] const auto append = [&](Pairs& pairs, size_t& npairs, auto mask, auto index, const Vector (&weights)[NChannels]) HWY_ATTR {
            for (size_t ichannel = 0; ichannel < NChannels; ++ichannel)
                hn::CompressStore(weights[ichannel], mask, d, pairs.weight + ichannel * Pairs::size_channel + npairs);
            npairs += hn::CompressStore(index, IndexMask(d, mask), di, pairs.ibin + npairs);
            if (npairs >= Pairs::capacity) {
                pairs.add_to(copies, npairs);
                npairs = 0;
            }
        };
        // Adds pairs, given their bins in one histogram, to the histograms of
        // their labels: that of the two labels with split_matrix; else that
        // of the split they share, or those of (first particle in split1) and
        // (second particle in split2).
        [[maybe_unused]] const auto append_splits = [&](Pairs& pairs, size_t& npairs, auto mask, auto index, const Vector (&weights)[NChannels],
                                                        auto split1, auto split2) HWY_ATTR {
            const auto size = hn::Set(di, static_cast<Index>(nbins_total));
            if (args.split_matrix) {
                append(pairs, npairs, mask, index + (split1 * hn::Set(di, static_cast<Index>(nsplits)) + split2) * size, weights);
            } else {
                const auto same = hn::Eq(split1, split2);
                const auto first = hn::IfThenElse(same, split1, split1 + hn::Set(di, static_cast<Index>(nsplits)));
                append(pairs, npairs, mask, index + first * size, weights);
                // Most pairs share their split when the splits are regions of the sky.
                const auto across = hn::AndNot(hn::RebindMask(d, same), mask);
                if (!hn::AllFalse(d, across))
                    append(pairs, npairs, across, index + (split2 + hn::Set(di, static_cast<Index>(2 * nsplits))) * size, weights);
            }
        };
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
#pragma omp for schedule(dynamic, 1) nowait
#endif
        for (long index1 = 0; index1 < static_cast<long>(cells1.size()); ++index1) {
            const size_t icell1 = cells1[index1];
            // The cells that can hold a neighbour of a particle of icell1, those of the
            // other CPU paths and of the CUDA kernels.
            const CellWindow window = get_cell_window(mattrs, icell1);

            for (size_t irun1 = mesh1.start[icell1]; irun1 < mesh1.start[icell1 + 1]; ++irun1) {
                const auto& run1 = mesh1.runs[irun1];
                for (int iwindow = 0; iwindow < window.ncells; ++iwindow) {
                    const size_t icell2 = get_window_cell(mattrs, window, iwindow);
                    // Pairs of cells visited from one side only, and
                    // counted in both orders; within a cell, each pair is
                    // visited in both orders.
                    if (symmetric && icell2 < icell1) continue;
                    const bool swap = symmetric && icell2 != icell1;

                    for (size_t irun2 = mesh2.start[icell2]; irun2 < mesh2.start[icell2 + 1]; ++irun2) {
                        const auto& run2 = mesh2.runs[irun2];
                        if (out_of_reach(run1.lo, run1.hi, run2.lo, run2.hi)) continue;
                        const size_t begin2 = run2.begin, end2 = run2.end;

                        for (size_t i = run1.begin; i < run1.end; ++i) {
                            const Float position1[3] = {mesh1.x[i], mesh1.y[i], mesh1.z[i]};
                            if (out_of_reach(position1, position1, run2.lo, run2.hi)) continue;
                            const auto x1 = hn::Set(d, mesh1.x[i]);
                            const auto y1 = hn::Set(d, mesh1.y[i]);
                            const auto z1 = hn::Set(d, mesh1.z[i]);
                            const auto weight1 = hn::Set(d, mesh1.weight[i]);

                            // Particle 1's unit-sphere position, for
                            // LOS_FIRSTPOINT and cos(theta), is constant
                            // across the j vector.
                            auto sx1 = hn::Zero(d), sy1 = hn::Zero(d),
                                 sz1 = hn::Zero(d);
                            if (los == LOS_FIRSTPOINT || with_costheta) {
                                sx1 = hn::Set(d, mesh1.sx[i]);
                                sy1 = hn::Set(d, mesh1.sy[i]);
                                sz1 = hn::Set(d, mesh1.sz[i]);
                            }

                            [[maybe_unused]] const auto spins1 = SetSpin(d, mesh1, i, args.spin_order1);

                            // The pairs of particle i with the vector of particles
                            // from j: the full vectors of the run, then the partial
                            // last one, which alone needs a mask. Inlined by force: a
                            // call per vector would cost as much as the pairs.
                            const auto pairs_with = [&](size_t j, auto partial) HWY_ATTR __attribute__((always_inline)) {
                                constexpr bool Partial = decltype(partial)::value;
                                const size_t nactive = Partial ? end2 - j : lanes;
                                const auto active = hn::FirstN(d, nactive);
                                const auto in_run = [&](auto mask) HWY_ATTR {
                                    if constexpr (Partial) return hn::And(active, mask);
                                    else return mask;
                                };
                                const auto load = [&](const Float* pointer) HWY_ATTR { return LoadActive<Partial>(d, pointer, nactive); };
                                // The labels of the pairs, with splits only.
                                [[maybe_unused]] auto split1 = hn::Zero(di), split2 = hn::Zero(di);
                                if (nsplits) {
                                    split1 = hn::Set(di, mesh1.split[i]);
                                    split2 = LoadActive<Partial>(di, &mesh2.split[j], nactive);
                                }
                                const auto x2 = load(&mesh2.x[j]);
                                const auto y2 = load(&mesh2.y[j]);
                                const auto z2 = load(&mesh2.z[j]);
                                const auto weight2 = load(&mesh2.weight[j]);
                                auto dx = x2 - x1;
                                auto dy = y2 - y1;
                                auto dz = z2 - z1;

                                if constexpr (Periodic) {
                                    dx = NearestImage(d, dx, boxsize[0]);
                                    dy = NearestImage(d, dy, boxsize[1]);
                                    dz = NearestImage(d, dz, boxsize[2]);
                                }

                                const auto s2 = dx * dx + dy * dy + dz * dz;

                                // The variable of the first axis, squared: s, or rp.
                                auto first2 = s2;
                                auto pi = hn::Zero(d);
                                if constexpr (RpPi) {
                                    if (los == LOS_Z) {
                                        pi = dz;
                                        first2 = dx * dx + dy * dy;
                                    } else if (los == LOS_X) {
                                        pi = dx;
                                        first2 = dy * dy + dz * dz;
                                    } else if (los == LOS_Y) {
                                        pi = dy;
                                        first2 = dx * dx + dz * dz;
                                    } else {
                                        if (los == LOS_FIRSTPOINT) {
                                            pi = dx * sx1 + dy * sy1 + dz * sz1;
                                        } else if (los == LOS_ENDPOINT) {
                                            pi = dx * load(&mesh2.sx[j]) + dy * load(&mesh2.sy[j]) + dz * load(&mesh2.sz[j]);
                                        } else {
                                            const auto lx = x2 + x1, ly = y2 + y1, lz = z2 + z1;
                                            const auto los2 = lx * lx + ly * ly + lz * lz;
                                            const auto safe = hn::Gt(los2, hn::Zero(d));
                                            pi = hn::IfThenElseZero(safe, (dx * lx + dy * ly + dz * lz) /
                                                                              hn::Sqrt(hn::IfThenElse(safe, los2, hn::Set(d, Float(1)))));
                                        }
                                        first2 = hn::Max(s2 - pi * pi, hn::Zero(d));
                                    }
                                }

                                // Many vectors hold no pair in range, and the
                                // square roots and divisions below are the
                                // bulk of the work.
                                if constexpr (RpPi) {
                                    if (hn::AllFalse(d, in_run(hn::And(hn::Le(first2, hn::Set(d, rp2_max)),
                                                                       hn::Le(pi * pi, hn::Set(d, pi2_max)))))) return;
                                } else {
                                    if (hn::AllFalse(d, in_run(hn::Le(s2, hn::Set(d, s2_max))))) return;
                                }

                                auto s = hn::Zero(d);
                                if constexpr (SBin::needs_s || NeedMu)
                                    s = hn::Sqrt(first2);

                                const auto sbinned = SBin::Index(d, s, first2, sbins);
                                auto in_bins = in_run(sbinned.in_bins);
                                auto ibin = sbinned.ibin;

                                // cos(theta) - kCosThetaOrigin, and the selections.
                                [[maybe_unused]] auto costheta = hn::Zero(d);
                                if constexpr (Weighting != PairWeighting::Product) {
                                    if (with_costheta) {
                                        const auto sx2 = load(&mesh2.sx[j]), sy2 = load(&mesh2.sy[j]), sz2 = load(&mesh2.sz[j]);
                                        if constexpr (kCosThetaOrigin<Float> == 0.) {
                                            // A particle with itself is at theta = 0, whatever the rounding.
                                            costheta = hn::Min(sx1 * sx2 + sy1 * sy2 + sz1 * sz2, hn::Set(d, Float(1)));
                                        } else {
                                            const auto dsx = sx2 - sx1, dsy = sy2 - sy1, dsz = sz2 - sz1;
                                            costheta = hn::Set(d, Float(-0.5)) * (dsx * dsx + dsy * dsy + dsz * dsz);
                                        }
                                    }
                                    if (args.select_theta)
                                        in_bins = hn::And(in_bins, hn::And(hn::Ge(costheta, hn::Set(d, costheta_min)),
                                                                           hn::Le(costheta, hn::Set(d, costheta_max))));
                                    if (args.select_s)
                                        in_bins = hn::And(in_bins, hn::And(hn::Ge(s2, hn::Set(d, select_s2_min)),
                                                                           hn::Le(s2, hn::Set(d, select_s2_max))));
                                }
                                auto in_bins_swapped = in_bins;
                                auto ibin_swapped = ibin;

                                // Adds the second axis, mu or pi, linearly binned or along its edges.
                                const auto index_second = [&](auto value) HWY_ATTR {
                                    if (HWY_UNLIKELY(!mubins.edges.empty())) return BinEdges::Ladder(d, value, mubins, mubins.edges.data(), mubins.lo, mubins.hi);
                                    return BinLinear::Index(d, value, value, mubins);
                                };
                                const auto bin_second = [&](auto value) HWY_ATTR {
                                    if (swap_flips_mu && swap) {
                                        const auto binned = index_second(hn::Neg(value));
                                        in_bins_swapped = hn::And(in_bins, binned.in_bins);
                                        ibin_swapped = ibin * hn::Set(di, static_cast<Index>(mubins.nbins)) + binned.ibin;
                                    }
                                    const auto binned = index_second(value);
                                    in_bins = hn::And(in_bins, binned.in_bins);
                                    ibin = ibin * hn::Set(di, static_cast<Index>(mubins.nbins)) + binned.ibin;
                                };
                                if constexpr (RpPi) bin_second(pi);

                                // Declared unconditionally but written only
                                // for poles; the compiler elides it entirely
                                // otherwise. mu stays inside this block, which
                                // keeps the (s, mu) path fast.
                                HWY_ALIGN Float
                                    lane_mu[HWY_MAX_LANES_D(decltype(d))];
                                if constexpr (NeedMu) {
                                    hn::VFromD<decltype(d)> numerator;
                                    hn::VFromD<decltype(d)> denominator;
                                    if (los == LOS_Z) {
                                        numerator = dz;
                                        denominator = s;
                                    } else if (los == LOS_X) {
                                        numerator = dx;
                                        denominator = s;
                                    } else if (los == LOS_Y) {
                                        numerator = dy;
                                        denominator = s;
                                    } else if (los == LOS_FIRSTPOINT) {
                                        numerator = dx * sx1 + dy * sy1 + dz * sz1;
                                        denominator = s;
                                    } else if (los == LOS_ENDPOINT) {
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

                                    if constexpr (NDim == 2) bin_second(mu);
                                    if constexpr (Poles) hn::Store(mu, d, lane_mu);
                                }

                                auto pair_weight = weight1 * weight2;
                                if constexpr (Weighting != PairWeighting::Product) {
                                    const auto counted = hn::Or(in_bins, in_bins_swapped);
                                    if (hn::AllFalse(d, counted)) return;
                                    if (has_bitwise) pair_weight = pair_weight * BitwiseFactor<Partial>(d, bitwise, mesh1, i, mesh2, j, nactive);
                                    if (has_angular) pair_weight = pair_weight * AngularFactor(d, angular, costheta, counted);
                                    if (has_negative) pair_weight = pair_weight - hn::Set(d, mesh1.negative_weight[i]) * load(&mesh2.negative_weight[j]);
                                }

                                if constexpr (Buffered) {
                                    // The weights of the pairs, and of the same swapped.
                                    Vector weights[NChannels], weights_swapped[NChannels];
                                    if constexpr (Weighting == PairWeighting::Spin) {
                                        const auto spins2 = LoadSpins<Partial>(d, mesh2, j, args.spin_order2, nactive);
                                        auto dsx = dx, dsy = dy, dsz = dz;
                                        if (!args.on_sphere) {
                                            dsx = load(&mesh2.sx[j]) - hn::Set(d, mesh1.sx[i]);
                                            dsy = load(&mesh2.sy[j]) - hn::Set(d, mesh1.sy[i]);
                                            dsz = load(&mesh2.sz[j]) - hn::Set(d, mesh1.sz[i]);
                                        }
                                        SetSpinWeights(d, pair_weight, spins1, spins2, dsx, dsy, dsz, weights, weights_swapped);
                                    } else {
                                        weights[0] = weights_swapped[0] = pair_weight;
                                    }
                                    // Without mu, a swapped pair is in the same bins; and in the same histogram
                                    // without splits, where the two make one pair.
                                    const auto add_pairs = [&](auto index, auto index_swapped) HWY_ATTR {
                                        if (nsplits) {
                                            append_splits(forward, nforward, in_bins, index, weights, split1, split2);
                                            if (swap) append_splits(swapped, nswapped, in_bins_swapped, index_swapped, weights_swapped, split2, split1);
                                            return;
                                        }
                                        if constexpr (NDim == 1) {
                                            if (swap)
                                                for (size_t ichannel = 0; ichannel < NChannels; ++ichannel) weights[ichannel] = weights[ichannel] + weights_swapped[ichannel];
                                        }
                                        append(forward, nforward, in_bins, index, weights);
                                        if (NDim == 2 && swap) append(swapped, nswapped, in_bins_swapped, index_swapped, weights_swapped);
                                    };
                                    if constexpr (Poles) {
                                        // (2 ell + 1) P_ell(mu) goes into the nells bins that
                                        // follow the separation bin, (-1)^ell times that for a swapped pair.
                                        HWY_ALIGN Float legendre[(MAX_POLE + 1) * HWY_MAX_LANES_D(decltype(d))];
                                        const auto mu = hn::Load(d, lane_mu);
                                        SetLegendre(d, legendre, ellmin, ellmax, ellstep_legendre, mu, mu * mu);
                                        Vector pair_weights[NChannels], pair_weights_swapped[NChannels];
                                        for (size_t ichannel = 0; ichannel < NChannels; ++ichannel) {
                                            pair_weights[ichannel] = weights[ichannel];
                                            pair_weights_swapped[ichannel] = weights_swapped[ichannel];
                                        }
                                        const auto first = ibin * hn::Set(di, static_cast<Index>(nells));
                                        for (size_t ill = 0; ill < nells; ++ill) {
                                            const int ell = ells[ill];
                                            // The two orders cancel, but for the plus cross channel of two spins.
                                            if (Weighting != PairWeighting::Spin && swap && !nsplits && ell % 2) continue;
                                            const auto factor = hn::Set(d, static_cast<Float>(2 * ell + 1)) * hn::Load(d, legendre + static_cast<size_t>(ell) * lanes);
                                            for (size_t ichannel = 0; ichannel < NChannels; ++ichannel) {
                                                weights[ichannel] = pair_weights[ichannel] * factor;
                                                weights_swapped[ichannel] = pair_weights_swapped[ichannel] * ((ell % 2) ? hn::Neg(factor) : factor);
                                            }
                                            const auto index = first + hn::Set(di, static_cast<Index>(ill));
                                            add_pairs(index, index);
                                        }
                                    } else {
                                        add_pairs(ibin, ibin_swapped);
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
                    }
                }
            }

            // Flush the replicated histogram once per primary cell: the values
            // accumulated there span one cell's pairs only, so Float precision
            // is ample before widening into the double accumulator.
            if constexpr (SC == ScatterKind::BinMajor) {
                for (size_t ibin = 0; ibin < nbins_geom; ++ibin) {
                    copies[0][ibin] += static_cast<double>(
                        hn::ReduceSum(d, hn::Load(d, &lane_histogram[ibin * lanes])));
                    hn::Store(hn::Zero(d), d, &lane_histogram[ibin * lanes]);
                }
            }
        }

        if constexpr (Buffered) {
            forward.add_to(copies, nforward);
            swapped.add_to(copies, nswapped);
        }

        // Sum over the threads and their copies, each on its range of bins once all are
        // complete: with splits, the histograms are tens of MB per thread.
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static)
#endif
        for (long block = 0; block < static_cast<long>((local_nbins + 4095) / 4096); ++block) {
            const size_t end = std::min(local_nbins, static_cast<size_t>(block + 1) * 4096);
            for (const double* other : locals) {
                if (!other) continue;
                for (size_t icopy = 0; icopy < ncopies; ++icopy) {
                    const double* counts = other + icopy * local_nbins * NChannels;
                    for (size_t ichannel = 0; ichannel < args.nchannels; ++ichannel)
                        for (size_t ibin = static_cast<size_t>(block) * 4096; ibin < end; ++ibin)
                            out[ichannel * local_nbins + ibin] += counts[ibin * NChannels + ichannel];
                }
            }
        }
    }
}

// These turn the runtime configuration into template parameters; Highway's
// own dispatch picks the SIMD target outside them.

template <class Float, int NDim, bool Poles, bool RpPi, class SBin, LOS_TYPE LOS, ScatterKind SC, PairWeighting Weighting>
static void DispatchPeriodic(const Count2KernelArgs& args, const VectorMesh<Float>& mesh1,
                             const VectorMesh<Float>& mesh2, const BinSpec<Float>& sbins,
                             const BinSpec<Float>& mubins) {
    if (args.mattrs.periodic) {
        Count2Impl<Float, NDim, Poles, RpPi, SBin, LOS, true, SC, Weighting>(args, mesh1, mesh2, sbins, mubins);
    } else {
        Count2Impl<Float, NDim, Poles, RpPi, SBin, LOS, false, SC, Weighting>(args, mesh1, mesh2, sbins, mubins);
    }
}

// The product of the individual weights. BinMajor serves it only, without
// splits: the other requests always take Scalar. Multipoles go through the pair
// buffer, nells entries per pair; `if constexpr` keeps BinMajor out of the
// Poles build.
template <class Float, int NDim, bool Poles, bool RpPi, class SBin, LOS_TYPE LOS>
static void DispatchScatter(const Count2KernelArgs& args, const VectorMesh<Float>& mesh1,
                            const VectorMesh<Float>& mesh2, const BinSpec<Float>& sbins,
                            const BinSpec<Float>& mubins) {
    if constexpr (!Poles) {
        if (args.config.scatter == ScatterKind::BinMajor && !args.nsplits) {
            DispatchPeriodic<Float, NDim, Poles, RpPi, SBin, LOS, ScatterKind::BinMajor, PairWeighting::Product>(args, mesh1, mesh2, sbins, mubins);
            return;
        }
    }
    DispatchPeriodic<Float, NDim, Poles, RpPi, SBin, LOS, ScatterKind::Scalar, PairWeighting::Product>(args, mesh1, mesh2, sbins, mubins);
}

// Internal: every part defines its own.
namespace {

// The kernel for one precision, one shape and one s binning: each is compiled
// in a part of its own, so that the parts compile in parallel. Multipoles ride
// the s axis only ((s, pole)); count2 sends any other combination to the
// generic path, so kPoles is never true for kNDim == 2.
void Count2Part(const Count2KernelArgs& args) {
    using Float = std::conditional_t<CUCOUNT_COUNT2_FLOAT32 != 0, float, double>;
    constexpr int kNDim = (CUCOUNT_COUNT2_SHAPE >= 2) ? 2 : 1;
    constexpr bool kRpPi = (CUCOUNT_COUNT2_SHAPE == 3);
    constexpr bool kPoles = (CUCOUNT_COUNT2_SHAPE == 1);
    using SBin = std::conditional_t<CUCOUNT_COUNT2_SBIN == BIN_LIN, BinLinear,
                                    std::conditional_t<CUCOUNT_COUNT2_SBIN == BIN_LOG, BinLog, BinEdges>>;
    // mu, or pi, is needed for the second axis and for the multipoles alike.
    constexpr bool kNeedMu = (kNDim == 2) || kPoles;

    BinSpec<Float> sbins, mubins;
    sbins.set(args.sedges, args.nsbins, /*squared=*/true);
    if (args.config.sbin == BIN_LIN) {
        sbins.inv_step = static_cast<Float>(1.0 / (args.sedges[1] - args.sedges[0]));
    } else if (args.config.sbin == BIN_LOG) {
        // Half, because the policy feeds log(s^2) rather than log(s).
        sbins.inv_step =
            static_cast<Float>(0.5 / std::log(args.sedges[1] / args.sedges[0]));
        sbins.log_sq_lo = static_cast<Float>(std::log(args.sedges[0] * args.sedges[0]));
    } else if (args.nsbins > BinSpec<Float>::kMaxLadder) {
        sbins.set_cells();
    }

    if constexpr (kNDim == 2) {
        mubins.set(args.muedges, args.nmubins, /*squared=*/false);
        mubins.inv_step = static_cast<Float>(1.0 / (args.muedges[1] - args.muedges[0]));
        if (args.config.mubin != BIN_LIN) mubins.edges.assign(args.muedges, args.muedges + args.nmubins + 1);
        // The last mu bin includes its upper edge, as get_sep_bin_index closes
        // it: a mu is in the bins below the next value above that edge, and
        // the index of the edge itself is clamped to the last bin.
        if constexpr (!kRpPi) mubins.hi = std::nextafter(mubins.hi, std::numeric_limits<Float>::infinity());
    }

    // Every resolution gives the same counts, so which one ran is invisible
    // in the result and only this says so.
    log_message(LOG_LEVEL_DEBUG, "cpu kernel: mesh %zu x %zu x %zu.\n",
                args.mattrs.meshsize[0], args.mattrs.meshsize[1], args.mattrs.meshsize[2]);

    CountTimer timer;
    const bool with_spos =
        (args.spin1 != nullptr) || (args.spin2 != nullptr) ||
        (args.angular_weight != nullptr) || args.select_theta ||
        (kNeedMu && (args.config.los == LOS_FIRSTPOINT ||
                     args.config.los == LOS_ENDPOINT));
    const VectorMesh<Float> mesh1 = set_vector_mesh<Float>(
        args.positions1, args.weights1, args.nparticles1, args.mattrs, args.spin1, with_spos,
        args.bitwise_weights1, args.nbitwise, args.negative_weights1, args.split1, args.nthreads);
    const VectorMesh<Float> mesh2 = set_vector_mesh<Float>(
        args.positions2, args.weights2, args.nparticles2, args.mattrs, args.spin2, with_spos,
        args.bitwise_weights2, args.nbitwise, args.negative_weights2, args.split2, args.nthreads);
    timer.meshed();

    const bool with_factors = (args.bitwise_weights1 && args.bitwise_weights2) ||
                              (args.negative_weights1 && args.negative_weights2) || args.angular_weight ||
                              args.select_s || args.select_theta;
    // Next to the cost of these weights, that of choosing the line of sight for
    // each vector is small, and one more template parameter doubles the time and
    // memory to compile the kernel.
    // Without mu, LOS_Z stands in for every line of sight.
    constexpr LOS_TYPE kAnyLos = kNeedMu ? LOS_NONE : LOS_Z;
    if (args.spin1 || args.spin2) {
        DispatchPeriodic<Float, kNDim, kPoles, kRpPi, SBin, kAnyLos, ScatterKind::Scalar, PairWeighting::Spin>(args, mesh1, mesh2, sbins, mubins);
    } else if (with_factors) {
        DispatchPeriodic<Float, kNDim, kPoles, kRpPi, SBin, kAnyLos, ScatterKind::Scalar, PairWeighting::Factors>(args, mesh1, mesh2, sbins, mubins);
    } else if (!kNeedMu || args.config.los == LOS_Z) {
        DispatchScatter<Float, kNDim, kPoles, kRpPi, SBin, LOS_Z>(args, mesh1, mesh2, sbins, mubins);
    } else if (args.config.los == LOS_X) {
        DispatchScatter<Float, kNDim, kPoles, kRpPi, SBin, LOS_X>(args, mesh1, mesh2, sbins, mubins);
    } else if (args.config.los == LOS_Y) {
        DispatchScatter<Float, kNDim, kPoles, kRpPi, SBin, LOS_Y>(args, mesh1, mesh2, sbins, mubins);
    } else if (args.config.los == LOS_FIRSTPOINT) {
        DispatchScatter<Float, kNDim, kPoles, kRpPi, SBin, LOS_FIRSTPOINT>(args, mesh1, mesh2, sbins, mubins);
    } else if (args.config.los == LOS_ENDPOINT) {
        DispatchScatter<Float, kNDim, kPoles, kRpPi, SBin, LOS_ENDPOINT>(args, mesh1, mesh2, sbins, mubins);
    } else {
        DispatchScatter<Float, kNDim, kPoles, kRpPi, SBin, LOS_MIDPOINT>(args, mesh1, mesh2, sbins, mubins);
    }

    timer.write(args.timings);
}

}  // namespace

#else  // CUCOUNT_COUNT2_PART

using D = hn::ScalableTag<double>;
using V = hn::Vec<D>;
using M = hn::Mask<D>;

// The spherical Bessel functions get_bessel(ell, k s) for the multipoles and
// the k of the plan, over (ell, k), a vector of k at a time: the same series
// below BESSEL_XMIN and closed forms above, with Highway's sine and cosine.
// Beyond their valid range, a vector is left to get_bessel.
HWY_INLINE void SetBessels(D d, const GenericPlan& plan, double s, double* bessel) {
    const size_t lanes = hn::Lanes(d);
    const size_t nk = plan.k.size();
    const Count2PoleLayout& layout = plan.layout;
    const V one = hn::Set(d, 1.);
    for (size_t ik = 0; ik < nk; ik += lanes) {
        const size_t nactive = std::min(lanes, nk - ik);
        const V x = hn::LoadN(d, &plan.k[ik], nactive) * hn::Set(d, s);
        if (HWY_UNLIKELY(!hn::AllTrue(d, hn::Le(hn::Abs(x), hn::Set(d, 39000.))))) {
            for (size_t ill = 0; ill < layout.nells; ill++)
                for (size_t i = ik; i < ik + nactive; i++) bessel[ill * nk + i] = pairmath::get_bessel(static_cast<int>(layout.ells[ill]), plan.k[i] * s);
            continue;
        }
        const M small = hn::Lt(x, hn::Set(d, pairmath::BESSEL_XMIN));
        const V x2 = x * x;
        const V invx = one / x;
        const V invx2 = invx * invx;
        V sin = hn::Zero(d), cos = hn::Zero(d);
        hn::SinCos(d, x, sin, cos);
        for (size_t ill = 0; ill < layout.nells; ill++) {
            V series = hn::Zero(d), closed = hn::Zero(d);
            if (layout.ells[ill] == 0) {
                series = one - x2 / hn::Set(d, 6.) + x2 * x2 / hn::Set(d, 120.) - x2 * x2 * x2 / hn::Set(d, 5040.);
                closed = sin * invx;
            }
            else if (layout.ells[ill] == 2) {
                series = x2 / hn::Set(d, 15.) - x2 * x2 / hn::Set(d, 210.) + x2 * x2 * x2 / hn::Set(d, 11340.);
                closed = (hn::Set(d, 3.) * invx2 - one) * sin * invx - hn::Set(d, 3.) * cos * invx2;
            }
            else if (layout.ells[ill] == 4) {
                const V invx3 = invx2 * invx, invx4 = invx2 * invx2;
                series = x2 * x2 / hn::Set(d, 945.) - x2 * x2 * x2 / hn::Set(d, 10395.);
                closed = hn::Set(d, 5.) * (hn::Set(d, 2.) * invx2 - hn::Set(d, 21.) * invx4) * cos +
                         (invx - hn::Set(d, 45.) * invx3 + hn::Set(d, 105.) * invx2 * invx3) * sin;
            }
            hn::StoreN(hn::IfThenElse(small, series, closed), d, bessel + ill * nk + ik, nactive);
        }
    }
}

// Adds factor times the size values to counts.
HWY_INLINE void AddScaled(D d, double factor, const double* values, size_t size, double* counts) {
    const size_t lanes = hn::Lanes(d);
    const V scale = hn::Set(d, factor);
    size_t i = 0;
    for (; i + lanes <= size; i += lanes) hn::StoreU(hn::LoadU(d, counts + i) + scale * hn::LoadU(d, values + i), d, counts + i);
    for (; i < size; i++) counts[i] += factor * values[i];
}

// Sweeps the candidates of primary i1 a vector at a time, and adds them to the
// counts of a thread: see the generic path in cpu/include/count2.h.
void Count2GenericRow(const GenericPlan& plan, size_t i1, GenericScratch& scratch, double* counts) {
    const D d;
    const hn::RebindToSigned<D> di;
    const size_t lanes = hn::Lanes(d);
    const MeshAttrs& mattrs = plan.attrs->mattrs;
    const WeightAttrs& wattrs = plan.attrs->wattrs;
    const Count2PoleLayout& layout = plan.layout;
    const VectorMesh<double>&particles1 = plan.particles1, &particles2 = plan.particles2;
    const double* position1 = mesh_position(*plan.mesh1, i1);
    const double* sposition1 = mesh_sposition(*plan.mesh1, i1);
    const V x1 = hn::Set(d, position1[0]), y1 = hn::Set(d, position1[1]), z1 = hn::Set(d, position1[2]);
    const V sx1 = hn::Set(d, sposition1[0]), sy1 = hn::Set(d, sposition1[1]), sz1 = hn::Set(d, sposition1[2]);
    const V zero = hn::Zero(d), unset = hn::Set(d, pairmath::kUnsetPairVariable);
    const V weight1 = hn::Set(d, particles1.weight.empty() ? 1. : particles1.weight[i1]);
    const SpinParticles<D> spins1 = SetSpin(d, particles1, i1, static_cast<int>(wattrs.spin[0]));
    const V negative1 = hn::Set(d, plan.with_negative ? particles1.negative_weight[i1] : 0.);
    const V split1 = hn::Set(d, plan.with_splits ? particles1.split[i1] : 0.);
    const V nsplits = hn::Set(d, static_cast<double>(plan.attrs->spattrs.nsplits));
    const V nbins = hn::Set(d, static_cast<double>(layout.nbins));
    const V nbins_per_flat = hn::Set(d, static_cast<double>(std::max(layout.nells, size_t(1)) * std::max(layout.nk, size_t(1))));
    const V cull_s2 = hn::Set(d, plan.cull_s2);
    const V cull_costheta_min = hn::Set(d, plan.cull_costheta_min), cull_costheta_max = hn::Set(d, plan.cull_costheta_max);
    const int ellmin = layout.nells ? static_cast<int>(layout.ells[0]) : 0, ellmax = layout.nells ? static_cast<int>(layout.ells[layout.nells - 1]) : 0;
    HWY_ALIGN double legendre[(MAX_POLE + 1) * HWY_MAX_LANES_D(D)];
    HWY_ALIGN double channels[MAX_NWEIGHT * HWY_MAX_LANES_D(D)];
    HWY_ALIGN int64_t lane_index[HWY_MAX_LANES_D(D)];

    scratch.ranges.clear();
    for_each_candidate_range(mattrs, *plan.mesh2, position1, sposition1,
                             [&](size_t begin, size_t end) { scratch.ranges.emplace_back(begin, end); });
    // What a vector of candidates can add on top of the capacity; CompressStore may write a whole vector.
    const size_t size = GenericScratch::kCapacity + (plan.nentries + 1) * lanes;
    if (scratch.bin.size() < size) {
        scratch.ambiguous.resize(size);
        scratch.bin.resize(size);
        scratch.weight.resize(size);
        scratch.bessel.resize(lanes * layout.nells * layout.nk);
    }

    size_t nentries = 0, nambiguous = 0;
    // Adds the entries and the ambiguous candidates found so far to the counts.
    const auto flush = [&]() {
        for (size_t ientry = 0; ientry < nentries; ientry++) counts[static_cast<size_t>(scratch.bin[ientry])] += scratch.weight[ientry];
        if (nambiguous) add_ambiguous(plan, i1, scratch, nambiguous, counts);
        nentries = nambiguous = 0;
    };
    for (const auto& range : scratch.ranges) {
        for (size_t j = range.first; j < range.second; j += lanes) {
            if (nentries > GenericScratch::kCapacity || nambiguous > GenericScratch::kCapacity) flush();
            const size_t nactive = std::min(lanes, range.second - j);
            const M valid = hn::FirstN(d, nactive);
            const auto index = hn::Iota(di, static_cast<int64_t>(j));
            M alive = valid, sure = valid;

            V x2 = zero, y2 = zero, z2 = zero, dx = zero, dy = zero, dz = zero, s2 = zero;
            if (plan.with_positions) {
                x2 = hn::LoadN(d, &particles2.x[j], nactive);
                y2 = hn::LoadN(d, &particles2.y[j], nactive);
                z2 = hn::LoadN(d, &particles2.z[j], nactive);
                dx = x2 - x1;
                dy = y2 - y1;
                dz = z2 - z1;
                if (mattrs.periodic) {
                    dx = NearestImage(d, dx, mattrs.boxsize[0]);
                    dy = NearestImage(d, dy, mattrs.boxsize[1]);
                    dz = NearestImage(d, dz, mattrs.boxsize[2]);
                }
                s2 = dx * dx + dy * dy + dz * dz;
                alive = hn::AndNot(hn::Gt(s2, cull_s2), alive);
                if (plan.selection.with_s) {
                    const V guard = hn::Set(d, plan.s2_guard);
                    const V lower = hn::Set(d, plan.selection.s2_min), upper = hn::Set(d, plan.selection.s2_max);
                    alive = hn::AndNot(hn::Or(hn::Lt(s2, lower - guard), hn::Gt(s2, upper + guard)), alive);
                    sure = hn::And(sure, hn::And(hn::Ge(s2, lower + guard), hn::Le(s2, upper - guard)));
                }
            }
            V sx2 = zero, sy2 = zero, sz2 = zero, costheta = zero;
            if (plan.with_spositions) {
                sx2 = hn::LoadN(d, &particles2.sx[j], nactive);
                sy2 = hn::LoadN(d, &particles2.sy[j], nactive);
                sz2 = hn::LoadN(d, &particles2.sz[j], nactive);
                costheta = sx1 * sx2 + sy1 * sy2 + sz1 * sz2;
                alive = hn::AndNot(hn::Or(hn::Lt(costheta, cull_costheta_min), hn::Gt(costheta, cull_costheta_max)), alive);
                if (plan.selection.with_theta) {
                    const V guard = hn::Set(d, plan.costheta_guard);
                    const V lower = hn::Set(d, plan.selection.costheta_min), upper = hn::Set(d, plan.selection.costheta_max);
                    alive = hn::AndNot(hn::Or(hn::Lt(costheta, lower - guard), hn::Gt(costheta, upper + guard)), alive);
                    sure = hn::And(sure, hn::And(hn::Ge(costheta, lower + guard), hn::Le(costheta, upper - guard)));
                }
            }
            if (hn::AllFalse(d, alive)) continue;

            // s, mu and mu2, as add_weight2 computes them.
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
                const M coincident = hn::Eq(s2, zero);
                mu = hn::IfThenZeroElse(coincident, mu);
                mu2 = hn::IfThenZeroElse(coincident, mu2);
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
            if (hn::AllFalse(d, binned)) continue;

            // The weights, as get_pair_weight and set_spin_weights compute them.
            V pair_weight = particles2.weight.empty() ? weight1 : weight1 * hn::LoadN(d, &particles2.weight[j], nactive);
            if (plan.with_bitwise) pair_weight = pair_weight * BitwiseFactor<true>(d, plan.bitwise, particles1, i1, particles2, j, nactive);
            if (plan.with_angular) pair_weight = pair_weight * AngularFactor(d, plan.angular, hn::Min(costheta, hn::Set(d, 1.)), binned);
            if (plan.with_negative) pair_weight = pair_weight - negative1 * hn::LoadN(d, &particles2.negative_weight[j], nactive);
            V weights[MAX_NWEIGHT], weights_swapped[MAX_NWEIGHT];
            const size_t nchannels = SetSpinWeights(d, pair_weight, spins1, LoadSpins<true>(d, particles2, j, static_cast<int>(wattrs.spin[1]), nactive),
                                                    sx2 - sx1, sy2 - sy1, sz2 - sz1, weights, weights_swapped);
            for (size_t ichannel = 0; ichannel < nchannels; ichannel++) hn::Store(weights[ichannel], d, channels + ichannel * lanes);
            if (layout.nells) SetLegendre(d, legendre, ellmin, ellmax, layout.ells_even ? 2 : 1, mu, mu2);

            if (layout.tail == Count2Tail::KPole) {
                HWY_ALIGN double lane_s[HWY_MAX_LANES_D(D)];
                hn::Store(s, d, lane_s);
                const size_t nlanes = hn::CompressStore(hn::Iota(di, int64_t{0}), hn::RebindMask(di, binned), di, lane_index);
                for (size_t ilane = 0; ilane < nlanes; ilane++)
                    SetBessels(d, plan, lane_s[lane_index[ilane]], &scratch.bessel[static_cast<size_t>(lane_index[ilane]) * layout.nells * layout.nk]);
            }

            // Adds the pairs of selected with their weights to the histograms of target, one per channel.
            const auto add_pairs = [&](M selected, V target) HWY_ATTR {
                V first = target * nbins + flat * nbins_per_flat;
                if (layout.tail == Count2Tail::KPole) {
                    // Pair by pair, over the k in vectors; the counts of the thread have k last (get_generic_index).
                    HWY_ALIGN double lane_first[HWY_MAX_LANES_D(D)];
                    hn::Store(first, d, lane_first);
                    const size_t nlanes = hn::CompressStore(hn::Iota(di, int64_t{0}), hn::RebindMask(di, selected), di, lane_index);
                    for (size_t ilane = 0; ilane < nlanes; ilane++) {
                        const size_t lane = static_cast<size_t>(lane_index[ilane]);
                        for (size_t ichannel = 0; ichannel < nchannels; ichannel++) {
                            double* bins = counts + static_cast<size_t>(lane_first[lane]) + ichannel * layout.split_size * layout.nbins;
                            for (size_t ill = 0; ill < layout.nells; ill++) {
                                const size_t ell = layout.ells[ill];
                                // (-1)^(ell / 2), the i^ell of the plane-wave expansion.
                                const double factor = ((ell / 2) % 2 ? -1. : 1.) * static_cast<double>(2 * ell + 1) * legendre[ell * lanes + lane];
                                AddScaled(d, channels[ichannel * lanes + lane] * factor, &scratch.bessel[(lane * layout.nells + ill) * layout.nk], layout.nk, bins + ill * layout.nk);
                            }
                        }
                    }
                    return;
                }
                for (size_t ichannel = 0; ichannel < nchannels; ichannel++) {
                    const V weight = hn::Load(d, channels + ichannel * lanes);
                    if (layout.tail == Count2Tail::Plain) {
                        hn::CompressStore(first, selected, d, &scratch.bin[nentries]);
                        nentries += hn::CompressStore(weight, selected, d, &scratch.weight[nentries]);
                    }
                    else {
                        for (size_t ill = 0; ill < layout.nells; ill++) {
                            const size_t ell = layout.ells[ill];
                            hn::CompressStore(first + hn::Set(d, static_cast<double>(ill)), selected, d, &scratch.bin[nentries]);
                            nentries += hn::CompressStore(weight * hn::Set(d, static_cast<double>(2 * ell + 1)) * hn::Load(d, legendre + ell * lanes), selected, d, &scratch.weight[nentries]);
                        }
                    }
                    first = first + nbins * hn::Set(d, static_cast<double>(layout.split_size));
                }
            };

            if (!plan.with_splits) {
                add_pairs(binned, zero);
            }
            else {
                // The histograms get_split_targets gives.
                const V split2 = hn::LoadN(d, &particles2.split[j], nactive);
                if (plan.attrs->spattrs.mode == SPLIT_MATRIX) {
                    add_pairs(binned, split1 * nsplits + split2);
                }
                else {
                    const M same = hn::Eq(split1, split2);
                    add_pairs(binned, hn::IfThenElse(same, split1, nsplits + split1));
                    add_pairs(hn::AndNot(same, binned), nsplits + nsplits + split2);
                }
            }
        }
    }
    flush();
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

namespace {

// The add of a pair to the counts of a thread.
struct GenericAdd {
    const Count2PoleLayout& layout;
    double* counts;
    void operator()(size_t index, double value) const { counts[get_generic_index(layout, index)] += value; }
};

// The spherical Bessel functions of k s, one k of the plan at a time.
struct GenericBessel {
    const GenericPlan& plan;
    int ell = 0;
    double s = 0.;
    void set(int new_ell, double new_s) { ell = new_ell; s = new_s; }
    double operator()(size_t ik) const { return pairmath::get_bessel(ell, plan.k[ik] * s); }
};

}  // namespace


// ---------------------------------------------------------------------------
// The plan of the sweep, and the pairs it leaves to the scalar code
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
                              const Count2PoleLayout& layout, int nthreads) {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    // The margin of the culls, relative to the squared separation bounds.
    constexpr double kCullMargin = 1e-10;

    GenericPlan plan;
    plan.attrs = &attrs;
    plan.layout = layout;
    plan.mesh1 = &mesh1;
    plan.mesh2 = &mesh2;
    const BinAttrs& battrs = attrs.battrs;

    // The factors of the weight that a pair takes from both of its particles.
    const IndexValue &index_value1 = mesh1.index_value, &index_value2 = mesh2.index_value;
    const WeightAttrs& wattrs = attrs.wattrs;
    plan.with_bitwise = index_value1.size_bitwise_weight && index_value2.size_bitwise_weight;
    if (plan.with_bitwise)
        plan.bitwise.set(index_value1.size_bitwise_weight, wattrs.bitwise.default_value, wattrs.bitwise.nrealizations, wattrs.bitwise.noffset,
                         wattrs.bitwise.p_nbits, wattrs.bitwise.p_correction_nbits);
    plan.with_angular = wattrs.angular.size && wattrs.angular.shape[0] + wattrs.angular.sep_is_edges[0] >= 2;
    if (plan.with_angular) plan.angular.set(wattrs.angular.sep[0], wattrs.angular.weight, wattrs.angular.shape[0], wattrs.angular.sep_is_edges[0]);
    plan.with_negative = index_value1.size_negative_weight && index_value2.size_negative_weight;
    plan.with_spin = index_value1.size_spin || index_value2.size_spin;
    plan.with_splits = index_value1.size_split && index_value2.size_split && attrs.spattrs.mode != SPLIT_NONE;
    const size_t nchannels = get_count2_weight_names(index_value1, index_value2).size();
    plan.nentries = nchannels * ((plan.with_splits && attrs.spattrs.mode != SPLIT_MATRIX) ? 2 : 1) * std::max(layout.nells, size_t(1));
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

    plan.selection = get_selection_ranges(attrs.sattrs);
    plan.costheta_guard = 1e-14;
    double s2_scale = 0.;
    for (const double bound : {plan.selection.s2_min, plan.selection.s2_max})
        if (std::isfinite(bound)) s2_scale = std::max(s2_scale, std::abs(bound));
    plan.s2_guard = kGenericGuard * s2_scale;

    // The two catalogues, SoA, as far as the sweep reads them.
    const bool with_mu = layout.required_mu || layout.required_mu2;
    plan.with_positions = layout.required_s || with_mu || plan.selection.with_s;
    plan.with_spositions = with_theta || plan.selection.with_theta || plan.with_angular || plan.with_spin || (with_mu && layout.los == LOS_ENDPOINT);
    for (const bool second : {false, true}) {
        const Mesh& mesh = second ? mesh2 : mesh1;
        MeshColumns columns;
        columns.positions = plan.with_positions;
        columns.spositions = plan.with_spositions;
        columns.weight = mesh.index_value.size_individual_weight;
        columns.spin = mesh.index_value.size_spin;
        columns.bitwise_weight = plan.with_bitwise;
        columns.negative_weight = plan.with_negative;
        columns.split = plan.with_splits;
        (second ? plan.particles2 : plan.particles1) = copy_mesh(mesh, columns, nthreads);
    }
    return plan;
}

void add_ambiguous(const GenericPlan& plan, size_t i1, const GenericScratch& scratch, size_t nambiguous, double* counts) {
    const Mesh &mesh1 = *plan.mesh1, &mesh2 = *plan.mesh2;
    const Count2Attrs& attrs = *plan.attrs;
    const double* position1 = mesh_position(mesh1, i1);
    const double* sposition1 = mesh_sposition(mesh1, i1);

    for (size_t ipair = 0; ipair < nambiguous; ipair++) {
        const size_t i2 = static_cast<size_t>(scratch.ambiguous[ipair]);
        if (!is_selected_pair(sposition1, mesh_sposition(mesh2, i2), position1, mesh_position(mesh2, i2),
                              attrs.sattrs, attrs.mattrs))
            continue;
        pairmath::add_weight2(GenericAdd{plan.layout, counts}, GenericBessel{plan}, sposition1, mesh_sposition(mesh2, i2),
                              position1, mesh_position(mesh2, i2), mesh_value(mesh1, i1), mesh_value(mesh2, i2),
                              mesh1.index_value, mesh2.index_value, attrs.battrs, attrs.wattrs, attrs.mattrs,
                              attrs.spattrs, plan.layout);
    }
}


// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

void count2_generic(const Count2Args& args) {
    CountTimer timer;

    const MeshAttrs& mattrs = args.attrs.mattrs;
    Mesh mesh1{}, mesh2{};
    const FreeMeshesAtExit free_meshes{&mesh1, &mesh2};
    mesh1 = set_mesh(args.particles1, mattrs, args.nthreads);
    mesh2 = set_mesh(args.particles2, mattrs, args.nthreads);

    const Count2PoleLayout layout =
        make_count2_pole_layout(mesh1.index_value, mesh2.index_value, args.attrs.battrs, args.attrs.spattrs);
    const size_t csize = layout.csize;
    const GenericPlan plan = make_generic_plan(args.attrs, mesh1, mesh2, layout, args.nthreads);

    timer.meshed();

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
            for (size_t ibin = 0; ibin < csize; ibin++) args.out[ibin] += local[get_generic_index(layout, ibin)];
        }
    }

    timer.write(args.timings);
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
template <> void count2_kernel_part<false, 3, BIN_LIN>(const Count2KernelArgs&);
template <> void count2_kernel_part<false, 3, BIN_LOG>(const Count2KernelArgs&);
template <> void count2_kernel_part<false, 3, BIN_CUSTOM>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 3, BIN_LIN>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 3, BIN_LOG>(const Count2KernelArgs&);
template <> void count2_kernel_part<true, 3, BIN_CUSTOM>(const Count2KernelArgs&);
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
    if (args.config.rp_pi) count2_kernel_sbin<Float32, 3>(args);
    else if (args.config.ndim == 2) count2_kernel_sbin<Float32, 2>(args);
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

// The positions of the particles on the unit sphere. Returns whether all have one, none being at the origin.
bool set_spositions(const Particles& particles, std::vector<double>& spositions, int nthreads) {
    spositions.resize(NDIM * particles.size);
    bool defined = true;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) reduction(&& : defined)
#endif
    for (long i = 0; i < static_cast<long>(particles.size); i++) {
        const double* position = &particles.positions[NDIM * i];
        const double norm = std::sqrt(pairmath::dot3(position, position));
        defined = defined && norm > 0.;
        for (size_t axis = 0; axis < NDIM; axis++) spositions[NDIM * i + axis] = position[axis] / norm;
    }
    return defined;
}

}  // namespace

void count2(const Count2Args& args, const Count2Tuning& tuning) {
    const Particles &particles1 = args.particles1, &particles2 = args.particles2;
    const MeshAttrs& mattrs = args.attrs.mattrs;
    const BinAttrs& battrs = args.attrs.battrs;
    const WeightAttrs& wattrs = args.attrs.wattrs;
    const SelectionAttrs& sattrs = args.attrs.sattrs;
    const SplitAttrs& spattrs = args.attrs.spattrs;

    // A label is an index into the histograms: one out of range would write out of them.
    if (spattrs.nsplits) {
        for (const Particles* particles : {&particles1, &particles2}) {
            for (size_t i = 0; i < particles->size; i++) {
                const long split = pairmath::get_split_label(&particles->values[i * particles->index_value.size], particles->index_value);
                if (split < 0 || static_cast<size_t>(split) >= spattrs.nsplits)
                    throw std::invalid_argument("count2: split labels must be in [0, nsplits)");
            }
        }
    }

    // The vectorised kernel serves s, (s, mu), (s, pole) and (rp, pi) on a
    // cartesian mesh, and theta on an angular one. Which second axis: ndim == 2 alone is ambiguous.
    const bool with_s = (battrs.ndim == 1 && battrs.var[0] == VAR_S);
    const bool with_mu = (battrs.ndim == 2 && battrs.var[0] == VAR_S && battrs.var[1] == VAR_MU);
    const bool with_poles = (battrs.ndim == 2 && battrs.var[0] == VAR_S && battrs.var[1] == VAR_POLE);
    const bool with_rp_pi = (battrs.ndim == 2 && battrs.var[0] == VAR_RP && battrs.var[1] == VAR_PI
                             && battrs.los[0] == battrs.los[1] && battrs.array[0][0] >= 0.);
    // theta is binned in the distance between the points on the unit sphere, the s of the
    // kernel then, which leaves none for a selection.
    bool with_theta = (mattrs.type == MESH_ANGULAR && battrs.ndim == 1 && battrs.var[0] == VAR_THETA
                       && battrs.array[0][0] >= 0. && battrs.array[0][battrs.shape[0]] <= 180.);
    for (size_t i = 0; i < sattrs.ndim; i++) with_theta = with_theta && sattrs.var[i] != VAR_S;
    std::vector<double> chords, spositions1, spositions2;
    if (with_theta) {
        for (size_t iedge = 0; iedge <= battrs.shape[0]; iedge++) chords.push_back(2. * std::sin(battrs.array[0][iedge] * DTORAD / 2.));
        // A particle at the origin, without angle, is left to the generic path.
        with_theta = set_spositions(particles1, spositions1, args.nthreads) && set_spositions(particles2, spositions2, args.nthreads);
    }
    bool vectorized = with_theta || ((mattrs.type == MESH_CARTESIAN) && (with_s || with_mu || with_poles || with_rp_pi));
    // Splits choose the histogram of a pair, from the labels of its two particles.
    if (spattrs.nsplits)
        vectorized = vectorized && spattrs.mode != SPLIT_NONE && particles1.index_value.size_split && particles2.index_value.size_split;
    // Anything the kernel does not cover (k axes, theta with another axis or a selection in s,
    // rp or pi alone) goes to the generic path, which is slower but complete;
    // the tuning has no effect there.
    if (!vectorized) {
        count2_generic(args);
        return;
    }

    Count2KernelArgs kernel_args;
    kernel_args.positions1 = with_theta ? spositions1.data() : particles1.positions;
    kernel_args.nparticles1 = particles1.size;
    kernel_args.positions2 = with_theta ? spositions2.data() : particles2.positions;
    kernel_args.nparticles2 = particles2.size;
    kernel_args.on_sphere = with_theta;
    kernel_args.nchannels = get_count2_weight_names(particles1.index_value, particles2.index_value).size();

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

    kernel_args.sedges = with_theta ? chords.data() : battrs.array[0];
    kernel_args.nsbins = battrs.shape[0];
    if (with_mu || with_rp_pi) {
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
    // re-checked here so that they keep the log fast path. The distances of
    // regular bins in theta are not regular.
    if (with_theta) {
        kernel_args.config.sbin = BIN_CUSTOM;
    } else if (battrs.bin[0] == BIN_LIN) {
        kernel_args.config.sbin = BIN_LIN;
    } else if (battrs.bin[0] == BIN_LOG || (battrs.asize[0] > 2 && is_log(battrs.array[0], battrs.asize[0]))) {
        kernel_args.config.sbin = BIN_LOG;
    } else {
        kernel_args.config.sbin = BIN_CUSTOM;
    }

    kernel_args.config.ndim = (with_mu || with_rp_pi) ? 2 : 1;
    kernel_args.config.rp_pi = with_rp_pi;
    if (with_mu || with_rp_pi) kernel_args.config.mubin = battrs.bin[1];
    if (with_mu || with_poles || with_rp_pi) kernel_args.config.los = battrs.los[1];
    if (spattrs.nsplits) {
        kernel_args.split1 = columns1.split.data();
        kernel_args.split2 = columns2.split.data();
        kernel_args.nsplits = spattrs.nsplits;
        kernel_args.split_matrix = (spattrs.mode == SPLIT_MATRIX);
    }
    kernel_args.symmetric = tuning.symmetric;
    // In single precision, the bins over all histograms are numbered in int32.
    const size_t nhistograms = std::max(kernel_args.split_matrix ? spattrs.nsplits * spattrs.nsplits : 3 * spattrs.nsplits, size_t(1));
    const size_t nbins_total = kernel_args.nsbins * std::max(kernel_args.nmubins, size_t(1)) * std::max(kernel_args.nells, size_t(1));
    kernel_args.config.float32 = tuning.float32 && nhistograms * nbins_total <= static_cast<size_t>(std::numeric_limits<int32_t>::max());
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
