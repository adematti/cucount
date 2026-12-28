// The weighting and accumulation of a pair count, shared by the CUDA and CPU
// backends: the pair variables and their bins, the jackknife split targets,
// the pair weight and its spin channels, and the plain, multipole and
// (k, multipole) accumulations.
//
// Header-only, as cmath.h. Each backend passes its own add(index, value),
// an atomic add into the histogram on the GPU, a plain one into a thread's
// histogram on the CPU, and its own spherical Bessel functions of k s:
// bessel.set(ell, s) before the ik = 0..nk-1 calls bessel(ik).

#pragma once

#include <string.h>

#include "cmath.h"
#include "mesh_math.h"
#include "layout.h"

namespace cucount {
namespace pairmath {

// The value of the pair variables s, mu and mu2 that a count does not compute.
constexpr double kUnsetPairVariable = -1000.;

// The jackknife label of a particle, a 64-bit integer that rides the
// double-valued wire format reinterpreted, like every other packed column.
CUCOUNT_HOST_DEVICE inline long get_split_label(const double *value, const IndexValue &index_value) {
    return get_packed_long(&value[index_value.start_split]);
}


// The splits a pair is added to, in split_targets: none without labels on
// both particles; in matrix mode, the one of the two labels; in jackknife
// mode, the split itself when both share it, else the first half of the cross
// splits for the label of particle 1, and the second half for that of
// particle 2. Returns their number.
CUCOUNT_HOST_DEVICE inline int get_split_targets(const double *value1, const double *value2,
                                                 const IndexValue &index_value1, const IndexValue &index_value2,
                                                 const SplitAttrs &spattrs, size_t *split_targets) {
    if (!(index_value1.size_split && index_value2.size_split) || spattrs.mode == SPLIT_NONE) return 0;
    const long split1 = get_split_label(value1, index_value1);
    const long split2 = get_split_label(value2, index_value2);
    if (spattrs.mode == SPLIT_MATRIX) {
        split_targets[0] = static_cast<size_t>(split1) * static_cast<size_t>(spattrs.nsplits) + static_cast<size_t>(split2);
        return 1;
    }
    if (split2 == split1) {
        split_targets[0] = static_cast<size_t>(split1);
        return 1;
    }
    split_targets[0] = static_cast<size_t>(spattrs.nsplits) + static_cast<size_t>(split1);
    split_targets[1] = static_cast<size_t>(spattrs.nsplits) * 2 + static_cast<size_t>(split2);
    return 2;
}


// The weight of a pair before spin: the product of the individual weights,
// times the bitwise (PIP) weight, times the angular upweight of its
// cos(theta), minus the product of the negative weights.
CUCOUNT_HOST_DEVICE inline double get_pair_weight(const double *sposition1, const double *sposition2,
                                                  const double *value1, const double *value2,
                                                  const IndexValue &index_value1, const IndexValue &index_value2,
                                                  const WeightAttrs &wattrs) {
    double pair_weight = 1.;
    if (index_value1.size_individual_weight) pair_weight *= value1[index_value1.start_individual_weight];
    if (index_value2.size_individual_weight) pair_weight *= value2[index_value2.start_individual_weight];
    if (index_value1.size_bitwise_weight && index_value2.size_bitwise_weight)
        pair_weight *= pair_bitwise_weight(value1, value2, index_value1, index_value2, wattrs.bitwise);
    if (wattrs.angular.size) {
        // Clamped as in add_weight2: a self pair rounded above 1 would miss a
        // table that starts at theta = 0, and take the weight 1.
        const double costheta[1] = {clamp_unit(dot3(sposition1, sposition2))};
        pair_weight *= lookup_angular_weight<1>(costheta, wattrs.angular);
    }
    if (index_value1.size_negative_weight && index_value2.size_negative_weight)
        pair_weight -= value1[index_value1.start_negative_weight] * value2[index_value2.start_negative_weight];
    return pair_weight;
}


// Adds factor times the wsize channel weights to bin bin_loc of each split
// target, or of the counts without splits. The channels are nbins apart, and
// split_size splits apart with splits.
CUCOUNT_EXEC_CHECK_DISABLE
template <class Add>
CUCOUNT_HOST_DEVICE inline void accumulate_weight2(Add &&add, const Count2PoleLayout &layout, const double *weight,
                                                   size_t wsize, size_t bin_loc, int nsplit_targets,
                                                   const size_t *split_targets, double factor) {
    if (nsplit_targets == 0) {
        for (size_t iweight = 0; iweight < wsize; iweight++) add(bin_loc + iweight * layout.nbins, weight[iweight] * factor);
        return;
    }
    const size_t weight_stride = layout.split_size * layout.nbins;
    const size_t offset0 = split_targets[0] * layout.nbins + bin_loc;
    if (nsplit_targets == 1) {
        for (size_t iweight = 0; iweight < wsize; iweight++) add(offset0 + iweight * weight_stride, weight[iweight] * factor);
        return;
    }
    const size_t offset1 = split_targets[1] * layout.nbins + bin_loc;
    for (size_t iweight = 0; iweight < wsize; iweight++) {
        const double weighted = weight[iweight] * factor;
        add(offset0 + iweight * weight_stride, weighted);
        add(offset1 + iweight * weight_stride, weighted);
    }
}


// Weights a pair in bin ibin of the leading binned axes and adds it to the
// counts, as the tail of the layout says: s, mu and mu2 are the separation
// and line-of-sight cosines of the pair, read only by the multipole tails.
CUCOUNT_EXEC_CHECK_DISABLE
template <class Add, class Bessel>
CUCOUNT_HOST_DEVICE inline void accumulate_pair(Add &&add, Bessel &&bessel, size_t ibin, double s, double mu, double mu2,
                                                const double *sposition1, const double *sposition2,
                                                const double *value1, const double *value2,
                                                const IndexValue &index_value1, const IndexValue &index_value2,
                                                const WeightAttrs &wattrs, const SplitAttrs &spattrs,
                                                const Count2PoleLayout &layout) {
    size_t split_targets[2] = {0, 0};
    const int nsplit_targets = get_split_targets(value1, value2, index_value1, index_value2, spattrs, split_targets);

    const double pair_weight = get_pair_weight(sposition1, sposition2, value1, value2, index_value1, index_value2, wattrs);
    double weight[MAX_NWEIGHT];
    const size_t wsize = set_spin_weights(pair_weight, sposition1, sposition2,
                                          index_value1.size_spin ? &value1[index_value1.start_spin] : nullptr, static_cast<int>(wattrs.spin[0]),
                                          index_value2.size_spin ? &value2[index_value2.start_spin] : nullptr, static_cast<int>(wattrs.spin[1]),
                                          weight);

    if (layout.tail == Count2Tail::Plain) {
        accumulate_weight2(add, layout, weight, wsize, ibin, nsplit_targets, split_targets, 1.);
        return;
    }
    double legendre_cache[MAX_POLE + 1];
    set_legendre(legendre_cache, static_cast<int>(layout.ells[0]), static_cast<int>(layout.ells[layout.nells - 1]), layout.ells_even ? 2 : 1, mu, mu2);
    if (layout.tail == Count2Tail::Pole) {
        for (size_t ill = 0; ill < layout.nells; ill++) {
            const size_t ell = layout.ells[ill];
            const double legendre_factor = (2 * ell + 1) * legendre_cache[ell];
            accumulate_weight2(add, layout, weight, wsize, ibin * layout.nells + ill, nsplit_targets, split_targets, legendre_factor);
        }
    }
    else if (layout.tail == Count2Tail::KPole) {
        for (size_t ill = 0; ill < layout.nells; ill++) {
            const int ell = static_cast<int>(layout.ells[ill]);
            // (-1)^(ell / 2), the i^ell of the plane-wave expansion.
            const double legendre_factor = (((ell / 2) & 1) ? -1.0 : 1.0) * (2 * ell + 1) * legendre_cache[ell];
            bessel.set(ell, s);
            for (size_t ik = 0; ik < layout.nk; ik++) {
                const size_t bin_loc = (ibin * layout.nk + ik) * layout.nells + ill;
                accumulate_weight2(add, layout, weight, wsize, bin_loc, nsplit_targets, split_targets, legendre_factor * bessel(ik));
            }
        }
    }
}


// Bins a pair along the leading binned axes, weights it and adds it to the
// counts; a pair outside any bin is dropped. mattrs gives the periodic
// wrapping of the separation.
CUCOUNT_EXEC_CHECK_DISABLE
template <class Add, class Bessel>
CUCOUNT_HOST_DEVICE inline void add_weight2(Add &&add, Bessel &&bessel,
                                            const double *sposition1, const double *sposition2,
                                            const double *position1, const double *position2,
                                            const double *value1, const double *value2,
                                            const IndexValue &index_value1, const IndexValue &index_value2,
                                            const BinAttrs &battrs, const WeightAttrs &wattrs, const MeshAttrs &mattrs,
                                            const SplitAttrs &spattrs, const Count2PoleLayout &layout) {
    if (layout.tail == Count2Tail::None) return;
    double diff[NDIM];
    meshmath::difference(diff, position2, position1, mattrs);
    const double s2 = dot3(diff, diff);
    double s = kUnsetPairVariable, mu = kUnsetPairVariable, mu2 = kUnsetPairVariable;
    if (layout.required_s) s = sqrt(s2);
    if (layout.required_mu || layout.required_mu2) {
        // The separation along the line of sight, over the norm of the line of
        // sight and s: mu, or its square without the sign.
        double parallel = 0.;
        if (layout.los == LOS_FIRSTPOINT) parallel = dot3(diff, sposition1);
        else if (layout.los == LOS_ENDPOINT) parallel = dot3(diff, sposition2);
        else if (layout.los == LOS_X) parallel = diff[0];
        else if (layout.los == LOS_Y) parallel = diff[1];
        else if (layout.los == LOS_Z) parallel = diff[2];
        if (layout.los == LOS_MIDPOINT) {
            const double midpoint[3] = {position1[0] + position2[0], position1[1] + position2[1], position1[2] + position2[2]};
            parallel = dot3(diff, midpoint);
            const double norm2 = dot3(midpoint, midpoint);
            if (layout.required_mu) mu = parallel / sqrt(norm2) / s;
            else mu2 = parallel * parallel / norm2 / s2;
        }
        else if (layout.required_mu) mu = parallel / s;
        else mu2 = (parallel * parallel) / s2;
        if (layout.required_mu) mu2 = mu * mu;
        // Coincident points take mu = mu2 = 0.
        if (s2 == 0.) mu = mu2 = 0.;
    }

    size_t ibin = 0;
    for (size_t idim = 0; idim < layout.nbinned; idim++) {
        const VAR_TYPE var = battrs.var[idim];
        double value = 0.;
        if (var == VAR_S) value = s;
        else if (var == VAR_MU) value = mu;
        // Clamped as the triplet counts do: a unit vector dotted with itself
        // can round above 1, and acos would then return NaN, dropping the
        // self pairs that cucount.types.count2 later subtracts from theta = 0.
        else if (var == VAR_THETA) value = acos(clamp_unit(dot3(sposition1, sposition2))) / DTORAD;
        else if (var == VAR_PI) value = mu * s;
        else if (var == VAR_RP) value = (s2 <= 0.) ? 0. : sqrt(s2 - s2 * mu2);
        const int ibin_loc = get_sep_bin_index(value, battrs.array[idim], static_cast<int>(battrs.shape[idim]), battrs.bin[idim], true, var == VAR_MU);
        if (ibin_loc < 0) return;
        ibin = ibin * static_cast<size_t>(battrs.shape[idim]) + static_cast<size_t>(ibin_loc);
    }
    accumulate_pair(add, bessel, ibin, s, mu, mu2, sposition1, sposition2, value1, value2,
                    index_value1, index_value2, wattrs, spattrs, layout);
}

}  // namespace pairmath
}  // namespace cucount
