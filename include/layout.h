#pragma once

// The output layouts shared by the CUDA and CPU bindings, which give the
// named weight channels a count produces and the shape of its result, and the
// pole layouts the kernels read. One definition, so the backends cannot
// disagree on channel names or ordering.

#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/types.h>

#include "args.h"
#include "common.h"


// The named weight channels of a pair count: (plus, cross) with one spinning catalogue,
// (plus plus, plus cross, cross cross) with two, then in all cases the weight without spin.
inline std::vector<std::string> get_count2_weight_names(const IndexValue& index_value1,
                                                        const IndexValue& index_value2) {
    const bool with_spin1 = index_value1.size_spin > 0, with_spin2 = index_value2.size_spin > 0;
    if (with_spin1 && with_spin2) return {"weight_plus_plus", "weight_plus_cross", "weight_cross_cross", "weight"};
    if (with_spin1 || with_spin2) return {"weight_plus", "weight_cross", "weight"};
    return {"weight"};
}


// The named, shaped result of a pair or triplet count: one array of the given
// shape per weight channel, of size elements each.
struct CountLayout {
    std::vector<std::string> names;
    std::vector<ssize_t> shape;
    size_t size;
};


// The layout of a pair count: its weight channels, of the split axis, if any,
// then the bin axes.
inline CountLayout get_count2_layout(
    const IndexValue index_value1,
    const IndexValue index_value2,
    const BinAttrs& battrs,
    const SplitAttrs& spattrs)
{
    std::vector<ssize_t> shape;
    if (spattrs.nsplits && spattrs.mode == SPLIT_MATRIX) {
        shape.push_back(static_cast<ssize_t>(spattrs.nsplits));
        shape.push_back(static_cast<ssize_t>(spattrs.nsplits));
    }
    else if (spattrs.nsplits) {
        shape.push_back(static_cast<ssize_t>(spattrs.size));
    }

    for (size_t idim = 0; idim < battrs.ndim; ++idim) {
        shape.push_back(static_cast<ssize_t>(battrs.shape[idim]));
    }

    size_t size = 1;
    for (ssize_t length : shape) {
        size *= static_cast<size_t>(length);
    }

    return {get_count2_weight_names(index_value1, index_value2), std::move(shape), size};
}


// The ell values of a multipole axis, in the order they are listed.
inline size_t fill_ells(const BinAttrs& battrs, int index, size_t* ells) {
    for (size_t ill = 0; ill < battrs.shape[index]; ill++) ells[ill] = static_cast<size_t>(battrs.array[index][ill]);
    return battrs.shape[index];
}


// How a binned pair is accumulated, read off the axes after the leading
// binned ones: plainly, onto the multipoles, onto the multipoles times the
// spherical Bessel functions of k s, or, for axes no pair count serves, not at
// all.
enum class Count2Tail { None, Plain, Pole, KPole };


// Which multipoles a count2 asks for, where they land, and what each pair
// needs computed. The kernels want this resolved once on the host rather than
// re-derived per pair: the CUDA backend copies it to constant memory, the CPU
// backend passes it down.
struct Count2PoleLayout {
    size_t nbins = 0;
    size_t csize = 0;
    size_t split_size = 1;
    size_t nells = 0;
    size_t ells[MAX_POLE + 2] = {0};
    bool ells_even = false;
    // The leading binned axes, those before the first multipole or k axis,
    // and what follows them; nk is the number of k of a (k, pole) tail.
    size_t nbinned = 0;
    Count2Tail tail = Count2Tail::None;
    size_t nk = 0;
    // The pair variables the axes need, and their line of sight.
    LOS_TYPE los = LOS_NONE;
    bool required_s = false, required_mu = false, required_mu2 = false;
};


inline Count2PoleLayout make_count2_pole_layout(const IndexValue index_value1,
                                                const IndexValue index_value2,
                                                const BinAttrs& battrs,
                                                const SplitAttrs& spattrs) {
    Count2PoleLayout layout;
    layout.nbins = battrs.size;
    layout.split_size = spattrs.size;
    layout.csize = get_count2_weight_names(index_value1, index_value2).size() * spattrs.size * battrs.size;

    if (battrs.ndim > 0 && battrs.var[battrs.ndim - 1] == VAR_POLE) {
        const int ipole = static_cast<int>(battrs.ndim) - 1;
        layout.nells = fill_ells(battrs, ipole, layout.ells);
        // set_legendre's closed forms serve any list of even multipoles.
        layout.ells_even = layout.nells > 0 && std::all_of(layout.ells, layout.ells + layout.nells, [](size_t ell) { return ell % 2 == 0; });
    }

    size_t nbinned = 0;
    while (nbinned < battrs.ndim && battrs.var[nbinned] != VAR_POLE && battrs.var[nbinned] != VAR_K) nbinned++;
    layout.nbinned = nbinned;
    if (nbinned == battrs.ndim) {
        layout.tail = Count2Tail::Plain;
    }
    else if (nbinned + 1 == battrs.ndim && battrs.var[nbinned] == VAR_POLE) {
        layout.tail = Count2Tail::Pole;
    }
    else if (nbinned + 2 == battrs.ndim && battrs.var[nbinned] == VAR_K && battrs.var[nbinned + 1] == VAR_POLE) {
        layout.tail = Count2Tail::KPole;
        layout.nk = battrs.shape[nbinned];
    }

    for (size_t idim = 0; idim < battrs.ndim; idim++) {
        const VAR_TYPE var = battrs.var[idim];
        if (var == VAR_S || var == VAR_K) layout.required_s = true;
        if (var == VAR_MU || var == VAR_PI) {
            layout.los = battrs.los[idim];
            layout.required_mu = true;
        }
        if (var == VAR_RP) {
            layout.los = battrs.los[idim];
            layout.required_mu2 = true;
        }
        // Odd multipoles need the sign of mu.
        if (var == VAR_POLE) {
            layout.los = battrs.los[idim];
            layout.required_mu2 = true;
            if (!layout.ells_even) layout.required_mu = true;
        }
    }
    layout.required_s |= layout.required_mu;
    return layout;
}


// ---------------------------------------------------------------------------
// Triplet counts
// ---------------------------------------------------------------------------

// The layout has at most MMAX_SIZE multipoles per leg, which bounds its number of projections.
constexpr int COUNT3_MAX_NPROJS = MMAX_SIZE * MMAX_SIZE * (2 * ELLMAX + 1);

// Which multipoles each leg of a triplet count projects onto, how many real
// spherical-harmonic coefficients that is per leg, and how many survive the
// contraction over m. nprojs == 0 means the plain, unprojected outer product
// of the two separation histograms.
struct Count3PoleLayout {
    size_t nbins = 0;
    size_t nprojs1 = 0;
    size_t nprojs2 = 0;
    size_t nprojs = 0;
    size_t csize = 0;
    size_t nells1 = 0;
    size_t nells2 = 0;
    int ellmax1 = 0;
    int ellmax2 = 0;
    size_t ells1[MMAX_SIZE] = {0};
    size_t ells2[MMAX_SIZE] = {0};
    // The output slot of each projection of the layout (ell1, ell2, then the
    // cos parts m = 0..mmax and the sin parts m = 1..mmax), -1 if not
    // accumulated; nprojs is then the number of output slots.
    int output_index[COUNT3_MAX_NPROJS] = {0};
};




inline Count3PoleLayout make_count3_pole_layout(const BinAttrs& battrs12,
                                                const BinAttrs& battrs13,
                                                const BinAttrs& battrs23,
                                                const std::vector<std::array<int, 3>>& ells = {}) {
    Count3PoleLayout layout;
    const bool poles = (battrs12.ndim > 1 && battrs13.ndim > 1 && battrs23.ndim == 0
                        && battrs12.var[1] == VAR_POLE && battrs13.var[1] == VAR_POLE);
    if (!ells.empty() && !poles)
        throw std::invalid_argument("ells needs the multipoles of the legs (1, 2) and (1, 3), and no (2, 3) axis");

    if (battrs12.ndim == 0 || battrs13.ndim == 0) return layout;

    layout.nbins = battrs12.shape[0] * battrs13.shape[0];

    if (battrs23.ndim > 0) {
        layout.nbins *= battrs23.shape[0];
        layout.csize = layout.nbins;
        return layout;
    }

    if (poles) {
        layout.nells1 = fill_ells(battrs12, 1, layout.ells1);
        layout.nells2 = fill_ells(battrs13, 1, layout.ells2);

        for (size_t ill1 = 0; ill1 < layout.nells1; ill1++) {
            const int ell1 = static_cast<int>(layout.ells1[ill1]);
            if (ell1 > layout.ellmax1) layout.ellmax1 = ell1;
            layout.nprojs1 += static_cast<size_t>(2 * ell1 + 1);

            for (size_t ill2 = 0; ill2 < layout.nells2; ill2++) {
                const int ell2 = static_cast<int>(layout.ells2[ill2]);
                if (ell2 > layout.ellmax2) layout.ellmax2 = ell2;
                layout.nprojs += static_cast<size_t>(2 * (ell1 < ell2 ? ell1 : ell2) + 1);
            }
        }

        for (size_t ill2 = 0; ill2 < layout.nells2; ill2++)
            layout.nprojs2 += static_cast<size_t>(2 * layout.ells2[ill2] + 1);

        // The output takes all the projections in the order of the layout, or those of ells in their order
        for (size_t iproj = 0; iproj < layout.nprojs; iproj++)
            layout.output_index[iproj] = ells.empty() ? static_cast<int>(iproj) : -1;
        for (size_t iell = 0; iell < ells.size(); iell++) {
            const int ell1 = ells[iell][0], ell2 = ells[iell][1], m = ells[iell][2];
            const std::string name = "(" + std::to_string(ell1) + ", " + std::to_string(ell2) + ", " + std::to_string(m) + ")";
            // The first projection of (ell1, ell2) in the layout
            long start = -1;
            size_t offset = 0;
            for (size_t ill1 = 0; ill1 < layout.nells1; ill1++) {
                for (size_t ill2 = 0; ill2 < layout.nells2; ill2++) {
                    const int layout_ell1 = static_cast<int>(layout.ells1[ill1]), layout_ell2 = static_cast<int>(layout.ells2[ill2]);
                    if (layout_ell1 == ell1 && layout_ell2 == ell2) start = static_cast<long>(offset);
                    offset += static_cast<size_t>(2 * std::min(layout_ell1, layout_ell2) + 1);
                }
            }
            const int mmax = std::min(ell1, ell2);
            if (start < 0 || std::abs(m) > mmax)
                throw std::invalid_argument("the projection " + name + " is not among the multipoles of the legs (1, 2) and (1, 3)");
            const size_t iproj = static_cast<size_t>(start) + static_cast<size_t>(m >= 0 ? m : mmax - m);
            if (layout.output_index[iproj] >= 0)
                throw std::invalid_argument("the projection " + name + " is given twice");
            layout.output_index[iproj] = static_cast<int>(iell);
        }
        if (!ells.empty()) layout.nprojs = ells.size();

        layout.csize = layout.nbins * layout.nprojs;
    }
    else {
        layout.csize = layout.nbins;
    }

    return layout;
}


// The layout of a triplet count: one "weight" channel, the non-pole axes of
// each leg in order, then the flattened projection axis when there is one.
inline CountLayout get_count3_layout(const BinAttrs& battrs12,
                                     const BinAttrs& battrs13,
                                     const BinAttrs& battrs23,
                                     const std::vector<std::array<int, 3>>& ells = {},
                                     const SplitAttrs& spattrs = {}) {
    const Count3PoleLayout pole_layout = make_count3_pole_layout(battrs12, battrs13, battrs23, ells);

    std::vector<ssize_t> shape;
    if (spattrs.mode == SPLIT_MATRIX) shape.assign(3, static_cast<ssize_t>(spattrs.nsplits));
    for (const BinAttrs* battrs : {&battrs12, &battrs13, &battrs23}) {
        for (size_t idim = 0; idim < battrs->ndim; ++idim) {
            if (battrs->var[idim] == VAR_POLE) continue;
            shape.push_back(static_cast<ssize_t>(battrs->shape[idim]));
        }
    }
    if (pole_layout.nprojs >= 1) shape.push_back(static_cast<ssize_t>(pole_layout.nprojs));

    size_t size = 1;
    for (ssize_t length : shape) size *= static_cast<size_t>(length);

    return {{"weight"}, std::move(shape), size};
}


// The layout of the N-point counts: one "weight" channel, the sets of
// separation bins, then the multiplets.
inline CountLayout get_countn_layout(const CountNAttrs& attrs) {
    const std::vector<ssize_t> shape = {static_cast<ssize_t>(attrs.bins.size()), static_cast<ssize_t>(attrs.ells.size())};
    return {{"weight"}, shape, attrs.bins.size() * attrs.ells.size()};
}
