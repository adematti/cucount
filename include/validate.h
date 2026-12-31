// The checks every entry point runs on a request before counting, whatever
// the backend and the binding (cpu/src/bind.cpp, cuda/src/bind.cu and the JAX
// FFI request builders of ffi_request.h): the bounds of the buffers the
// kernels share, and what both backends implement.
//
// The Python frontends decline unsupported requests by name first; these
// checks are the backstop that keeps a direct call to an extension from
// reading or writing out of bounds, or from silently ignoring part of a
// request (a selection on another variable, a multipole axis on one triplet
// leg only).

#pragma once

#include <stdexcept>
#include <string>

#include "common.h"
#include "args.h"
#include "countn_plan.h"

// The scatter of the CPU count2 kernel, from its name, the value of the
// tuning key of the Python frontends.
inline ScatterKind get_scatter_kind(const std::string& scatter) {
    if (scatter == "scalar") return ScatterKind::Scalar;
    if (scatter == "binmajor") return ScatterKind::BinMajor;
    throw std::invalid_argument("scatter must be one of: scalar, binmajor");
}

// The pair counts. The ell list rides a buffer of MAX_POLE + 2, and the
// Legendre cache of MAX_POLE + 1 entries is indexed by ell, so both the
// number of multipoles and the largest ell are bounded.
inline void validate_count2(const Count2Attrs& attrs, const IndexValue& index_value1,
                            const IndexValue& index_value2) {
    const BinAttrs& battrs = attrs.battrs;
    if (attrs.mattrs.type != MESH_CARTESIAN && attrs.mattrs.type != MESH_ANGULAR)
        throw std::invalid_argument("count2: mesh type not implemented");
    // mu, rp, pi and the multipoles are taken along a line of sight, which
    // has to be named.
    for (size_t idim = 0; idim < battrs.ndim; idim++) {
        const VAR_TYPE var = battrs.var[idim];
        if ((var == VAR_MU || var == VAR_RP || var == VAR_PI || var == VAR_POLE) && battrs.los[idim] == LOS_NONE)
            throw std::invalid_argument("count2: mu, rp, pi and multipole axes need a line of sight");
    }
    for (size_t idim = 0; idim < battrs.ndim; idim++) {
        if (battrs.var[idim] != VAR_POLE) continue;
        if (battrs.shape[idim] > MAX_POLE + 2)
            throw std::invalid_argument("count2: too many multipoles requested");
        // The spherical Bessel functions of a (k, pole) tail are implemented for ell = 0, 2 and 4 only.
        const bool kpoles = (idim > 0 && battrs.var[idim - 1] == VAR_K);
        for (size_t ill = 0; ill < battrs.shape[idim]; ill++) {
            const FLOAT ell = battrs.array[idim][ill];
            if (ell > MAX_POLE)
                throw std::invalid_argument("count2: multipole ell above MAX_POLE requested");
            if (kpoles && ell != 0. && ell != 2. && ell != 4.)
                throw std::invalid_argument("count2: (k, pole) axes are implemented for ell = 0, 2 and 4 only");
        }
    }
    for (size_t idim = 0; idim < attrs.sattrs.ndim; idim++) {
        if (attrs.sattrs.var[idim] != VAR_S && attrs.sattrs.var[idim] != VAR_THETA)
            throw std::invalid_argument("count2: only s and theta selections are implemented");
    }
    // A pair has one angle: the angular upweight is looked up along one axis.
    if (attrs.wattrs.angular.size && attrs.wattrs.angular.ndim != 1)
        throw std::invalid_argument("count2: only 1D angular weights are implemented");
    for (const IndexValue* index_value : {&index_value1, &index_value2}) {
        if (index_value->size_split > 1)
            throw std::invalid_argument("count2: only one split label is supported");
        // The spin projection reads two components from the start of the spin columns.
        if (index_value->size_spin && index_value->size_spin != 2)
            throw std::invalid_argument("count2: spin needs exactly 2 components");
        if (index_value->size_negative_weight > 1)
            throw std::invalid_argument("count2: only one negative weight is supported");
    }
    if (attrs.spattrs.nsplits && !(index_value1.size_split && index_value2.size_split))
        throw std::invalid_argument("count2: jackknife splits need a split label on both catalogues");
    if (index_value1.size_bitwise_weight != index_value2.size_bitwise_weight)
        throw std::invalid_argument("count2: both catalogues must carry the same number of bitwise weights");
}

// The triplet counts, count3 (close false) and count3close (close true, with
// an optional (2, 3) axis). Each leg (1, 2) and (1, 3) bins in s or theta,
// with an optional multipole axis on both legs or on neither.
inline void validate_count3(const Count3Attrs& attrs, const bool close) {
    for (const MeshAttrs* mattrs : {&attrs.mattrs1, &attrs.mattrs2, &attrs.mattrs3}) {
        if (mattrs->type != MESH_CARTESIAN && mattrs->type != MESH_ANGULAR)
            throw std::invalid_argument("count3: mesh type not implemented");
    }
    for (const BinAttrs* battrs : {&attrs.battrs12, &attrs.battrs13}) {
        if (battrs->ndim < 1 || battrs->ndim > 2)
            throw std::invalid_argument("count3: each triplet leg takes one separation axis and an optional multipole axis");
        if (battrs->var[0] != VAR_S && battrs->var[0] != VAR_THETA)
            throw std::invalid_argument("count3: triplet legs bin in s or theta only");
        if (battrs->ndim == 2 && battrs->var[1] != VAR_POLE)
            throw std::invalid_argument("count3: the second triplet axis must be the multipole axis");
    }
    const bool poles12 = (attrs.battrs12.ndim == 2), poles13 = (attrs.battrs13.ndim == 2);
    if (poles12 != poles13)
        throw std::invalid_argument("count3: either both triplet legs carry a multipole axis or neither");
    if (poles12) {
        // The ell list of a leg rides a buffer of MMAX_SIZE entries.
        for (const BinAttrs* battrs : {&attrs.battrs12, &attrs.battrs13}) {
            if (battrs->shape[1] > MMAX_SIZE)
                throw std::invalid_argument("count3: too many multipoles requested");
            for (size_t ill = 0; ill < battrs->shape[1]; ill++) {
                if (battrs->array[1][ill] > ELLMAX)
                    throw std::invalid_argument("count3: triplet multipoles are implemented up to ell = " + std::to_string(ELLMAX));
            }
        }
    }
    if (attrs.spattrs.mode != SPLIT_NONE && (close || attrs.spattrs.mode != SPLIT_MATRIX))
        throw std::invalid_argument("count3: only matrix splits are implemented, and none for count3close");
    if (close && attrs.battrs23.ndim > 0) {
        if (attrs.battrs23.ndim != 1 || (attrs.battrs23.var[0] != VAR_S && attrs.battrs23.var[0] != VAR_THETA))
            throw std::invalid_argument("count3close: the (2, 3) triplet axis bins in s or theta only");
    }
}


// The N-point counts: bins in s only, a line of sight that is that of the first
// particle or an axis, multiplets that couple to a scalar, and, among the legs
// of a same catalogue, increasing bins.
inline void validate_countn(const CountNAttrs& attrs) {
    if (attrs.n < 3 || attrs.n > COUNTN_MAX)
        throw std::invalid_argument("countn: n must be between 3 and " + std::to_string(COUNTN_MAX));
    const size_t nlegs = static_cast<size_t>(attrs.n - 1);
    if (attrs.catalogs.size() != nlegs) throw std::invalid_argument("countn: each of the n - 1 legs must have a catalogue");
    for (const int catalog : attrs.catalogs)
        if (catalog < 0 || catalog >= static_cast<int>(attrs.mattrs2.size())) throw std::invalid_argument("countn: a leg has no such catalogue");
    if (attrs.battrs.ndim != 1 || attrs.battrs.var[0] != VAR_S)
        throw std::invalid_argument("countn: the only binning is in s");
    if (attrs.los == LOS_MIDPOINT || attrs.los == LOS_ENDPOINT)
        throw std::invalid_argument("countn: the line of sight must be 'firstpoint', 'x', 'y' or 'z'");
    for (const std::vector<int>& ells : attrs.ells) {
        std::string name;
        for (const int ell : ells) name += (name.empty() ? "" : ", ") + std::to_string(ell);
        name = "countn: the multiplet (" + name + ")";
        if (ells.size() != get_countn_nells(attrs.n))
            throw std::invalid_argument(name + " does not have the " + std::to_string(get_countn_nells(attrs.n)) + " multipoles of n = " + std::to_string(attrs.n));
        const CountNMultiplet multiplet = split_countn_ells(attrs.n, ells);
        bool triangle = true;
        for (const CountNChain& chain : multiplet.chains) {
            for (size_t index = 0; index < chain.size(); index += (index == 0) ? 1 : 2)
                if (chain[index] < 0 || chain[index] > ELLMAX)
                    throw std::invalid_argument(name + " has a leg out of the multipoles implemented, 0 to " + std::to_string(ELLMAX));
            for (size_t index = 2; index < chain.size(); index += 2)
                triangle = triangle && chain[index] >= std::abs(chain[index - 2] - chain[index - 1]) && chain[index] <= chain[index - 2] + chain[index - 1];
        }
        const int ell1 = multiplet.chains[0].back(), ell2 = multiplet.chains[1].back();
        triangle = triangle && multiplet.ell >= std::abs(ell1 - ell2) && multiplet.ell <= ell1 + ell2;
        if (!triangle) throw std::invalid_argument(name + " violates the triangle conditions");
        if (attrs.los == LOS_NONE && multiplet.ell != 0) throw std::invalid_argument(name + " needs a line of sight");
    }
    for (const std::vector<int>& bins : attrs.bins) {
        bool valid = (bins.size() == nlegs);
        for (size_t ileg = 0; valid && ileg < nlegs; ileg++) {
            valid = bins[ileg] >= 0 && bins[ileg] < static_cast<int>(attrs.battrs.shape[0]);
            for (size_t jleg = 0; jleg < ileg; jleg++) valid = valid && (attrs.catalogs[ileg] != attrs.catalogs[jleg] || bins[jleg] < bins[ileg]);
        }
        if (!valid) throw std::invalid_argument("countn: a set of bins must be n - 1 separation bins, increasing among the legs of a same catalogue");
    }
}
