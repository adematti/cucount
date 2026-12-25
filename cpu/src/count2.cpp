// count2: the dispatch between the Highway kernel and the generic path,
// and the lowering of the shared attrs to the kernel's flattened arguments.

#include <stdexcept>
#include <vector>

#include "binning.h"
#include "count2.h"
#include "count2_generic.h"

namespace cucount {
namespace cpu {

namespace {

// Contiguous copies of the packed-value columns the kernel consumes; O(n)
// doubles, trivial next to the pair loop.
struct Columns {
    std::vector<double> weight, spin, bitwise_weight, negative_weight;
    std::vector<size_t> split;

    explicit Columns(const Particles& particles) : split(extract_splits(particles)) {
        const IndexValue& index_value = particles.index_value;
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

template <typename T>
T* data_or_null(std::vector<T>& vector) { return vector.empty() ? nullptr : vector.data(); }

}  // namespace

void count2(const Count2Args& args, const Count2Tuning& tuning) {
    const Particles &p1 = args.p1, &p2 = args.p2;
    const MeshAttrs& mattrs = args.attrs.mattrs;
    const BinAttrs& battrs = args.attrs.battrs;
    const WeightAttrs& wattrs = args.attrs.wattrs;
    const SelectionAttrs& sattrs = args.attrs.sattrs;
    const SplitAttrs& spattrs = args.attrs.spattrs;

    // Anything the vectorised kernel does not cover (theta, rp, pi or k axes,
    // the angular mesh) goes to the generic path; the tuning has no effect there.
    if (!is_vectorized(p1.index_value, p2.index_value, battrs, wattrs, sattrs, mattrs, spattrs)) {
        count2_generic(args);
        return;
    }

    // Which second axis: mu bins, or the multipoles. ndim == 2 alone is
    // ambiguous, as (s, pole) has ndim 2 as well.
    const bool with_mu = (battrs.ndim == 2 && battrs.var[1] == VAR_MU);
    const bool with_poles = (battrs.ndim == 2 && battrs.var[1] == VAR_POLE);

    Count2KernelArgs a;
    a.pos1 = p1.positions;
    a.n1 = p1.size;
    a.pos2 = p2.positions;
    a.n2 = p2.size;

    Columns columns1(p1), columns2(p2);
    a.w1 = data_or_null(columns1.weight);
    a.w2 = data_or_null(columns2.weight);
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
    // forms; anything else takes the full recursion, exactly as on the GPU.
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
    if (with_mu || with_poles) {
        // An axis has to be named once mu is binned or projected on.
        if (battrs.los[1] == LOS_NONE)
            throw std::invalid_argument("count2: line of sight not implemented");
        a.cfg.los = battrs.los[1];
    }
    if (spattrs.nsplits) {
        a.split1 = columns1.split.data();
        a.split2 = columns2.split.data();
        a.nsplits = spattrs.nsplits;
    }
    a.symmetric = tuning.symmetric;
    a.cfg.periodic = mattrs.periodic;
    a.cfg.float32 = tuning.float32;
    a.cfg.scatter = tuning.scatter;
    a.nthreads = args.nthreads;

    // The mesh comes from MeshAttrs, exactly as the CUDA backend receives it,
    // so meshsize= and refine= mean the same thing on both backends.
    a.smax = mattrs.smax;
    for (int axis = 0; axis < 3; ++axis) {
        a.boxsize[axis] = mattrs.boxsize[axis];
        a.origin[axis] = mattrs.boxcenter[axis] - 0.5 * mattrs.boxsize[axis];
        a.meshsize[axis] = mattrs.meshsize[axis];
    }

    a.out = args.out;
    a.timings = args.timings;
    count2_kernel(a);
}

}  // namespace cpu
}  // namespace cucount
