// JAX FFI entry points for the CPU backend: cucountlib.ffi_cpu.
//
// Mirrors cuda/src/ffi_bind.cu. The FFI hands the handler only buffers and
// attributes, so the settings of a call -- the mesh, binning, weighting,
// selection and split attrs, and the particles' value layout -- travel as its
// "request" attribute, encoded by count2_request / count3_request
// (include/ffi_request.h).
//
// Two differences from the CUDA module, both because there is no device. The
// handlers take no stream, and the scratch buffer the CUDA handlers carve
// device allocations out of is accepted and ignored: the CPU paths allocate
// their own per-thread buffers. Keeping it in the signature means the jax
// frontend can call either module through one code path.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "count2.h"
#include "count3close.h"

#define CUCOUNT_NO_CUDA
#include "attrs.h"
#include "layout.h"
#include "ffi_request.h"

#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"

namespace py = pybind11;
namespace ffi = xla::ffi;
using namespace cucount::cpu;
using cucount_ffi::Count2Request;
using cucount_ffi::Count3Request;
using cucount_ffi::DecodedRequest;

namespace {

Particles ffi_particles(const ffi::Buffer<ffi::F64>& positions,
                        const ffi::Buffer<ffi::F64>& values,
                        IndexValue index_value) {
    Particles particles;
    particles.positions = const_cast<double*>(positions.typed_data());
    particles.values = const_cast<double*>(values.typed_data());
    particles.size = positions.dimensions().front();
    particles.index_value = index_value;
    return particles;
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

ffi::Error run_count2(const Count2Request& request,
                      const ffi::Buffer<ffi::F64>& positions1, const ffi::Buffer<ffi::F64>& values1,
                      const ffi::Buffer<ffi::F64>& positions2, const ffi::Buffer<ffi::F64>& values2,
                      ffi::ResultBuffer<ffi::F64>& counts) {
    const MeshAttrs& mattrs = request.attrs.mattrs;
    const BinAttrs& battrs = request.attrs.battrs;
    const WeightAttrs& wattrs = request.attrs.wattrs;
    const SelectionAttrs& sattrs = request.attrs.sattrs;
    const SplitAttrs& spattrs = request.attrs.spattrs;
    const IndexValue* index_value = request.index_value;

    const Particles p1 = ffi_particles(positions1, values1, index_value[0]);
    const Particles p2 = ffi_particles(positions2, values2, index_value[1]);

    Count2Layout layout = get_count2_layout(index_value[0], index_value[1],
                                            battrs, spattrs);
    const size_t csize = layout.nweights * layout.size;
    double* out = counts->typed_data();
    std::memset(out, 0, csize * sizeof(double));
    if (layout.size == 0) return ffi::Error::Success();

    if (!is_vectorized(index_value[0], index_value[1], battrs, wattrs, sattrs,
                       mattrs, spattrs)) {
        Count2Args g;
        g.p1 = p1;
        g.p2 = p2;
        g.attrs.mattrs = mattrs;
        g.attrs.battrs = battrs;
        g.attrs.wattrs = wattrs;
        g.attrs.sattrs = sattrs;
        g.attrs.spattrs = spattrs;
        g.nthreads = request.nthreads;
        g.out = out;
        Count2(g);
        return ffi::Error::Success();
    }

    // The vectorised kernel wants its own flattened columns; the pybind
    // binding does this too, and it is O(n) beside the pair loop.
    Count2KernelArgs a;
    a.pos1 = p1.positions;
    a.n1 = p1.size;
    a.pos2 = p2.positions;
    a.n2 = p2.size;

    std::vector<double> w1, w2, spin1, spin2, bw1, bw2, nw1, nw2;
    auto extract = [](const Particles& p, std::vector<double>& w,
                      std::vector<double>& spin, std::vector<double>& bw,
                      std::vector<double>& nw) {
        const IndexValue& iv = p.index_value;
        if (iv.size_individual_weight) {
            w.resize(p.size);
            for (size_t i = 0; i < p.size; i++)
                w[i] = p.values[i * iv.size + iv.start_individual_weight];
        }
        if (iv.size_spin) {
            spin.resize(2 * p.size);
            for (size_t i = 0; i < p.size; i++) {
                spin[2 * i + 0] = p.values[i * iv.size + iv.start_spin + 0];
                spin[2 * i + 1] = p.values[i * iv.size + iv.start_spin + 1];
            }
        }
        if (iv.size_bitwise_weight) {
            bw.resize(p.size * iv.size_bitwise_weight);
            for (size_t i = 0; i < p.size; i++)
                for (size_t ib = 0; ib < iv.size_bitwise_weight; ib++)
                    bw[i * iv.size_bitwise_weight + ib] =
                        p.values[i * iv.size + iv.start_bitwise_weight + ib];
        }
        if (iv.size_negative_weight) {
            nw.resize(p.size);
            for (size_t i = 0; i < p.size; i++)
                nw[i] = p.values[i * iv.size + iv.start_negative_weight];
        }
    };
    extract(p1, w1, spin1, bw1, nw1);
    extract(p2, w2, spin2, bw2, nw2);
    const std::vector<size_t> split1 = extract_splits(p1), split2 = extract_splits(p2);

    a.w1 = w1.empty() ? nullptr : w1.data();
    a.w2 = w2.empty() ? nullptr : w2.data();
    if (!spin1.empty()) { a.spin1 = spin1.data(); a.spin_order1 = (int)wattrs.spin[0]; }
    if (!spin2.empty()) { a.spin2 = spin2.data(); a.spin_order2 = (int)wattrs.spin[1]; }
    if (!bw1.empty() && !bw2.empty()) {
        a.bw1 = bw1.data();
        a.bw2 = bw2.data();
        a.nbitwise = p1.index_value.size_bitwise_weight;
        a.bitwise_default = wattrs.bitwise.default_value;
        a.bitwise_nrealizations = wattrs.bitwise.nrealizations;
        a.bitwise_noffset = wattrs.bitwise.noffset;
        a.bitwise_p_nbits = wattrs.bitwise.p_nbits;
        a.bitwise_p_correction = wattrs.bitwise.p_correction_nbits;
    }
    if (!nw1.empty() && !nw2.empty()) { a.nw1 = nw1.data(); a.nw2 = nw2.data(); }
    for (size_t i = 0; i < sattrs.ndim; i++) {
        if (sattrs.var[i] == VAR_S) {
            a.sel_s = true;
            a.sel_s_min = sattrs.smin[i];
            a.sel_s_max = sattrs.smax[i];
        }
        else {
            a.sel_theta = true;
            a.sel_ct_min = sattrs.smin[i];
            a.sel_ct_max = sattrs.smax[i];
        }
    }
    if (wattrs.angular.size) {
        a.angular_sep = wattrs.angular.sep[0];
        a.angular_weight = wattrs.angular.weight;
        a.angular_shape = wattrs.angular.shape[0];
        a.angular_bin = static_cast<int>(wattrs.angular.bin[0]);
        a.angular_sep_is_edges = wattrs.angular.sep_is_edges[0];
    }

    const bool ok2 = (battrs.ndim == 2 && battrs.var[1] == VAR_MU);
    const bool okp = (battrs.ndim == 2 && battrs.var[1] == VAR_POLE);

    a.sedges = battrs.array[0];
    a.nsbins = battrs.shape[0];
    if (ok2) {
        a.muedges = battrs.array[1];
        a.nmubins = battrs.shape[1];
    }
    std::vector<int> ells;
    if (okp) {
        for (size_t i = 0; i < battrs.shape[1]; i++)
            ells.push_back(static_cast<int>(battrs.array[1][i]));
        a.ells = ells.data();
        a.nells = ells.size();
        a.ells_even = true;
        for (int ell : ells) if (ell % 2) a.ells_even = false;
    }

    // s-bin policy from the shared classification: data() marks BIN_LIN via
    // is_linear, but flags BIN_LOG only above 1000 bins; re-check smaller
    // grids here so they keep the Log fast path.
    if (battrs.bin[0] == BIN_LIN) a.cfg.sbin = BIN_LIN;
    else if (battrs.bin[0] == BIN_LOG ||
             (battrs.asize[0] > 2 && battrs.array[0][0] > 0. &&
              is_log(battrs.array[0], battrs.asize[0],
                     battrs.array[0][1] / battrs.array[0][0])))
        a.cfg.sbin = BIN_LOG;
    else a.cfg.sbin = BIN_CUSTOM;

    a.cfg.ndim = ok2 ? 2 : 1;
    if (ok2 || okp) {
        // LOS_NONE is the one LOS_TYPE the kernel cannot serve: an axis has to
        // be named once mu is binned or projected on.
        if (battrs.los[1] == LOS_NONE)
            return ffi::Error::Internal("cpu backend: line of sight not implemented");
        a.cfg.los = battrs.los[1];
    }
    if (spattrs.nsplits) {
        a.split1 = split1.data();
        a.split2 = split2.data();
        a.nsplits = spattrs.nsplits;
    }
    a.symmetric = request.symmetric;
    a.cfg.periodic = mattrs.periodic;
    a.nthreads = request.nthreads;
    a.smax = mattrs.smax;
    for (int axis = 0; axis < 3; ++axis) {
        a.meshsize[axis] = mattrs.meshsize[axis];
        a.boxsize[axis] = mattrs.boxsize[axis];
        a.origin[axis] = mattrs.boxcenter[axis] - 0.5 * mattrs.boxsize[axis];
    }
    a.out = out;

    Count2Kernel(a);
    return ffi::Error::Success();
}

// The handlers decode the request and run; an exception (a malformed request,
// an allocation failure) becomes an FFI error instead of escaping into XLA.
ffi::Error count2Impl(ffi::Buffer<ffi::F64> positions1, ffi::Buffer<ffi::F64> values1,
                      ffi::Buffer<ffi::F64> positions2, ffi::Buffer<ffi::F64> values2,
                      ffi::ResultBuffer<ffi::F64> counts,
                      ffi::ResultBuffer<ffi::F64> buffer,
                      ffi::Span<const uint8_t> request) {
    (void)buffer;  // device scratch on the CUDA side; unused here
    try {
        const DecodedRequest<Count2Request> decoded(request.begin(), request.size());
        return run_count2(decoded.request, positions1, values1, positions2, values2, counts);
    } catch (const std::exception& error) {
        return ffi::Error::InvalidArgument(error.what());
    }
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    count2ffi, count2Impl,
    ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Attr<ffi::Span<const uint8_t>>("request")
);

// count3 and count3close: the same request, the same particles; count3 has no
// (2, 3) leg and ignores close_pair.
template <void (*Run)(const Count3Args&), bool close>
ffi::Error count3_handler(ffi::Buffer<ffi::F64> positions1, ffi::Buffer<ffi::F64> values1,
                          ffi::Buffer<ffi::F64> positions2, ffi::Buffer<ffi::F64> values2,
                          ffi::Buffer<ffi::F64> positions3, ffi::Buffer<ffi::F64> values3,
                          ffi::ResultBuffer<ffi::F64> counts,
                          ffi::ResultBuffer<ffi::F64> buffer,
                          ffi::Span<const uint8_t> request_bytes) {
    (void)buffer;
    try {
        const DecodedRequest<Count3Request> decoded(request_bytes.begin(), request_bytes.size());
        const Count3Request& request = decoded.request;
        Count3Args a;
        a.p1 = ffi_particles(positions1, values1, request.index_value[0]);
        a.p2 = ffi_particles(positions2, values2, request.index_value[1]);
        a.p3 = ffi_particles(positions3, values3, request.index_value[2]);
        a.attrs = request.attrs;
        a.nthreads = request.nthreads;
        a.close_pair = request.close_pair;

        BinAttrs none{};
        const Count3Layout layout = get_count3_layout(request.attrs.battrs12, request.attrs.battrs13,
                                                      close ? request.attrs.battrs23 : none, request.attrs.ells);
        a.out = counts->typed_data();
        std::memset(a.out, 0, layout.nweights * layout.size * sizeof(double));
        if (layout.size == 0) return ffi::Error::Success();
        Run(a);
        return ffi::Error::Success();
    } catch (const std::exception& error) {
        return ffi::Error::InvalidArgument(error.what());
    }
}

// The arguments of both triplet handlers: three catalogues, the counts, the
// (unused) scratch buffer, the request.
inline auto count3_binding() {
    return ffi::Ffi::Bind()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Attr<ffi::Span<const uint8_t>>("request");
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(count3ffi, (count3_handler<Count3, false>), count3_binding());
XLA_FFI_DEFINE_HANDLER_SYMBOL(count3closeffi, (count3_handler<Count3Close, true>), count3_binding());

template <typename T>
py::capsule EncapsulateFfiCall(T* fn) {
    static_assert(std::is_invocable_r_v<XLA_FFI_Error*, T, XLA_FFI_CallFrame*>,
                  "an FFI call must have the signature XLA_FFI_Error*(XLA_FFI_CallFrame*)");
    return py::capsule(reinterpret_cast<void*>(fn));
}

}  // namespace

PYBIND11_MODULE(ffi_cpu, m) {
    m.doc() = "JAX FFI entry points for the portable CPU backend";

    register_attrs(m);
    // The frontends size the default meshes for close_pair only when this is
    // set; an older build walked every close pair from particle 1.
    m.attr("count3close_strategies") = true;

    cucount_ffi::register_requests(m);
    m.def("count2", []() { return EncapsulateFfiCall(count2ffi); });
    m.def("count3close", []() { return EncapsulateFfiCall(count3closeffi); });
    m.def("count3", []() { return EncapsulateFfiCall(count3ffi); });
}
