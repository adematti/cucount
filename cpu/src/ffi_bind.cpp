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

#include <algorithm>

// First, because they pull in cmath.h, which undefines common.h's convenience
// macros on its way out; attrs.h's own include of common.h then restores them.
#include "count2_driver.h"
#include "count3.h"
#include "count3close.h"

#define CUCOUNT_NO_CUDA
#include "ffi_handler.h"

namespace py = pybind11;
using namespace cucount::cpu;
using namespace cucount_ffi;

namespace {

ffi::Error count2Impl(F64Buffer positions1, F64Buffer values1, F64Buffer positions2, F64Buffer values2,
                      ffi::ResultBuffer<ffi::F64> counts, ffi::ResultBuffer<ffi::F64> buffer,
                      ffi::Span<const uint8_t> request_bytes) {
    (void)buffer;  // device scratch on the CUDA side; unused here
    return run_request<Count2Request>(request_bytes, [&](const Count2Request& request) {
        Count2Args args;
        args.p1 = ffi_particles(positions1, values1, request.index_value[0]);
        args.p2 = ffi_particles(positions2, values2, request.index_value[1]);
        args.attrs = request.attrs;
        args.nthreads = request.nthreads;
        args.out = counts->typed_data();
        const Count2Layout layout = get_count2_layout(request.index_value[0], request.index_value[1],
                                                      request.attrs.battrs, request.attrs.spattrs);
        std::fill_n(args.out, layout.nweights * layout.size, 0.);
        Count2Tuning tuning;
        tuning.symmetric = request.symmetric;
        if (layout.size) CountPairs(args, tuning);
        return ffi::Error::Success();
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(count2ffi, count2Impl, bind_count<2>(ffi::Ffi::Bind()));

// count3 and count3close: the same request, the same particles; count3 has no
// (2, 3) leg and ignores close_pair.
template <void (*Run)(const Count3Args&)>
ffi::Error count3_handler(F64Buffer positions1, F64Buffer values1, F64Buffer positions2, F64Buffer values2,
                          F64Buffer positions3, F64Buffer values3,
                          ffi::ResultBuffer<ffi::F64> counts, ffi::ResultBuffer<ffi::F64> buffer,
                          ffi::Span<const uint8_t> request_bytes) {
    (void)buffer;
    return run_request<Count3Request>(request_bytes, [&](const Count3Request& request) {
        Count3Args args;
        args.p1 = ffi_particles(positions1, values1, request.index_value[0]);
        args.p2 = ffi_particles(positions2, values2, request.index_value[1]);
        args.p3 = ffi_particles(positions3, values3, request.index_value[2]);
        args.attrs = request.attrs;
        args.nthreads = request.nthreads;
        args.close_pair = request.close_pair;
        args.out = counts->typed_data();
        const Count3Layout layout = get_count3_layout(request.attrs.battrs12, request.attrs.battrs13,
                                                      request.attrs.battrs23, request.attrs.ells);
        std::fill_n(args.out, layout.nweights * layout.size, 0.);
        if (layout.size) Run(args);
        return ffi::Error::Success();
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(count3ffi, count3_handler<Count3>, bind_count<3>(ffi::Ffi::Bind()));
XLA_FFI_DEFINE_HANDLER_SYMBOL(count3closeffi, count3_handler<Count3Close>, bind_count<3>(ffi::Ffi::Bind()));

}  // namespace

PYBIND11_MODULE(ffi_cpu, m) {
    m.doc() = "JAX FFI entry points for the portable CPU backend";

    register_attrs(m);
    // The frontends size the default meshes for close_pair only when this is
    // set; an older build walked every close pair from particle 1.
    m.attr("count3close_strategies") = true;

    register_requests(m);
    m.def("count2", []() { return encapsulate(count2ffi); });
    m.def("count3close", []() { return encapsulate(count3closeffi); });
    m.def("count3", []() { return encapsulate(count3ffi); });
}
