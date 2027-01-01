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
// their own per-thread buffers. Keeping it in the signature, its size given by
// the same *_scratch_size functions, means the jax frontend can call either
// module through one code path. In turn, these handlers alone read the CPU
// tuning of a request: its threads, its Highway target, and for count2 the
// precision of the geometry and the scatter of the histogram.

#include <algorithm>
#include <vector>

#include "cucount.h"

#include "ffi_handler.h"

namespace py = pybind11;
using namespace cucount::cpu;
using namespace cucount_ffi;

namespace {

ffi::Error count2_handler(F64Buffer positions1, F64Buffer values1, F64Buffer positions2, F64Buffer values2,
                      ffi::ResultBuffer<ffi::F64> counts, ffi::ResultBuffer<ffi::F64> buffer,
                      ffi::Span<const uint8_t> request_bytes) {
    (void)buffer;  // device scratch on the CUDA side; unused here
    return run_request<Count2Request>(request_bytes, [&](const Count2Request& request) {
        Count2Args args;
        args.particles1 = ffi_particles(positions1, values1, request.index_value[0]);
        args.particles2 = ffi_particles(positions2, values2, request.index_value[1]);
        args.attrs = request.attrs;
        args.nthreads = request.nthreads;
        args.out = counts->typed_data();
        const CountLayout layout = get_count2_layout(request.index_value[0], request.index_value[1],
                                                      request.attrs.battrs, request.attrs.spattrs);
        std::fill_n(args.out, layout.names.size() * layout.size, 0.);
        const Count2Tuning tuning{request.symmetric, request.float32, request.scatter};
        const TargetPin pin(request.isa.data());
        if (layout.size) count2(args, tuning);
        return ffi::Error::Success();
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(count2ffi, count2_handler, bind_count<2>(ffi::Ffi::Bind()));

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
        args.particles1 = ffi_particles(positions1, values1, request.index_value[0]);
        args.particles2 = ffi_particles(positions2, values2, request.index_value[1]);
        args.particles3 = ffi_particles(positions3, values3, request.index_value[2]);
        args.attrs = request.attrs;
        args.nthreads = request.nthreads;
        args.close_pair = request.close_pair;
        args.out = counts->typed_data();
        const CountLayout layout = get_count3_layout(request.attrs.battrs12, request.attrs.battrs13,
                                                      request.attrs.battrs23, request.attrs.ells);
        std::fill_n(args.out, layout.names.size() * layout.size, 0.);
        const TargetPin pin(request.isa.data());
        if (layout.size) Run(args);
        return ffi::Error::Success();
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(count3ffi, count3_handler<count3>, bind_count<3>(ffi::Ffi::Bind()));
XLA_FFI_DEFINE_HANDLER_SYMBOL(count3closeffi, count3_handler<count3close>, bind_count<3>(ffi::Ffi::Bind()));

ffi::Error countn_handler(ffi::RemainingArgs catalogues, ffi::ResultBuffer<ffi::F64> counts, ffi::ResultBuffer<ffi::F64> buffer,
                          ffi::Span<const uint8_t> request_bytes) {
    (void)buffer;
    return run_request<CountNRequest>(request_bytes, [&](const CountNRequest& request) {
        const std::vector<Particles> particles = ffi_catalogues(catalogues, request.index_value);
        const CountLayout layout = get_countn_layout(request.attrs);
        std::fill_n(counts->typed_data(), layout.size, 0.);
        const TargetPin pin(request.isa.data());
        if (layout.size) countn({particles[0], {particles.begin() + 1, particles.end()}, request.attrs, request.nthreads, counts->typed_data()});
        return ffi::Error::Success();
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(countnffi, countn_handler, bind_count_catalogues(ffi::Ffi::Bind()));

}  // namespace

PYBIND11_MODULE(ffi_cpu, m) {
    m.doc() = "JAX FFI entry points for the portable CPU backend";

    register_attrs(m);

    register_requests(m);
    m.def("count2", []() { return encapsulate(count2ffi); });
    m.def("count3close", []() { return encapsulate(count3closeffi); });
    m.def("count3", []() { return encapsulate(count3ffi); });
    m.def("countn", []() { return encapsulate(countnffi); });
    // The scratch buffer goes unused: it takes one value, whatever the call.
    for (const char* name : {"count2_scratch_size", "count3close_scratch_size", "count3_scratch_size", "countn_scratch_size"})
        m.def(name, [](py::object, py::object) { return 1; },
              "The scratch buffer (float64 values) of a call: one value, unused on the CPU.",
              py::arg("request"), py::arg("nparticles"));
}
