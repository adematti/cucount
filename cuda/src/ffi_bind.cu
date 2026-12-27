// JAX FFI entry points for the CUDA backend: cucountlib.ffi_cuda. The FFI hands
// a handler only buffers and attributes, so the settings of a call travel as
// its "request" attribute, encoded by count2_request / count3_request
// (include/ffi_request.h). Mirrors cpu/src/ffi_bind.cpp.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <array>
#include <string>

#include "count2.h"
#include "count3close.h"
#include "count3.h"
#include "cucount.h"
#include "ffi_handler.h"

namespace py = pybind11;
using namespace cucount_ffi;

#define MAX_NBLOCKS 256
#define MAX_NTHREADS_PER_BLOCK 512

using RequestBytes = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

// The scratch buffer (float64 values) the count2 handler takes for catalogues
// of nparticles particles, with the settings of a request from count2_request:
// the two meshes, then the count.
size_t count2_scratch_size_py(RequestBytes request_bytes, const std::array<size_t, 2>& nparticles)
{
    const DecodedRequest<Count2Request> decoded(request_bytes.data(), request_bytes.size());
    const Count2Request& request = decoded.request;
    size_t nbytes = count2_scratch_size(request.attrs, request.index_value[0], request.index_value[1], MAX_NBLOCKS);
    for (size_t icatalogue = 0; icatalogue < 2; icatalogue++)
        nbytes += mesh_scratch_size(request.attrs.mattrs, request.index_value[icatalogue], nparticles[icatalogue]);
    return (nbytes + sizeof(double) - 1) / sizeof(double);
}

// The same for the count3close (close) and count3 handlers, with a request
// from count3_request: the three meshes, then the count.
template <bool close>
size_t count3_scratch_size_py(RequestBytes request_bytes, const std::array<size_t, 3>& nparticles)
{
    const DecodedRequest<Count3Request> decoded(request_bytes.data(), request_bytes.size());
    const Count3Attrs& attrs = decoded.request.attrs;
    const MeshAttrs mattrs[3] = {attrs.mattrs1, attrs.mattrs2, attrs.mattrs3};
    size_t nbytes = close ? count3close_scratch_size(attrs, MAX_NBLOCKS) : count3_scratch_size(attrs, nparticles[0]);
    for (size_t icatalogue = 0; icatalogue < 3; icatalogue++)
        nbytes += mesh_scratch_size(mattrs[icatalogue], decoded.request.index_value[icatalogue], nparticles[icatalogue]);
    return (nbytes + sizeof(double) - 1) / sizeof(double);
}

// The device allocations of a handler, carved out of its scratch buffer.
DeviceMemoryBuffer scratch_buffer(ffi::ResultBuffer<ffi::F64> buffer, const size_t nthreads_per_block)
{
    DeviceMemoryBuffer membuffer;
    membuffer.ptr = (void *) buffer->typed_data();
    membuffer.size = buffer->dimensions().front() * sizeof(double);
    membuffer.offset = 0;
    membuffer.nblocks = MAX_NBLOCKS;
    membuffer.nthreads_per_block = nthreads_per_block;
    return membuffer;
}

ffi::Error cuda_status()
{
    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }
    return ffi::Error::Success();
}

ffi::Error count2Impl(
    cudaStream_t stream,
    F64Buffer positions1, F64Buffer values1,
    F64Buffer positions2, F64Buffer values2,
    ffi::ResultBuffer<ffi::F64> counts,
    ffi::ResultBuffer<ffi::F64> buffer,
    ffi::Span<const uint8_t> request_bytes)
{
    return run_request<Count2Request>(request_bytes, [&](const Count2Request& request) {
        const Particles particles[2] = {ffi_particles(positions1, values1, request.index_value[0]),
                                        ffi_particles(positions2, values2, request.index_value[1])};
        const MeshAttrs mattrs[2] = {request.attrs.mattrs, request.attrs.mattrs};
        // 16 x 512 threads per block is above every device's limit, so the occupancy choice stands.
        DeviceMemoryBuffer membuffer = scratch_buffer(buffer, MAX_NTHREADS_PER_BLOCK * 16);
        Mesh meshes[MAX_NMESH];
        set_meshes(particles, mattrs, 2, meshes, &membuffer, stream);
        count2(counts->typed_data(), meshes, request.attrs, &membuffer, stream);
        return cuda_status();
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(count2ffi, count2Impl, bind_count<2>(ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()));

// count3 and count3close: the same request, the same particles, one mesh per
// catalogue; count3 has no (2, 3) leg and ignores close_pair.
template <bool close>
ffi::Error count3_handler(
    cudaStream_t stream,
    F64Buffer positions1, F64Buffer values1,
    F64Buffer positions2, F64Buffer values2,
    F64Buffer positions3, F64Buffer values3,
    ffi::ResultBuffer<ffi::F64> counts,
    ffi::ResultBuffer<ffi::F64> buffer,
    ffi::Span<const uint8_t> request_bytes)
{
    return run_request<Count3Request>(request_bytes, [&](const Count3Request& request) {
        const Count3Attrs& attrs = request.attrs;
        const Particles particles[3] = {ffi_particles(positions1, values1, request.index_value[0]),
                                        ffi_particles(positions2, values2, request.index_value[1]),
                                        ffi_particles(positions3, values3, request.index_value[2])};
        const MeshAttrs mattrs[3] = {attrs.mattrs1, attrs.mattrs2, attrs.mattrs3};
        DeviceMemoryBuffer membuffer = scratch_buffer(buffer, close ? MAX_NTHREADS_PER_BLOCK * 16 : MAX_NTHREADS_PER_BLOCK);
        Mesh meshes[MAX_NMESH];
        set_meshes(particles, mattrs, 3, meshes, &membuffer, stream);
        if (close)
            count3close(counts->typed_data(), meshes[0], meshes[1], meshes[2], attrs,
                        close_pair_enum(request.close_pair), &membuffer, stream);
        else
            count3(counts->typed_data(), meshes[0], meshes[1], meshes[2], attrs, &membuffer, stream);
        return cuda_status();
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(count3closeffi, count3_handler<true>, bind_count<3>(ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()));
XLA_FFI_DEFINE_HANDLER_SYMBOL(count3ffi, count3_handler<false>, bind_count<3>(ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()));

PYBIND11_MODULE(ffi_cuda, m) {
    register_attrs(m);
    register_requests(m);
    m.def("count2", []() { return encapsulate(count2ffi); });
    m.def("count3close", []() { return encapsulate(count3closeffi); });
    m.def("count3", []() { return encapsulate(count3ffi); });
    m.def("count2_scratch_size", &count2_scratch_size_py,
          "The scratch buffer (float64 values) of a count2 call on catalogues of nparticles particles, with the settings of a request.",
          py::arg("request"), py::arg("nparticles"));
    m.def("count3close_scratch_size", &count3_scratch_size_py<true>,
          "The scratch buffer (float64 values) of a count3close call on catalogues of nparticles particles, with the settings of a request.",
          py::arg("request"), py::arg("nparticles"));
    m.def("count3_scratch_size", &count3_scratch_size_py<false>,
          "The scratch buffer (float64 values) of a count3 call on catalogues of nparticles particles, with the settings of a request.",
          py::arg("request"), py::arg("nparticles"));
}
