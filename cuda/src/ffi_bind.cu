#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cuda.h>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <type_traits>
#include <memory>

#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"

#include "mesh.h"
#include "count2.h"
#include "count3close.h"
#include "count3.h"
#include "common.h"
#include "cucount.h"
#include "ffi_request.h"

// JAX FFI entry points for the CUDA backend: cucountlib.ffi_cuda. The FFI hands
// a handler only buffers and attributes, so the settings of a call travel as
// its "request" attribute, encoded by count2_request / count3_request
// (include/ffi_request.h). Mirrors cpu/src/ffi_bind.cpp.

namespace py = pybind11;
namespace ffi = xla::ffi;
using cucount_ffi::Count2Request;
using cucount_ffi::Count3Request;
using cucount_ffi::DecodedRequest;

#define MAX_NBLOCKS 256
#define MAX_NTHREADS_PER_BLOCK 512

// The scratch count3 needs (in float64 values) for nparticles1 particles 1,
// with the settings of a request from count3_request.
size_t count3_scratch_size_py(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> request, size_t nparticles1)
{
    const DecodedRequest<Count3Request> decoded(request.data(), request.size());
    const size_t nbytes = count3_scratch_size(decoded.request.attrs, nparticles1);
    return (nbytes + sizeof(FLOAT) - 1) / sizeof(FLOAT);
}

CLOSE_PAIR close_pair_from_code(int code)
{
    if (code == 13) return CLOSE_PAIR_13;
    if (code == 23) return CLOSE_PAIR_23;
    return CLOSE_PAIR_12;
}


// -----------------------------------------------------------------------------
// FFI helpers
// -----------------------------------------------------------------------------

void set_mem_buffer(DeviceMemoryBuffer *membuffer, ffi::ResultBuffer<ffi::F64> buffer) {
    membuffer->ptr = (void *) buffer->typed_data();
    membuffer->size = buffer->dimensions().front() * 8 / sizeof(char);
    membuffer->offset = 0;
}

Particles get_ffi_particles(
    ffi::Buffer<ffi::F64> positions,
    ffi::Buffer<ffi::F64> values,
    IndexValue index_value)
{
    Particles particles;
    particles.positions = positions.typed_data();
    particles.values = values.typed_data();
    particles.size = positions.dimensions().front();
    particles.index_value = index_value;
    return particles;
}

// -----------------------------------------------------------------------------
// Handlers: each decodes its request and runs; an exception (a malformed
// request, an allocation failure) becomes an FFI error instead of escaping
// into XLA.
// -----------------------------------------------------------------------------

ffi::Error cuda_status()
{
    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(
            std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }
    return ffi::Error::Success();
}

ffi::Error count2Impl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> positions1,
    ffi::Buffer<ffi::F64> values1,
    ffi::Buffer<ffi::F64> positions2,
    ffi::Buffer<ffi::F64> values2,
    ffi::ResultBuffer<ffi::F64> counts,
    ffi::ResultBuffer<ffi::F64> buffer,
    ffi::Span<const uint8_t> request_bytes)
{
    try {
        const DecodedRequest<Count2Request> decoded(request_bytes.begin(), request_bytes.size());
        const Count2Request& request = decoded.request;

        Particles list_particles[MAX_NMESH];
        Mesh list_mesh[MAX_NMESH];
        for (size_t imesh = 0; imesh < MAX_NMESH; imesh++) {
            list_particles[imesh].size = 0;
            list_mesh[imesh].total_nparticles = 0;
        }
        list_particles[0] = get_ffi_particles(positions1, values1, request.index_value[0]);
        list_particles[1] = get_ffi_particles(positions2, values2, request.index_value[1]);

        DeviceMemoryBuffer membuffer;
        set_mem_buffer(&membuffer, buffer);
        membuffer.nblocks = MAX_NBLOCKS;
        membuffer.nthreads_per_block = MAX_NTHREADS_PER_BLOCK * 16;  // not used in memory allocation

        set_mesh(list_particles, list_mesh, request.attrs.mattrs, &membuffer, stream);
        count2(counts->typed_data(), list_mesh, request.attrs, &membuffer, stream);
        return cuda_status();
    } catch (const std::exception& error) {
        return ffi::Error::InvalidArgument(error.what());
    }
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    count2ffi, count2Impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Attr<ffi::Span<const uint8_t>>("request")
);

// count3 and count3close: the same request, the same particles, one mesh per
// catalogue; count3 has no (2, 3) leg and ignores close_pair.
template <bool close>
ffi::Error count3_handler(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> positions1,
    ffi::Buffer<ffi::F64> values1,
    ffi::Buffer<ffi::F64> positions2,
    ffi::Buffer<ffi::F64> values2,
    ffi::Buffer<ffi::F64> positions3,
    ffi::Buffer<ffi::F64> values3,
    ffi::ResultBuffer<ffi::F64> counts,
    ffi::ResultBuffer<ffi::F64> buffer,
    ffi::Span<const uint8_t> request_bytes)
{
    try {
        const DecodedRequest<Count3Request> decoded(request_bytes.begin(), request_bytes.size());
        const Count3Request& request = decoded.request;
        const Count3Attrs& attrs = request.attrs;

        const Particles particles[3] = {
            get_ffi_particles(positions1, values1, request.index_value[0]),
            get_ffi_particles(positions2, values2, request.index_value[1]),
            get_ffi_particles(positions3, values3, request.index_value[2])};
        const MeshAttrs mattrs[3] = {attrs.mattrs1, attrs.mattrs2, attrs.mattrs3};

        DeviceMemoryBuffer membuffer;
        set_mem_buffer(&membuffer, buffer);
        membuffer.nblocks = MAX_NBLOCKS;
        membuffer.nthreads_per_block = close ? MAX_NTHREADS_PER_BLOCK * 16 : MAX_NTHREADS_PER_BLOCK;

        // One catalogue at a time, each with its own mesh attrs.
        Mesh meshes[3];
        for (size_t icatalogue = 0; icatalogue < 3; icatalogue++) {
            Particles plist[MAX_NMESH];
            Mesh mlist[MAX_NMESH];
            for (size_t imesh = 0; imesh < MAX_NMESH; ++imesh) {
                plist[imesh].size = 0;
                mlist[imesh].total_nparticles = 0;
            }
            plist[0] = particles[icatalogue];
            set_mesh(plist, mlist, mattrs[icatalogue], &membuffer, stream);
            meshes[icatalogue] = mlist[0];
        }

        if (close)
            count3close(counts->typed_data(), meshes[0], meshes[1], meshes[2], attrs,
                        close_pair_from_code(request.close_pair), &membuffer, stream);
        else
            count3(counts->typed_data(), meshes[0], meshes[1], meshes[2], attrs, &membuffer, stream);
        return cuda_status();
    } catch (const std::exception& error) {
        return ffi::Error::InvalidArgument(error.what());
    }
}

// The arguments of both triplet handlers: the stream, three catalogues, the
// counts, the scratch buffer, the request.
inline auto count3_binding()
{
    return ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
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

XLA_FFI_DEFINE_HANDLER_SYMBOL(count3closeffi, count3_handler<true>, count3_binding());
XLA_FFI_DEFINE_HANDLER_SYMBOL(count3ffi, count3_handler<false>, count3_binding());

// -----------------------------------------------------------------------------
// Capsule helper
// -----------------------------------------------------------------------------

template <typename T>
py::capsule EncapsulateFfiCall(T *fn) {
    static_assert(std::is_invocable_r_v<XLA_FFI_Error *, T, XLA_FFI_CallFrame *>,
                  "Encapsulated function must be an XLA FFI handler");
    return py::capsule(reinterpret_cast<void *>(fn));
}

// -----------------------------------------------------------------------------
// Module
// -----------------------------------------------------------------------------

PYBIND11_MODULE(ffi_cuda, m) {
    register_attrs(m);
    cucount_ffi::register_requests(m);
    m.def("count2", []() { return EncapsulateFfiCall(count2ffi); });
    m.def("count3close", []() { return EncapsulateFfiCall(count3closeffi); });
    m.def("count3", []() { return EncapsulateFfiCall(count3ffi); });
    m.def("count3_scratch_size", &count3_scratch_size_py,
          "The count3 scratch size (float64 values) for nparticles1 particles 1, with the settings of a request.",
          py::arg("request"), py::arg("nparticles1"));
}
