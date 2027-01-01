// JAX FFI entry points for the CUDA backend: cucountlib.ffi_cuda. The FFI hands
// a handler only buffers and attributes, so the settings of a call travel as
// its "request" attribute, encoded by count2_request / count3_request / countn_request
// (include/ffi_request.h). Mirrors cpu/src/ffi_bind.cpp.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <array>
#include <string>
#include <vector>

#include "count2.h"
#include "count3close.h"
#include "count3.h"
#include "countn.h"
#include "cucount.h"
#include "group_cuda.h"
#include "ffi_handler.h"

namespace py = pybind11;
using namespace cucount::cuda;
using namespace cucount_ffi;

namespace {

constexpr int MAX_NBLOCKS = 256;
constexpr int MAX_NTHREADS_PER_BLOCK = 512;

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

// The same for the countn handler, with a request from countn_request.
size_t countn_scratch_size_py(RequestBytes request_bytes, const std::vector<size_t>& nparticles)
{
    const DecodedRequest<CountNRequest> decoded(request_bytes.data(), request_bytes.size());
    const CountNRequest& request = decoded.request;
    if (nparticles.size() != request.index_value.size()) throw std::invalid_argument("countn: each catalogue must have a number of particles");
    size_t nbytes = countn_scratch_size(request.attrs, nparticles[0]);
    for (size_t icatalogue = 0; icatalogue < nparticles.size(); icatalogue++)
        nbytes += mesh_scratch_size(icatalogue ? request.attrs.mattrs2[icatalogue - 1] : request.attrs.mattrs1, request.index_value[icatalogue], nparticles[icatalogue]);
    return (nbytes + sizeof(double) - 1) / sizeof(double);
}

// The device allocations of a handler, carved out of its scratch buffer.
DeviceMemoryBuffer scratch_buffer(ffi::ResultBuffer<ffi::F64> buffer, const size_t nthreads_per_block)
{
    return DeviceMemoryBuffer(buffer->typed_data(), buffer->dimensions().front() * sizeof(double), MAX_NBLOCKS,
                              nthreads_per_block);
}

ffi::Error cuda_status()
{
    cudaError_t last_error = cudaGetLastError();
    if (last_error != cudaSuccess) {
        return ffi::Error::Internal(std::string("CUDA error: ") + cudaGetErrorString(last_error));
    }
    return ffi::Error::Success();
}

ffi::Error count2_handler(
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
        const std::vector<Mesh> meshes = set_meshes(particles, mattrs, 2, &membuffer, stream);
        Count2Args args;
        args.mesh1 = meshes[0];
        args.mesh2 = meshes[1];
        args.attrs = request.attrs;
        args.buffer = &membuffer;
        args.stream = stream;
        args.out = counts->typed_data();
        count2(args);
        return cuda_status();
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(count2ffi, count2_handler, bind_count<2>(ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()));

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
        const std::vector<Mesh> meshes = set_meshes(particles, mattrs, 3, &membuffer, stream);
        Count3Args args;
        args.mesh1 = meshes[0];
        args.mesh2 = meshes[1];
        args.mesh3 = meshes[2];
        args.attrs = attrs;
        args.close_pair = request.close_pair;
        args.buffer = &membuffer;
        args.stream = stream;
        args.out = counts->typed_data();
        if (close) count3close(args);
        else count3(args);
        return cuda_status();
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(count3closeffi, count3_handler<true>, bind_count<3>(ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()));
XLA_FFI_DEFINE_HANDLER_SYMBOL(count3ffi, count3_handler<false>, bind_count<3>(ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()));

ffi::Error countn_handler(
    cudaStream_t stream,
    ffi::RemainingArgs catalogues,
    ffi::ResultBuffer<ffi::F64> counts,
    ffi::ResultBuffer<ffi::F64> buffer,
    ffi::Span<const uint8_t> request_bytes)
{
    return run_request<CountNRequest>(request_bytes, [&](const CountNRequest& request) {
        const std::vector<Particles> particles = ffi_catalogues(catalogues, request.index_value);
        std::vector<MeshAttrs> mattrs = {request.attrs.mattrs1};
        mattrs.insert(mattrs.end(), request.attrs.mattrs2.begin(), request.attrs.mattrs2.end());
        DeviceMemoryBuffer membuffer = scratch_buffer(buffer, MAX_NTHREADS_PER_BLOCK);
        const std::vector<Mesh> meshes = set_meshes(particles.data(), mattrs.data(), particles.size(), &membuffer, stream);
        countn({meshes[0], {meshes.begin() + 1, meshes.end()}, request.attrs, &membuffer, stream, counts->typed_data()});
        return cuda_status();
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(countnffi, countn_handler, bind_count_catalogues(ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()));

// The request of the grouping of particles, the "request" attribute of its FFI call.
py::array_t<uint8_t> group_request_py(const py::dict& index_value, FLOAT cellsize, bool angular, std::array<FLOAT, NDIM> boxsize, int spin, uint64_t seed)
{
    const GroupRequest request{{angular, cellsize, {boxsize[0], boxsize[1], boxsize[2]}, spin, seed}, index_value_from_dict(index_value)};
    cucount::cells::validate_cells(request.attrs, request.index_value);
    return bytes_array(encode_request(request));
}

// The scratch buffer (float64 values) the group handler takes for nparticles particles.
size_t group_scratch_size_py(size_t nparticles)
{
    return (group_scratch_size(nparticles) + sizeof(double) - 1) / sizeof(double);
}

// The groups go to the first entries of group_positions and group_values, as long as the particles; the others are not set.
ffi::Error group_handler(
    cudaStream_t stream,
    F64Buffer positions, F64Buffer values,
    ffi::ResultBuffer<ffi::F64> group_positions,
    ffi::ResultBuffer<ffi::F64> group_values,
    ffi::ResultBuffer<ffi::S64> size,
    ffi::ResultBuffer<ffi::F64> buffer,
    ffi::Span<const uint8_t> request_bytes)
{
    return run_request<GroupRequest>(request_bytes, [&](const GroupRequest& request) {
        DeviceMemoryBuffer membuffer = scratch_buffer(buffer, MAX_NTHREADS_PER_BLOCK);
        const int64_t ngroups = group_particles(ffi_particles(positions, values, request.index_value), request.attrs,
                                                group_positions->typed_data(), group_values->typed_data(), &membuffer, stream);
        CUDA_CHECK(cudaMemcpyAsync(size->typed_data(), &ngroups, sizeof(ngroups), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return cuda_status();
    });
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(groupffi, group_handler,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<F64Buffer>().Arg<F64Buffer>()
                                  .Ret<F64Buffer>().Ret<F64Buffer>().Ret<ffi::Buffer<ffi::S64>>().Ret<F64Buffer>()
                                  .Attr<ffi::Span<const uint8_t>>("request"));
}  // namespace


PYBIND11_MODULE(ffi_cuda, m) {
    register_attrs(m);
    register_requests(m);
    m.def("count2", []() { return encapsulate(count2ffi); });
    m.def("count3close", []() { return encapsulate(count3closeffi); });
    m.def("count3", []() { return encapsulate(count3ffi); });
    m.def("countn", []() { return encapsulate(countnffi); });
    m.def("group", []() { return encapsulate(groupffi); });
    m.def("group_request", &group_request_py,
          "The request of a group call, for particles of layout index_value: the FFI call's 'request' attribute.",
          py::arg("index_value"), py::arg("cellsize"), py::arg("angular") = false, py::arg("boxsize") = std::array<FLOAT, NDIM>{},
          py::arg("spin") = 0, py::arg("seed") = 0);
    m.def("group_scratch_size", &group_scratch_size_py, "The scratch buffer (float64 values) of a group call on nparticles particles.",
          py::arg("nparticles"));
    m.def("count2_scratch_size", &count2_scratch_size_py,
          "The scratch buffer (float64 values) of a count2 call on catalogues of nparticles particles, with the settings of a request.",
          py::arg("request"), py::arg("nparticles"));
    m.def("count3close_scratch_size", &count3_scratch_size_py<true>,
          "The scratch buffer (float64 values) of a count3close call on catalogues of nparticles particles, with the settings of a request.",
          py::arg("request"), py::arg("nparticles"));
    m.def("count3_scratch_size", &count3_scratch_size_py<false>,
          "The scratch buffer (float64 values) of a count3 call on catalogues of nparticles particles, with the settings of a request.",
          py::arg("request"), py::arg("nparticles"));
    m.def("countn_scratch_size", &countn_scratch_size_py,
          "The scratch buffer (float64 values) of a countn call on catalogues of nparticles particles, with the settings of a request.",
          py::arg("request"), py::arg("nparticles"));
}
