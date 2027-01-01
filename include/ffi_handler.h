// What the JAX FFI modules of both backends share (cpu/src/ffi_bind.cpp,
// cuda/src/ffi_bind.cu): the catalogue buffers as Particles, the handler
// signatures, the decoding of a call's request and the capsules.

#pragma once

#include <exception>
#include <type_traits>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>

#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"

#include "ffi_request.h"

namespace cucount_ffi {

namespace ffi = xla::ffi;
using F64Buffer = ffi::Buffer<ffi::F64>;

// A catalogue from its positions and packed values, laid out as index_value says.
inline Particles ffi_particles(F64Buffer positions, F64Buffer values, const IndexValue& index_value) {
    Particles particles{};
    particles.positions = positions.typed_data();
    particles.values = values.typed_data();
    particles.size = positions.dimensions().front();
    particles.index_value = index_value;
    return particles;
}

// The catalogues of a handler that takes any number of them, the positions and values of each.
inline std::vector<Particles> ffi_catalogues(ffi::RemainingArgs args, const std::vector<IndexValue>& index_value) {
    if (args.size() != 2 * index_value.size()) throw std::invalid_argument("cucount FFI call: each catalogue must have positions and values");
    std::vector<Particles> particles;
    for (size_t icatalogue = 0; icatalogue < index_value.size(); icatalogue++) {
        const auto positions = args.get<F64Buffer>(2 * icatalogue), values = args.get<F64Buffer>(2 * icatalogue + 1);
        if (!positions.has_value() || !values.has_value()) throw std::invalid_argument("cucount FFI call: the catalogues must be float64 arrays");
        particles.push_back(ffi_particles(*positions, *values, index_value[icatalogue]));
    }
    return particles;
}

// The arguments of a handler after those binding already holds (the CUDA
// stream): positions and values of each of ncatalogues catalogues, the counts
// and the scratch buffer, then the request. The binding methods take rvalues only.
template <size_t ncatalogues, typename Binding>
auto bind_count(Binding binding) {
    if constexpr (ncatalogues == 0) {
        return std::move(binding).template Ret<F64Buffer>().template Ret<F64Buffer>().template Attr<ffi::Span<const uint8_t>>("request");
    } else {
        return bind_count<ncatalogues - 1>(std::move(binding).template Arg<F64Buffer>().template Arg<F64Buffer>());
    }
}

// The same for any number of catalogues (ffi_catalogues).
template <typename Binding>
auto bind_count_catalogues(Binding binding) {
    return bind_count<0>(std::move(binding).RemainingArgs());
}

// Decodes the request and runs body(request). An exception becomes an FFI
// error instead of escaping into XLA: std::invalid_argument (a malformed
// request, a setting the backend cannot run) an invalid argument, any other
// (an allocation or CUDA failure) an internal error.
template <typename Request, typename Body>
ffi::Error run_request(ffi::Span<const uint8_t> request_bytes, Body body) {
    try {
        const DecodedRequest<Request> decoded(request_bytes.begin(), request_bytes.size());
        return body(decoded.request);
    } catch (const std::invalid_argument& error) {
        return ffi::Error::InvalidArgument(error.what());
    } catch (const std::exception& error) {
        return ffi::Error::Internal(error.what());
    }
}

template <typename Handler>
py::capsule encapsulate(Handler* handler) {
    static_assert(std::is_invocable_r_v<XLA_FFI_Error*, Handler, XLA_FFI_CallFrame*>,
                  "an FFI call must have the signature XLA_FFI_Error*(XLA_FFI_CallFrame*)");
    return py::capsule(reinterpret_cast<void *>(handler));
}

}  // namespace cucount_ffi
