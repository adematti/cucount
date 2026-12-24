// The settings of one JAX FFI call, encoded into the byte array the call
// carries as its "request" attribute. Shared by cucountlib.ffi_cpu and
// cucountlib.ffi_cuda.
//
// The FFI hands a handler buffers and attributes only. The settings used to be
// staged in module globals by setters called at trace time and read by the
// handler at execution time, so that two calls traced into one jitted function,
// or a cached jitted function run after another call, counted with the
// settings of whichever call was staged last. Carried as an attribute, the
// settings are part of the compiled call: each call keeps its own, and two
// calls with the same settings encode to the same bytes, so jax reuses the
// compiled call.
//
// The encoding writes each field of a request in the order of encode_fields,
// the arrays the attrs point to after the struct holding the pointers. Bytes
// are compared by jax to look up a compiled call, so the attrs builders in
// attrs.h zero their structs before filling them: padding and unused slots
// then encode to zeros.

#ifndef _CUCOUNT_FFI_REQUEST_
#define _CUCOUNT_FFI_REQUEST_

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "common.h"
#include "args.h"
#include "attrs.h"
#include "layout.h"

namespace cucount_ffi {

namespace py = pybind11;

// The settings of a count2 call.
struct Count2Request {
    Count2Attrs attrs;
    IndexValue index_value[2];
    // The same particles on both sides (CPU kernel only).
    bool symmetric = false;
    // CPU threads (CPU backend only).
    int nthreads = 1;
};

// The settings of a count3 or count3close call.
struct Count3Request {
    Count3Attrs attrs;
    IndexValue index_value[3];
    // count3close only: the close pair, 12, 13 or 23.
    int close_pair = 12;
    // CPU threads (CPU backend only).
    int nthreads = 1;
};

// The arrays a struct points to, with their lengths, read from the struct
// itself. Structs that point to nothing have none.
template <class T, class Visit>
inline void visit_arrays(T&, Visit&&) {}

template <class Visit>
inline void visit_arrays(BinAttrs& battrs, Visit&& visit) {
    for (size_t idim = 0; idim < MAX_NBIN; idim++)
        visit(battrs.array[idim], idim < battrs.ndim ? battrs.asize[idim] : 0);
}

template <class Visit>
inline void visit_arrays(WeightAttrs& wattrs, Visit&& visit) {
    visit(wattrs.bitwise.p_correction_nbits, wattrs.bitwise.p_nbits * wattrs.bitwise.p_nbits);
    for (size_t idim = 0; idim < MAX_NBIN; idim++) {
        size_t size = 0;
        if (idim < wattrs.angular.ndim)
            size = wattrs.angular.sep_is_edges[idim] ? wattrs.angular.shape[idim] + 1 : wattrs.angular.shape[idim];
        visit(wattrs.angular.sep[idim], size);
    }
    visit(wattrs.angular.weight, wattrs.angular.size);
}

// Every field of a request, in encoding order: add a field here when adding
// one to a request or to the attrs it holds.
template <class Codec>
inline void encode_fields(Codec& codec, Count2Request& request) {
    codec(request.attrs.mattrs);
    codec(request.attrs.battrs);
    codec(request.attrs.wattrs);
    codec(request.attrs.sattrs);
    codec(request.attrs.spattrs);
    for (IndexValue& index_value : request.index_value) codec(index_value);
    codec(request.symmetric);
    codec(request.nthreads);
}

template <class Codec>
inline void encode_fields(Codec& codec, Count3Request& request) {
    Count3Attrs& attrs = request.attrs;
    for (MeshAttrs* mattrs : {&attrs.mattrs1, &attrs.mattrs2, &attrs.mattrs3}) codec(*mattrs);
    for (BinAttrs* battrs : {&attrs.battrs12, &attrs.battrs13, &attrs.battrs23}) codec(*battrs);
    codec(attrs.wattrs);
    for (SelectionAttrs* sattrs : {&attrs.sattrs12, &attrs.sattrs13, &attrs.sattrs23,
                                   &attrs.veto12, &attrs.veto13, &attrs.veto23})
        codec(*sattrs);
    codec(attrs.nearer);
    codec(attrs.ells);
    codec(attrs.symmetric);
    for (IndexValue& index_value : request.index_value) codec(index_value);
    codec(request.close_pair);
    codec(request.nthreads);
}

// Tells a count2 request from a count3 one, and both from stray bytes.
template <class Request> constexpr uint64_t request_tag();
template <> constexpr uint64_t request_tag<Count2Request>() { return 0x6375636f756e7432ULL; }
template <> constexpr uint64_t request_tag<Count3Request>() { return 0x6375636f756e7433ULL; }

class Encoder {
public:
    std::vector<uint8_t> bytes;

    template <class T>
    void operator()(const T& field) {
        static_assert(std::is_trivially_copyable<T>::value, "fields are encoded as their bytes");
        T copy = field;
        std::vector<std::pair<const double*, size_t>> arrays;
        visit_arrays(copy, [&](double*& array, size_t size) {
            arrays.emplace_back(array, array ? size : 0);
            array = nullptr;  // the address differs from call to call; the array follows
        });
        append(&copy, sizeof(T));
        for (const auto& array : arrays) {
            const uint64_t size = array.second;
            append(&size, sizeof(size));
            append(array.first, size * sizeof(double));
        }
    }

    void operator()(const std::vector<std::array<int, 3>>& ells) {
        const uint64_t size = ells.size();
        append(&size, sizeof(size));
        append(ells.data(), size * sizeof(ells[0]));
    }

    void append(const void* data, size_t size) {
        const uint8_t* begin = static_cast<const uint8_t*>(data);
        bytes.insert(bytes.end(), begin, begin + size);
    }
};

class Decoder {
public:
    // Owns the arrays the decoded attrs point to; a deque does not move them.
    std::deque<std::vector<double>>& arrays;
    const uint8_t* data;
    size_t size, offset = 0;

    Decoder(std::deque<std::vector<double>>& arrays, const uint8_t* data, size_t size)
        : arrays(arrays), data(data), size(size) {}

    template <class T>
    void operator()(T& field) {
        static_assert(std::is_trivially_copyable<T>::value, "fields are decoded from their bytes");
        read(&field, sizeof(T));
        visit_arrays(field, [&](double*& array, size_t expected) {
            uint64_t length = 0;
            read(&length, sizeof(length));
            array = nullptr;
            if (length == 0) return;
            if (length != expected) throw std::invalid_argument("cucount FFI request: array length does not match its attrs");
            arrays.emplace_back(length);
            read(arrays.back().data(), length * sizeof(double));
            array = arrays.back().data();
        });
    }

    void operator()(std::vector<std::array<int, 3>>& ells) {
        uint64_t length = 0;
        read(&length, sizeof(length));
        if (length > (size - offset) / sizeof(ells[0])) throw std::invalid_argument("cucount FFI request: truncated");
        ells.resize(length);
        read(ells.data(), length * sizeof(ells[0]));
    }

    void read(void* destination, size_t nbytes) {
        if (nbytes > size - offset) throw std::invalid_argument("cucount FFI request: truncated");
        std::memcpy(destination, data + offset, nbytes);
        offset += nbytes;
    }
};

template <class Request>
inline std::vector<uint8_t> encode_request(Request request) {
    Encoder encoder;
    const uint64_t tag = request_tag<Request>();
    encoder.append(&tag, sizeof(tag));
    encode_fields(encoder, request);
    return std::move(encoder.bytes);
}

// A request decoded from its bytes, with the arrays its attrs point to.
template <class Request>
struct DecodedRequest {
    Request request;
    std::deque<std::vector<double>> arrays;

    DecodedRequest(const uint8_t* data, size_t size) {
        Decoder decoder(arrays, data, size);
        uint64_t tag = 0;
        decoder.read(&tag, sizeof(tag));
        if (tag != request_tag<Request>()) throw std::invalid_argument("cucount FFI request: not a request of this entry point");
        encode_fields(decoder, request);
        if (decoder.offset != size) throw std::invalid_argument("cucount FFI request: trailing bytes");
    }
    DecodedRequest(const DecodedRequest&) = delete;
    DecodedRequest& operator=(const DecodedRequest&) = delete;
};

// The value layout of a particle, from cucount.numpy's IndexValue._to_c().
inline IndexValue index_value_from_dict(const py::dict& sizes) {
    auto size = [&](const char* name) { return sizes.contains(name) ? py::cast<int>(sizes[name]) : 0; };
    return get_index_value(size("size_split"), size("size_spin"), size("size_individual_weight"),
                           size("size_bitwise_weight"), size("size_negative_weight"));
}

inline py::tuple shape_tuple(const std::vector<ssize_t>& shape) {
    py::tuple out(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) out[i] = py::int_(shape[i]);
    return out;
}

inline py::array_t<uint8_t> bytes_array(const std::vector<uint8_t>& bytes) {
    py::array_t<uint8_t> out(bytes.size());
    if (!bytes.empty()) std::memcpy(out.mutable_data(), bytes.data(), bytes.size());
    return out;
}

// (request, names, shape) of a count2 call: the request to pass as the FFI
// call's "request" attribute, the names and shape of its output.
inline py::tuple count2_request_py(MeshAttrs_py mattrs, BinAttrs_py battrs,
                                   const std::vector<py::dict>& index_values, WeightAttrs_py wattrs,
                                   const SelectionAttrs_py sattrs, const SplitAttrs_py spattrs,
                                   const bool symmetric, const int nthreads) {
    if (index_values.size() != 2) throw std::invalid_argument("count2: index_values must hold two particle layouts");
    Count2Request request;
    request.attrs.mattrs = mattrs.data();
    request.attrs.battrs = battrs.data();
    request.attrs.wattrs = wattrs.data();
    request.attrs.sattrs = sattrs.data();
    request.attrs.spattrs = spattrs.data();
    for (size_t i = 0; i < 2; i++) request.index_value[i] = index_value_from_dict(index_values[i]);
    request.symmetric = symmetric;
    request.nthreads = nthreads;
    const Count2Layout layout = get_count2_layout(request.index_value[0], request.index_value[1],
                                                  request.attrs.battrs, request.attrs.spattrs);
    return py::make_tuple(bytes_array(encode_request(request)), layout.names, shape_tuple(layout.shape));
}

// (request, names, shape) of a count3close call (battrs23 given) or a count3
// call (battrs23 None).
inline py::tuple count3_request_py(MeshAttrs_py mattrs1, MeshAttrs_py mattrs2, MeshAttrs_py mattrs3,
                                   BinAttrs_py battrs12, BinAttrs_py battrs13,
                                   const std::vector<py::dict>& index_values, py::object battrs23,
                                   WeightAttrs_py wattrs,
                                   const SelectionAttrs_py sattrs12, const SelectionAttrs_py sattrs13,
                                   const SelectionAttrs_py sattrs23, const SelectionAttrs_py veto12,
                                   const SelectionAttrs_py veto13, const SelectionAttrs_py veto23,
                                   py::tuple close_pair, const bool nearer,
                                   const std::vector<std::array<int, 3>>& ells, const bool symmetric,
                                   const int nthreads) {
    if (index_values.size() != 3) throw std::invalid_argument("count3: index_values must hold three particle layouts");
    if (close_pair.size() != 2) throw std::invalid_argument("count3close: close_pair must be (1, 2), (1, 3) or (2, 3)");
    int first = py::cast<int>(close_pair[0]), second = py::cast<int>(close_pair[1]);
    if (first > second) std::swap(first, second);
    const int close_pair_code = 10 * first + second;
    if (close_pair_code != 12 && close_pair_code != 13 && close_pair_code != 23)
        throw std::invalid_argument("count3close: close_pair must be (1, 2), (1, 3) or (2, 3)");

    Count3Request request;
    Count3Attrs& attrs = request.attrs;
    attrs.mattrs1 = mattrs1.data();
    attrs.mattrs2 = mattrs2.data();
    attrs.mattrs3 = mattrs3.data();
    attrs.battrs12 = battrs12.data();
    attrs.battrs13 = battrs13.data();
    std::memset(&attrs.battrs23, 0, sizeof(BinAttrs));
    if (!battrs23.is_none()) attrs.battrs23 = py::cast<BinAttrs_py>(battrs23).data();
    attrs.wattrs = wattrs.data();
    attrs.sattrs12 = sattrs12.data();
    attrs.sattrs13 = sattrs13.data();
    attrs.sattrs23 = sattrs23.data();
    attrs.veto12 = veto12.data();
    attrs.veto13 = veto13.data();
    attrs.veto23 = veto23.data();
    attrs.nearer = nearer;
    attrs.ells = ells;
    attrs.symmetric = symmetric;
    for (size_t i = 0; i < 3; i++) request.index_value[i] = index_value_from_dict(index_values[i]);
    request.close_pair = close_pair_code;
    request.nthreads = nthreads;
    const Count3Layout layout = get_count3_layout(attrs.battrs12, attrs.battrs13, attrs.battrs23, attrs.ells);
    return py::make_tuple(bytes_array(encode_request(request)), layout.names, shape_tuple(layout.shape));
}

// The pybind definitions of the request builders, the same in both FFI modules.
inline void register_requests(py::module_& m) {
    m.def("count2_request", &count2_request_py,
          "(request, names, shape) of a count2 call: the request is the FFI call's 'request' attribute.",
          py::arg("mattrs"), py::arg("battrs"), py::arg("index_values"),
          py::arg("wattrs") = WeightAttrs_py(),
          py::arg("sattrs") = SelectionAttrs_py(),
          py::arg("spattrs") = SplitAttrs_py(),
          py::arg("symmetric") = false,
          py::arg("nthreads") = 1);
    m.def("count3_request", &count3_request_py,
          "(request, names, shape) of a count3close call (battrs23 given) or a count3 call (battrs23 None).",
          py::arg("mattrs1"), py::arg("mattrs2"), py::arg("mattrs3"),
          py::arg("battrs12"), py::arg("battrs13"), py::arg("index_values"),
          py::arg("battrs23") = py::none(),
          py::arg("wattrs") = WeightAttrs_py(),
          py::arg("sattrs12") = SelectionAttrs_py(),
          py::arg("sattrs13") = SelectionAttrs_py(),
          py::arg("sattrs23") = SelectionAttrs_py(),
          py::arg("veto12") = SelectionAttrs_py(),
          py::arg("veto13") = SelectionAttrs_py(),
          py::arg("veto23") = SelectionAttrs_py(),
          py::arg("close_pair") = py::make_tuple(1, 2),
          py::arg("nearer") = false,
          py::arg("ells") = std::vector<std::array<int, 3>>{},
          py::arg("symmetric") = false,
          py::arg("nthreads") = 1);
}

}  // namespace cucount_ffi

#endif  // _CUCOUNT_FFI_REQUEST_
