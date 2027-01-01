// What the CPU and CUDA extensions (cpu/src/bind.cpp, cuda/src/bind.cu) share
// on the Python side: the histogram allocation and the named-channel output,
// and the triplet entry points whole, which take the same arguments on both.
//
// Each extension supplies a Backend with the triplet counts themselves:
//     static void count3(const Count3Call& call, const CountOutput& output);
//     static void count3close(const Count3Call& call, const CountOutput& output);
// def_triplet_counts<Backend> then defines count3 and count3close in its module.

#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "attrs.h"
#include "layout.h"
#include "validate.h"

namespace py = pybind11;

// Where a count writes: the histogram of size values, zeroed, and the mesh and
// count seconds, unless timings is null.
struct CountOutput {
    double* counts;
    size_t size;
    double* timings;
};

// The catalogues and settings of a triplet count. count3 leaves the (2, 3)
// members of attrs default and ignores close_pair. isa names the Highway
// target of the CPU kernels, empty for the automatic choice; the CUDA backend
// ignores it.
struct Count3Call {
    Particles particles[3];
    Count3Attrs attrs;
    int close_pair = 12;
    int nthreads = 1;
    std::string isa;
};

// The same for the N-point counts: particles 1, and the catalogues of the
// particles around them.
struct CountNCall {
    Particles particles1;
    std::vector<Particles> particles2;
    CountNAttrs attrs;
    int nthreads = 1;
    std::string isa;
};

// Runs count(output) on the zeroed histogram of the layout, without the GIL
// (the counts touch no Python object), and returns one array per channel,
// named and shaped by the layout, with the timings if asked for. Zero
// requested bins is the empty result.
template <typename Count>
py::object run_counts(const CountLayout& layout, const bool return_timings, Count count) {
    const size_t size = layout.names.size() * layout.size;
    py::array_t<double> counts(size);
    std::fill_n(counts.mutable_data(), size, 0.);
    double timings[2] = {0., 0.};
    if (layout.size) {
        const CountOutput output{counts.mutable_data(), size, return_timings ? timings : nullptr};
        py::gil_scoped_release unlock;
        count(output);
    }
    py::dict result;
    for (size_t iweight = 0; iweight < layout.names.size(); ++iweight) {
        py::array_t<double> channel({static_cast<ssize_t>(layout.size)}, {static_cast<ssize_t>(sizeof(double))},
                                    counts.data() + iweight * layout.size, counts);
        result[layout.names[iweight].c_str()] = channel.attr("reshape")(layout.shape);
    }
    if (return_timings) return py::make_tuple(result, py::make_tuple(timings[0], timings[1]));
    return std::move(result);
}

template <typename Backend>
py::object count3_py(Particles_py& particles1, Particles_py& particles2, Particles_py& particles3,
                     MeshAttrs_py mattrs1, MeshAttrs_py mattrs2, MeshAttrs_py mattrs3,
                     BinAttrs_py battrs12, BinAttrs_py battrs13, WeightAttrs_py wattrs,
                     const SelectionAttrs_py sattrs12, const SelectionAttrs_py sattrs13,
                     const SelectionAttrs_py veto12, const SelectionAttrs_py veto13,
                     const std::vector<std::array<int, 3>>& ells, const bool symmetric, const SplitAttrs_py spattrs,
                     const int nthreads, const std::string& isa, const bool return_timings) {
    Count3Call call{{particles1.data(), particles2.data(), particles3.data()},
                    get_count3_attrs(mattrs1, mattrs2, mattrs3, battrs12, battrs13, nullptr, wattrs, sattrs12, sattrs13,
                                     nullptr, veto12, veto13, nullptr, false, ells, symmetric)};
    call.attrs.spattrs = spattrs.data();
    call.nthreads = nthreads;
    call.isa = isa;
    // Before any device call, so that a malformed request is refused the same
    // way on a machine without a GPU.
    validate_count3(call.attrs, false);
    for (const Particles& particles : call.particles) {
        if (call.attrs.spattrs.nsplits && particles.index_value.size_split != 1)
            throw std::invalid_argument("count3: splits need one split label on the three catalogues");
    }
    const CountLayout layout = get_count3_layout(call.attrs.battrs12, call.attrs.battrs13, call.attrs.battrs23,
                                                  call.attrs.ells, call.attrs.spattrs);
    return run_counts(layout, return_timings, [&](const CountOutput& output) { Backend::count3(call, output); });
}

template <typename Backend>
py::object count3close_py(Particles_py& particles1, Particles_py& particles2, Particles_py& particles3,
                          MeshAttrs_py mattrs1, MeshAttrs_py mattrs2, MeshAttrs_py mattrs3,
                          BinAttrs_py battrs12, BinAttrs_py battrs13, py::object battrs23,
                          WeightAttrs_py wattrs,
                          const SelectionAttrs_py sattrs12, const SelectionAttrs_py sattrs13,
                          const SelectionAttrs_py sattrs23, const SelectionAttrs_py veto12,
                          const SelectionAttrs_py veto13, const SelectionAttrs_py veto23,
                          py::tuple close_pair, const bool nearer, const std::vector<std::array<int, 3>>& ells,
                          const int nthreads, const std::string& isa, const bool return_timings) {
    // Held for the call, so that the (2, 3) edges stay valid.
    std::optional<BinAttrs_py> battrs23_held;
    if (!battrs23.is_none()) battrs23_held = battrs23.cast<BinAttrs_py>();
    Count3Call call{{particles1.data(), particles2.data(), particles3.data()},
                    get_count3_attrs(mattrs1, mattrs2, mattrs3, battrs12, battrs13, battrs23_held ? &*battrs23_held : nullptr,
                                     wattrs, sattrs12, sattrs13, &sattrs23, veto12, veto13, &veto23, nearer, ells, false)};
    call.close_pair = close_pair_code(close_pair);
    call.nthreads = nthreads;
    call.isa = isa;
    validate_count3(call.attrs, true);
    const CountLayout layout = get_count3_layout(call.attrs.battrs12, call.attrs.battrs13, call.attrs.battrs23,
                                                  call.attrs.ells);
    return run_counts(layout, return_timings, [&](const CountOutput& output) { Backend::count3close(call, output); });
}

// Defines count3 and count3close, with the docstrings of the extension.
template <typename Backend>
void def_triplet_counts(py::module_& m, const char* count3_doc, const char* count3close_doc) {
    m.def("count3", &count3_py<Backend>, count3_doc,
          py::arg("particles1"), py::arg("particles2"), py::arg("particles3"),
          py::arg("mattrs1"), py::arg("mattrs2"), py::arg("mattrs3"),
          py::arg("battrs12"), py::arg("battrs13"),
          py::arg("wattrs") = WeightAttrs_py(),
          py::arg("sattrs12") = SelectionAttrs_py(),
          py::arg("sattrs13") = SelectionAttrs_py(),
          py::arg("veto12") = SelectionAttrs_py(),
          py::arg("veto13") = SelectionAttrs_py(),
          py::arg("ells") = std::vector<std::array<int, 3>>{},
          py::arg("symmetric") = false,
          py::arg("spattrs") = SplitAttrs_py(),
          py::arg("nthreads") = 1,
          py::arg("isa") = "",
          py::arg("return_timings") = false);

    m.def("count3close", &count3close_py<Backend>, count3close_doc,
          py::arg("particles1"), py::arg("particles2"), py::arg("particles3"),
          py::arg("mattrs1"), py::arg("mattrs2"), py::arg("mattrs3"),
          py::arg("battrs12"), py::arg("battrs13"),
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
          py::arg("nthreads") = 1,
          py::arg("isa") = "",
          py::arg("return_timings") = false);
}

template <typename Backend>
py::object countn_py(Particles_py& particles1, const std::vector<Particles_py>& particles2, MeshAttrs_py mattrs1, const std::vector<MeshAttrs_py>& mattrs2,
                     BinAttrs_py battrs, const int n, const std::vector<std::vector<int>>& ells, const std::vector<std::vector<int>>& bins,
                     const std::vector<int>& catalogs, const std::string& los, WeightAttrs_py wattrs, const SelectionAttrs_py sattrs, const SelectionAttrs_py veto,
                     const int nthreads, const std::string& isa, const bool return_timings) {
    CountNCall call{particles1.data(), {}, get_countn_attrs(n, mattrs1, mattrs2, catalogs, battrs, wattrs, sattrs, veto, los, ells, bins), nthreads, isa};
    for (const Particles_py& particles : particles2) call.particles2.push_back(particles.data());
    if (particles2.size() != mattrs2.size()) throw std::invalid_argument("countn: each catalogue must have a mesh");
    validate_countn(call.attrs);
    return run_counts(get_countn_layout(call.attrs), return_timings, [&](const CountOutput& output) { Backend::countn(call, output); });
}

// Defines countn, tuning_doc being what the extension does of nthreads and isa.
template <typename Backend>
void def_countn(py::module_& m, const std::string& tuning_doc) {
    const std::string doc =
        "N-point counts, n = 3 to 6: of n - 1 particles around each particle 1,\n"
        "particle i of the catalogue particles2[catalogs[i]], in the sets bins of\n"
        "n - 1 separation bins, on the functions ells of their directions and of\n"
        "the line of sight los ('' without). The result has shape (bins, ells).\n" + tuning_doc;
    m.def("countn", &countn_py<Backend>, doc.c_str(),
          py::arg("particles1"), py::arg("particles2"),
          py::arg("mattrs1"), py::arg("mattrs2"),
          py::arg("battrs"), py::arg("n"), py::arg("ells"), py::arg("bins"),
          py::arg("catalogs"), py::arg("los") = "",
          py::arg("wattrs") = WeightAttrs_py(),
          py::arg("sattrs") = SelectionAttrs_py(),
          py::arg("veto") = SelectionAttrs_py(),
          py::arg("nthreads") = 1,
          py::arg("isa") = "",
          py::arg("return_timings") = false);
}
