#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>

// First, because they pull in cmath.h, which undefines common.h's convenience
// macros on its way out; attrs.h's own include of common.h then restores them
// for the rest of this translation unit.
#include "count2_driver.h"
#include "count3.h"
#include "count3close.h"

#define CUCOUNT_NO_CUDA
#include "bind.h"

namespace py = pybind11;
using namespace cucount::cpu;

namespace {

ScatterKind parse_scatter(const std::string& scatter) {
    if (scatter == "scalar") return ScatterKind::Scalar;
    if (scatter == "binmajor") return ScatterKind::BinMajor;
    throw std::invalid_argument("scatter must be one of: scalar, binmajor");
}

// The attrs-based entry point, mirroring cucountlib.cuda.count2, plus the
// tuning of the vectorised kernel.
py::object count2_py(Particles_py& particles1, Particles_py& particles2,
                     MeshAttrs_py mattrs, BinAttrs_py battrs, WeightAttrs_py wattrs,
                     const SelectionAttrs_py sattrs, const SplitAttrs_py spattrs,
                     const int nthreads, const bool float32,
                     const std::string& scatter, const bool symmetric,
                     const bool return_timings) {
    Count2Args args;
    args.p1 = particles1.data();
    args.p2 = particles2.data();
    args.attrs = Count2Attrs{mattrs.data(), battrs.data(), wattrs.data(), sattrs.data(), spattrs.data()};
    args.nthreads = nthreads;
    validate_count2(args.attrs, args.p1.index_value, args.p2.index_value);
    const Count2Tuning tuning{symmetric, float32, parse_scatter(scatter)};
    const Count2Layout layout = get_count2_layout(args.p1.index_value, args.p2.index_value,
                                                  args.attrs.battrs, args.attrs.spattrs);
    return run_counts(layout, return_timings, [&](const CountOutput& output) {
        args.out = output.counts;
        args.timings = output.timings;
        CountPairs(args, tuning);
    });
}

// The triplet counts of def_triplet_counts.
struct CpuBackend {
    static Count3Args args(const Count3Call& call, const CountOutput& output) {
        Count3Args args;
        args.p1 = call.particles[0];
        args.p2 = call.particles[1];
        args.p3 = call.particles[2];
        args.attrs = call.attrs;
        args.nthreads = call.nthreads;
        args.close_pair = call.close_pair;
        args.out = output.counts;
        args.timings = output.timings;
        return args;
    }
    static void count3(const Count3Call& call, const CountOutput& output) { Count3(args(call, output)); }
    static void count3close(const Count3Call& call, const CountOutput& output) { Count3Close(args(call, output)); }
};

}  // namespace

// The kernel touches no Python objects and releases the GIL, so the module
// is safe to import into a free-threaded interpreter without re-enabling it.
PYBIND11_MODULE(cpu, m, py::mod_gil_not_used()) {
    m.doc() = "Portable-SIMD CPU pair counting";

    // Same attrs classes as the other extensions (module_local, one shared
    // registration); the frontend's cucount_attrs instances also cast in
    // through pybind's foreign module_local loading.
    register_attrs(m);

    m.def("count2", &count2_py,
          py::arg("particles1"), py::arg("particles2"),
          py::arg("mattrs"), py::arg("battrs"),
          py::arg("wattrs") = WeightAttrs_py(),
          py::arg("sattrs") = SelectionAttrs_py(),
          py::arg("spattrs") = SplitAttrs_py(),
          py::arg("nthreads") = 1,
          py::arg("float32") = false,
          py::arg("scatter") = "scalar",
          py::arg("symmetric") = false,
          py::arg("return_timings") = false,
          "Pair counts on the CPU with the same signature and named-channel\n"
          "output as cucountlib.cucount.count2; nthreads means CPU threads.\n"
          "Every ordered pair is counted, matching the CUDA backend, so an\n"
          "autocorrelation counts each pair twice and includes self-pairs.\n"
          "symmetric declares such an autocorrelation (the same particles\n"
          "twice), which then takes about half the time for the same counts.");

    def_triplet_counts<CpuBackend>(m,
          "Factorized triplet counts on the CPU, with the same signature and\n"
          "output as cucountlib.cuda.count3; nthreads means CPU threads.\n"
          "ells lists the projections (ell1, ell2, m) to accumulate, as\n"
          "count3close takes them. symmetric declares catalogues 2 and 3 the\n"
          "same particles: with the same binning, selection and mesh on both\n"
          "legs, the histograms of the leg (1, 3) then serve both.",
          "Close triplet counts on the CPU, with the same signature and output\n"
          "as cucountlib.cuda.count3close; nthreads means CPU threads and\n"
          "close_pair picks the search strategy, as on CUDA.");
    // The frontends size the default meshes for close_pair only when this is
    // set; an older build walked every close pair from particle 1.
    m.attr("count3close_strategies") = true;

    m.def("set_target", &SetTarget, py::arg("name") = "",
          "Restrict Highway to one ISA (e.g. 'AVX2'); '' restores automatic "
          "selection. Returns the target now in use, or None if unavailable.");
    m.def("current_target", &CurrentTarget);
    m.def("available_targets", &AvailableTargets);
}
