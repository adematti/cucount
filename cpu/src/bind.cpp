#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>

#include "cucount.h"

#include "bind.h"

namespace py = pybind11;
using namespace cucount::cpu;

namespace {

// The attrs-based entry point, mirroring cucountlib.cuda.count2, plus the
// Highway target and the tuning of the vectorised kernel.
py::object count2_py(Particles_py& particles1, Particles_py& particles2,
                     MeshAttrs_py mattrs, BinAttrs_py battrs, WeightAttrs_py wattrs,
                     const SelectionAttrs_py sattrs, const SplitAttrs_py spattrs,
                     const int nthreads, const std::string& isa, const bool float32,
                     const std::string& scatter, const bool symmetric,
                     const bool return_timings) {
    Count2Args args;
    args.particles1 = particles1.data();
    args.particles2 = particles2.data();
    args.attrs = Count2Attrs{mattrs.data(), battrs.data(), wattrs.data(), sattrs.data(), spattrs.data()};
    args.nthreads = nthreads;
    validate_count2(args.attrs, args.particles1.index_value, args.particles2.index_value);
    const Count2Tuning tuning{symmetric, float32, get_scatter_kind(scatter)};
    const CountLayout layout = get_count2_layout(args.particles1.index_value, args.particles2.index_value,
                                                  args.attrs.battrs, args.attrs.spattrs);
    return run_counts(layout, return_timings, [&](const CountOutput& output) {
        args.out = output.counts;
        args.timings = output.timings;
        const TargetPin pin(isa.c_str());
        count2(args, tuning);
    });
}

// The triplet counts of def_triplet_counts.
struct CpuBackend {
    static Count3Args args(const Count3Call& call, const CountOutput& output) {
        Count3Args args;
        args.particles1 = call.particles[0];
        args.particles2 = call.particles[1];
        args.particles3 = call.particles[2];
        args.attrs = call.attrs;
        args.nthreads = call.nthreads;
        args.close_pair = call.close_pair;
        args.out = output.counts;
        args.timings = output.timings;
        return args;
    }
    static void count3(const Count3Call& call, const CountOutput& output) {
        const TargetPin pin(call.isa.c_str());
        cucount::cpu::count3(args(call, output));
    }
    static void count3close(const Count3Call& call, const CountOutput& output) {
        const TargetPin pin(call.isa.c_str());
        cucount::cpu::count3close(args(call, output));
    }
    static void countn(const CountNCall& call, const CountOutput& output) {
        const TargetPin pin(call.isa.c_str());
        cucount::cpu::countn({call.particles1, call.particles2, call.attrs, call.nthreads, output.counts, output.timings});
    }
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
          py::arg("isa") = "",
          py::arg("float32") = false,
          py::arg("scatter") = "scalar",
          py::arg("symmetric") = false,
          py::arg("return_timings") = false,
          "Pair counts on the CPU with the same signature and named-channel\n"
          "output as cucountlib.cuda.count2; nthreads means CPU threads,\n"
          "isa pins a Highway target for the call ('' for the automatic one).\n"
          "Every ordered pair is counted, matching the CUDA backend, so an\n"
          "autocorrelation counts each pair twice and includes self-pairs.\n"
          "symmetric declares such an autocorrelation (the same particles\n"
          "twice), which then takes about half the time for the same counts.");

    def_triplet_counts<CpuBackend>(m,
          "Factorized triplet counts on the CPU, with the same signature and\n"
          "output as cucountlib.cuda.count3; nthreads means CPU threads and\n"
          "isa pins a Highway target for the call ('' for the automatic one).\n"
          "ells lists the projections (ell1, ell2, m) to accumulate, as\n"
          "count3close takes them. symmetric declares catalogues 2 and 3 the\n"
          "same particles: with the same binning, selection and mesh on both\n"
          "legs, the histograms of the leg (1, 3) then serve both.",
          "Close triplet counts on the CPU, with the same signature and output\n"
          "as cucountlib.cuda.count3close; nthreads means CPU threads, isa\n"
          "pins a Highway target for the call ('' for the automatic one) and\n"
          "close_pair picks the search strategy, as on CUDA.");

    def_countn<CpuBackend>(m,
          "N-point counts on the CPU, n = 3 to 6: of n - 1 particles around each\n"
          "particle 1, particle i of the catalogue particles2[catalogs[i]], in the\n"
          "sets bins of n - 1 separation bins, on the functions ells of their\n"
          "directions and of the line of sight los ('' without). The result has\n"
          "shape (bins, ells).\n"
          "nthreads means CPU threads and isa pins a Highway target for the call\n"
          "('' for the automatic one).");

    m.def("set_target", &set_target, py::arg("name") = "",
          "Restrict Highway to one ISA (e.g. 'AVX2'); '' restores automatic "
          "selection. Returns the target now in use, or None if unavailable.");
    m.def("current_target", &current_target);
    m.def("available_targets", &available_targets);
}
