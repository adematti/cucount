// The CUDA extension, cucountlib.cuda: the pair, triplet and N-point counts of numpy
// catalogues, on one or several GPUs.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <thread>
#include <vector>

#include "count2.h"
#include "count3close.h"
#include "count3.h"
#include "countn.h"
#include "cucount.h"
#include "group_cuda.h"
#include "bind.h"
#include "bind_group.h"

namespace py = pybind11;
using namespace cucount::cuda;

namespace {

// A CUDA stream of the current device, destroyed with this object.
struct CudaStream {
    cudaStream_t stream = nullptr;
    CudaStream() { CUDA_CHECK(cudaStreamCreate(&stream)); }
    ~CudaStream() { cudaStreamDestroy(stream); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
};


// Runs a count on min(nthreads, device count) GPUs, one host thread each.
// Catalogue 1 is split into contiguous slices, one per GPU; the other
// catalogues are copied whole. Each GPU builds one mesh per catalogue,
// catalogue i with mattrs[i], then count(device_counts, meshes, membuffer,
// stream) fills its zeroed histogram, and the histograms are summed into
// output.counts. The GPUs run concurrently, so the timings are those of the
// slowest. An exception on a GPU, its device memory freed, is rethrown here
// once every GPU is done.
template <typename Count>
void count_on_gpus(const Particles* catalogues, const MeshAttrs* mattrs, const size_t ncatalogues,
                   const int nthreads, const CountOutput& output, Count count)
{
    int ngpus = 1;
    CUDA_CHECK(cudaGetDeviceCount(&ngpus));
    ngpus = std::min(nthreads, ngpus);
    const size_t size = output.size, nparticles1 = catalogues[0].size;
    std::vector<std::vector<FLOAT>> device_counts_host(ngpus);
    std::vector<std::array<double, 2>> device_timings(ngpus, {0., 0.});
    std::vector<std::exception_ptr> errors(ngpus);
    std::vector<std::thread> workers;

    for (int device = 0; device < ngpus; ++device) {
        const size_t start = (device * nparticles1) / ngpus, end = ((device + 1) * nparticles1) / ngpus;
        if (end <= start) continue;
        workers.emplace_back([&, device, start, end]() {
            using Clock = std::chrono::steady_clock;
            using Seconds = std::chrono::duration<double>;
            // An exception cannot leave its thread: it is kept for the caller
            try {
                CUDA_CHECK(cudaSetDevice(device));
                const CudaStream owner;
                const cudaStream_t stream = owner.stream;
                // Without a size, every allocation goes to cudaMalloc, and those still held are freed with membuffer
                DeviceMemoryBuffer membuffer;

                std::vector<Particles> host_particles(catalogues, catalogues + ncatalogues), device_particles;
                Particles& slice = host_particles[0];
                slice.size = end - start;
                slice.positions += start * NDIM;
                if (slice.values != nullptr) slice.values += start * slice.index_value.size;
                for (const Particles& particles : host_particles) device_particles.push_back(copy_particles_to_device(particles, &membuffer));

                // set_mesh and the counts synchronize internally, so the host
                // clock needs no barrier of its own.
                const auto mesh_start = Clock::now();
                const std::vector<Mesh> meshes = set_meshes(device_particles.data(), mattrs, ncatalogues, &membuffer, stream);
                const auto count_start = Clock::now();
                for (Particles& particles : device_particles) free_device_particles(&particles, &membuffer);

                FLOAT* device_counts = static_cast<FLOAT *>(my_device_malloc(size * sizeof(FLOAT), &membuffer));
                CUDA_CHECK(cudaMemsetAsync(device_counts, 0, size * sizeof(FLOAT), stream));
                count(device_counts, meshes, &membuffer, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                device_timings[device] = {Seconds(count_start - mesh_start).count(), Seconds(Clock::now() - count_start).count()};

                device_counts_host[device].resize(size);
                CUDA_CHECK(cudaMemcpy(device_counts_host[device].data(), device_counts, size * sizeof(FLOAT), cudaMemcpyDeviceToHost));
                // The meshes and the counts are freed with membuffer
            } catch (...) {
                errors[device] = std::current_exception();
            }
        });
    }
    for (auto& worker : workers) worker.join();
    for (const std::exception_ptr& error : errors) {
        if (error) std::rethrow_exception(error);
    }

    for (int device = 0; device < ngpus; ++device) {
        for (size_t i = 0; i < device_counts_host[device].size(); ++i) output.counts[i] += device_counts_host[device][i];
    }
    if (output.timings) {
        for (int device = 0; device < ngpus; ++device) {
            output.timings[0] = std::max(output.timings[0], device_timings[device][0]);
            output.timings[1] = std::max(output.timings[1], device_timings[device][1]);
        }
    }
}


py::object count2_py(Particles_py& particles1, Particles_py& particles2,
                     MeshAttrs_py mattrs, BinAttrs_py battrs, WeightAttrs_py wattrs = WeightAttrs_py(),
                     const SelectionAttrs_py sattrs = SelectionAttrs_py(),
                     const SplitAttrs_py spattrs = SplitAttrs_py(),
                     const int nthreads = 1,
                     const bool return_timings = false)
{
    const Particles particles[2] = {particles1.data(), particles2.data()};
    const Count2Attrs attrs{mattrs.data(), battrs.data(), wattrs.data(), sattrs.data(), spattrs.data()};
    // Before the first CUDA call, so that a malformed request is refused the
    // same way on a machine without a GPU.
    validate_count2(attrs, particles[0].index_value, particles[1].index_value);
    const CountLayout layout = get_count2_layout(particles[0].index_value, particles[1].index_value,
                                                  attrs.battrs, attrs.spattrs);
    return run_counts(layout, return_timings, [&](const CountOutput& output) {
        const MeshAttrs list_mattrs[2] = {attrs.mattrs, attrs.mattrs};
        count_on_gpus(particles, list_mattrs, 2, nthreads, output,
                      [&](FLOAT* device_counts, const std::vector<Mesh>& meshes, DeviceMemoryBuffer* membuffer, cudaStream_t stream) {
                          Count2Args args;
                          args.mesh1 = meshes[0];
                          args.mesh2 = meshes[1];
                          args.attrs = attrs;
                          args.buffer = membuffer;
                          args.stream = stream;
                          args.out = device_counts;
                          count2(args);
                      });
    });
}


// The triplet counts of def_triplet_counts, and the N-point ones of def_countn.
struct CudaBackend {
    // Runs count on the GPUs of the call, each with the args of its meshes, buffer, stream and histogram.
    template <typename Count>
    static void run_on_gpus(const Count3Call& call, const CountOutput& output, Count count) {
        const MeshAttrs mattrs[3] = {call.attrs.mattrs1, call.attrs.mattrs2, call.attrs.mattrs3};
        count_on_gpus(call.particles, mattrs, 3, call.nthreads, output,
                      [&](FLOAT* device_counts, const std::vector<Mesh>& meshes, DeviceMemoryBuffer* membuffer, cudaStream_t stream) {
                          Count3Args args;
                          args.mesh1 = meshes[0];
                          args.mesh2 = meshes[1];
                          args.mesh3 = meshes[2];
                          args.attrs = call.attrs;
                          args.close_pair = call.close_pair;
                          args.buffer = membuffer;
                          args.stream = stream;
                          args.out = device_counts;
                          count(args);
                      });
    }
    static void count3(const Count3Call& call, const CountOutput& output) { run_on_gpus(call, output, cucount::cuda::count3); }
    static void count3close(const Count3Call& call, const CountOutput& output) { run_on_gpus(call, output, cucount::cuda::count3close); }
    static void countn(const CountNCall& call, const CountOutput& output) {
        std::vector<Particles> particles = {call.particles1};
        particles.insert(particles.end(), call.particles2.begin(), call.particles2.end());
        std::vector<MeshAttrs> mattrs = {call.attrs.mattrs1};
        mattrs.insert(mattrs.end(), call.attrs.mattrs2.begin(), call.attrs.mattrs2.end());
        count_on_gpus(particles.data(), mattrs.data(), particles.size(), call.nthreads, output,
                      [&](FLOAT* device_counts, const std::vector<Mesh>& meshes, DeviceMemoryBuffer* membuffer, cudaStream_t stream) {
                          cucount::cuda::countn({meshes[0], {meshes.begin() + 1, meshes.end()}, call.attrs, membuffer, stream, device_counts});
                      });
    }
};


// The groups of host particles, made on the current GPU: nthreads is ignored.
Groups group_on_gpu(const Particles& particles, const CellAttrs& attrs, int nthreads) {
    const CudaStream owner;
    DeviceMemoryBuffer membuffer;
    const Particles device_particles = copy_particles_to_device(particles, &membuffer);
    const size_t position_nbytes = NDIM * sizeof(FLOAT), value_nbytes = particles.index_value.size * sizeof(FLOAT);
    FLOAT* positions = static_cast<FLOAT *>(my_device_malloc(particles.size * position_nbytes, &membuffer));
    FLOAT* values = static_cast<FLOAT *>(my_device_malloc(particles.size * value_nbytes, &membuffer));
    Groups groups;
    groups.size = group_particles(device_particles, attrs, positions, values, &membuffer, owner.stream);
    groups.positions.reset(new FLOAT[groups.size * NDIM]);
    groups.values.reset(new FLOAT[groups.size * particles.index_value.size]);
    CUDA_CHECK(cudaMemcpy(groups.positions.get(), positions, groups.size * position_nbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(groups.values.get(), values, groups.size * value_nbytes, cudaMemcpyDeviceToHost));
    return groups;
}


// GPUs this process can use, honouring CUDA_VISIBLE_DEVICES. No device or no
// usable driver is an answer, 0, not an error: this is how a frontend decides
// whether to run on the GPU at all, including on nodes that have none.
int device_count_py() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();  // clear the sticky error state
        return 0;
    }
    return count;
}

}  // namespace


PYBIND11_MODULE(cuda, m) {

    register_attrs(m);

    m.def("device_count", &device_count_py,
          "Number of GPUs this process can use (honours CUDA_VISIBLE_DEVICES); 0 without a device or driver");

    m.def("count2", &count2_py, "Take particle positions and weights (numpy arrays), perform 2-pt counts on the GPU and return a numpy array",
        py::arg("particles1"),
        py::arg("particles2"),
        py::arg("mattrs"),
        py::arg("battrs"),
        py::arg("wattrs") = WeightAttrs_py(),
        py::arg("sattrs") = SelectionAttrs_py(),
        py::arg("spattrs") = SplitAttrs_py(),
        py::arg("nthreads") = 1,
        py::arg("return_timings") = false);

    def_group(m, group_on_gpu, "This runs on one GPU: nthreads is ignored.");

    def_triplet_counts<CudaBackend>(m,
        "Take three particle catalogs, run factorized 3-point counts on the GPU and return numpy arrays; "
        "nthreads means GPUs, and isa, a CPU tuning key, is ignored",
        "Take three particle catalogs, run 3-point close counts on the GPU and return numpy arrays; "
        "nthreads means GPUs, and isa, a CPU tuning key, is ignored");

    def_countn<CudaBackend>(m, "nthreads means GPUs, and isa, a CPU tuning key, is ignored.");
}
