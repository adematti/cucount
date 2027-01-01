#include "countn.h"
#include "cmath.h"
#include "count3.h"
#include "countn_plan.h"
#include "gemm.h"
#include "sweep.h"

#include <algorithm>
#include <array>
#include <vector>

namespace cucount {
namespace cuda {

/*
 * countn.cu
 *
 * N-point counts around each primary, by the plan of include/countn_plan.h,
 * which the CPU backend shares. The primaries are taken in batches, each of them a row of
 * a matrix, which holds its weight, its histograms, and the tensors of the pairs of legs
 * and of the two halves:
 *   - one block per primary fills its histograms (sweep_leg, as count3), the bins of a harmonic
 *     next to each other, as the coupling reads them together;
 *   - others couple the legs into the tensors, those of the first half times the weight;
 *   - the tensors of the two halves are multiplied, summed over the primaries (cuda/src/gemm.cu);
 *   - the products are combined into the counts on the host, once, at the end.
 */


// Threads of the coupling kernel, and the entries of the tensors that a block of it computes.
constexpr int COUNTN_COUPLE_THREADS = 256;
constexpr int COUNTN_COUPLE_ENTRIES = 64 * COUNTN_COUPLE_THREADS;


static __device__ __constant__ Count3Leg device_legs[COUNTN_MAX - 1];
static __device__ __constant__ Count3Columns device_columns;
static __device__ __constant__ Count3PbarRecursion device_recursion;


// ============================================================================
// Histograms, one block per primary
// ============================================================================

// Writes the weight of primaries[start + blockIdx.x] to the first entry of its
// (zeroed) row, and adds its histograms to the next ones, those of the ncatalogs catalogues one after the other.
__global__ void __launch_bounds__(COUNT3_HISTOGRAM_THREADS, COUNT3_HISTOGRAM_MIN_BLOCKS) countn_histogram_kernel(
    Mesh mesh1,
    const unsigned int *primaries,
    size_t start,
    LOS_TYPE los,
    int ncatalogs,
    size_t catalog_stride,
    FLOAT *rows,
    size_t ncols)
{
    __shared__ Count3SweepMemory memory;

    const size_t i1 = primaries[start + blockIdx.x];
    const FLOAT *position1 = mesh_position(mesh1, i1);
    const FLOAT *sposition1 = mesh_sposition(mesh1, i1);
    FLOAT local_frame[3][NDIM];
    cucount::pairmath::build_los_frame(sposition1, los, local_frame);

    FLOAT *row = rows + blockIdx.x * ncols;
    if (threadIdx.x == 0) row[0] = cucount::pairmath::get_particle_weight(mesh_value(mesh1, i1), mesh1.index_value);
    for (int icatalog = 0; icatalog < ncatalogs; icatalog++)
        sweep_leg(device_legs[icatalog], device_columns, device_recursion, false, position1, sposition1, local_frame, static_cast<FLOAT>(1.),
                  row + 1 + icatalog * catalog_stride, memory);
}


// ============================================================================
// Tensors
// ============================================================================

// A component of the tensors of a chain, for each set of bins: where that of the first set goes
// in the row, the others next to it, and the terms of its coupling. Without terms, it is the histogram itself.
struct CountNTask {
    size_t out;
    // The multipole of the last leg in its histogram, and that of the first leg, or the pair of legs, which it is coupled with.
    size_t leg, previous;
    unsigned int terms_begin, terms_end;
};


// A term of a coupling, as CountNTerm, whose 32 bytes a thread loads at once: the entries of the two parts of
// the leg, and that of what it is coupled with, from those of the task.
struct alignas(16) CountNPackedTerm {
    double coefficient[2];
    unsigned int leg[2], previous, unused;
};


// A set of bins: where the bin of its last leg is in the row, for the first harmonic, and that of its first leg, or its pair.
struct CountNSet {
    size_t leg, previous;
};


// Computes the entries of the ntasks tasks and nsets sets of bins, the block (primary, part)
// those of its part. The ones of a warp are mostly of the same task, for consecutive sets of bins: it
// writes them next to each other, and reads the bins of a few harmonics.
__global__ void countn_couple_kernel(
    const CountNTask *tasks,
    size_t ntasks,
    const CountNSet *sets,
    size_t nsets,
    const CountNPackedTerm *terms,
    bool weighted,
    FLOAT *rows,
    size_t ncols)
{
    FLOAT *row = rows + blockIdx.x * ncols;
    const FLOAT weight = weighted ? row[0] : static_cast<FLOAT>(1.);
    const unsigned int begin = blockIdx.y * COUNTN_COUPLE_ENTRIES;
    const unsigned int end = min(static_cast<unsigned int>(ntasks * nsets), begin + COUNTN_COUPLE_ENTRIES);
    for (unsigned int index = begin + threadIdx.x; index < end; index += blockDim.x) {
        const CountNTask &task = tasks[index / static_cast<unsigned int>(nsets)];
        const unsigned int iset = index % static_cast<unsigned int>(nsets);
        const FLOAT *leg = row + sets[iset].leg + task.leg;
        const FLOAT *previous = row + task.previous + sets[iset].previous;
        FLOAT sum = (task.terms_begin == task.terms_end) ? leg[0] : static_cast<FLOAT>(0.);
        for (unsigned int iterm = task.terms_begin; iterm < task.terms_end; iterm++) {
            const double2 coefficient = reinterpret_cast<const double2 *>(terms + iterm)[0];
            const uint4 entry = reinterpret_cast<const uint4 *>(terms + iterm)[1];
            sum = fma(previous[entry.z], fma(coefficient.x, leg[entry.x], coefficient.y * leg[entry.y]), sum);
        }
        row[task.out + iset] = weight * sum;
    }
}


// ============================================================================
// Host
// ============================================================================

// The tasks and the sets of bins of a half, from tasks_begin and sets_begin.
struct CountNStage {
    size_t tasks_begin, ntasks, sets_begin, nsets;
};


// What the kernels compute for a plan: the columns of the row of a primary, and how they are filled and multiplied.
struct CountNLayout {
    size_t ncols = 0;
    // The pairs of legs, if any, the first half and the second one.
    CountNStage stages[3];
    std::vector<CountNTask> tasks;
    std::vector<CountNSet> sets;
    std::vector<CountNPackedTerm> terms;
    Gemm gemm;
};


static CountNLayout make_countn_layout(const CountNPlan &plan)
{
    CountNLayout layout;
    const CountNHalf *halves[3] = {&plan.pairs, &plan.halves[0], &plan.halves[1]};

    // The entries of a tensor follow each other component by component, then chain by chain, then set by set
    std::vector<size_t> offsets[3];
    layout.ncols = 1 + plan.nhistograms();
    for (int ihalf = 0; ihalf < 3; ihalf++) {
        for (const CountNTensors &tensors : halves[ihalf]->tensors) {
            offsets[ihalf].push_back(layout.ncols);
            layout.ncols += halves[ihalf]->sets.size() * tensors.chains.size() * tensors.ncomponents();
        }
    }

    // Bin 0 of the harmonic (0, 0) of a bin of a catalogue
    auto get_histogram = [&](int ibin) { return 1 + (static_cast<size_t>(ibin) / plan.nbins) * plan.nbins * plan.nharmonics() + static_cast<size_t>(ibin) % plan.nbins; };
    for (int ihalf = 0; ihalf < 3; ihalf++) {
        const CountNHalf &half = *halves[ihalf];
        const size_t tasks_begin = layout.tasks.size(), sets_begin = layout.sets.size();
        for (const std::vector<int> &set : half.sets) {
            const size_t previous = (set.size() == 3) ? plan.pairs.sets_index.at({set[0], set[1]}) : get_histogram(set[0]);
            layout.sets.push_back({get_histogram(set.back()), previous});
        }
        for (size_t itensors = 0; itensors < half.tensors.size(); itensors++) {
            const CountNTensors &tensors = half.tensors[itensors];
            const size_t nchains = tensors.chains.size();
            for (size_t component = 0; component < tensors.ncomponents(); component++) {
                for (size_t ichain = 0; ichain < nchains; ichain++) {
                    const CountNChain &chain = tensors.chains[ichain];
                    const size_t ell = static_cast<size_t>(chain[chain.size() == 1 ? 0 : chain.size() - 2]);
                    CountNTask task = {};
                    task.out = offsets[ihalf][itensors] + (component * nchains + ichain) * half.sets.size();
                    task.leg = (ell * ell + (chain.size() == 1 ? component : 0)) * plan.nbins;
                    // From a component of what the last leg is coupled with to the next one
                    size_t previous_component_stride = plan.nbins;
                    if (chain.size() == 3) task.previous = static_cast<size_t>(chain[0] * chain[0]) * plan.nbins;
                    if (chain.size() == 5) {
                        const auto [ipairs, ipair_chain] = plan.pairs.find_chain({chain.begin(), chain.begin() + 3});
                        task.previous = offsets[0][ipairs] + ipair_chain * plan.pairs.sets.size();
                        previous_component_stride = plan.pairs.tensors[ipairs].chains.size() * plan.pairs.sets.size();
                    }
                    task.terms_begin = static_cast<unsigned int>(layout.terms.size());
                    if (chain.size() > 1) {
                        const CountNCoupling &coupling = plan.couplings[tensors.couplings[ichain]];
                        for (int iterm = coupling.start[component]; iterm < coupling.start[component + 1]; iterm++) {
                            const CountNTerm &term = coupling.terms[iterm];
                            layout.terms.push_back({{term.coefficient[0], term.coefficient[1]},
                                                    {static_cast<unsigned int>(term.leg[0] * plan.nbins), static_cast<unsigned int>(term.leg[1] * plan.nbins)},
                                                    static_cast<unsigned int>(term.previous * previous_component_stride), 0});
                        }
                    }
                    task.terms_end = static_cast<unsigned int>(layout.terms.size());
                    layout.tasks.push_back(task);
                }
            }
        }
        layout.stages[ihalf] = {tasks_begin, layout.tasks.size() - tasks_begin, sets_begin, half.sets.size()};
    }

    std::vector<GemmProduct> products;
    for (const CountNProduct &product : plan.products) {
        const size_t nchains1 = plan.halves[0].tensors[product.first].chains.size(), nchains2 = plan.halves[1].tensors[product.second].chains.size();
        const size_t nsets1 = plan.halves[0].sets.size(), nsets2 = plan.halves[1].sets.size();
        // The sets of bins of the block, for each chain
        for (const CountNBlock &block : plan.blocks)
            products.push_back({{offsets[1][product.first] + product.component1 * nchains1 * nsets1 + block.first_begin, block.first_end - block.first_begin, nchains1, nsets1, nchains1 * nsets1},
                                {offsets[2][product.second] + product.component2 * nchains2 * nsets2 + block.second_begin, block.second_end - block.second_begin, nchains2, nsets2, nchains2 * nsets2},
                                product.ncomponents, product.offset + block.offset * nchains1 * nchains2, false});
    }
    layout.gemm = make_gemm(products);
    return layout;
}


// The device memory (bytes) of a copy of values: one more, as the slices of a buffer are not aligned.
template <typename T>
static size_t copy_nbytes(const std::vector<T> &values) { return (values.size() + 1) * sizeof(T); }


// The primaries of a batch: as many as 1 GiB holds, between 16 and 65536, and at most nprimaries.
static size_t get_countn_nrows(const CountNLayout &layout, size_t nprimaries)
{
    return std::min(std::clamp<size_t>((size_t(1) << 30) / (layout.ncols * sizeof(FLOAT)), 16, 65536), nprimaries);
}


size_t countn_scratch_size(const CountNAttrs &attrs, size_t nparticles1)
{
    const CountNPlan plan = make_countn_plan(attrs);
    if (plan.size == 0 || nparticles1 == 0) return 0;
    const CountNLayout layout = make_countn_layout(plan);
    const size_t nrows = get_countn_nrows(layout, nparticles1);
    // The edges of the legs, the tasks, the sets and the terms, the primaries, then the rows of a batch and the products
    size_t nbytes = attrs.mattrs2.size() * bin_attrs_scratch_size(attrs.battrs);
    nbytes += copy_nbytes(layout.tasks) + copy_nbytes(layout.sets) + copy_nbytes(layout.terms);
    nbytes += primaries_scratch_size(nparticles1, false) + gemm_scratch_size(layout.gemm);
    return nbytes + (nrows * layout.ncols + plan.size) * sizeof(FLOAT);
}


// A copy of values on the device, aligned as their type: what cudaMalloc allocates is already, a slice of a buffer may not be.
template <typename T>
static T *copy_to_device(const std::vector<T> &values, DeviceMemoryBuffer *buffer, cudaStream_t stream)
{
    const size_t address = reinterpret_cast<size_t>(my_device_malloc(copy_nbytes(values), buffer));
    T *device_values = reinterpret_cast<T *>((address + alignof(T) - 1) / alignof(T) * alignof(T));
    CUDA_CHECK(cudaMemcpyAsync(device_values, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    return device_values;
}


void countn(const CountNArgs& args)
{
    const CountNPlan plan = make_countn_plan(args.attrs);
    const size_t csize = args.attrs.bins.size() * args.attrs.ells.size();
    if (csize == 0) return;
    CUDA_CHECK(cudaMemsetAsync(args.out, 0, csize * sizeof(FLOAT), args.stream));
    if (plan.size == 0 || args.mesh1.total_nparticles == 0) return;

    Count3Leg legs[COUNTN_MAX - 1] = {};
    for (size_t icatalog = 0; icatalog < plan.ncatalogs; icatalog++) {
        legs[icatalog] = {args.meshes2[icatalog], args.attrs.mattrs2[icatalog], args.attrs.sattrs, args.attrs.veto, args.attrs.battrs};
        copy_bin_attrs_to_device(&legs[icatalog].battrs, &args.attrs.battrs, args.buffer);
    }
    Count3Columns columns;
    columns.with_poles = true;
    columns.norders = plan.ellmax + 1;
    columns.ellmax = plan.ellmax;
    plan.set_columns(columns.column);
    for (auto &orders : columns.column) for (auto &parts : orders) for (int &column : parts) if (column > 0) column *= static_cast<int>(plan.nbins);
    std::fill(columns.bin_stride, columns.bin_stride + MMAX_SIZE, 1);
    const Count3PbarRecursion recursion = make_countn_recursion();
    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_legs, legs, sizeof(legs), 0, cudaMemcpyHostToDevice, args.stream));
    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_columns, &columns, sizeof(columns), 0, cudaMemcpyHostToDevice, args.stream));
    CUDA_CHECK(cudaMemcpyToSymbolAsync(device_recursion, &recursion, sizeof(recursion), 0, cudaMemcpyHostToDevice, args.stream));

    CountNLayout layout = make_countn_layout(plan);
    CountNTask *tasks = copy_to_device(layout.tasks, args.buffer, args.stream);
    CountNSet *sets = copy_to_device(layout.sets, args.buffer, args.stream);
    CountNPackedTerm *terms = copy_to_device(layout.terms, args.buffer, args.stream);
    Primaries primaries = list_primaries(args.mesh1, false, args.buffer, args.stream);

    if (primaries.size > 0) {
        const size_t nrows = get_countn_nrows(layout, primaries.size), ncols = layout.ncols;
        set_gemm(&layout.gemm, args.buffer, args.stream);
        FLOAT *rows = static_cast<FLOAT *>(my_device_malloc(nrows * ncols * sizeof(FLOAT), args.buffer));
        FLOAT *products = static_cast<FLOAT *>(my_device_malloc(plan.size * sizeof(FLOAT), args.buffer));
        CUDA_CHECK(cudaMemsetAsync(products, 0, plan.size * sizeof(FLOAT), args.stream));
        // Without line of sight, any frame serves
        const LOS_TYPE los = (args.attrs.los == LOS_NONE) ? LOS_Z : args.attrs.los;

        for (size_t start = 0; start < primaries.size; start += nrows) {
            const size_t nbatch = std::min(nrows, primaries.size - start);
            CUDA_CHECK(cudaMemset2DAsync(rows, ncols * sizeof(FLOAT), 0, (1 + plan.nhistograms()) * sizeof(FLOAT), nbatch, args.stream));
            countn_histogram_kernel<<<static_cast<unsigned int>(nbatch), COUNT3_HISTOGRAM_THREADS, 0, args.stream>>>(
                args.mesh1, primaries.indices, start, los, static_cast<int>(plan.ncatalogs), plan.nbins * plan.nharmonics(), rows, ncols);
            CUDA_CHECK(cudaGetLastError());
            for (int istage = 0; istage < 3; istage++) {
                const CountNStage &stage = layout.stages[istage];
                if (stage.ntasks == 0) continue;
                const dim3 grid(static_cast<unsigned int>(nbatch), static_cast<unsigned int>((stage.ntasks * stage.nsets + COUNTN_COUPLE_ENTRIES - 1) / COUNTN_COUPLE_ENTRIES));
                countn_couple_kernel<<<grid, COUNTN_COUPLE_THREADS, 0, args.stream>>>(
                    tasks + stage.tasks_begin, stage.ntasks, sets + stage.sets_begin, stage.nsets, terms, istage == 1, rows, ncols);
                CUDA_CHECK(cudaGetLastError());
            }
            add_gemm(layout.gemm, rows, ncols, rows, ncols, nbatch, products, args.stream);
        }

        // The counts, from the products, on the host
        std::vector<FLOAT> products_host(plan.size), counts_host(csize, static_cast<FLOAT>(0.));
        CUDA_CHECK(cudaMemcpyAsync(products_host.data(), products, plan.size * sizeof(FLOAT), cudaMemcpyDeviceToHost, args.stream));
        CUDA_CHECK(cudaStreamSynchronize(args.stream));
        countn_add_counts(plan, products_host.data(), counts_host.data(), true);
        CUDA_CHECK(cudaMemcpyAsync(args.out, counts_host.data(), csize * sizeof(FLOAT), cudaMemcpyHostToDevice, args.stream));
        CUDA_CHECK(cudaStreamSynchronize(args.stream));

        my_device_free(products, args.buffer);
        my_device_free(rows, args.buffer);
        free_gemm(&layout.gemm, args.buffer);
    }
    free_primaries(&primaries, args.buffer);
    my_device_free(terms, args.buffer);
    my_device_free(sets, args.buffer);
    my_device_free(tasks, args.buffer);
    for (size_t icatalog = 0; icatalog < plan.ncatalogs; icatalog++) free_device_bin_attrs(&legs[icatalog].battrs, args.buffer);
}

}  // namespace cuda
}  // namespace cucount
