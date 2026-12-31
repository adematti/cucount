// N-point counts: see cpu/include/countn.h, and include/countn_plan.h for the
// method.
//
// The primaries are taken in batches, each by one thread. Their histograms are
// stored primary by primary along the vectors (entry i of the histogram of
// primary p is at i * nprimaries + p), so that every tensor is computed for
// whole vectors of primaries, and a component of a matrix column is contiguous:
//     1. the histograms of the legs, one per catalogue (sweep_leg);
//     2. the tensors that are kept: the pairs of legs that a third one
//        completes, and the second half if it has two legs (CoupleTensors);
//     3. those of the first half, a strip of columns at a time, multiplied by the
//        second half while they are in the caches (AddProducts).
// The products are summed on each thread, then over the threads.
//
// Multi-ISA translation unit: foreach_target.h re-includes this file once per
// SIMD target, for CoupleTensors and AddProducts only.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "countn.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/countn.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h

#include "hwy/highway.h"
#include "hwy/aligned_allocator.h"

#include "cmath.h"

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// The columns [column_begin, column_end) of tensors, the coupling of previous
// with the histograms legs, into out, for nprimaries primaries, a multiple of 8.
void CoupleTensors(const CountNPlan& plan, const CountNTensors& tensors, size_t column_begin, size_t column_end, size_t nprimaries,
                   const double* HWY_RESTRICT previous, const double* HWY_RESTRICT legs, double* HWY_RESTRICT out) {
    const hn::CappedTag<double, 8> d;
    const size_t lanes = hn::Lanes(d);
    for (size_t icolumn = column_begin; icolumn < column_end; icolumn++) {
        const CountNCoupling& coupling = plan.couplings[tensors.couplings[icolumn % tensors.chains.size()]];
        const double* tensor = previous + tensors.previous[icolumn] * nprimaries;
        const double* leg = legs + tensors.leg[icolumn] * nprimaries;
        for (size_t component = 0; component < tensors.ncomponents(); component++, out += nprimaries) {
            const CountNTerm *begin = coupling.terms.data() + coupling.start[component], *end = coupling.terms.data() + coupling.start[component + 1];
            size_t iprimary = 0;
            // Four vectors of sums at a time, for the latency of the multiply-adds.
            for (; iprimary + 4 * lanes <= nprimaries; iprimary += 4 * lanes) {
                auto sum0 = hn::Zero(d), sum1 = hn::Zero(d), sum2 = hn::Zero(d), sum3 = hn::Zero(d);
                for (const CountNTerm* term = begin; term != end; term++) {
                    const auto coefficient0 = hn::Set(d, term->coefficient[0]), coefficient1 = hn::Set(d, term->coefficient[1]);
                    const double* values = tensor + term->previous * nprimaries + iprimary;
                    const double *leg0 = leg + term->leg[0] * nprimaries + iprimary, *leg1 = leg + term->leg[1] * nprimaries + iprimary;
                    const auto couple = [&](size_t offset, auto sum) {
                        const auto coupled = hn::MulAdd(coefficient1, hn::Load(d, leg1 + offset), hn::Mul(coefficient0, hn::Load(d, leg0 + offset)));
                        return hn::MulAdd(coupled, hn::Load(d, values + offset), sum);
                    };
                    sum0 = couple(0, sum0);
                    sum1 = couple(lanes, sum1);
                    sum2 = couple(2 * lanes, sum2);
                    sum3 = couple(3 * lanes, sum3);
                }
                hn::Store(sum0, d, out + iprimary);
                hn::Store(sum1, d, out + iprimary + lanes);
                hn::Store(sum2, d, out + iprimary + 2 * lanes);
                hn::Store(sum3, d, out + iprimary + 3 * lanes);
            }
            for (; iprimary < nprimaries; iprimary += lanes) {
                auto sum = hn::Zero(d);
                for (const CountNTerm* term = begin; term != end; term++) {
                    const auto coupled = hn::MulAdd(hn::Set(d, term->coefficient[1]), hn::Load(d, leg + term->leg[1] * nprimaries + iprimary),
                                                    hn::Mul(hn::Set(d, term->coefficient[0]), hn::Load(d, leg + term->leg[0] * nprimaries + iprimary)));
                    sum = hn::MulAdd(coupled, hn::Load(d, tensor + term->previous * nprimaries + iprimary), sum);
                }
                hn::Store(sum, d, out + iprimary);
            }
        }
    }
}

// Rows and columns of the register tile: 12 sums, 3 values of second and one of first in 16 registers.
constexpr size_t kTileRows = 4, kTileColumns = 3;

// tile (kTileRows x NColumns) = the scalar products, ndepth long, of the rows first by the columns second.
template <size_t NColumns>
HWY_INLINE void MultiplyTile(const double* const* HWY_RESTRICT first, const double* const* HWY_RESTRICT second, size_t offset2,
                             size_t ndepth, double* HWY_RESTRICT tile) {
    const hn::CappedTag<double, 8> d;
    const size_t lanes = hn::Lanes(d);
    const double *first0 = first[0], *first1 = first[1], *first2 = first[2], *first3 = first[3];
    const double* second0 = second[0] + offset2;
    const double* second1 = (NColumns > 1) ? second[1] + offset2 : second0;
    const double* second2 = (NColumns > 2) ? second[2] + offset2 : second0;
    auto sum00 = hn::Zero(d), sum01 = hn::Zero(d), sum02 = hn::Zero(d), sum10 = hn::Zero(d), sum11 = hn::Zero(d), sum12 = hn::Zero(d);
    auto sum20 = hn::Zero(d), sum21 = hn::Zero(d), sum22 = hn::Zero(d), sum30 = hn::Zero(d), sum31 = hn::Zero(d), sum32 = hn::Zero(d);
    for (size_t idepth = 0; idepth < ndepth; idepth += lanes) {
        const auto column0 = hn::Load(d, second0 + idepth), column1 = hn::Load(d, second1 + idepth), column2 = hn::Load(d, second2 + idepth);
        auto row = hn::Load(d, first0 + idepth);
        sum00 = hn::MulAdd(row, column0, sum00);
        if constexpr (NColumns > 1) sum01 = hn::MulAdd(row, column1, sum01);
        if constexpr (NColumns > 2) sum02 = hn::MulAdd(row, column2, sum02);
        row = hn::Load(d, first1 + idepth);
        sum10 = hn::MulAdd(row, column0, sum10);
        if constexpr (NColumns > 1) sum11 = hn::MulAdd(row, column1, sum11);
        if constexpr (NColumns > 2) sum12 = hn::MulAdd(row, column2, sum12);
        row = hn::Load(d, first2 + idepth);
        sum20 = hn::MulAdd(row, column0, sum20);
        if constexpr (NColumns > 1) sum21 = hn::MulAdd(row, column1, sum21);
        if constexpr (NColumns > 2) sum22 = hn::MulAdd(row, column2, sum22);
        row = hn::Load(d, first3 + idepth);
        sum30 = hn::MulAdd(row, column0, sum30);
        if constexpr (NColumns > 1) sum31 = hn::MulAdd(row, column1, sum31);
        if constexpr (NColumns > 2) sum32 = hn::MulAdd(row, column2, sum32);
    }
    const auto store = [&](size_t row, auto sum0, auto sum1, auto sum2) {
        tile[row * NColumns] = hn::ReduceSum(d, sum0);
        if constexpr (NColumns > 1) tile[row * NColumns + 1] = hn::ReduceSum(d, sum1);
        if constexpr (NColumns > 2) tile[row * NColumns + 2] = hn::ReduceSum(d, sum2);
    };
    store(0, sum00, sum01, sum02);
    store(1, sum10, sum11, sum12);
    store(2, sum20, sum21, sum22);
    store(3, sum30, sum31, sum32);
}

// out[row * ncolumns + column] += sign times the scalar product of first[row]
// + offset1 and second[column] + offset2, depth values each.
void AddProducts(const double* const* first, size_t offset1, size_t nrows, const double* const* second, size_t offset2, size_t ncolumns,
                 size_t depth, double sign, double* HWY_RESTRICT out) {
    // The columns of a block stay in the L2 cache of a core, those of a tile and its rows in L1.
    constexpr size_t block_depth = 256, block_columns = 20 * kTileColumns;
    for (size_t depth0 = 0; depth0 < depth; depth0 += block_depth) {
        const size_t ndepth = std::min(block_depth, depth - depth0);
        for (size_t column0 = 0; column0 < ncolumns; column0 += block_columns) {
            const size_t column1 = std::min(column0 + block_columns, ncolumns);
            for (size_t row0 = 0; row0 < nrows; row0 += kTileRows) {
                const size_t ntile_rows = std::min(kTileRows, nrows - row0);
                // Past the last row, it is repeated, and its products are left out.
                const double* tile_first[kTileRows];
                for (size_t row = 0; row < kTileRows; row++) tile_first[row] = first[row0 + std::min(row, ntile_rows - 1)] + offset1 + depth0;
                for (size_t column = column0; column < column1; column += kTileColumns) {
                    const size_t ntile_columns = std::min(kTileColumns, column1 - column);
                    double tile[kTileRows * kTileColumns];
                    if (ntile_columns == 3) MultiplyTile<3>(tile_first, second + column, offset2 + depth0, ndepth, tile);
                    else if (ntile_columns == 2) MultiplyTile<2>(tile_first, second + column, offset2 + depth0, ndepth, tile);
                    else MultiplyTile<1>(tile_first, second + column, offset2 + depth0, ndepth, tile);
                    for (size_t row = 0; row < ntile_rows; row++)
                        for (size_t icolumn = 0; icolumn < ntile_columns; icolumn++)
                            out[(row0 + row) * ncolumns + column + icolumn] += sign * tile[row * ntile_columns + icolumn];
                }
            }
        }
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace cucount {
namespace cpu {

HWY_EXPORT(CoupleTensors);
HWY_EXPORT(AddProducts);

void countn(const CountNArgs& args) {
    CountTimer timer;

    const size_t ncatalogs = args.particles2.size();
    Mesh mesh1{};
    std::vector<Mesh> meshes2(ncatalogs, Mesh{});
    const FreeMeshesAtExit free_mesh1{&mesh1};
    std::vector<std::unique_ptr<FreeMeshesAtExit>> free_meshes2;
    mesh1 = set_mesh(args.particles1, args.attrs.mattrs1, args.nthreads);
    for (size_t icatalog = 0; icatalog < ncatalogs; icatalog++) {
        free_meshes2.push_back(std::make_unique<FreeMeshesAtExit>(std::initializer_list<Mesh*>{&meshes2[icatalog]}));
        meshes2[icatalog] = set_mesh(args.particles2[icatalog], args.attrs.mattrs2[icatalog], args.nthreads);
    }

    timer.meshed();

    const CountNPlan plan = make_countn_plan(args.attrs);

    // The primaries of a batch: 1 MiB of histograms and tensors, between 16 and 128.
    const size_t batch_size = (size_t(1) << 20) / (sizeof(double) * (plan.nhistograms() + plan.ntables) + 1);
    const size_t nprimaries = std::min<size_t>(std::max<size_t>(batch_size / 16 * 16, 16), 128);

    // Each leg carries the root of order n - 1 of the absolute value of the
    // weight of its primary, whose product is the weight. Its sign goes to the products, a batch having one only.
    std::vector<size_t> primaries;
    std::vector<double> roots;
    struct Batch {
        size_t begin, end;
        double sign;
    };
    std::vector<Batch> batches;
    for (const double sign : {1., -1.}) {
        const size_t begin = primaries.size();
        for (size_t i1 = 0; i1 < mesh1.total_nparticles; i1++) {
            const double weight1 = sign * pairmath::get_particle_weight(mesh_value(mesh1, i1), mesh1.index_value);
            if (!(weight1 > 0.)) continue;
            primaries.push_back(i1);
            roots.push_back(std::pow(weight1, 1. / static_cast<double>(args.attrs.n - 1)));
        }
        for (size_t start = begin; start < primaries.size(); start += nprimaries) batches.push_back({start, std::min(start + nprimaries, primaries.size()), sign});
    }

    // The legs, as sweep_leg fills them, one per catalogue.
    std::vector<Count3Leg> legs;
    for (size_t icatalog = 0; icatalog < ncatalogs; icatalog++) {
        int column[MMAX_SIZE][MMAX_SIZE][2];
        size_t bin_stride[MMAX_SIZE];
        std::fill(bin_stride, bin_stride + MMAX_SIZE, plan.nharmonics() * nprimaries);
        const size_t first_column = icatalog * plan.nbins * plan.nharmonics();
        for (int ell = 0; ell < MMAX_SIZE; ell++) {
            for (int m = 0; m < MMAX_SIZE; m++) {
                const bool used = plan.used[ell] && m <= ell;
                column[ell][m][0] = used ? static_cast<int>((first_column + static_cast<size_t>(ell * ell + (m > 0 ? 2 * m - 1 : 0))) * nprimaries) : -1;
                column[ell][m][1] = (used && m > 0) ? static_cast<int>((first_column + static_cast<size_t>(ell * ell + 2 * m)) * nprimaries) : -1;
            }
        }
        Count3Leg leg = make_leg(args.attrs.mattrs2[icatalog], args.attrs.battrs, args.attrs.sattrs, args.attrs.veto, column, bin_stride, plan.ellmax + 1, plan.ellmax);
        // From Pbar_ell^m cos(m phi), sin(m phi) to the real harmonics of the plan, normalised.
        for (int ell = 0; ell < MMAX_SIZE; ell++) {
            for (int m = 0; m <= ell; m++) {
                const double norm = std::sqrt(static_cast<double>((m > 0 ? 2 : 1) * (2 * ell + 1))) * (m % 2 == 0 ? 1. : -1.);
                for (double& coefficient : leg.power_coefficients[ell][m]) coefficient *= norm;
            }
        }
        // A pair at zero separation, such as a particle with itself, has no direction: it is left out.
        leg.s2_min = std::max(leg.s2_min, std::numeric_limits<double>::min());
        leg.mesh = std::make_shared<const VectorMesh<double>>(vector_mesh(meshes2[icatalog], leg.with_theta, args.nthreads));
        legs.push_back(std::move(leg));
    }

    // The columns of the first half multiplied at a time.
    const size_t nstrip = 12 * 4;
    const CountNHalf &first = plan.halves[0], &second = plan.halves[1];
    size_t strip_size = 0;
    for (const CountNTensors& tensors : first.tensors)
        if (!tensors.couplings.empty()) strip_size = std::max(strip_size, nstrip * tensors.ncomponents() * nprimaries);

    std::vector<double> values(plan.size, 0.);
    std::vector<const double*> thread_values;

#ifdef _OPENMP
#pragma omp parallel num_threads(args.nthreads)
#endif
    {
        Count3Scratch scratch;
        auto histograms = hwy::AllocateAligned<double>(plan.nhistograms() * nprimaries);
        auto tables = hwy::AllocateAligned<double>(std::max<size_t>(plan.ntables * nprimaries, 1));
        auto strip = hwy::AllocateAligned<double>(std::max<size_t>(strip_size, 1));
        std::vector<double> products(plan.size, 0.);
#ifdef _OPENMP
#pragma omp critical
#endif
        thread_values.push_back(products.data());

        // Where the columns of the second half are, and those of the first one if it is a single leg.
        std::vector<std::vector<const double*>> columns1(first.tensors.size()), columns2(second.tensors.size());
        for (size_t itensors = 0; itensors < first.tensors.size(); itensors++) {
            const CountNTensors& tensors = first.tensors[itensors];
            if (tensors.couplings.empty())
                for (const size_t offset : tensors.leg) columns1[itensors].push_back(histograms.get() + offset * nprimaries);
        }
        for (size_t itensors = 0; itensors < second.tensors.size(); itensors++) {
            const CountNTensors& tensors = second.tensors[itensors];
            for (size_t icolumn = 0; icolumn < tensors.leg.size(); icolumn++)
                columns2[itensors].push_back(tensors.couplings.empty() ? histograms.get() + tensors.leg[icolumn] * nprimaries
                                                                       : tables.get() + (tensors.offset + icolumn * tensors.ncomponents()) * nprimaries);
        }
        std::vector<const double*> strip_columns(nstrip);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (long ibatch = 0; ibatch < static_cast<long>(batches.size()); ibatch++) {
            const Batch& batch = batches[static_cast<size_t>(ibatch)];
            // The last primaries of a batch that is not full are zero.
            std::fill(histograms.get(), histograms.get() + plan.nhistograms() * nprimaries, 0.);
            for (size_t index = batch.begin; index < batch.end; index++) {
                const double *position1 = mesh_position(mesh1, primaries[index]), *sposition1 = mesh_sposition(mesh1, primaries[index]);
                // The line of sight is the axis of the frame. Without, any frame serves.
                double local_frame[3][3];
                pairmath::build_los_frame(sposition1, (args.attrs.los == LOS_NONE) ? LOS_Z : args.attrs.los, local_frame);
                for (const Count3Leg& leg : legs) sweep_leg(leg, position1, sposition1, local_frame, roots[index], histograms.get() + (index - batch.begin), scratch);
            }
            for (const CountNTensors& tensors : plan.pairs.tensors)
                HWY_DYNAMIC_DISPATCH(CoupleTensors)(plan, tensors, 0, tensors.leg.size(), nprimaries, histograms.get(), histograms.get(), tables.get() + tensors.offset * nprimaries);

            size_t product_begin = 0;
            for (size_t itensors = 0; itensors < first.tensors.size(); itensors++) {
                const CountNTensors& tensors1 = first.tensors[itensors];
                size_t product_end = product_begin;
                while (product_end < plan.products.size() && plan.products[product_end].first == itensors) product_end++;
                for (const CountNTensors& tensors2 : second.tensors)
                    if (!tensors2.couplings.empty() && tensors2.first_use == itensors)
                        HWY_DYNAMIC_DISPATCH(CoupleTensors)(plan, tensors2, 0, tensors2.leg.size(), nprimaries, histograms.get(), histograms.get(), tables.get() + tensors2.offset * nprimaries);

                const size_t nchains1 = tensors1.chains.size();
                for (const CountNBlock& block : plan.blocks) {
                    for (size_t row = block.first_begin * nchains1; row < block.first_end * nchains1; row += nstrip) {
                        const size_t nrows = std::min(nstrip, block.first_end * nchains1 - row);
                        const double* const* rows = strip_columns.data();
                        if (tensors1.couplings.empty()) rows = columns1[itensors].data() + row;
                        else {
                            // A third leg completes a pair, a second one another leg.
                            const double* previous = plan.pairs.tensors.empty() ? histograms.get() : tables.get();
                            HWY_DYNAMIC_DISPATCH(CoupleTensors)(plan, tensors1, row, row + nrows, nprimaries, previous, histograms.get(), strip.get());
                            for (size_t irow = 0; irow < nrows; irow++) strip_columns[irow] = strip.get() + irow * tensors1.ncomponents() * nprimaries;
                        }
                        for (size_t iproduct = product_begin; iproduct < product_end; iproduct++) {
                            const CountNProduct& product = plan.products[iproduct];
                            const size_t nchains2 = second.tensors[product.second].chains.size(), ncolumns = (block.second_end - block.second_begin) * nchains2;
                            HWY_DYNAMIC_DISPATCH(AddProducts)(rows, product.component1 * nprimaries, nrows,
                                                              columns2[product.second].data() + block.second_begin * nchains2, product.component2 * nprimaries, ncolumns,
                                                              product.ncomponents * nprimaries, batch.sign,
                                                              products.data() + product.offset + block.offset * nchains1 * nchains2 + (row - block.first_begin * nchains1) * ncolumns);
                        }
                    }
                }
                product_begin = product_end;
            }
        }

        // The sum over the threads, each of them for a part of the products.
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (long index = 0; index < static_cast<long>(plan.size); index++)
            for (const double* other_values : thread_values) values[static_cast<size_t>(index)] += other_values[index];
    }

    countn_add_counts(plan, values.data(), args.out);

    timer.write(args.timings);
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
