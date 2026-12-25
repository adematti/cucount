// Accumulated matrix products C += A^T B: see cpu/include/gemm.h.
//
// Multi-ISA translation unit, as count2_kernel.cpp: foreach_target.h re-includes
// this file once per SIMD target, and HWY_DYNAMIC_DISPATCH picks the best one
// the machine supports. Only the kernel (GemmPanel) is per target; the
// threading lives in the HWY_ONCE part, so no OpenMP region is outlined
// inside target-specific code.
//
// Blocked and packed as GotoBLAS does. The depth is walked in chunks: the
// rows of a chunk, read once and in order, are copied by all the threads,
// tile by tile, depth-major and zero-padded, into the panels of every
// product; then each thread accumulates its blocks of C (the same blocks from
// chunk to chunk, so they stay in its caches) from the packed panels, with a
// register-tiled inner loop (kGemmTileRows rows x two vectors of columns)
// that reads both contiguously. A and B, the histograms of a batch, are
// read from memory once per product.

#include <algorithm>
#include <cstddef>

#include "gemm.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/gemm.cpp"
#include "hwy/foreach_target.h"  // must precede highway.h

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace cucount {
namespace cpu {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Columns of C in the register tile: two vectors.
size_t GemmTileCols() {
    const hn::ScalableTag<double> tag;
    return 2 * hn::Lanes(tag);
}

// c (leading dimension ldc; rows x cols, at most ntile_rows x ntile_cols
// tiles) += the products of the packed tiles of A (ntile_rows, kGemmTileRows
// values per depth) and of B (ntile_cols, GemmTileCols() values per depth),
// ndepth deep.
void GemmPanel(const double* packed_a, const double* packed_b, size_t ndepth, size_t ntile_rows, size_t ntile_cols,
               size_t rows, size_t cols, double* c, size_t ldc) {
    const hn::ScalableTag<double> tag;
    const size_t lanes = hn::Lanes(tag);
    const size_t tile_cols = 2 * lanes;
    // A tile across an edge of C goes through this one, and only its entries inside C are added.
    HWY_ALIGN double edge[kGemmTileRows * 2 * HWY_MAX_LANES_D(decltype(tag))];

    for (size_t jtile = 0; jtile < ntile_cols; jtile++) {
        const double* tile_b = packed_b + jtile * tile_cols * ndepth;
        for (size_t itile = 0; itile < ntile_rows; itile++) {
            const double* tile_a = packed_a + itile * kGemmTileRows * ndepth;
            auto sum00 = hn::Zero(tag), sum01 = hn::Zero(tag), sum10 = hn::Zero(tag), sum11 = hn::Zero(tag);
            auto sum20 = hn::Zero(tag), sum21 = hn::Zero(tag), sum30 = hn::Zero(tag), sum31 = hn::Zero(tag);
            auto sum40 = hn::Zero(tag), sum41 = hn::Zero(tag), sum50 = hn::Zero(tag), sum51 = hn::Zero(tag);
            for (size_t idepth = 0; idepth < ndepth; idepth++) {
                const auto b_vector0 = hn::Load(tag, tile_b + idepth * tile_cols);
                const auto b_vector1 = hn::Load(tag, tile_b + idepth * tile_cols + lanes);
                const double* a_values = tile_a + idepth * kGemmTileRows;
                auto a_value = hn::Set(tag, a_values[0]);
                sum00 = hn::MulAdd(a_value, b_vector0, sum00); sum01 = hn::MulAdd(a_value, b_vector1, sum01);
                a_value = hn::Set(tag, a_values[1]);
                sum10 = hn::MulAdd(a_value, b_vector0, sum10); sum11 = hn::MulAdd(a_value, b_vector1, sum11);
                a_value = hn::Set(tag, a_values[2]);
                sum20 = hn::MulAdd(a_value, b_vector0, sum20); sum21 = hn::MulAdd(a_value, b_vector1, sum21);
                a_value = hn::Set(tag, a_values[3]);
                sum30 = hn::MulAdd(a_value, b_vector0, sum30); sum31 = hn::MulAdd(a_value, b_vector1, sum31);
                a_value = hn::Set(tag, a_values[4]);
                sum40 = hn::MulAdd(a_value, b_vector0, sum40); sum41 = hn::MulAdd(a_value, b_vector1, sum41);
                a_value = hn::Set(tag, a_values[5]);
                sum50 = hn::MulAdd(a_value, b_vector0, sum50); sum51 = hn::MulAdd(a_value, b_vector1, sum51);
            }
            const size_t first_row = itile * kGemmTileRows, first_col = jtile * tile_cols;
            const bool inside = (first_row + kGemmTileRows <= rows) && (first_col + tile_cols <= cols);
            double* out = inside ? c + first_row * ldc + first_col : edge;
            const size_t out_ld = inside ? ldc : tile_cols;
            if (!inside) std::fill(edge, edge + kGemmTileRows * tile_cols, 0.);
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum00), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum01), tag, out + lanes);
            out += out_ld;
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum10), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum11), tag, out + lanes);
            out += out_ld;
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum20), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum21), tag, out + lanes);
            out += out_ld;
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum30), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum31), tag, out + lanes);
            out += out_ld;
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum40), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum41), tag, out + lanes);
            out += out_ld;
            hn::StoreU(hn::Add(hn::LoadU(tag, out), sum50), tag, out);
            hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum51), tag, out + lanes);
            if (!inside) {
                const size_t count_rows = std::min(kGemmTileRows, rows - first_row), count_cols = std::min(tile_cols, cols - first_col);
                for (size_t row = 0; row < count_rows; row++)
                    for (size_t col = 0; col < count_cols; col++) c[(first_row + row) * ldc + first_col + col] += edge[row * tile_cols + col];
            }
        }
    }
}

// Copies the rows [depth_begin, depth_end) of a depth chunk (depth0, ndepth
// deep) into the tiles of every panel, each tile depth-major. The tiles of A
// are kGemmTileRows wide, those of B two vectors.
void GemmPack(const GemmPanelSource* panels, size_t npanels, size_t depth0, size_t depth_begin, size_t depth_end, size_t ndepth,
              double* packed) {
    const hn::ScalableTag<double> tag;
    const size_t lanes = hn::Lanes(tag);
    for (size_t idepth = depth_begin; idepth < depth_end; idepth++) {
        for (size_t ipanel = 0; ipanel < npanels; ipanel++) {
            const GemmPanelSource& panel = panels[ipanel];
            const double* source = panel.source + (depth0 + idepth) * panel.ld;
            double* tiles = packed + panel.offset + idepth * panel.width;
            const size_t nfull = panel.count / panel.width, tile_stride = panel.width * ndepth;
            if (panel.width == kGemmTileRows) {
                for (size_t itile = 0; itile < nfull; itile++) {
                    const double* from = source + itile * kGemmTileRows;
                    double* to = tiles + itile * tile_stride;
                    for (size_t irow = 0; irow < kGemmTileRows; irow++) to[irow] = from[irow];
                }
            }
            else {
                for (size_t itile = 0; itile < nfull; itile++) {
                    const double* from = source + itile * panel.width;
                    double* to = tiles + itile * tile_stride;
                    for (size_t icol = 0; icol < panel.width; icol += lanes) hn::Store(hn::LoadU(tag, from + icol), tag, to + icol);
                }
            }
            if (nfull * panel.width < panel.count) {
                double* to = tiles + nfull * tile_stride;
                const size_t remainder = panel.count - nfull * panel.width;
                for (size_t icol = 0; icol < panel.width; icol++) to[icol] = (icol < remainder) ? source[nfull * panel.width + icol] : 0.;
            }
        }
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

#include <vector>

#include "hwy/aligned_allocator.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace cucount {
namespace cpu {

HWY_EXPORT(GemmTileCols);
HWY_EXPORT(GemmPanel);
HWY_EXPORT(GemmPack);

void gemm_tn_accumulate(const GemmProblem* problems, size_t nproblems, size_t depth, int nthreads, GemmWorkspace& workspace) {
    if (depth == 0 || nproblems == 0) return;
    nthreads = std::max(nthreads, 1);
    const size_t tile_cols = HWY_DYNAMIC_DISPATCH(GemmTileCols)();
    // A block of C, one task: block_tile_rows x block_tile_cols tiles.
    const size_t block_tile_rows = 8, block_tile_cols = 16;
    const size_t depth_chunk = 256;

    // The panels to pack: the columns of A or B that a product reads, each
    // panel once however many products read it, cut in tiles of width
    // columns, and where its tiles start for a chunk depth_chunk deep.
    std::vector<GemmPanelSource> panels;
    size_t packed_size = 0;
    const auto panel_index = [&](const double* source, size_t ld, size_t count, size_t width) {
        for (size_t ipanel = 0; ipanel < panels.size(); ipanel++) {
            const GemmPanelSource& panel = panels[ipanel];
            if (panel.source == source && panel.ld == ld && panel.count == count && panel.width == width) return ipanel;
        }
        panels.push_back({source, ld, count, width, packed_size});
        packed_size += (count + width - 1) / width * width * depth_chunk;
        return panels.size() - 1;
    };
    std::vector<size_t> panel_a(nproblems), panel_b(nproblems);
    for (size_t iproblem = 0; iproblem < nproblems; iproblem++) {
        const GemmProblem& problem = problems[iproblem];
        panel_a[iproblem] = panel_index(problem.a, problem.lda, problem.rows, kGemmTileRows);
        panel_b[iproblem] = panel_index(problem.b, problem.ldb, problem.cols, tile_cols);
    }

    // The blocks of C, column panel by column panel, so that the threads
    // given neighbouring blocks share the tiles of B.
    struct Block {
        size_t problem, tile_row0, ntile_rows, tile_col0, ntile_cols;
    };
    std::vector<Block> blocks;
    for (size_t iproblem = 0; iproblem < nproblems; iproblem++) {
        const GemmProblem& problem = problems[iproblem];
        const size_t ntile_rows = (problem.rows + kGemmTileRows - 1) / kGemmTileRows;
        const size_t ntile_cols = (problem.cols + tile_cols - 1) / tile_cols;
        for (size_t tile_col0 = 0; tile_col0 < ntile_cols; tile_col0 += block_tile_cols) {
            const size_t nblock_tile_cols = std::min(block_tile_cols, ntile_cols - tile_col0);
            for (size_t tile_row0 = 0; tile_row0 < ntile_rows; tile_row0 += block_tile_rows) {
                if (problem.upper && tile_row0 * kGemmTileRows >= std::min(problem.cols, (tile_col0 + nblock_tile_cols) * tile_cols)) continue;
                blocks.push_back({iproblem, tile_row0, std::min(block_tile_rows, ntile_rows - tile_row0), tile_col0, nblock_tile_cols});
            }
        }
    }
    if (blocks.empty()) return;

    if (workspace.size < packed_size) {
        workspace.packed = hwy::AllocateAligned<double>(packed_size);
        workspace.size = packed_size;
    }
    double* packed = workspace.packed.get();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    for (size_t depth0 = 0; depth0 < depth; depth0 += depth_chunk) {
        const size_t ndepth = std::min(depth_chunk, depth - depth0);

        // The rows of the chunk shared out among the threads, each copied
        // into the tiles of every panel (the tiles of one chunk are ndepth deep).
#ifdef _OPENMP
        const size_t nparts = static_cast<size_t>(omp_get_num_threads()), part = static_cast<size_t>(omp_get_thread_num());
#else
        const size_t nparts = 1, part = 0;
#endif
        const size_t part_depth = (ndepth + nparts - 1) / nparts;
        const size_t depth_begin = std::min(ndepth, part * part_depth), depth_end = std::min(ndepth, depth_begin + part_depth);
        if (depth_begin < depth_end)
            HWY_DYNAMIC_DISPATCH(GemmPack)(panels.data(), panels.size(), depth0, depth_begin, depth_end, ndepth, packed);
#ifdef _OPENMP
#pragma omp barrier
#endif

        // The blocks of C, each to the same thread at every chunk.
#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
        for (long iblock = 0; iblock < static_cast<long>(blocks.size()); iblock++) {
            const Block& block = blocks[static_cast<size_t>(iblock)];
            const GemmProblem& problem = problems[block.problem];
            const size_t row0 = block.tile_row0 * kGemmTileRows, col0 = block.tile_col0 * tile_cols;
            HWY_DYNAMIC_DISPATCH(GemmPanel)(packed + panels[panel_a[block.problem]].offset + block.tile_row0 * kGemmTileRows * ndepth,
                                            packed + panels[panel_b[block.problem]].offset + block.tile_col0 * tile_cols * ndepth,
                                            ndepth, block.ntile_rows, block.ntile_cols,
                                            std::min(block.ntile_rows * kGemmTileRows, problem.rows - row0),
                                            std::min(block.ntile_cols * tile_cols, problem.cols - col0),
                                            problem.c + row0 * problem.ldc + col0, problem.ldc);
        }
    }
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
