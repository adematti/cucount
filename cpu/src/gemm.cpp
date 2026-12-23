// Accumulated matrix products C += A^T B: see cpu/include/gemm.h.
//
// Multi-ISA translation unit, as count2.cpp: foreach_target.h re-includes
// this file once per SIMD target, and HWY_DYNAMIC_DISPATCH picks the best one
// the machine supports. Only the kernel (GemmBlock) is per target; the
// threading lives in the HWY_ONCE part, so no OpenMP region is outlined
// inside target-specific code.
//
// Blocked and packed as GotoBLAS does: a block of C (block_rows x block_cols)
// is accumulated over chunks of the depth, each chunk of A and B first copied
// tile by tile, depth-major and zero-padded, so that the register-tiled inner
// loop (kGemmTileRows rows x two vectors of columns) reads both contiguously.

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

// block (row-major, leading dimension block_ld, sized to whole tiles) +=
// A[depth_begin:depth_end, row0:row0 + nrows]^T B[depth_begin:depth_end, col0:col0 + ncols].
// packed_a holds block_rows x depth_chunk values, packed_b block_cols x depth_chunk.
void GemmBlock(const GemmProblem& problem, size_t row0, size_t nrows, size_t col0, size_t ncols,
               size_t depth_begin, size_t depth_end, size_t depth_chunk, double* packed_a, double* packed_b,
               double* block, size_t block_ld) {
    const hn::ScalableTag<double> tag;
    const size_t lanes = hn::Lanes(tag);
    const size_t tile_cols = 2 * lanes;
    const size_t ntile_rows = (nrows + kGemmTileRows - 1) / kGemmTileRows;
    const size_t ntile_cols = (ncols + tile_cols - 1) / tile_cols;

    for (size_t depth0 = depth_begin; depth0 < depth_end; depth0 += depth_chunk) {
        const size_t ndepth = std::min(depth_chunk, depth_end - depth0);

        for (size_t itile = 0; itile < ntile_rows; itile++) {
            double* packed = packed_a + itile * kGemmTileRows * ndepth;
            const size_t first = itile * kGemmTileRows, count = std::min(kGemmTileRows, nrows - first);
            for (size_t idepth = 0; idepth < ndepth; idepth++) {
                const double* source = problem.a + (depth0 + idepth) * problem.lda + row0 + first;
                size_t irow = 0;
                for (; irow < count; irow++) packed[idepth * kGemmTileRows + irow] = source[irow];
                for (; irow < kGemmTileRows; irow++) packed[idepth * kGemmTileRows + irow] = 0.;
            }
        }
        for (size_t jtile = 0; jtile < ntile_cols; jtile++) {
            double* packed = packed_b + jtile * tile_cols * ndepth;
            const size_t first = jtile * tile_cols, count = std::min(tile_cols, ncols - first);
            for (size_t idepth = 0; idepth < ndepth; idepth++) {
                const double* source = problem.b + (depth0 + idepth) * problem.ldb + col0 + first;
                size_t icol = 0;
                for (; icol < count; icol++) packed[idepth * tile_cols + icol] = source[icol];
                for (; icol < tile_cols; icol++) packed[idepth * tile_cols + icol] = 0.;
            }
        }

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
                double* out = block + itile * kGemmTileRows * block_ld + jtile * tile_cols;
                hn::StoreU(hn::Add(hn::LoadU(tag, out), sum00), tag, out);
                hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum01), tag, out + lanes);
                out += block_ld;
                hn::StoreU(hn::Add(hn::LoadU(tag, out), sum10), tag, out);
                hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum11), tag, out + lanes);
                out += block_ld;
                hn::StoreU(hn::Add(hn::LoadU(tag, out), sum20), tag, out);
                hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum21), tag, out + lanes);
                out += block_ld;
                hn::StoreU(hn::Add(hn::LoadU(tag, out), sum30), tag, out);
                hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum31), tag, out + lanes);
                out += block_ld;
                hn::StoreU(hn::Add(hn::LoadU(tag, out), sum40), tag, out);
                hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum41), tag, out + lanes);
                out += block_ld;
                hn::StoreU(hn::Add(hn::LoadU(tag, out), sum50), tag, out);
                hn::StoreU(hn::Add(hn::LoadU(tag, out + lanes), sum51), tag, out + lanes);
            }
        }
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace cpu
}  // namespace cucount
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

#include <memory>
#include <mutex>
#include <vector>

#include "hwy/aligned_allocator.h"

namespace cucount {
namespace cpu {

HWY_EXPORT(GemmTileCols);
HWY_EXPORT(GemmBlock);

void GemmTnAccumulate(const GemmProblem* problems, size_t nproblems, size_t depth, int nthreads) {
    if (depth == 0) return;
    nthreads = std::max(nthreads, 1);
    const size_t tile_cols = HWY_DYNAMIC_DISPATCH(GemmTileCols)();
    const size_t block_rows = 8 * kGemmTileRows;
    const size_t block_cols = 16 * tile_cols;
    const size_t depth_chunk = 256;

    struct Block {
        size_t problem, row0, nrows, col0, ncols;
    };
    std::vector<Block> blocks;
    for (size_t iproblem = 0; iproblem < nproblems; iproblem++) {
        const GemmProblem& problem = problems[iproblem];
        for (size_t row0 = 0; row0 < problem.rows; row0 += block_rows)
            for (size_t col0 = 0; col0 < problem.cols; col0 += block_cols) {
                const size_t ncols = std::min(block_cols, problem.cols - col0);
                if (problem.upper && row0 >= col0 + ncols) continue;
                blocks.push_back({iproblem, row0, std::min(block_rows, problem.rows - row0), col0, ncols});
            }
    }
    if (blocks.empty()) return;

    // Enough tasks for every thread: with few blocks, the depth is split too
    // (each part at least four chunks deep), the parts of a block adding up
    // under its lock.
    size_t nparts = (4 * static_cast<size_t>(nthreads) + blocks.size() - 1) / blocks.size();
    nparts = std::max<size_t>(1, std::min(nparts, depth / (4 * depth_chunk)));
    const size_t part_depth = (depth + nparts - 1) / nparts;
    const long ntasks = static_cast<long>(blocks.size() * nparts);
    std::unique_ptr<std::mutex[]> locks(new std::mutex[blocks.size()]);

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
#endif
    {
        auto packed_a = hwy::AllocateAligned<double>(block_rows * depth_chunk);
        auto packed_b = hwy::AllocateAligned<double>(block_cols * depth_chunk);
        auto local = hwy::AllocateAligned<double>(block_rows * block_cols);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (long itask = 0; itask < ntasks; itask++) {
            const size_t iblock = static_cast<size_t>(itask) / nparts;
            const Block& block = blocks[iblock];
            const size_t depth_begin = (static_cast<size_t>(itask) % nparts) * part_depth;
            const size_t depth_end = std::min(depth, depth_begin + part_depth);
            if (depth_begin >= depth_end) continue;
            const GemmProblem& problem = problems[block.problem];
            std::fill(local.get(), local.get() + block_rows * block_cols, 0.);
            HWY_DYNAMIC_DISPATCH(GemmBlock)(problem, block.row0, block.nrows, block.col0, block.ncols, depth_begin, depth_end,
                                            depth_chunk, packed_a.get(), packed_b.get(), local.get(), block_cols);
            std::lock_guard<std::mutex> guard(locks[iblock]);
            for (size_t row = 0; row < block.nrows; row++) {
                double* out = problem.c + (block.row0 + row) * problem.ldc + block.col0;
                const double* source = local.get() + row * block_cols;
                for (size_t col = 0; col < block.ncols; col++) out[col] += source[col];
            }
        }
    }
}

}  // namespace cpu
}  // namespace cucount

#endif  // HWY_ONCE
