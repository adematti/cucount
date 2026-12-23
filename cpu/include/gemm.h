// Accumulated matrix products C += A^T B on the CPU, for the factorized
// triplet counts (count3.cpp): A and B are the histograms of the same batch of
// primaries (one row per primary), C the products of the two legs.
#pragma once

#include <cstddef>

namespace cucount {
namespace cpu {

// Rows of C in the kernel's register tile (its columns are two SIMD vectors).
constexpr size_t kGemmTileRows = 6;

// One product: C (rows x cols, row-major, leading dimension ldc) +=
// A^T B, with A (depth x rows, leading dimension lda) and B (depth x cols,
// leading dimension ldb) both row-major; depth is the GemmTnAccumulate argument.
// With upper (a symmetric product), the blocks of C below its diagonal are
// left out, and only the entries on and above it are certain to be accumulated.
struct GemmProblem {
    size_t rows = 0, cols = 0;
    const double* a = nullptr;
    size_t lda = 0;
    const double* b = nullptr;
    size_t ldb = 0;
    double* c = nullptr;
    size_t ldc = 0;
    bool upper = false;
};

// Accumulates every product, the threads sharing the blocks of all of them
// (and splitting the depth when there are few blocks).
void GemmTnAccumulate(const GemmProblem* problems, size_t nproblems, size_t depth, int nthreads);

}  // namespace cpu
}  // namespace cucount
