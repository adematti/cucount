// The matrix products of count3 and countn: those of the histograms of a batch
// of primaries, one row per primary, summed over them (cuda/src/gemm.cu).

#pragma once

#include <vector>

#include "device.h"


namespace cucount {
namespace cuda {

// The columns of a matrix that enter a product: nruns runs of size consecutive
// ones, run_stride apart, for each component, component_stride apart.
struct GemmColumns {
    size_t offset, size, nruns = 1, run_stride = 0, component_stride = 0;
};


// One product, row-major from c_offset: entry (row, col) is the sum over the
// primaries, and over ncomponents components, of the products of the column row
// of a and the column col of b. Of a symmetric product, only the entries on and
// above the diagonal are certain to be computed.
struct GemmProduct {
    GemmColumns a, b;
    size_t ncomponents = 1, c_offset = 0;
    bool symmetric = false;
};


// The tile of a product that a block computes: its first row and column,
// c_offset that of its first entry, c_stride the number of columns of the product. The kernel
// computes tile_rows x tile_cols entries, the first rows x cols of which are in the product.
struct GemmTile {
    GemmColumns a, b;
    size_t row, col, c_offset, c_stride;
    unsigned int rows, cols, ncomponents, tile_rows, tile_cols;
};


// The products cut in tiles, on the host and on the device.
struct Gemm {
    std::vector<GemmTile> tiles_host;
    GemmTile *tiles = nullptr;
};


// The tiles of the products. Nothing on the device yet.
Gemm make_gemm(const std::vector<GemmProduct> &products);

// The device memory (bytes) set_gemm takes from a buffer.
size_t gemm_scratch_size(const Gemm &gemm);

void set_gemm(Gemm *gemm, DeviceMemoryBuffer *buffer, cudaStream_t stream);

void free_gemm(Gemm *gemm, DeviceMemoryBuffer *buffer);

// Adds the products of the matrices a and b, of nrows primaries and ncols_a and ncols_b columns, to out.
void add_gemm(const Gemm &gemm, const FLOAT *a, size_t ncols_a, const FLOAT *b, size_t ncols_b, size_t nrows, FLOAT *out, cudaStream_t stream);

}  // namespace cuda
}  // namespace cucount
