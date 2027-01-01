#include "gemm.h"

#include <algorithm>

namespace cucount {
namespace cuda {

/*
 * gemm.cu
 *
 * The FP64 matrix products of count3 and countn (cuda/include/gemm.h), in
 * tiles: a block computes one tile, for one part of the batch of primaries.
 */


// The tiles have GEMM_ROWS[i] rows by GEMM_COLS[j] columns, so that few of the
// products they compute are past the edges of a matrix. They are
// computed by GEMM_THREADS threads, GEMM_DEPTH components of primaries at a time,
// or more for the smaller ones, which fit in the same shared memory: the less often the
// threads wait for the next ones.
// The batch is cut in parts of at least GEMM_MIN_PART primaries, until there are
// GEMM_MIN_BLOCKS blocks, a few times what runs at once on a GPU.
constexpr size_t GEMM_ROWS[] = {16, 32, 64}, GEMM_COLS[] = {8, 16, 32, 64};
constexpr int GEMM_MAX_TILE = 64;
constexpr int GEMM_DEPTH = 16;
constexpr int GEMM_THREADS = 256;
// Registers for GEMM_KERNEL_BLOCKS blocks per multiprocessor: 64 per thread (left free, the compiler
// takes twice as many, and half as many blocks run).
constexpr int GEMM_KERNEL_BLOCKS = 4;
constexpr size_t GEMM_MIN_BLOCKS = 4096;
constexpr size_t GEMM_MIN_PART = 64;


// What a thread copies of a matrix to the tile of SIZE columns in shared memory,
// DEPTH components of primaries after the others, zero past the edges.
template <int SIZE, int DEPTH>
struct GemmLoader {
    static constexpr int NLOADS = (DEPTH * SIZE + GEMM_THREADS - 1) / GEMM_THREADS;
    const FLOAT *entries[NLOADS];
    unsigned int components[NLOADS];
    unsigned int ncomponents, step_component;
    size_t step, step_primary;

    // The columns are those of the matrix, of ncols columns, from the first of the tile.
    __device__ __forceinline__ GemmLoader(const FLOAT *matrix, size_t ncols, const GemmColumns &columns, size_t first, unsigned int ncomponents)
        : ncomponents(ncomponents), step_component(DEPTH % ncomponents),
          step((DEPTH / ncomponents) * ncols + step_component * columns.component_stride), step_primary(ncols - ncomponents * columns.component_stride)
    {
        #pragma unroll
        for (int iload = 0; iload < NLOADS; iload++) {
            const unsigned int index = threadIdx.x + iload * GEMM_THREADS, idepth = index / SIZE;
            const size_t column = first + index % SIZE;
            components[iload] = idepth % ncomponents;
            entries[iload] = matrix + (idepth / ncomponents) * ncols + components[iload] * columns.component_stride
                + columns.offset + (column / columns.size) * columns.run_stride + column % columns.size;
        }
    }

    // Copies those from depth0, and moves on to the next ones.
    __device__ __forceinline__ void load(FLOAT *tile, unsigned int depth0, unsigned int depth, unsigned int size)
    {
        #pragma unroll
        for (int iload = 0; iload < NLOADS; iload++) {
            const unsigned int index = threadIdx.x + iload * GEMM_THREADS;
            if (index >= DEPTH * SIZE) break;
            tile[index] = (depth0 + index / SIZE < depth && index % SIZE < size) ? *entries[iload] : static_cast<FLOAT>(0.);
            entries[iload] += step;
            components[iload] += step_component;
            if (components[iload] >= ncomponents) {
                components[iload] -= ncomponents;
                entries[iload] += step_primary;
            }
        }
    }
};


// Adds the products of a tile of ROWS by COLS, over the nrows primaries of the matrices a and b, to out.
template <int ROWS, int COLS>
__device__ __forceinline__ void add_tile(
    const GemmTile &tile,
    const FLOAT *a,
    size_t ncols_a,
    const FLOAT *b,
    size_t ncols_b,
    unsigned int nrows,
    FLOAT *out,
    FLOAT *a_tile,
    FLOAT *b_tile)
{
    constexpr int DEPTH = GEMM_DEPTH * GEMM_MAX_TILE / (ROWS > COLS ? ROWS : COLS);
    GemmLoader<ROWS, DEPTH> a_loader(a, ncols_a, tile.a, tile.row, tile.ncomponents);
    GemmLoader<COLS, DEPTH> b_loader(b, ncols_b, tile.b, tile.col, tile.ncomponents);
    // The components of the primaries, one after the other.
    const unsigned int depth = nrows * tile.ncomponents;

    // Each thread sums the products of rows thread_row + THREAD_ROWS i and
    // columns thread_col + THREAD_COLS j of the tile.
    constexpr int THREAD_COLS = (COLS < 16) ? COLS : 16, THREAD_ROWS = GEMM_THREADS / THREAD_COLS;
    constexpr int NROWS = ROWS / THREAD_ROWS, NCOLS = COLS / THREAD_COLS;
    const int thread_col = threadIdx.x % THREAD_COLS, thread_row = threadIdx.x / THREAD_COLS;
    FLOAT sums[NROWS][NCOLS];
    #pragma unroll
    for (int irow = 0; irow < NROWS; irow++) {
        #pragma unroll
        for (int icol = 0; icol < NCOLS; icol++) sums[irow][icol] = static_cast<FLOAT>(0.);
    }

    for (unsigned int depth0 = 0; depth0 < depth; depth0 += DEPTH) {
        a_loader.load(a_tile, depth0, depth, tile.rows);
        b_loader.load(b_tile, depth0, depth, tile.cols);
        __syncthreads();
        #pragma unroll
        for (int idepth = 0; idepth < DEPTH; idepth++) {
            FLOAT a_values[NROWS], b_values[NCOLS];
            #pragma unroll
            for (int irow = 0; irow < NROWS; irow++) a_values[irow] = a_tile[idepth * ROWS + thread_row + THREAD_ROWS * irow];
            #pragma unroll
            for (int icol = 0; icol < NCOLS; icol++) b_values[icol] = b_tile[idepth * COLS + thread_col + THREAD_COLS * icol];
            #pragma unroll
            for (int irow = 0; irow < NROWS; irow++) {
                #pragma unroll
                for (int icol = 0; icol < NCOLS; icol++) sums[irow][icol] = fma(a_values[irow], b_values[icol], sums[irow][icol]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int irow = 0; irow < NROWS; irow++) {
        const unsigned int row = thread_row + THREAD_ROWS * irow;
        if (row >= tile.rows) break;
        #pragma unroll
        for (int icol = 0; icol < NCOLS; icol++) {
            const unsigned int col = thread_col + THREAD_COLS * icol;
            if (col < tile.cols) atomicAdd(&out[tile.c_offset + row * tile.c_stride + col], sums[irow][icol]);
        }
    }
}


// Block (tile, part): adds the products of its tile over the primaries
// [part * nrows_part, (part + 1) * nrows_part) of the batch. The tiles of every shape run
// together, as those of a single one may be too few for the GPU.
__global__ void __launch_bounds__(GEMM_THREADS, GEMM_KERNEL_BLOCKS) gemm_kernel(
    const GemmTile *tiles,
    const FLOAT *a,
    size_t ncols_a,
    const FLOAT *b,
    size_t ncols_b,
    size_t nrows,
    size_t nrows_part,
    FLOAT *out)
{
    __shared__ FLOAT a_tile[GEMM_DEPTH * GEMM_MAX_TILE], b_tile[GEMM_DEPTH * GEMM_MAX_TILE];
    const GemmTile tile = tiles[blockIdx.x];
    const size_t begin = static_cast<size_t>(blockIdx.y) * nrows_part;
    const unsigned int nrows_block = static_cast<unsigned int>(min(nrows, begin + nrows_part) - begin);
    a += begin * ncols_a;
    b += begin * ncols_b;
    // With 8 columns, the threads take 32 rows at least
    switch (100 * tile.tile_rows + tile.tile_cols) {
        case 1608:
        case 3208: add_tile<32, 8>(tile, a, ncols_a, b, ncols_b, nrows_block, out, a_tile, b_tile); break;
        case 6408: add_tile<64, 8>(tile, a, ncols_a, b, ncols_b, nrows_block, out, a_tile, b_tile); break;
        case 1616: add_tile<16, 16>(tile, a, ncols_a, b, ncols_b, nrows_block, out, a_tile, b_tile); break;
        case 3216: add_tile<32, 16>(tile, a, ncols_a, b, ncols_b, nrows_block, out, a_tile, b_tile); break;
        case 6416: add_tile<64, 16>(tile, a, ncols_a, b, ncols_b, nrows_block, out, a_tile, b_tile); break;
        case 1632: add_tile<16, 32>(tile, a, ncols_a, b, ncols_b, nrows_block, out, a_tile, b_tile); break;
        case 3232: add_tile<32, 32>(tile, a, ncols_a, b, ncols_b, nrows_block, out, a_tile, b_tile); break;
        case 6432: add_tile<64, 32>(tile, a, ncols_a, b, ncols_b, nrows_block, out, a_tile, b_tile); break;
        case 1664: add_tile<16, 64>(tile, a, ncols_a, b, ncols_b, nrows_block, out, a_tile, b_tile); break;
        case 3264: add_tile<32, 64>(tile, a, ncols_a, b, ncols_b, nrows_block, out, a_tile, b_tile); break;
        case 6464: add_tile<64, 64>(tile, a, ncols_a, b, ncols_b, nrows_block, out, a_tile, b_tile); break;
    }
}


// The size of the next tile, of the left rows or columns: the
// smallest that holds them if at most a quarter of it is empty, or the largest that they fill.
template <size_t NSIZES>
static size_t get_tile_size(size_t left, const size_t (&sizes)[NSIZES])
{
    size_t isize = 0;
    while (isize + 1 < NSIZES && sizes[isize] < left) isize++;
    while (isize > 0 && 4 * left < 3 * sizes[isize]) isize--;
    return sizes[isize];
}


Gemm make_gemm(const std::vector<GemmProduct> &products)
{
    Gemm gemm;
    for (const GemmProduct &product : products) {
        const size_t product_rows = product.a.size * product.a.nruns, product_cols = product.b.size * product.b.nruns;
        for (size_t row = 0; row < product_rows;) {
            const size_t tile_rows = get_tile_size(product_rows - row, GEMM_ROWS), rows = std::min(product_rows - row, tile_rows);
            for (size_t col = 0; col < product_cols;) {
                const size_t tile_cols = get_tile_size(product_cols - col, GEMM_COLS), cols = std::min(product_cols - col, tile_cols);
                // Left out if it is below the diagonal
                if (!product.symmetric || col + cols > row)
                    gemm.tiles_host.push_back({
                        product.a, product.b, row, col, product.c_offset + row * product_cols + col, product_cols,
                        static_cast<unsigned int>(rows), static_cast<unsigned int>(cols), static_cast<unsigned int>(product.ncomponents),
                        static_cast<unsigned int>(tile_rows), static_cast<unsigned int>(tile_cols)});
                col += cols;
            }
            row += rows;
        }
    }
    // The longest first, so that the GPU is busy until the end
    std::stable_sort(gemm.tiles_host.begin(), gemm.tiles_host.end(), [](const GemmTile &tile1, const GemmTile &tile2) {
        return tile1.ncomponents * (tile1.tile_rows * tile1.tile_cols + 1024) > tile2.ncomponents * (tile2.tile_rows * tile2.tile_cols + 1024);
    });
    return gemm;
}


size_t gemm_scratch_size(const Gemm &gemm) { return gemm.tiles_host.size() * sizeof(GemmTile); }


void set_gemm(Gemm *gemm, DeviceMemoryBuffer *buffer, cudaStream_t stream)
{
    gemm->tiles = static_cast<GemmTile *>(my_device_malloc(gemm_scratch_size(*gemm), buffer));
    CUDA_CHECK(cudaMemcpyAsync(gemm->tiles, gemm->tiles_host.data(), gemm_scratch_size(*gemm), cudaMemcpyHostToDevice, stream));
}


void free_gemm(Gemm *gemm, DeviceMemoryBuffer *buffer)
{
    my_device_free(gemm->tiles, buffer);
    gemm->tiles = nullptr;
}


void add_gemm(const Gemm &gemm, const FLOAT *a, size_t ncols_a, const FLOAT *b, size_t ncols_b, size_t nrows, FLOAT *out, cudaStream_t stream)
{
    const size_t ntiles = gemm.tiles_host.size();
    if (ntiles == 0 || nrows == 0) return;
    const size_t nparts_max = std::min((GEMM_MIN_BLOCKS + ntiles - 1) / ntiles, std::max<size_t>(nrows / GEMM_MIN_PART, 1));
    const size_t nrows_part = (nrows + nparts_max - 1) / nparts_max, nparts = (nrows + nrows_part - 1) / nrows_part;
    const dim3 grid(static_cast<unsigned int>(ntiles), static_cast<unsigned int>(nparts));
    gemm_kernel<<<grid, GEMM_THREADS, 0, stream>>>(gemm.tiles, a, ncols_a, b, ncols_b, nrows, nrows_part, out);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda
}  // namespace cucount
