#ifndef _CUCOUNT_COMMON_
#define _CUCOUNT_COMMON_

#include <stdlib.h>
#include <stdexcept>
#include <string>
#include <vector>
// CUCOUNT_NO_CUDA: CUDA-free consumers (the CPU backend, the cucount_attrs
// extension, the logger) use only the type definitions and declarations
// below; the CUDA helper macros are harmless as long as they are never
// expanded there.
#ifndef CUCOUNT_NO_CUDA
#include <cuda.h>
#endif

// The floating-point type of positions, weights and counts.
typedef double FLOAT;

#ifdef __CUDACC__
// For the CUDA sources only, so that no CPU translation unit, the SIMD
// kernels least of all, sees macros with such common names.
#define MAX(a, b) (((a) > (b)) ? (a) : (b))
#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#endif

#define NDIM 3
#define MAX_NMESH 3  // 3-pt correlation function at maximum
#define MAX_NBIN 3  // maximum number of binning dimensions
#define MAX_POLE 8
#define DTORAD 0.017453292519943295 // x deg = x*DTORAD rad
// The highest multipole of a leg of a triplet count, and the number of
// multipoles (or azimuthal orders) up to it.
#define ELLMAX 7
#define MMAX_SIZE (ELLMAX + 1)


// Logging levels
typedef enum {LOG_LEVEL_DEBUG, LOG_LEVEL_INFO, LOG_LEVEL_WARN, LOG_LEVEL_ERROR} LogLevel;

// Declare the global logging level as extern
extern LogLevel global_log_level;

void log_message(LogLevel level, const char *format, ...);

typedef enum {MESH_NONE, MESH_CARTESIAN, MESH_ANGULAR} MESH_TYPE;
typedef enum {VAR_NONE, VAR_S, VAR_MU, VAR_RP, VAR_PI, VAR_THETA, VAR_POLE, VAR_K} VAR_TYPE;
typedef enum {LOS_NONE, LOS_FIRSTPOINT, LOS_ENDPOINT, LOS_MIDPOINT, LOS_X, LOS_Y, LOS_Z} LOS_TYPE;
typedef enum {SPLIT_NONE, SPLIT_JACKKNIFE} SPLIT_TYPE;
typedef enum {BIN_CUSTOM, BIN_LIN, BIN_LOG} BIN_TYPE;

// How the CPU count2 kernel writes its histogram back; the CUDA backend has no
// counterpart, as this is a CPU tuning knob, not part of what a request asks
// for. Scalar adds the pairs in range one by one, through the pair buffer;
// BinMajor accumulates a per-lane replicated histogram, flushed once per
// primary cell.
enum class ScatterKind { Scalar, BinMajor };


#define atomicAddSizet(address, val)                            \
    (sizeof(size_t) == 4 ?                                      \
        atomicAdd((unsigned int*)(address), (unsigned int)(val)) \
      : atomicAdd((unsigned long long*)(address), (unsigned long long)(val)))


// Throws std::runtime_error for a CUDA call that fails, so that the count
// raises in Python, or returns an FFI error, instead of ending the process.
// The error is cleared first, so that the next CUDA call does not see it.
#define CUDA_CHECK(call)                                                                        \
    do {                                                                                        \
        cudaError_t err = call;                                                                 \
        if (err != cudaSuccess) {                                                               \
            cudaGetLastError();                                                                 \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +           \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(err)); \
        }                                                                                       \
    } while (0)

#define CONFIGURE_KERNEL_LAUNCH(kernel, nblocks_var, nthreads_var, buffer) \
    do { \
        cudaOccupancyMaxPotentialBlockSize(&(nblocks_var), &(nthreads_var), kernel, 0, 0); \
        if (buffer->nblocks) {nblocks_var = MIN(buffer->nblocks, nblocks_var); nthreads_var = MIN(buffer->nthreads_per_block, nthreads_var);}; \
        log_message(LOG_LEVEL_DEBUG, "Configured kernel with %d blocks and %d threads per block.\n", (nblocks_var), (nthreads_var)); \
    } while (0)


typedef struct {
    // To check/modify when adding new weighting scheme
    size_t start_split, size_split, start_spin, size_spin, start_individual_weight, size_individual_weight, start_bitwise_weight, size_bitwise_weight,
    start_negative_weight, size_negative_weight, size;
} IndexValue;


#define MAX_NWEIGHT 4

// The particles of one catalogue in the cells of a mesh, on either backend
// (set_mesh of cuda/src/mesh.cu and cpu/include/mesh.h): those of cell icell
// are cumnparticles[icell] to cumnparticles[icell + 1], each with its
// position, its position on the unit sphere and index_value.size values.
typedef struct {
    size_t size;  // cells
    size_t total_nparticles;
    size_t *cumnparticles;  // size + 1 offsets
    FLOAT *spositions;
    FLOAT *positions;
    FLOAT *values;  // split labels, spin components, individual, bitwise and negative weights, in this order
    IndexValue index_value;
} Mesh;


// Particles
typedef struct {
    size_t size;
    FLOAT *spositions;  // positions on the sphere
    FLOAT *positions;
    FLOAT *values;  // split labels, spin components, individual, bitwise and negative weights, in this order
    IndexValue index_value;
} Particles; // Particles


typedef struct {
    VAR_TYPE var[MAX_NBIN];
    LOS_TYPE los[MAX_NBIN];
    BIN_TYPE bin[MAX_NBIN];
    FLOAT min[MAX_NBIN], max[MAX_NBIN], step[MAX_NBIN];
    FLOAT *array[MAX_NBIN];
    size_t shape[MAX_NBIN], asize[MAX_NBIN];
    size_t size;
    size_t ndim;  // binning dimensionality (e.g. 1D or 2D)
} BinAttrs;


typedef struct {
    VAR_TYPE var[MAX_NBIN];
    FLOAT min[MAX_NBIN], max[MAX_NBIN];
    FLOAT smin[MAX_NBIN], smax[MAX_NBIN];
    size_t ndim;
} SelectionAttrs;


typedef struct {
    SPLIT_TYPE mode;
    size_t nsplits;
    size_t size;
} SplitAttrs;


typedef struct {
    size_t meshsize[NDIM];
    FLOAT boxsize[NDIM];
    FLOAT boxcenter[NDIM];
    FLOAT smax;
    MESH_TYPE type;
    bool periodic;
} MeshAttrs;


typedef struct {
    FLOAT default_value;
    FLOAT nrealizations;
    int noffset;
    size_t p_nbits;
    FLOAT *p_correction_nbits;
} BitwiseWeight;


typedef struct {
    FLOAT *sep[MAX_NBIN];        // points if !sep_is_edges; edges if sep_is_edges
    bool sep_is_edges[MAX_NBIN]; // false: length shape[i]; true: length shape[i] + 1
    BIN_TYPE bin[MAX_NBIN];
    FLOAT *weight;
    size_t shape[MAX_NBIN];      // interpolation: nsep; binned: nbins
    size_t size;
    size_t ndim;
} AngularWeight;


// To check/modify when adding new weighting scheme
typedef struct {
    size_t spin[MAX_NMESH];
    BitwiseWeight bitwise;
    AngularWeight angular;
} WeightAttrs;


// Where the device memory of a count comes from. A buffer with a size (the
// JAX FFI handlers, whose scratch buffer XLA owns, sized by the
// *_scratch_size functions) hands out consecutive slices of it and takes none
// back. A buffer without one (the numpy bindings) takes each allocation from
// cudaMalloc, and frees those still held when it goes out of scope, as when a
// count throws.
struct DeviceMemoryBuffer {
    void* ptr = nullptr;
    size_t size = 0;
    size_t offset = 0;
    // The largest kernel launch, 0 for no limit.
    size_t nblocks = 0;
    size_t nthreads_per_block = 0;
    // Without a size: the cudaMalloc allocations not freed yet.
    std::vector<void*> allocations;

    DeviceMemoryBuffer() = default;
    DeviceMemoryBuffer(void* ptr, size_t size, size_t nblocks, size_t nthreads_per_block)
        : ptr(ptr), size(size), nblocks(nblocks), nthreads_per_block(nthreads_per_block) {}
    DeviceMemoryBuffer(const DeviceMemoryBuffer&) = delete;
    DeviceMemoryBuffer& operator=(const DeviceMemoryBuffer&) = delete;
    ~DeviceMemoryBuffer();
};


// Inline (rather than defined in a CUDA-linked TU) so the CUDA-free
// extensions can build Particles too.
inline IndexValue get_index_value(int size_split, int size_spin, int size_individual_weight, int size_bitwise_weight, int size_negative_weight) {
    // To check/modify when adding new weighting scheme
    IndexValue index_value = {0};  // sets everything to 0
    if (size_split) {
        index_value.start_split = index_value.size;
        index_value.size_split = size_split;
        index_value.size += size_split;
    }
    if (size_spin) {
        index_value.start_spin = index_value.size;
        index_value.size_spin = size_spin;
        index_value.size += size_spin;
    }
    if (size_individual_weight) {
        index_value.start_individual_weight = index_value.size;
        index_value.size_individual_weight = size_individual_weight;
        index_value.size += size_individual_weight;
    }
    if (size_bitwise_weight) {
        index_value.start_bitwise_weight = index_value.size;
        index_value.size_bitwise_weight = size_bitwise_weight;
        index_value.size += size_bitwise_weight;
    }
    if (size_negative_weight) {
        index_value.start_negative_weight = index_value.size;
        index_value.size_negative_weight = size_negative_weight;
        index_value.size += size_negative_weight;
    }
    return index_value;
}

void* my_device_malloc(size_t nbytes, DeviceMemoryBuffer* buffer);

void my_device_free(void* ptr, DeviceMemoryBuffer* buffer);

Particles copy_particles_to_device(const Particles &particles, DeviceMemoryBuffer *buffer);

void free_device_particles(Particles *particles, DeviceMemoryBuffer *buffer);

void copy_bin_attrs_to_device(BinAttrs *device_battrs, const BinAttrs *host_battrs, DeviceMemoryBuffer *buffer);

void free_device_bin_attrs(BinAttrs *device_battrs, DeviceMemoryBuffer *buffer);

void copy_weight_attrs_to_device(WeightAttrs *device_attrs, const WeightAttrs *host_attrs, DeviceMemoryBuffer *buffer);

void free_device_weight_attrs(WeightAttrs *device_attrs, DeviceMemoryBuffer *buffer);

// The device memory (bytes) copy_bin_attrs_to_device and copy_weight_attrs_to_device take from a buffer.
size_t bin_attrs_scratch_size(const BinAttrs &battrs);

size_t weight_attrs_scratch_size(const WeightAttrs &wattrs);


#endif //_CUCOUNT_COMMON_