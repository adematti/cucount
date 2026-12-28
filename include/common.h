#pragma once

#include <stdlib.h>

// The floating-point type of positions, weights and counts.
using FLOAT = double;


constexpr int NDIM = 3;
constexpr int MAX_NMESH = 3;  // 3-pt correlation function at maximum
constexpr int MAX_NBIN = 3;  // maximum number of binning dimensions
constexpr int MAX_POLE = 8;
constexpr double DTORAD = 0.017453292519943295;  // x deg = x*DTORAD rad
// The highest multipole of a leg of a triplet count, and the number of
// multipoles (or azimuthal orders) up to it.
constexpr int ELLMAX = 7;
constexpr int MMAX_SIZE = ELLMAX + 1;


// Logging levels
enum LogLevel {LOG_LEVEL_DEBUG, LOG_LEVEL_INFO, LOG_LEVEL_WARN, LOG_LEVEL_ERROR};

// Declare the global logging level as extern
extern LogLevel global_log_level;

void log_message(LogLevel level, const char *format, ...);

enum MESH_TYPE {MESH_NONE, MESH_CARTESIAN, MESH_ANGULAR};
enum VAR_TYPE {VAR_NONE, VAR_S, VAR_MU, VAR_RP, VAR_PI, VAR_THETA, VAR_POLE, VAR_K};
enum LOS_TYPE {LOS_NONE, LOS_FIRSTPOINT, LOS_ENDPOINT, LOS_MIDPOINT, LOS_X, LOS_Y, LOS_Z};
enum SPLIT_TYPE {SPLIT_NONE, SPLIT_JACKKNIFE, SPLIT_MATRIX};
enum BIN_TYPE {BIN_CUSTOM, BIN_LIN, BIN_LOG};

// How the CPU count2 kernel writes its histogram back; the CUDA backend has no
// counterpart, as this is a CPU tuning knob, not part of what a request asks
// for. Scalar adds the pairs in range one by one, through the pair buffer;
// BinMajor accumulates a per-lane replicated histogram, flushed once per
// primary cell.
enum class ScatterKind { Scalar, BinMajor };


struct IndexValue {
    // To check/modify when adding new weighting scheme
    size_t start_split, size_split, start_spin, size_spin, start_individual_weight, size_individual_weight, start_bitwise_weight, size_bitwise_weight,
    start_negative_weight, size_negative_weight, size;
};


constexpr int MAX_NWEIGHT = 4;

// The particles of one catalogue in the cells of a mesh, on either backend
// (set_mesh of cuda/src/mesh.cu and cpu/include/mesh.h): those of cell icell
// are cumnparticles[icell] to cumnparticles[icell + 1], each with its
// position, its position on the unit sphere and index_value.size values.
struct Mesh {
    size_t size;  // cells
    size_t total_nparticles;
    size_t *cumnparticles;  // size + 1 offsets
    FLOAT *spositions;
    FLOAT *positions;
    FLOAT *values;  // split labels, spin components, individual, bitwise and negative weights, in this order
    IndexValue index_value;
};


// Particles
struct Particles {
    size_t size;
    FLOAT *spositions;  // positions on the sphere
    FLOAT *positions;
    FLOAT *values;  // split labels, spin components, individual, bitwise and negative weights, in this order
    IndexValue index_value;
};


struct BinAttrs {
    VAR_TYPE var[MAX_NBIN];
    LOS_TYPE los[MAX_NBIN];
    BIN_TYPE bin[MAX_NBIN];
    FLOAT min[MAX_NBIN], max[MAX_NBIN], step[MAX_NBIN];
    FLOAT *array[MAX_NBIN];
    size_t shape[MAX_NBIN], asize[MAX_NBIN];
    size_t size;
    size_t ndim;  // binning dimensionality (e.g. 1D or 2D)
};


struct SelectionAttrs {
    VAR_TYPE var[MAX_NBIN];
    FLOAT min[MAX_NBIN], max[MAX_NBIN];
    FLOAT smin[MAX_NBIN], smax[MAX_NBIN];
    size_t ndim;
};


struct SplitAttrs {
    SPLIT_TYPE mode;
    size_t nsplits;
    size_t size;
};


struct MeshAttrs {
    size_t meshsize[NDIM];
    FLOAT boxsize[NDIM];
    FLOAT boxcenter[NDIM];
    FLOAT smax;
    MESH_TYPE type;
    bool periodic;
};


struct BitwiseWeight {
    FLOAT default_value;
    FLOAT nrealizations;
    int noffset;
    size_t p_nbits;
    FLOAT *p_correction_nbits;
};


struct AngularWeight {
    FLOAT *sep[MAX_NBIN];        // points if !sep_is_edges; edges if sep_is_edges
    bool sep_is_edges[MAX_NBIN]; // false: length shape[i]; true: length shape[i] + 1
    BIN_TYPE bin[MAX_NBIN];
    FLOAT *weight;
    size_t shape[MAX_NBIN];      // interpolation: nsep; binned: nbins
    size_t size;
    size_t ndim;
};


// To check/modify when adding new weighting scheme
struct WeightAttrs {
    size_t spin[MAX_NMESH];
    BitwiseWeight bitwise;
    AngularWeight angular;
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
