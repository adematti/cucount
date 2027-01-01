#pragma once

// The Python-facing attribute classes (BinAttrs, SelectionAttrs, WeightAttrs,
// MeshAttrs, SplitAttrs, Particles) and their helpers, in host C++ over the
// types of common.h. Every extension compiles them (cucountlib.attrs, .cpu,
// .cuda, .ffi_cpu and .ffi_cuda) and registers them module_local; instances still cast across modules
// through pybind's foreign module_local loading.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>  // std::vector conversions in the attrs properties

#include "common.h"
#include "args.h"
#include "binning.h"

namespace py = pybind11;


// Set the global logging level from a string
inline void setup_logging(const std::string& level_str) {
    std::string level = level_str;
    std::transform(level.begin(), level.end(), level.begin(), ::tolower);
    if (level == "debug") {
        global_log_level = LOG_LEVEL_DEBUG;
    } else if (level == "info") {
        global_log_level = LOG_LEVEL_INFO;
    } else if (level == "warn" || level == "warning") {
        global_log_level = LOG_LEVEL_WARN;
    } else if (level == "error") {
        global_log_level = LOG_LEVEL_ERROR;
    } else {
        throw std::invalid_argument("Unknown log level: " + level_str);
    }
}


inline VAR_TYPE string_to_var_type(const std::string& var_name) {
    if (var_name == "") return VAR_NONE;
    if (var_name == "s") return VAR_S;
    if (var_name == "mu") return VAR_MU;
    if (var_name == "rp") return VAR_RP;
    if (var_name == "pi") return VAR_PI;
    if (var_name == "theta") return VAR_THETA;
    if (var_name == "pole") return VAR_POLE;
    if (var_name == "k") return VAR_K;
    throw std::invalid_argument("Invalid VAR_TYPE string: " + var_name);
}


// inverse mapping for VAR_TYPE -> string
inline std::string var_type_to_string(VAR_TYPE var_type) {
    switch (var_type) {
        case VAR_NONE: return "";
        case VAR_S: return "s";
        case VAR_MU: return "mu";
        case VAR_RP: return "rp";
        case VAR_PI: return "pi";
        case VAR_THETA: return "theta";
        case VAR_POLE: return "pole";
        case VAR_K: return "k";
        default: return "";
    }
}


inline LOS_TYPE string_to_los_type(const std::string& los_name) {
    if (los_name == "") return LOS_NONE;
    if (los_name == "firstpoint") return LOS_FIRSTPOINT;
    if (los_name == "endpoint") return LOS_ENDPOINT;
    if (los_name == "midpoint") return LOS_MIDPOINT;
    if (los_name == "x") return LOS_X;
    if (los_name == "y") return LOS_Y;
    if (los_name == "z") return LOS_Z;
    throw std::invalid_argument("Invalid LOS_TYPE string: " + los_name);
}


// inverse mapping for LOS_TYPE -> string
inline std::string los_type_to_string(LOS_TYPE los_type) {
    switch (los_type) {
        case LOS_NONE: return "";
        case LOS_FIRSTPOINT: return "firstpoint";
        case LOS_ENDPOINT: return "endpoint";
        case LOS_MIDPOINT: return "midpoint";
        case LOS_X: return "x";
        case LOS_Y: return "y";
        case LOS_Z: return "z";
        default: return "";
    }
}



// Helper function to reorder a vector based on sorted indices
template <typename T>
void reorder(std::vector<T>& vec, const std::vector<size_t>& indices) {
    std::vector<T> temp(vec.size());
    for (size_t i = 0; i < indices.size(); i++) {
        temp[i] = vec[indices[i]];
    }
    vec = std::move(temp);
}



struct BinAttrs_py {
    std::vector<FLOAT> min, max, step;
    std::vector<VAR_TYPE> var;
    std::vector<LOS_TYPE> los;
    std::vector<BIN_TYPE> bin;
    std::vector<py::array_t<FLOAT>> array; // The edges of each variable (the values for pole and k)

    // Constructor that takes a Python dictionary
    BinAttrs_py(const py::kwargs& kwargs) {
        for (auto item : kwargs) {
            // Extract the variable name and range tuple
            std::string var_name = py::cast<std::string>(item.first);
            // Parse the values
            VAR_TYPE v = string_to_var_type(var_name);
            var.push_back(v);
            bool los_required = ((v == VAR_MU) || (v == VAR_RP) || (v == VAR_PI) || (v == VAR_POLE));

            // The edges min + i * step up to max, computed rather than accumulated, so that rounding drops no edge.
            auto push_linear_edges = [&](FLOAT edge_min, FLOAT edge_max, FLOAT edge_step) {
                if (!(edge_step > 0.) || edge_max < edge_min)
                    throw std::invalid_argument("Invalid (min, max, step) for key: " + var_name + ", expected step > 0 and max >= min");
                const size_t nedges = static_cast<size_t>(std::floor((edge_max - edge_min) / edge_step + 1e-9)) + 1;
                std::vector<FLOAT> edges(nedges);
                for (size_t iedge = 0; iedge < nedges; iedge++) edges[iedge] = edge_min + iedge * edge_step;
                min.push_back(edge_min);
                max.push_back(edge_max);
                step.push_back(edge_step);
                array.push_back(py::array_t<FLOAT>(edges.size(), edges.data()));
                bin.push_back(BIN_LIN);
            };

            // Handle different types of values
            if ((py::isinstance<py::array>(item.second)) && (!los_required)) {
                // Case: {key: numpy array}
                auto edges = py::cast<py::array_t<FLOAT>>(item.second);
                min.push_back(edges.at(0));
                max.push_back(edges.at(edges.size() - 1));
                step.push_back((max.back() - min.back()) / (edges.size() - 1));
                los.push_back(LOS_NONE);
                array.push_back(py::array_t<FLOAT>(edges.attr("copy")()));
                bin.push_back(BIN_CUSTOM);
            } else if (py::isinstance<py::tuple>(item.second)) {
                auto tuple = py::cast<py::tuple>(item.second);
                if ((tuple.size() == 3) && (!los_required)) {
                    // Case: {key: (FLOAT, FLOAT, FLOAT)}
                    push_linear_edges(py::cast<FLOAT>(tuple[0]), py::cast<FLOAT>(tuple[1]), py::cast<FLOAT>(tuple[2]));
                    los.push_back(LOS_NONE);
                }
                else if ((tuple.size() == 4) && (los_required)) {
                    // Case: {key: (FLOAT, FLOAT, FLOAT, string)}
                    push_linear_edges(py::cast<FLOAT>(tuple[0]), py::cast<FLOAT>(tuple[1]), py::cast<FLOAT>(tuple[2]));
                    los.push_back(string_to_los_type(py::cast<std::string>(tuple[3])));
                } else if ((tuple.size() == 2) && (los_required)) {
                    // Case: {key: (numpy array, string)}
                    auto edges = py::cast<py::array_t<FLOAT>>(tuple[0]);
                    min.push_back(edges.at(0));
                    max.push_back(edges.at(edges.size() - 1));
                    FLOAT diff = max.back() - min.back();
                    if (diff == 0.) step.push_back(2.); // in case ells = [0] or (0, 0, 1)
                    else step.push_back((max.back() - min.back()) / (edges.size() - 1));
                    los.push_back(string_to_los_type(py::cast<std::string>(tuple[1])));
                    array.push_back(py::array_t<FLOAT>(edges.attr("copy")()));
                    bin.push_back(BIN_CUSTOM);
                } else {
                    throw std::invalid_argument("Invalid tuple format for key: " + var_name);
                }
            } else {
                throw std::invalid_argument("Invalid value type (expected tuple or array) for key: " + var_name);
            }
            if (step.back() == 0.) throw std::invalid_argument("Invalid step = 0. for key: " + var_name);
        }

        // Ensure LOS consistency for all variables that require it:
        bool los_seen = false;
        LOS_TYPE common_los = LOS_NONE;
        for (size_t i = 0; i < var.size(); ++i) {
            if (los[i] != LOS_NONE) {
                if (!los_seen) {
                    common_los = los[i];
                    los_seen = true;
                } else if (los[i] != common_los) {
                    throw std::invalid_argument("All LOS specifications must be the same for variables that require LOS");
                }
            }
        }

        // Sort variables to ensure VAR_POLE is last
        std::vector<size_t> indices(var.size());
        size_t current_index = 0;
        for (size_t i = 0; i < var.size(); i++) {
            if (var[i] == VAR_POLE) {
                indices[var.size() - 1] = i;
            }
            else if (var[i] == VAR_K) {
                if (var.size() < 2) throw std::invalid_argument("k must be always used with pole");
                indices[var.size() - 2] = i;
            }
            else {
                indices[current_index] = i;
                current_index += 1;
            }
        }
        // Reorder all attributes based on the sorted indices
        reorder(var, indices);
        reorder(min, indices);
        reorder(max, indices);
        reorder(step, indices);
        reorder(los, indices);
        reorder(bin, indices);
        reorder(array, indices);
    }

    // Method to get the number of bins for each variable
    std::vector<size_t> shape() const {
        std::vector<size_t> sizes;
        for (size_t i = 0; i < var.size(); i++) {
            size_t nbins = array[i].shape(0) - 1;
            if (var[i] == VAR_K) nbins += 1;  // k-values, not edges
            if (var[i] == VAR_POLE) nbins += 1;  // poles, not edges
            sizes.push_back(nbins);
        }
        return sizes;
    }

    // Method to get the number of bins for each variable
    size_t size() const {
        auto sizes = shape();
        size_t size = 1;
        for (size_t i = 0; i < var.size(); i++) size *= sizes[i];
        return size;
    }

    size_t ndim() const {
        return var.size();
    }

    // Return list of variable names in the same order as `var`
    std::vector<std::string> varnames() const {
        std::vector<std::string> out;
        out.reserve(var.size());
        for (auto var_type : var) out.push_back(var_type_to_string(var_type));
        return out;
    }

    // Return list of los names in the same order as `los`
    std::vector<std::string> losnames() const {
        std::vector<std::string> out;
        out.reserve(los.size());
        for (auto los_type : los) out.push_back(los_type_to_string(los_type));
        return out;
    }

    BinAttrs data() {
        BinAttrs battrs;
        // Zeroed first: padding and unused slots are then zeros, so equal attrs have equal bytes (ffi_request.h).
        std::memset(&battrs, 0, sizeof(battrs));
        auto sizes = shape();
        battrs.ndim = ndim();
        battrs.size = size();
        for (size_t i = 0; i < battrs.ndim; i++) {
            battrs.var[i] = var[i];
            battrs.min[i] = min[i];
            battrs.max[i] = max[i];
            battrs.los[i] = los[i];
            battrs.shape[i] = sizes[i];
            battrs.asize[i] = array[i].shape(0);
            battrs.array[i] = array[i].mutable_data();
            battrs.step[i] = step[i];
            battrs.bin[i] = BIN_CUSTOM;
            if (is_linear(battrs.array[i], battrs.asize[i], step[i])) {
                battrs.bin[i] = BIN_LIN;
            } else if ((sizes[i] > 1000) && (battrs.array[i][0] > static_cast<FLOAT>(0.)) && is_log(battrs.array[i], battrs.asize[i])) {
                battrs.bin[i] = BIN_LOG;
            }
        }
        return battrs;
    }
};


// Expose the SelectionAttrs struct to Python
struct SelectionAttrs_py {
    std::vector<FLOAT> min, max;
    std::vector<VAR_TYPE> var;

    // Default constructor
    SelectionAttrs_py() {}

    // Constructor that takes a Python dictionary
    SelectionAttrs_py(const py::kwargs& kwargs) {
        for (auto item : kwargs) {
            // Extract the variable name and range tuple
            std::string var_name = py::cast<std::string>(item.first);
            auto range_tuple = py::cast<std::tuple<FLOAT, FLOAT>>(item.second);

            // Parse the values
            var.push_back(string_to_var_type(var_name));
            min.push_back(std::get<0>(range_tuple));
            max.push_back(std::get<1>(range_tuple));
        }
        // Only theta and s selections are implemented.
        for (size_t i = 0; i < var.size(); ++i) {
            if (var[i] != VAR_THETA && var[i] != VAR_S) {
                throw std::invalid_argument(
                    "SelectionAttrs currently only implemented for 'theta' or 's'"
                );
            }
        }
    }

    size_t ndim() const {
        return var.size();
    }

    // Return list of variable names in the same order as `var`
    std::vector<std::string> varnames() const {
        std::vector<std::string> out;
        out.reserve(var.size());
        for (auto var_type : var) out.push_back(var_type_to_string(var_type));
        return out;
    }

    SelectionAttrs data() const {
        SelectionAttrs sattrs;
        std::memset(&sattrs, 0, sizeof(sattrs));
        sattrs.ndim = ndim();

        for (size_t i = 0; i < sattrs.ndim; i++) {
            sattrs.var[i] = var[i];
            sattrs.min[i] = min[i];
            sattrs.max[i] = max[i];
            sattrs.smin[i] = min[i];
            sattrs.smax[i] = max[i];

            // Handle special case for VAR_THETA
            if (var[i] == VAR_THETA) {
                sattrs.smin[i] = cos(max[i] * DTORAD);
                sattrs.smax[i] = cos(min[i] * DTORAD);
                if (min[i] <= 0.) sattrs.smax[i] = 2.;  // margin for numerical approximation
            }

        }
        return sattrs;
    }
};


// Expose the WeightAttrs struct to Python

struct WeightAttrs_py {
    std::vector<size_t> spin;

    // Bitwise
    FLOAT bitwise_default_value = 0.0;
    FLOAT bitwise_nrealizations = 0.0;
    int bitwise_noffset = 0;
    py::array_t<FLOAT> bitwise_p_correction_nbits;

    // Angular
    std::vector<py::array_t<FLOAT>> angular_sep;
    std::vector<bool> angular_sep_is_edges;
    py::array_t<FLOAT> angular_weight;

    WeightAttrs_py() {}

    WeightAttrs_py(const py::kwargs& kwargs) {
        for (auto item : kwargs) {
            std::string var_name = py::cast<std::string>(item.first);

            if (var_name == "spin") {
                if (!py::isinstance<py::iterable>(item.second)) {
                    throw std::invalid_argument("Invalid type for 'spin' (expected iterable)");
                }
                for (auto order : py::cast<py::iterable>(item.second)) {
                    spin.push_back(py::cast<size_t>(order));
                }
            }

            else if (var_name == "angular") {
                if (!py::isinstance<py::dict>(item.second)) {
                    throw std::invalid_argument("Invalid type for 'angular' (expected dict)");
                }

                py::dict angular = py::cast<py::dict>(item.second);

                const bool has_sep = angular.contains("sep");
                const bool has_edges = angular.contains("edges");
                const bool has_weight = angular.contains("weight");

                if (!has_weight) {
                    throw std::invalid_argument("'angular' dict must contain key 'weight'");
                }
                if (has_sep == has_edges) {
                    throw std::invalid_argument(
                        "'angular' dict must contain exactly one of 'sep' or 'edges'");
                }

                angular_weight = py::array_t<FLOAT>(angular["weight"].attr("copy")());

                if (!angular_weight.size()) {
                    throw std::invalid_argument(
                        "'angular.weight' must be provided and non-empty");
                }

                py::buffer_info weight_info = angular_weight.request();
                if (weight_info.ndim < 1 || weight_info.ndim > MAX_NBIN) {
                    throw std::invalid_argument(
                        "'angular.weight' must have ndim between 1 and MAX_NBIN");
                }

                py::object sep_obj = has_sep ? angular["sep"] : angular["edges"];
                const bool sep_is_edges = has_edges;

                if (!py::isinstance<py::iterable>(sep_obj)) {
                    throw std::invalid_argument(
                        has_sep
                            ? "'angular.sep' must be an iterable of 1D arrays"
                            : "'angular.edges' must be an iterable of 1D arrays");
                }

                for (auto obj : py::cast<py::iterable>(sep_obj)) {
                    auto sep = py::array_t<FLOAT>(
                        py::cast<py::object>(obj).attr("copy")()
                    );

                    if (sep.ndim() != 1) {
                        throw std::invalid_argument(
                            has_sep
                                ? "Each entry of 'angular.sep' must be a 1D array"
                                : "Each entry of 'angular.edges' must be a 1D array");
                    }

                    angular_sep.push_back(std::move(sep));
                    angular_sep_is_edges.push_back(sep_is_edges);
                }

                if (static_cast<ssize_t>(angular_sep.size()) != weight_info.ndim) {
                    throw std::invalid_argument(
                        has_sep
                            ? "'angular.sep' must contain one 1D array per weight dimension"
                            : "'angular.edges' must contain one 1D array per weight dimension");
                }

                for (ssize_t i = 0; i < weight_info.ndim; i++) {
                    const ssize_t expected =
                        sep_is_edges ? weight_info.shape[i] + 1 : weight_info.shape[i];

                    if (static_cast<ssize_t>(angular_sep[i].size()) != expected) {
                        throw std::invalid_argument(
                            sep_is_edges
                                ? "Each 'angular.edges[i]' must have length weight.shape(i) + 1"
                                : "Each 'angular.sep[i]' must have length weight.shape(i)");
                    }
                }
            }

            else if (var_name == "bitwise") {
                if (!py::isinstance<py::dict>(item.second)) {
                    throw std::invalid_argument(
                        "'bitwise' must be provided as a dict with keys "
                        "'default_value', 'nrealizations', 'noffset', "
                        "'p_correction_nbits'");
                }

                py::dict bitwise = py::cast<py::dict>(item.second);

                if (bitwise.contains("default_value")) {
                    bitwise_default_value = py::cast<FLOAT>(bitwise["default_value"]);
                }
                if (bitwise.contains("nrealizations")) {
                    bitwise_nrealizations = py::cast<FLOAT>(bitwise["nrealizations"]);
                }
                if (bitwise.contains("noffset")) {
                    bitwise_noffset = py::cast<int>(bitwise["noffset"]);
                }
                if (bitwise.contains("p_correction_nbits")) {
                    auto p_correction = py::cast<py::array_t<FLOAT>>(
                        bitwise["p_correction_nbits"]
                    );

                    if (p_correction.ndim() != 2) {
                        throw std::invalid_argument(
                            "'p_correction_nbits' must be a 2D array");
                    }
                    if (p_correction.shape(0) != p_correction.shape(1)) {
                        throw std::invalid_argument(
                            "'p_correction_nbits' must be a square array");
                    }

                    bitwise_p_correction_nbits =
                        py::array_t<FLOAT>(p_correction.attr("copy")());
                }
            }

            else {
                throw std::invalid_argument(
                    "Invalid argument '" + var_name + "' for WeightAttrs");
            }
        }
    }

    WeightAttrs data() {
        WeightAttrs wattrs;
        std::memset(&wattrs, 0, sizeof(wattrs));

        for (size_t i = 0; i < MAX_NMESH; i++) {
            wattrs.spin[i] = i < spin.size() ? spin[i] : 0;
        }

        // Angular weights. An axis is linear or logarithmic only if all its edges (or points) are.
        if (angular_weight.size()) {
            py::buffer_info weight_info = angular_weight.request();

            wattrs.angular.ndim = static_cast<size_t>(weight_info.ndim);
            wattrs.angular.size = static_cast<size_t>(angular_weight.size());
            wattrs.angular.weight = angular_weight.mutable_data();

            for (ssize_t i = 0; i < weight_info.ndim; i++) {
                wattrs.angular.sep[i] = angular_sep[i].mutable_data();
                wattrs.angular.sep_is_edges[i] = angular_sep_is_edges[i];
                wattrs.angular.shape[i] = static_cast<size_t>(weight_info.shape[i]);

                const FLOAT *sep = wattrs.angular.sep[i];
                const size_t shape = wattrs.angular.shape[i];
                const size_t nbins = wattrs.angular.sep_is_edges[i] ? shape : shape - 1;

                if (sep && nbins >= 1) {
                    if (is_linear(sep, nbins + 1, sep[1] - sep[0])) {
                        wattrs.angular.bin[i] = BIN_LIN;
                    } else if ((nbins > 1000) && (sep[0] > static_cast<FLOAT>(0.)) && is_log(sep, nbins + 1)) {
                        wattrs.angular.bin[i] = BIN_LOG;
                    }
                }
            }
        }

        // Bitwise
        wattrs.bitwise.default_value = bitwise_default_value;
        wattrs.bitwise.nrealizations = bitwise_nrealizations;
        wattrs.bitwise.noffset = bitwise_noffset;
        wattrs.bitwise.p_nbits = 0;
        wattrs.bitwise.p_correction_nbits = nullptr;

        if (bitwise_p_correction_nbits.size()) {
            wattrs.bitwise.p_nbits =
                static_cast<size_t>(bitwise_p_correction_nbits.shape(0));
            wattrs.bitwise.p_correction_nbits =
                bitwise_p_correction_nbits.mutable_data();
        }

        return wattrs;
    }
};


// Expose the MeshAttrs struct to Python
struct MeshAttrs_py {
    // use std::vector for simple, copyable storage
    std::vector<FLOAT> boxsize;    // length NDIM (optional)
    std::vector<FLOAT> boxcenter;  // length NDIM (optional)
    std::vector<size_t> meshsize;  // length NDIM (optional)

    FLOAT smax = 0.0;
    bool periodic = false;
    MESH_TYPE type = MESH_CARTESIAN;

    MeshAttrs_py() {}

    // Read named kwargs; expect array-like inputs (no scalar expansion)
    MeshAttrs_py(const py::kwargs& kwargs) {
        for (auto item : kwargs) {
            std::string key = py::cast<std::string>(item.first);
            if (key == "boxsize") {
                boxsize = py::cast<std::vector<FLOAT>>(item.second);
            } else if (key == "boxcenter") {
                boxcenter = py::cast<std::vector<FLOAT>>(item.second);
            } else if (key == "meshsize") {
                meshsize = py::cast<std::vector<size_t>>(item.second);
            } else if (key == "smax") {
                smax = py::cast<FLOAT>(item.second);
            } else if (key == "periodic") {
                periodic = py::cast<bool>(item.second);
            } else if (key == "type") {
                if (py::isinstance<py::str>(item.second)) {
                    std::string t = py::cast<std::string>(item.second);
                    std::transform(t.begin(), t.end(), t.begin(), ::tolower);
                    if (t == "angular") type = MESH_ANGULAR;
                    else if (t == "cartesian") type = MESH_CARTESIAN;
                    else throw std::invalid_argument("Invalid mesh type: " + t);
                } else {
                    type = static_cast<MESH_TYPE>(py::cast<int>(item.second));
                }
            } else {
                throw std::invalid_argument("Unknown MeshAttrs_py argument: " + key);
            }
        }
    }

    // Convert to plain C MeshAttrs. Missing entries are filled with sensible defaults.
    MeshAttrs data() const {
        MeshAttrs mattrs;
        std::memset(&mattrs, 0, sizeof(mattrs));
        for (size_t axis = 0; axis < NDIM; axis++) {
            mattrs.meshsize[axis] = (axis < meshsize.size() ? meshsize[axis] : 1);
            mattrs.boxsize[axis] = (axis < boxsize.size() ? boxsize[axis] : 0.0);
            mattrs.boxcenter[axis] = (axis < boxcenter.size() ? boxcenter[axis] : 0.0);
        }
        mattrs.type = type;
        mattrs.smax = smax;
        mattrs.periodic = periodic;
        return mattrs;
    }
};


// Helper function for SPLIT_TYPE conversion
inline SPLIT_TYPE string_to_split_type(const std::string& split_name) {
    if (split_name == "jackknife") return SPLIT_JACKKNIFE;
    if (split_name == "matrix") return SPLIT_MATRIX;
    if (split_name == "none") return SPLIT_NONE;
    throw std::invalid_argument("Invalid SPLIT_TYPE string: " + split_name);
}


// Expose the SplitAttrs struct to Python
struct SplitAttrs_py {
    SPLIT_TYPE mode;
    size_t nsplits;
    size_t size;

    // Default constructor
    SplitAttrs_py() : mode(SPLIT_NONE), nsplits(0), size(1) {}

    // Constructor from Python dictionary
    // Expected format: {"mode": "jackknife", "nsplits": 100}
    SplitAttrs_py(const py::kwargs& kwargs)
        : mode(SPLIT_NONE), nsplits(0), size(1) {

        if (kwargs.size() == 0) {
            return;
        }
        // Extract mode
        if (kwargs.contains("mode")) {
            std::string mode_str = py::cast<std::string>(kwargs["mode"]);
            mode = string_to_split_type(mode_str);
        } else {
            throw std::invalid_argument("SplitAttrs requires 'mode' argument");
        }
        // Extract nsplits
        if (kwargs.contains("nsplits")) {
            nsplits = py::cast<size_t>(kwargs["nsplits"]);
            if ((mode != SPLIT_NONE) & (nsplits < 1)) {
                throw std::invalid_argument("Number of splits must be >= 1");
            }
        } else {
            throw std::invalid_argument("SplitAttrs requires 'nsplits' argument");
        }
        // Calculate size
        if (mode == SPLIT_JACKKNIFE) {
            size = 3 * nsplits;
        }
        // One histogram per ordered pair of labels
        if (mode == SPLIT_MATRIX) {
            size = nsplits * nsplits;
        }
    }

    // Convert to plain C SplitAttrs
    SplitAttrs data() const {
        SplitAttrs spattrs;
        std::memset(&spattrs, 0, sizeof(spattrs));
        spattrs.mode = mode;
        spattrs.nsplits = nsplits;
        spattrs.size = size;
        return spattrs;
    }

};


// The close pair of count3close from its Python tuple, (1, 2), (1, 3) or
// (2, 3) in either order, as the code 12, 13 or 23.
inline int close_pair_code(py::tuple close_pair) {
    const char* message = "count3close: close_pair must be (1, 2), (1, 3) or (2, 3)";
    if (close_pair.size() != 2) throw std::invalid_argument(message);
    int first = py::cast<int>(close_pair[0]), second = py::cast<int>(close_pair[1]);
    if (first > second) std::swap(first, second);
    const int code = 10 * first + second;
    if (code != 12 && code != 13 && code != 23) throw std::invalid_argument(message);
    return code;
}

// The attrs of a triplet count from those of Python: count3close's, or
// count3's, which have no (2, 3) axis, selection or veto (null). The attrs
// point into the edges of battrs23, which must outlive them. Its padding is
// zeroed, since the FFI request encodes the attrs byte for byte.
inline Count3Attrs get_count3_attrs(MeshAttrs_py& mattrs1, MeshAttrs_py& mattrs2, MeshAttrs_py& mattrs3,
                                    BinAttrs_py& battrs12, BinAttrs_py& battrs13, BinAttrs_py* battrs23,
                                    WeightAttrs_py& wattrs,
                                    const SelectionAttrs_py& sattrs12, const SelectionAttrs_py& sattrs13,
                                    const SelectionAttrs_py* sattrs23, const SelectionAttrs_py& veto12,
                                    const SelectionAttrs_py& veto13, const SelectionAttrs_py* veto23,
                                    const bool nearer, const std::vector<std::array<int, 3>>& ells,
                                    const bool symmetric) {
    Count3Attrs attrs{};
    attrs.mattrs1 = mattrs1.data();
    attrs.mattrs2 = mattrs2.data();
    attrs.mattrs3 = mattrs3.data();
    attrs.battrs12 = battrs12.data();
    attrs.battrs13 = battrs13.data();
    std::memset(&attrs.battrs23, 0, sizeof(BinAttrs));
    if (battrs23) attrs.battrs23 = battrs23->data();
    attrs.wattrs = wattrs.data();
    attrs.sattrs12 = sattrs12.data();
    attrs.sattrs13 = sattrs13.data();
    if (sattrs23) attrs.sattrs23 = sattrs23->data();
    attrs.veto12 = veto12.data();
    attrs.veto13 = veto13.data();
    if (veto23) attrs.veto23 = veto23->data();
    attrs.nearer = nearer;
    attrs.ells = ells;
    attrs.symmetric = symmetric;
    return attrs;
}

// The attrs of the N-point counts from those of Python, mattrs2 being the
// meshes of the catalogues of the legs. They point into the edges of battrs.
inline CountNAttrs get_countn_attrs(const int n, const MeshAttrs_py& mattrs1, const std::vector<MeshAttrs_py>& mattrs2, const std::vector<int>& catalogs,
                                    BinAttrs_py& battrs, WeightAttrs_py& wattrs, const SelectionAttrs_py& sattrs, const SelectionAttrs_py& veto,
                                    const std::string& los, const std::vector<std::vector<int>>& ells, const std::vector<std::vector<int>>& bins) {
    CountNAttrs attrs;
    attrs.n = n;
    attrs.mattrs1 = mattrs1.data();
    for (const MeshAttrs_py& mattrs : mattrs2) attrs.mattrs2.push_back(mattrs.data());
    attrs.catalogs = catalogs;
    attrs.battrs = battrs.data();
    attrs.wattrs = wattrs.data();
    attrs.sattrs = sattrs.data();
    attrs.veto = veto.data();
    attrs.los = string_to_los_type(los);
    attrs.ells = ells;
    attrs.bins = bins;
    return attrs;
}

// Expose the Particles struct to Python: the (N, 3) positions plus the
// packed values, laid out by IndexValue as split labels, spin components,
// individual weights, bitwise weights and negative weights, in this order.
// Both backends consume this identical layout.
struct Particles_py {
    py::array_t<FLOAT> positions;
    py::array_t<FLOAT> values; // The packed values, (N, index_value.size), empty without values
    IndexValue index_value;

    Particles_py(py::array_t<FLOAT> positions_, py::array_t<FLOAT> values_ = py::none(),
        const int size_split = 0, const int size_spin = 0, const int size_individual_weight = 0, const int size_bitwise_weight = 0, const int size_negative_weight = 0)
        : positions(positions_), values(py::array_t<FLOAT>()) {

        this->index_value = get_index_value(size_split, size_spin, size_individual_weight, size_bitwise_weight, size_negative_weight);

        // Ensure positions are C-contiguous
        if (!(this->positions.flags() & py::array::c_style)) this->positions = py::array_t<FLOAT>(this->positions.attr("copy")());
        if (this->positions.ndim() != 2 || this->positions.shape(1) != NDIM)
            throw std::invalid_argument("Particles_py: positions must have shape (N, " + std::to_string(NDIM) + ")");
        size_t npositions = this->positions.shape(0);

        if (this->index_value.size) {
            if (py::isinstance<py::none>(values_)) {
                throw std::invalid_argument(
                    "Particles_py: non-trivial values are indicated with size_*, but input values are empty");
            }
            auto array = py::cast<py::array_t<FLOAT>>(values_);
            if (!(array.flags() & py::array::c_style)) array = py::array_t<FLOAT>(array.attr("copy")());
            if (array.shape(0) != npositions) {
                throw std::invalid_argument(
                    "Particles_py: positions and values must have the same length, but got positions.shape(0) = " +
                    std::to_string(npositions) + " and values.shape(0) = " + std::to_string(array.shape(0))
                );
            }
            // Every consumer strides the rows by index_value.size.
            if (array.ndim() != 2 || static_cast<size_t>(array.shape(1)) != this->index_value.size) {
                throw std::invalid_argument(
                    "Particles_py: expected values with values.shape(1) = " +
                    std::to_string(this->index_value.size) + " but got values.ndim() = " + std::to_string(array.ndim())
                );
            }
            this->values = array;
        }

    }

    // Method to get the number of particles automatically
    size_t size() const {
        return positions.shape(0);
    }

    // The arrays are only read, so that those that cannot be written, such as the arrays of JAX, are accepted
    Particles data() const {
        Particles particles{};  // no values: values stays null
        particles.index_value = index_value;
        particles.size = size();
        particles.positions = const_cast<FLOAT*>(positions.data());
        particles.values = const_cast<FLOAT*>(values.data());
        return particles;
    }
};


// One registration used by every extension (cucountlib.attrs, .cpu, .cuda,
// .ffi_cpu and .ffi_cuda), so the bindings cannot drift apart.
inline void register_attrs(py::module_ &m) {
    py::class_<Particles_py>(m, "Particles", py::module_local())
    .def(py::init<py::array_t<FLOAT>, py::array_t<FLOAT>, int, int, int, int, int>(),
         py::arg("positions"),
         py::arg("values") = py::none(),
         py::arg("size_split") = 0,
         py::arg("size_spin") = 0,
         py::arg("size_individual_weight") = 0,
         py::arg("size_bitwise_weight") = 0,
         py::arg("size_negative_weight") = 0)
    .def_property_readonly("size", &Particles_py::size)
    .def_readonly("positions", &Particles_py::positions)
    .def_readonly("values", &Particles_py::values);

    py::class_<BinAttrs_py>(m, "BinAttrs", py::module_local())
        .def(py::init<py::kwargs>()) // Accept Python kwargs
        .def_property_readonly("shape", &BinAttrs_py::shape)
        .def_property_readonly("size", &BinAttrs_py::size)
        .def_property_readonly("ndim", &BinAttrs_py::ndim)
        .def_property_readonly("varnames", &BinAttrs_py::varnames, "Return list of variable names in order (e.g. ['s','mu'])")
        .def_property_readonly("losnames", &BinAttrs_py::losnames, "Return list of line-of-sight names in order")
        .def_readonly("var", &BinAttrs_py::var)
        .def_readonly("min", &BinAttrs_py::min)
        .def_readonly("max", &BinAttrs_py::max)
        .def_readonly("step", &BinAttrs_py::step) // The lambda approach is safer to avoid exposing internal mutable containers
        .def_property_readonly("array", [](const BinAttrs_py &b) -> std::vector<py::array_t<FLOAT>> {return b.array;});

    py::class_<SelectionAttrs_py>(m, "SelectionAttrs", py::module_local())
        .def(py::init<py::kwargs>()) // Accept Python kwargs
        .def_property_readonly("ndim", &SelectionAttrs_py::ndim)
        .def_property_readonly("varnames", &SelectionAttrs_py::varnames, "Return list of variable names in order (e.g. ['theta'])")
        .def_readonly("var", &SelectionAttrs_py::var)
        .def_readonly("min", &SelectionAttrs_py::min)
        .def_readonly("max", &SelectionAttrs_py::max);

    py::class_<WeightAttrs_py>(m, "WeightAttrs", py::module_local())
        .def(py::init<py::kwargs>()); // Accept Python kwargs

    py::class_<MeshAttrs_py>(m, "MeshAttrs", py::module_local())
        .def(py::init<py::kwargs>());

    py::class_<SplitAttrs_py>(m, "SplitAttrs", py::module_local())
        .def(py::init<py::kwargs>())
        .def_readonly("nsplits", &SplitAttrs_py::nsplits)
        .def_readonly("size", &SplitAttrs_py::size);

    m.def("setup_logging", &setup_logging, "Set the global logging level (debug, info, warn, error)");
}
