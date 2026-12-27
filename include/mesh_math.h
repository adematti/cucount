// The cell meshes of both backends: cell indices, the particles of a Mesh,
// the window of cells around a particle and the walk over it, and the pair
// geometry, so that the CUDA kernels and the CPU paths bucket particles into
// the same cells and visit the same candidates, in the same order.
//
// Written with the ternaries of common.h's MIN and MAX, which only the CUDA
// sources see (the compiler turns them into integer min / max instructions).
#pragma once

#include "cmath.h"

namespace cucount {
namespace meshmath {


CUCOUNT_HOST_DEVICE inline int wrap_periodic_int(int idx, int meshsize) {
    int r = idx % meshsize;
    return (r < 0) ? r + meshsize : r;
}


// A cartesian cell index along one axis: wrapped on a periodic mesh, clamped
// to the edge cells otherwise. A position outside the box is routine there:
// the default meshes of a triplet count are built from one catalogue each and
// walked from the particles of another, and wrapping would put its window on
// the far side of the box, dropping its neighbours. Clamping only brings cells
// closer together, so every neighbour within smax stays inside the window.
CUCOUNT_HOST_DEVICE inline int mesh_axis_index(int idx, int meshsize, bool periodic) {
    if (periodic) return wrap_periodic_int(idx, meshsize);
    int lower = (idx > 0) ? idx : 0;
    return (lower < meshsize - 1) ? lower : meshsize - 1;
}


// The separation along one axis, brought back to the nearest image: within
// [-boxsize / 2, boxsize / 2], half a box keeping its sign (llrint rounds
// halves to even), and exact for positions inside the box. NearestImage
// (cpu/include/count2-inl.h) is its vector form. llrint rather than rint: the
// scalar CPU code compiles for baseline x86-64, where rint becomes a sequence
// holding three more vector registers, which slows the loop over the triplets
// of count3close even on non-periodic meshes.
CUCOUNT_HOST_DEVICE inline double wrap_periodic_float(double dxyz, double boxsize) {
    return dxyz - boxsize * static_cast<double>(llrint(dxyz / boxsize));
}


CUCOUNT_HOST_DEVICE inline double wrap_angle(double phi) {
    phi = fmod(phi, 2 * M_PI);
    if (phi < 0) phi += 2 * M_PI;
    return phi;
}


// The cell of a position along one axis of a cartesian mesh.
CUCOUNT_HOST_DEVICE inline int cartesian_axis_index(const MeshAttrs &mattrs, int axis, const double *position) {
    double offset = mattrs.boxcenter[axis] - mattrs.boxsize[axis] / 2;
    int index = static_cast<int>(floor((position[axis] - offset) * mattrs.meshsize[axis] / mattrs.boxsize[axis]));
    return mesh_axis_index(index, static_cast<int>(mattrs.meshsize[axis]), mattrs.periodic);
}


// The cell of a position on a cartesian mesh, the last axis running fastest.
CUCOUNT_HOST_DEVICE inline size_t cartesian_cell_index(const MeshAttrs &mattrs, const double *position) {
    size_t index = 0;
    for (int axis = 0; axis < NDIM; axis++) index = index * mattrs.meshsize[axis] + cartesian_axis_index(mattrs, axis, position);
    return index;
}


// The cell of (cos theta, phi) on an angular mesh, meshsize[0] cells in
// cos theta by meshsize[1] in phi.
CUCOUNT_HOST_DEVICE inline size_t angular_cell_index(const MeshAttrs &mattrs, double cth, double phi) {
    int icth = (cth == 1) ? (static_cast<int>(mattrs.meshsize[0]) - 1) : static_cast<int>(0.5 * (1 + cth) * mattrs.meshsize[0]);
    int iphi = static_cast<int>(0.5 * wrap_angle(phi) / M_PI * mattrs.meshsize[1]);
    return iphi + icth * mattrs.meshsize[1];
}


// The cell of a particle; on an angular mesh, the origin goes to the pole.
CUCOUNT_HOST_DEVICE inline size_t cell_index(const MeshAttrs &mattrs, const double *position) {
    if (mattrs.type != MESH_ANGULAR) return cartesian_cell_index(mattrs, position);
    double r = sqrt(pairmath::dot3(position, position));
    double cth, phi;
    if (r == 0) {
        cth = 1.;
        phi = 0.;
    }
    else {
        double x_norm = position[0] / r, y_norm = position[1] / r;
        cth = position[2] / r;
        if (x_norm == 0 && y_norm == 0) {
            phi = 0.;
        }
        else {
            phi = atan2(y_norm, x_norm);
            if (phi < 0) phi += 2 * M_PI;
        }
    }
    return angular_cell_index(mattrs, cth, phi);
}


// The cells along one axis of a cartesian mesh (bounds[2 * axis],
// bounds[2 * axis + 1], inclusive, before any periodic wrapping) that can hold
// a neighbour within smax of a particle of cell index along that axis. A
// periodic axis that the window wraps all the way round is swept once, else
// a cell would be visited twice.
CUCOUNT_HOST_DEVICE inline void set_cartesian_axis_bounds(int axis, int index, const MeshAttrs &mattrs, int *bounds) {
    int meshsize = static_cast<int>(mattrs.meshsize[axis]);
    int delta = static_cast<int>(ceil(mattrs.smax / mattrs.boxsize[axis] * meshsize));

    bounds[2 * axis] = index - delta;
    bounds[2 * axis + 1] = index + delta;

    if (!mattrs.periodic) {
        bounds[2 * axis] = (bounds[2 * axis] > 0) ? bounds[2 * axis] : 0;
        bounds[2 * axis + 1] = (bounds[2 * axis + 1] < meshsize - 1) ? bounds[2 * axis + 1] : meshsize - 1;
    }
    else if (2 * delta + 1 >= meshsize) {
        bounds[2 * axis] = 0;
        bounds[2 * axis + 1] = meshsize - 1;
    }
}


// The cells that can hold a neighbour within smax of position, along each axis.
CUCOUNT_HOST_DEVICE inline void set_cartesian_bounds(const double *position, const MeshAttrs &mattrs, int *bounds) {
    for (int axis = 0; axis < NDIM; axis++) set_cartesian_axis_bounds(axis, cartesian_axis_index(mattrs, axis, position), mattrs, bounds);
}


// The (cos theta, phi) cells that can hold a neighbour within smax of a
// particle of the cell (icth, iphi): bounds[0..1] in cos theta, bounds[2..3]
// in phi (before wrapping). On an angular mesh, smax is cos(theta_max).
CUCOUNT_HOST_DEVICE inline void set_angular_cell_bounds(int icth, int iphi, const MeshAttrs &mattrs, int *bounds) {
    double theta = acos(-1.0 + 2.0 * (icth + 0.5) / mattrs.meshsize[0]);
    double th_hi = acos(-1.0 + 2.0 * (icth + 0.0) / mattrs.meshsize[0]);
    double th_lo = acos(-1.0 + 2.0 * (icth + 1.0) / mattrs.meshsize[0]);
    double phi_hi = 2 * M_PI * ((iphi + 1.0) / mattrs.meshsize[1]);
    double phi_lo = 2 * M_PI * ((iphi + 0.0) / mattrs.meshsize[1]);
    double theta_max = acos(mattrs.smax);

    double cth_max, cth_min;

    if (th_hi > M_PI - theta_max) {
        cth_min = -1;
        // The window may also wrap the north pole: cos(th_lo - theta_max) is even in
        // its argument and would describe a spurious southern cap instead.
        cth_max = (th_lo < theta_max) ? 1. : cos(th_lo - theta_max);
        bounds[2] = 0;
        bounds[3] = static_cast<int>(mattrs.meshsize[1]) - 1;
    }
    else if (th_lo < theta_max) {
        cth_min = (th_hi + theta_max > M_PI) ? -1. : cos(th_hi + theta_max);
        cth_max = 1;
        bounds[2] = 0;
        bounds[3] = static_cast<int>(mattrs.meshsize[1]) - 1;
    }
    else {
        double dphi;
        double calpha = cos(theta_max);
        cth_min = cos(th_hi + theta_max);
        cth_max = cos(th_lo - theta_max);

        if (theta < 0.5 * M_PI) {
            double cth_lo = cos(th_lo);
            dphi = acos(sqrt((calpha * calpha - cth_lo * cth_lo) / (1 - cth_lo * cth_lo)));
        }
        else {
            double cth_hi = cos(th_hi);
            dphi = acos(sqrt((calpha * calpha - cth_hi * cth_hi) / (1 - cth_hi * cth_hi)));
        }

        if (dphi < M_PI) {
            double phi_min = phi_lo - dphi;
            double phi_max = phi_hi + dphi;
            bounds[2] = static_cast<int>(floor(0.5 * phi_min / M_PI * mattrs.meshsize[1]));
            bounds[3] = static_cast<int>(floor(0.5 * phi_max / M_PI * mattrs.meshsize[1]));
        }
        else {
            bounds[2] = 0;
            bounds[3] = static_cast<int>(mattrs.meshsize[1]) - 1;
        }
    }

    double cth_box_min = mattrs.boxcenter[0] - mattrs.boxsize[0] / 2.;
    double cth_box_max = mattrs.boxcenter[0] + mattrs.boxsize[0] / 2.;
    cth_min = (cth_min > cth_box_min) ? cth_min : cth_box_min;
    cth_max = (cth_max < cth_box_max) ? cth_max : cth_box_max;

    bounds[0] = static_cast<int>(0.5 * (1 + cth_min) * mattrs.meshsize[0]);
    bounds[1] = static_cast<int>(0.5 * (1 + cth_max) * mattrs.meshsize[0]);

    if (bounds[0] < 0) bounds[0] = 0;
    if (bounds[1] >= static_cast<int>(mattrs.meshsize[0])) bounds[1] = static_cast<int>(mattrs.meshsize[0]) - 1;
}


// The (cos theta, phi) cells that can hold a neighbour within smax of the unit
// vector sposition.
CUCOUNT_HOST_DEVICE inline void set_angular_bounds(const double *sposition, const MeshAttrs &mattrs, int *bounds) {
    double cth = sposition[2];
    double phi = atan2(sposition[1], sposition[0]);
    if (phi < 0) phi += 2 * M_PI;

    int icth = (cth >= 1) ? (static_cast<int>(mattrs.meshsize[0]) - 1) : static_cast<int>(0.5 * (1 + cth) * mattrs.meshsize[0]);
    int iphi = static_cast<int>(0.5 * phi / M_PI * mattrs.meshsize[1]);
    set_angular_cell_bounds(icth, iphi, mattrs, bounds);
}


// The cells of a mesh: meshsize[0] x meshsize[1] on an angular mesh, the
// three axes on a cartesian one.
CUCOUNT_HOST_DEVICE inline size_t mesh_ncells(const MeshAttrs &mattrs) {
    size_t ncells = mattrs.meshsize[0] * mattrs.meshsize[1];
    if (mattrs.type != MESH_ANGULAR) ncells *= mattrs.meshsize[2];
    return ncells;
}


// The position, the position on the unit sphere and the values (null without
// values) of particle iparticle of a mesh, in cell order.
CUCOUNT_HOST_DEVICE inline const double *mesh_position(const Mesh &mesh, size_t iparticle) {
    return mesh.positions + NDIM * iparticle;
}

CUCOUNT_HOST_DEVICE inline const double *mesh_sposition(const Mesh &mesh, size_t iparticle) {
    return mesh.spositions + NDIM * iparticle;
}

CUCOUNT_HOST_DEVICE inline const double *mesh_value(const Mesh &mesh, size_t iparticle) {
    return mesh.index_value.size ? mesh.values + mesh.index_value.size * iparticle : nullptr;
}


// The window of cells that can hold a neighbour within smax of a particle:
// bounds[2 * axis] to bounds[2 * axis + 1] along each axis, inclusive, before
// any periodic wrapping, and shape[axis] cells, ncells in all. An angular
// window has one cell along the third axis.
struct CellWindow {
    int bounds[2 * NDIM];
    int shape[NDIM];
    int ncells;
};

// The shape and the number of cells of a window from its bounds.
CUCOUNT_HOST_DEVICE inline void set_window_shape(CellWindow &window) {
    window.ncells = 1;
    CUCOUNT_UNROLL
    for (int axis = 0; axis < NDIM; axis++) {
        const int extent = window.bounds[2 * axis + 1] - window.bounds[2 * axis] + 1;
        window.shape[axis] = (extent > 0) ? extent : 0;
        window.ncells *= window.shape[axis];
    }
}

// The window of a particle, at position, and sposition on the unit sphere.
CUCOUNT_HOST_DEVICE inline CellWindow get_cell_window(const MeshAttrs &mattrs, const double *position, const double *sposition) {
    CellWindow window;
    window.bounds[4] = window.bounds[5] = 0;
    if (mattrs.type == MESH_ANGULAR) set_angular_bounds(sposition, mattrs, window.bounds);
    else set_cartesian_bounds(position, mattrs, window.bounds);
    set_window_shape(window);
    return window;
}

// The window of the particles of cell icell, for a walk cell by cell.
CUCOUNT_HOST_DEVICE inline CellWindow get_cell_window(const MeshAttrs &mattrs, size_t icell) {
    CellWindow window;
    window.bounds[4] = window.bounds[5] = 0;
    if (mattrs.type == MESH_ANGULAR) {
        set_angular_cell_bounds(static_cast<int>(icell / mattrs.meshsize[1]), static_cast<int>(icell % mattrs.meshsize[1]), mattrs, window.bounds);
    }
    else {
        for (int axis = NDIM - 1; axis >= 0; axis--) {
            set_cartesian_axis_bounds(axis, static_cast<int>(icell % mattrs.meshsize[axis]), mattrs, window.bounds);
            icell /= mattrs.meshsize[axis];
        }
    }
    set_window_shape(window);
    return window;
}


// What the cell index along one axis adds to the index of the cell: wrapped on
// a periodic axis (all three on a cartesian mesh, which the bounds clamp when
// it is not periodic; phi on an angular one), times the cells of the axes that
// run faster.
CUCOUNT_HOST_DEVICE inline size_t get_cell_offset(const MeshAttrs &mattrs, int axis, int index) {
    if (mattrs.type == MESH_ANGULAR) {
        if (axis == 0) return static_cast<size_t>(index) * mattrs.meshsize[1];
        if (axis == 1) return static_cast<size_t>(wrap_periodic_int(index, static_cast<int>(mattrs.meshsize[1])));
        return 0;
    }
    size_t stride = 1;
    for (int faster = axis + 1; faster < NDIM; faster++) stride *= mattrs.meshsize[faster];
    return static_cast<size_t>(wrap_periodic_int(index, static_cast<int>(mattrs.meshsize[axis]))) * stride;
}


// The cell of the iwindow-th cell of the window, 0 <= iwindow < ncells, the
// last axis running fastest: the order of for_each_window_cell.
CUCOUNT_HOST_DEVICE inline size_t get_window_cell(const MeshAttrs &mattrs, const CellWindow &window, int iwindow) {
    const int index2 = window.bounds[4] + iwindow % window.shape[2];
    iwindow /= window.shape[2];
    const int index1 = window.bounds[2] + iwindow % window.shape[1];
    const int index0 = window.bounds[0] + iwindow / window.shape[1];
    return get_cell_offset(mattrs, 0, index0) + get_cell_offset(mattrs, 1, index1) + get_cell_offset(mattrs, 2, index2);
}


// Call op(icell) for each cell of the window, in the order of get_window_cell.
// (A CUDA kernel passes a device lambda: the host side of this template is
// never called with one.)
CUCOUNT_EXEC_CHECK_DISABLE
template <class Op>
CUCOUNT_HOST_DEVICE inline void for_each_window_cell(const MeshAttrs &mattrs, const CellWindow &window, Op &&op) {
    for (int index0 = window.bounds[0]; index0 <= window.bounds[1]; index0++) {
        const size_t offset0 = get_cell_offset(mattrs, 0, index0);
        for (int index1 = window.bounds[2]; index1 <= window.bounds[3]; index1++) {
            const size_t offset1 = offset0 + get_cell_offset(mattrs, 1, index1);
            for (int index2 = window.bounds[4]; index2 <= window.bounds[5]; index2++)
                op(offset1 + get_cell_offset(mattrs, 2, index2));
        }
    }
}


// position1 - position2, each axis brought back to the nearest image on a
// periodic mesh.
CUCOUNT_HOST_DEVICE inline void difference(double *diff, const double *position1, const double *position2,
                                           const MeshAttrs &mattrs) {
    CUCOUNT_UNROLL
    for (int axis = 0; axis < NDIM; axis++) {
        diff[axis] = position1[axis] - position2[axis];
        if (mattrs.periodic) diff[axis] = wrap_periodic_float(diff[axis], mattrs.boxsize[axis]);
    }
}


// Whether a pair passes every cut of sattrs: theta cuts on cos(theta) of the
// unit vectors, s cuts on the squared separation.
CUCOUNT_HOST_DEVICE inline bool is_selected_pair(const double *sposition1, const double *sposition2,
                                                 const double *position1, const double *position2,
                                                 const SelectionAttrs &sattrs, const MeshAttrs &mattrs) {
    bool selected = true;
    for (size_t i = 0; i < sattrs.ndim; i++) {
        int var = sattrs.var[i];
        if (var == VAR_THETA) {
            double costheta = pairmath::dot3(sposition1, sposition2);
            selected &= (costheta >= sattrs.smin[i]) && (costheta <= sattrs.smax[i]);
        }
        if (var == VAR_S) {
            double diff[NDIM];
            difference(diff, position2, position1, mattrs);
            const double s2 = pairmath::dot3(diff, diff);
            selected &= (s2 >= sattrs.smin[i] * sattrs.smin[i]) && (s2 <= sattrs.smax[i] * sattrs.smax[i]);
        }
    }
    return selected;
}


}  // namespace meshmath
}  // namespace cucount
