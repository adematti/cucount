#pragma once

// What an entry point is asked to count, bundled: the mesh, the binning, the
// weighting, the selections and the splits. Shared by both backends, so the
// two cannot drift on what a request consists of, and so neither host
// signature has to carry seventeen parameters.
//
// Deliberately only the attrs. What each backend needs to *run* the request --
// particles or an already-built mesh, a device buffer and stream, a thread
// count, where to write -- stays in its own signature, because those have
// nothing in common.

#include <array>
#include <vector>

#include "common.h"


struct Count2Attrs {
    MeshAttrs mattrs;
    BinAttrs battrs;
    WeightAttrs wattrs;
    SelectionAttrs sattrs;
    SplitAttrs spattrs;
};


// One bundle for both triplet entry points: count3 is count3close without a
// (2, 3) axis, so it simply leaves battrs23 / sattrs23 / veto23 default.
struct Count3Attrs {
    MeshAttrs mattrs1;
    MeshAttrs mattrs2;
    MeshAttrs mattrs3;

    BinAttrs battrs12;
    BinAttrs battrs13;
    BinAttrs battrs23;

    WeightAttrs wattrs;

    SelectionAttrs sattrs12;
    SelectionAttrs sattrs13;
    SelectionAttrs sattrs23;
    SelectionAttrs veto12;
    SelectionAttrs veto13;
    SelectionAttrs veto23;

    // count3close only: keep the triplets whose particle outside the close
    // pair is at least as near the first particle of the pair as the second
    // (s13 <= s23 for the close pair (1, 2)), so that each unordered triplet
    // is counted once, from the nearer member of its close pair.
    bool nearer = false;

    // The projections (ell1, ell2, m) to accumulate, among the products of the
    // multipoles of the legs (1, 2) and (1, 3), in the order of the output;
    // m < 0 stands for the imaginary part of |m|. If empty, all the
    // projections are accumulated, in the order of the layout.
    std::vector<std::array<int, 3>> ells;

    // count3 only: catalogues 2 and 3 are the same particles. With the same
    // binning, selection, veto and mesh on both legs, the histograms of the
    // leg (1, 3) then serve the leg (1, 2) too (count3_same_legs).
    bool symmetric = false;

    // count3 only, on the CPU: with SPLIT_MATRIX, one histogram per triplet of
    // the labels of particles 1, 2 and 3.
    SplitAttrs spattrs{};
};
