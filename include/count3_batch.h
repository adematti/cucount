#pragma once

// Triplet counts as matrix products, shared by the CPU and CUDA backends, and
// the Pbar recursion, which serves count3close too.
//
// For each primary, count3 histograms catalogue 2 against the (1, 2)
// separation and catalogue 3 against the (1, 3) one (with multipoles, their
// projections onto the real spherical harmonics of the primary's frame), and
// adds the outer product of the two histograms, contracted over m, to the
// counts. The histograms of a batch of primaries are the rows of two
// matrices, H2 (weighted by the primary) and H3, so that the outer products of
// the batch sum to H2^T H3; the products are contracted over m into the counts
// once, at the end.
//
// A histogram row holds, for each order m = 0, ..., norders - 1, the columns
// that the projections to accumulate need: the cos part of a multipole
// ell >= m of the leg and, for m > 0, its sin part. When every column of one
// leg meets every column of the other (all the projections), the order is one
// product of all its columns, laid out bin by bin (the parts of a bin side by
// side): nbins12 x width12(m) rows by nbins13 x width13(m) columns. When only
// some blocks (ell1, part1) x (ell2, part2) are needed (a list of
// projections), each (ell, part) of the order has its bins side by side, and
// each block needed is a product of its own, nbins12 x nbins13.
//
// When catalogues 2 and 3 are the same particles with the same binning,
// selections and mesh on both legs, H2 = w1 H3: the histogram of the leg
// (1, 3) is computed once, and the products are symmetric, so that only their
// entries on and above the diagonal are computed.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "args.h"
#include "cmath.h"
#include "layout.h"


// The blocks (ell1, part1) x (ell2, part2) of order m, part 0 for cos, 1 for sin.
constexpr int COUNT3_NBLOCKS = 4 * MMAX_SIZE * MMAX_SIZE * MMAX_SIZE;

inline size_t count3_block_index(int m, int ell1, int part1, int ell2, int part2) {
    return ((static_cast<size_t>(m) * MMAX_SIZE + static_cast<size_t>(ell1)) * 2 + static_cast<size_t>(part1)) * MMAX_SIZE * 2
           + static_cast<size_t>(ell2) * 2 + static_cast<size_t>(part2);
}


// The blocks that the projections of the layout need: for (ell1, ell2, m),
// cos x cos and sin x sin for its cos slot, sin x cos and cos x sin for its
// sin slot.
inline std::vector<bool> count3_needed_blocks(const Count3PoleLayout& layout) {
    std::vector<bool> needed(COUNT3_NBLOCKS, false);
    size_t iproj = 0;
    for (size_t iell1 = 0; iell1 < layout.nells1; iell1++) {
        const int ell1 = static_cast<int>(layout.ells1[iell1]);
        for (size_t iell2 = 0; iell2 < layout.nells2; iell2++) {
            const int ell2 = static_cast<int>(layout.ells2[iell2]);
            const int mmax = std::min(ell1, ell2);
            for (int m = 0; m <= mmax; m++) {
                if (layout.output_index[iproj + static_cast<size_t>(m)] >= 0) {
                    needed[count3_block_index(m, ell1, 0, ell2, 0)] = true;
                    if (m > 0) needed[count3_block_index(m, ell1, 1, ell2, 1)] = true;
                }
                if (m > 0 && layout.output_index[iproj + static_cast<size_t>(mmax + m)] >= 0) {
                    needed[count3_block_index(m, ell1, 1, ell2, 0)] = true;
                    needed[count3_block_index(m, ell1, 0, ell2, 1)] = true;
                }
            }
            iproj += static_cast<size_t>(2 * mmax + 1);
        }
    }
    return needed;
}


// Whether two meshes of the same particles are the same: the same cells, and
// the same window around a particle.
inline bool same_mesh_attrs(const MeshAttrs& mattrs1, const MeshAttrs& mattrs2) {
    for (int axis = 0; axis < NDIM; axis++) {
        if (mattrs1.meshsize[axis] != mattrs2.meshsize[axis] || mattrs1.boxsize[axis] != mattrs2.boxsize[axis]
            || mattrs1.boxcenter[axis] != mattrs2.boxcenter[axis])
            return false;
    }
    return mattrs1.smax == mattrs2.smax && mattrs1.type == mattrs2.type && mattrs1.periodic == mattrs2.periodic;
}


// Whether the two legs histogram the same thing: catalogues 2 and 3 declared
// the same particles (attrs.symmetric), with the same binning, selection, veto
// and mesh (which sets the periodic box of the separations).
inline bool count3_same_legs(const Count3Attrs& attrs) {
    if (!attrs.symmetric) return false;
    const BinAttrs &battrs12 = attrs.battrs12, &battrs13 = attrs.battrs13;
    if (battrs12.ndim != battrs13.ndim) return false;
    for (size_t idim = 0; idim < battrs12.ndim; idim++) {
        if (battrs12.var[idim] != battrs13.var[idim] || battrs12.los[idim] != battrs13.los[idim] || battrs12.bin[idim] != battrs13.bin[idim]
            || battrs12.min[idim] != battrs13.min[idim] || battrs12.max[idim] != battrs13.max[idim] || battrs12.step[idim] != battrs13.step[idim]
            || battrs12.shape[idim] != battrs13.shape[idim] || battrs12.asize[idim] != battrs13.asize[idim])
            return false;
        if (battrs12.asize[idim] && !std::equal(battrs12.array[idim], battrs12.array[idim] + battrs12.asize[idim], battrs13.array[idim]))
            return false;
    }
    auto same_selection = [](const SelectionAttrs& selection1, const SelectionAttrs& selection2) {
        if (selection1.ndim != selection2.ndim) return false;
        for (size_t idim = 0; idim < selection1.ndim; idim++) {
            if (selection1.var[idim] != selection2.var[idim] || selection1.min[idim] != selection2.min[idim] || selection1.max[idim] != selection2.max[idim]
                || selection1.smin[idim] != selection2.smin[idim] || selection1.smax[idim] != selection2.smax[idim])
                return false;
        }
        return true;
    };
    if (!same_selection(attrs.sattrs12, attrs.sattrs13) || !same_selection(attrs.veto12, attrs.veto13)) return false;
    return same_mesh_attrs(attrs.mattrs2, attrs.mattrs3);
}


// The labels of the particles that have histograms of their own, 1 without splits.
inline size_t get_count3_nsplits(const Count3Attrs& attrs) {
    return (attrs.spattrs.mode == SPLIT_MATRIX) ? attrs.spattrs.nsplits : 1;
}


struct Count3Batch {
    // Per leg, 0 for (1, 2) and 1 for (1, 3): its bins, and the columns of a
    // primary's histogram row (every order). With splits, the separation bins
    // of each label of the secondaries follow each other: bin ibin of label
    // isplit is isplit * (nbins / nsplits) + ibin.
    size_t nsplits = 1;
    size_t nbins[2] = {0, 0};
    size_t ncols[2] = {0, 0};
    // For each order m: the first column of its histogram, its columns per
    // bin, and whether its products are the blocks needed (the bins of each
    // (ell, part) side by side) rather than one product of all its columns
    // (the parts of each bin side by side).
    size_t order_offset[2][MMAX_SIZE] = {};
    size_t order_width[2][MMAX_SIZE] = {};
    bool blocks[MMAX_SIZE] = {};
    // The column of bin 0 of the cos (0) and sin (1) parts of the multipole ell
    // of the leg, order m, -1 if not histogrammed; that of bin ibin is
    // ibin * bin_stride[leg][m] further.
    int column[2][MMAX_SIZE][MMAX_SIZE][2] = {};
    size_t bin_stride[2][MMAX_SIZE] = {};
    // Orders histogrammed, m = 0, ..., norders - 1; 1 without multipoles (a
    // single column per bin, the weight).
    int norders = 0;
    // The legs are the same (count3_same_legs): the histogram of the leg
    // (1, 3) is computed, and H2 = w1 H3, of the same columns.
    bool same_legs = false;
};


inline Count3Batch make_count3_batch(const Count3PoleLayout& layout, const BinAttrs& battrs12, const BinAttrs& battrs13, bool same_legs, size_t nsplits = 1) {
    Count3Batch batch;
    for (int leg = 0; leg < 2; leg++)
        for (int ell = 0; ell < MMAX_SIZE; ell++)
            for (int m = 0; m < MMAX_SIZE; m++)
                batch.column[leg][ell][m][0] = batch.column[leg][ell][m][1] = -1;
    if (battrs12.ndim == 0 || battrs13.ndim == 0) return batch;
    batch.nsplits = nsplits;
    batch.nbins[0] = nsplits * battrs12.shape[0];
    batch.nbins[1] = nsplits * battrs13.shape[0];
    batch.same_legs = same_legs;

    if (layout.nprojs == 0) {
        batch.norders = 1;
        for (int leg = 0; leg < 2; leg++) {
            batch.order_width[leg][0] = batch.bin_stride[leg][0] = 1;
            batch.column[leg][0][0][0] = 0;
            batch.ncols[leg] = batch.nbins[leg];
        }
        return batch;
    }

    // The (ell, m) of each leg that a needed block involves; with the same
    // legs, those of either leg, so that both legs have the same columns.
    const std::vector<bool> needed = count3_needed_blocks(layout);
    bool used[2][MMAX_SIZE][MMAX_SIZE] = {};
    for (int m = 0; m < MMAX_SIZE; m++)
        for (int ell1 = m; ell1 < MMAX_SIZE; ell1++)
            for (int ell2 = m; ell2 < MMAX_SIZE; ell2++)
                for (int part1 = 0; part1 < 2; part1++)
                    for (int part2 = 0; part2 < 2; part2++) {
                        if (!needed[count3_block_index(m, ell1, part1, ell2, part2)]) continue;
                        used[0][ell1][m] = used[1][ell2][m] = true;
                        batch.norders = std::max(batch.norders, m + 1);
                    }
    if (same_legs)
        for (int ell = 0; ell < MMAX_SIZE; ell++)
            for (int m = 0; m < MMAX_SIZE; m++) used[0][ell][m] = used[1][ell][m] = used[0][ell][m] || used[1][ell][m];

    for (int m = 0; m < batch.norders; m++) {
        const int nparts = (m > 0) ? 2 : 1;
        bool all = true;
        for (int ell1 = m; ell1 < MMAX_SIZE; ell1++)
            for (int ell2 = m; ell2 < MMAX_SIZE; ell2++)
                for (int part1 = 0; part1 < nparts; part1++)
                    for (int part2 = 0; part2 < nparts; part2++)
                        if (used[0][ell1][m] && used[1][ell2][m]) all = all && needed[count3_block_index(m, ell1, part1, ell2, part2)];
        batch.blocks[m] = !all;
    }

    for (int leg = 0; leg < 2; leg++) {
        size_t offset = 0;
        for (int m = 0; m < batch.norders; m++) {
            const int nparts = (m > 0) ? 2 : 1;
            size_t width = 0;
            for (int ell = m; ell < MMAX_SIZE; ell++) {
                if (!used[leg][ell][m]) continue;
                for (int part = 0; part < nparts; part++) {
                    const size_t index = width++;
                    batch.column[leg][ell][m][part] = static_cast<int>(offset + (batch.blocks[m] ? index * batch.nbins[leg] : index));
                }
            }
            batch.order_offset[leg][m] = offset;
            batch.order_width[leg][m] = width;
            batch.bin_stride[leg][m] = batch.blocks[m] ? 1 : width;
            offset += batch.nbins[leg] * width;
        }
        batch.ncols[leg] = offset;
    }
    return batch;
}


// One matrix product of the batches: the columns [a_offset, a_offset + rows)
// of H2 by [b_offset, b_offset + cols) of H3, summed over the primaries, into
// rows x cols entries (row-major) from c_offset. A symmetric product (the same
// columns of both legs, with H2 = w1 H3) needs only its entries on and above
// the diagonal; count3_contract copies the others across it.
struct Count3Product {
    size_t a_offset = 0, rows = 0, b_offset = 0, cols = 0, c_offset = 0;
    bool symmetric = false;
};


// Where a block (ell1, part1) x (ell2, part2) of order m is in the products:
// its entry of bins (ibin12, ibin13) is at offset + ibin12 * row_stride +
// ibin13 * col_stride; offset < 0 if the block is not computed.
struct Count3Block {
    long offset = -1;
    size_t row_stride = 0, col_stride = 0;
};


// The products of count3, and where each block is in them (count3_block_index).
struct Count3Plan {
    std::vector<Count3Product> products;
    std::vector<Count3Block> blocks;
    size_t size = 0;
};


inline Count3Plan make_count3_plan(const Count3Batch& batch, const Count3PoleLayout& layout) {
    Count3Plan plan;
    plan.blocks.resize(COUNT3_NBLOCKS);
    auto add_product = [&](size_t a_offset, size_t rows, size_t b_offset, size_t cols, bool symmetric) {
        Count3Product product;
        product.a_offset = a_offset;
        product.rows = rows;
        product.b_offset = b_offset;
        product.cols = cols;
        product.c_offset = plan.size;
        product.symmetric = symmetric;
        plan.products.push_back(product);
        plan.size += rows * cols;
        return static_cast<long>(product.c_offset);
    };
    const size_t nbin12 = batch.nbins[0], nbin13 = batch.nbins[1];
    if (batch.norders == 0) return plan;
    if (layout.nprojs == 0) {
        Count3Block& block = plan.blocks[count3_block_index(0, 0, 0, 0, 0)];
        block.offset = add_product(0, nbin12, 0, nbin13, batch.same_legs);
        block.row_stride = nbin13;
        block.col_stride = 1;
        return plan;
    }

    const std::vector<bool> needed = count3_needed_blocks(layout);
    for (int m = 0; m < batch.norders; m++) {
        const int nparts = (m > 0) ? 2 : 1;
        const size_t width12 = batch.order_width[0][m], width13 = batch.order_width[1][m];
        if (width12 == 0 || width13 == 0) continue;
        if (!batch.blocks[m]) {
            const size_t cols = nbin13 * width13;
            const long offset = add_product(batch.order_offset[0][m], nbin12 * width12, batch.order_offset[1][m], cols, batch.same_legs);
            for (int ell1 = m; ell1 < MMAX_SIZE; ell1++)
                for (int ell2 = m; ell2 < MMAX_SIZE; ell2++)
                    for (int part1 = 0; part1 < nparts; part1++)
                        for (int part2 = 0; part2 < nparts; part2++) {
                            const int column12 = batch.column[0][ell1][m][part1], column13 = batch.column[1][ell2][m][part2];
                            if (column12 < 0 || column13 < 0) continue;
                            Count3Block& block = plan.blocks[count3_block_index(m, ell1, part1, ell2, part2)];
                            block.offset = offset + static_cast<long>((column12 - batch.order_offset[0][m]) * cols + (column13 - batch.order_offset[1][m]));
                            block.row_stride = width12 * cols;
                            block.col_stride = width13;
                        }
            continue;
        }
        for (int ell1 = m; ell1 < MMAX_SIZE; ell1++)
            for (int ell2 = m; ell2 < MMAX_SIZE; ell2++)
                for (int part1 = 0; part1 < nparts; part1++)
                    for (int part2 = 0; part2 < nparts; part2++) {
                        const int column12 = batch.column[0][ell1][m][part1], column13 = batch.column[1][ell2][m][part2];
                        if (column12 < 0 || column13 < 0) continue;
                        // With the same legs, a block is the transpose of the block across the diagonal: the one above it is computed.
                        const bool wanted = needed[count3_block_index(m, ell1, part1, ell2, part2)]
                                            || (batch.same_legs && needed[count3_block_index(m, ell2, part2, ell1, part1)]);
                        if (!wanted || (batch.same_legs && column12 > column13)) continue;
                        const long offset = add_product(static_cast<size_t>(column12), nbin12, static_cast<size_t>(column13), nbin13,
                                                        batch.same_legs && column12 == column13);
                        Count3Block& block = plan.blocks[count3_block_index(m, ell1, part1, ell2, part2)];
                        block.offset = offset;
                        block.row_stride = nbin13;
                        block.col_stride = 1;
                        if (batch.same_legs && column12 != column13) {
                            Count3Block& transpose = plan.blocks[count3_block_index(m, ell2, part2, ell1, part1)];
                            transpose.offset = offset;
                            transpose.row_stride = 1;
                            transpose.col_stride = nbin13;
                        }
                    }
    }
    return plan;
}


// Coefficients of the recursions of the normalized associated Legendre
// functions Pbar_ell^m(mu) = sqrt((ell - m)! / (ell + m)!) P_ell^m(mu)
// (Condon-Shortley phase), with s = sqrt(1 - mu^2):
// Pbar_m^m = diagonal[m] s Pbar_{m-1}^{m-1}, Pbar_{m+1}^m = first[m] mu Pbar_m^m,
// and Pbar_ell^m = up[ell][m][0] mu Pbar_{ell-1}^m - up[ell][m][1] Pbar_{ell-2}^m.
struct Count3PbarRecursion {
    double diagonal[MMAX_SIZE] = {};
    double first[MMAX_SIZE] = {};
    double up[MMAX_SIZE][MMAX_SIZE][2] = {};
};


inline Count3PbarRecursion make_count3_pbar_recursion() {
    Count3PbarRecursion recursion;
    for (int m = 0; m < MMAX_SIZE; m++) {
        if (m > 0) recursion.diagonal[m] = -std::sqrt(static_cast<double>(2 * m - 1) / static_cast<double>(2 * m));
        recursion.first[m] = std::sqrt(static_cast<double>(2 * m + 1));
        for (int ell = m + 2; ell < MMAX_SIZE; ell++) {
            const double norm = std::sqrt(static_cast<double>(ell * ell - m * m));
            recursion.up[ell][m][0] = static_cast<double>(2 * ell - 1) / norm;
            recursion.up[ell][m][1] = std::sqrt(static_cast<double>((ell - 1) * (ell - 1) - m * m)) / norm;
        }
    }
    return recursion;
}


// Where the Pbar_ell^m of each ell start in the array of a leg with multipoles
// ells, ell by ell, m = 0, ..., ell (-1 for an ell the leg does not have); returns
// the number of Pbar of the leg.
inline size_t set_count3_ell_offsets(const size_t* ells, size_t nells, int ell_offsets[MMAX_SIZE]) {
    std::fill(ell_offsets, ell_offsets + MMAX_SIZE, -1);
    size_t npbar = 0;
    for (size_t iell = 0; iell < nells; iell++) {
        ell_offsets[ells[iell]] = static_cast<int>(npbar);
        npbar += ells[iell] + 1;
    }
    return npbar;
}


// Pbar_ell^m(mu) of the orders m = 0, ..., mmax and the degrees ell = m, ...,
// ellmax, rho being sqrt(1 - mu^2), by the recursions over ell at fixed m,
// into pbar[ell_offsets[ell] + m] (an ell whose offset is < 0 is skipped).
CUCOUNT_HOST_DEVICE inline void set_count3_pbar(double mu, double rho, int ellmax, int mmax, const int *ell_offsets,
                                                const Count3PbarRecursion &recursion, double *pbar) {
    double pbar_mm = 1.;
    for (int m = 0; m <= mmax; m++) {
        if (m > 0) pbar_mm *= recursion.diagonal[m] * rho;
        double pbar_previous = 0., pbar_ell = pbar_mm;
        for (int ell = m; ell <= ellmax; ell++) {
            if (ell == m + 1) {
                pbar_previous = pbar_ell;
                pbar_ell = recursion.first[m] * mu * pbar_ell;
            }
            else if (ell > m + 1) {
                const double pbar_next = recursion.up[ell][m][0] * mu * pbar_ell - recursion.up[ell][m][1] * pbar_previous;
                pbar_previous = pbar_ell;
                pbar_ell = pbar_next;
            }
            const int offset = ell_offsets[ell];
            if (offset >= 0) pbar[offset + m] = pbar_ell;
        }
    }
}


// Rows (primaries) of a batch: as many as 1 GiB of histograms holds, between
// 256 and 65536, and at most nprimaries.
inline size_t count3_batch_rows(const Count3Batch& batch, size_t nprimaries) {
    const size_t bytes_per_row = std::max<size_t>((batch.ncols[0] + batch.ncols[1]) * sizeof(double), 1);
    size_t rows = (size_t(1) << 30) / bytes_per_row;
    rows = std::min<size_t>(std::max<size_t>(rows, 256), 65536);
    return std::max<size_t>(std::min(rows, nprimaries), 1);
}


// Where bins ibin12 and ibin13 of the batch are in the counts, of axes the
// labels of particles 2 and 3, then the separation bins.
inline size_t count3_output_bin(const Count3Batch& batch, size_t ibin12, size_t ibin13) {
    const size_t nbin12 = batch.nbins[0] / batch.nsplits, nbin13 = batch.nbins[1] / batch.nsplits;
    const size_t isplit = (ibin12 / nbin12) * batch.nsplits + ibin13 / nbin13;
    return (isplit * nbin12 + ibin12 % nbin12) * nbin13 + ibin13 % nbin13;
}


// Adds the products (as accumulated over the batches) to the counts,
// contracted over m: for the multipoles (ell1, ell2) and m <= min(ell1, ell2),
// the cos slot takes cos2 cos3 + sin2 sin3 and the sin slot
// sin2 cos3 - cos2 sin3, times sqrt((2 ell1 + 1) (2 ell2 + 1)). The entries
// below the diagonal of the symmetric products are first copied from above it.
inline void count3_contract(const Count3Batch& batch, const Count3PoleLayout& layout, const Count3Plan& plan, double* values, double* counts) {
    for (const Count3Product& product : plan.products) {
        if (!product.symmetric) continue;
        double* matrix = values + product.c_offset;
        for (size_t irow = 1; irow < product.rows; irow++)
            for (size_t icol = 0; icol < irow; icol++) matrix[irow * product.cols + icol] = matrix[icol * product.cols + irow];
    }
    const size_t nbin12 = batch.nbins[0], nbin13 = batch.nbins[1];
    if (batch.norders == 0) return;
    auto entry = [&](const Count3Block& block, size_t ibin12, size_t ibin13) {
        return values[static_cast<size_t>(block.offset) + ibin12 * block.row_stride + ibin13 * block.col_stride];
    };
    if (layout.nprojs == 0) {
        const Count3Block& block = plan.blocks[count3_block_index(0, 0, 0, 0, 0)];
        for (size_t ibin12 = 0; ibin12 < nbin12; ibin12++)
            for (size_t ibin13 = 0; ibin13 < nbin13; ibin13++) counts[count3_output_bin(batch, ibin12, ibin13)] += entry(block, ibin12, ibin13);
        return;
    }
    size_t iproj = 0;
    for (size_t iell1 = 0; iell1 < layout.nells1; iell1++) {
        const int ell1 = static_cast<int>(layout.ells1[iell1]);
        for (size_t iell2 = 0; iell2 < layout.nells2; iell2++) {
            const int ell2 = static_cast<int>(layout.ells2[iell2]);
            const int mmax = std::min(ell1, ell2);
            const double ell_norm = std::sqrt(static_cast<double>((2 * ell1 + 1) * (2 * ell2 + 1)));
            for (int m = 0; m <= mmax; m++) {
                const int icos = layout.output_index[iproj + static_cast<size_t>(m)];
                const int isin = (m > 0) ? layout.output_index[iproj + static_cast<size_t>(mmax + m)] : -1;
                if (icos < 0 && isin < 0) continue;
                const Count3Block& cos_cos = plan.blocks[count3_block_index(m, ell1, 0, ell2, 0)];
                for (size_t ibin12 = 0; ibin12 < nbin12; ibin12++) {
                    for (size_t ibin13 = 0; ibin13 < nbin13; ibin13++) {
                        double* counts_bin = counts + count3_output_bin(batch, ibin12, ibin13) * layout.nprojs;
                        if (m == 0) {
                            counts_bin[icos] += ell_norm * entry(cos_cos, ibin12, ibin13);
                            continue;
                        }
                        if (icos >= 0)
                            counts_bin[icos] += ell_norm * (entry(cos_cos, ibin12, ibin13)
                                                            + entry(plan.blocks[count3_block_index(m, ell1, 1, ell2, 1)], ibin12, ibin13));
                        if (isin >= 0)
                            counts_bin[isin] += ell_norm * (entry(plan.blocks[count3_block_index(m, ell1, 1, ell2, 0)], ibin12, ibin13)
                                                            - entry(plan.blocks[count3_block_index(m, ell1, 0, ell2, 1)], ibin12, ibin13));
                    }
                }
            }
            iproj += static_cast<size_t>(2 * mmax + 1);
        }
    }
}
