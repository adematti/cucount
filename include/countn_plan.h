#pragma once

// N-point counts, n = 3 to 6, as matrix products: what is counted, and the
// tables and the products to compute it, shared by the backends.
//
// Around each primary, the particles of the other catalogues are histogrammed
// against their separation, projected onto the spherical harmonics of its
// direction: a_lm(b) for bin b. The counts are the products of n - 1 such
// histograms, the legs, on functions of their directions and of the line of
// sight that a rotation of them all leaves unchanged, summed over the primaries.
// These are the isotropic functions of Cahn & Slepian 2020 (arXiv:2010.14418),
// as encore computes them (Philcox et al. 2021, arXiv:2105.08722) without line of sight.
//
// Such a function couples its directions one after the other, through the
// intermediate multipoles that label it with those of the legs. Here the legs
// are split in two halves, of one to three legs each,
//     n = 3: (1) and (2), n = 4: (1, 2) and (3), n = 5: (1, 2) and (3, 4),
//     n = 6: (1, 2, 3) and (4, 5).
// The legs of a half are coupled into a tensor A_LM: the first with the second,
// and the result with the third. The two tensors, of ranks L and L', are coupled
// with the multipole ell of the line of sight. In the frame where it is the axis,
// this last step multiplies the components M of the two tensors, with a weight
// that depends on M: so the counts are matrix products, whose depth is
// primaries x components, and the products of each order |M| serve every
// multipole of the line of sight. Without line of sight, L = L', the weight is
// the same for all the components, and any frame serves.
//
// The tensors are those of the real harmonics: component 0 is the order 0, and
// the components 2 m - 1 and 2 m are sqrt(2) (-1)^m times the cos and sin parts
// of the order m. The coupling of two real tensors is real if the sum of its
// three multipoles is even, and -i times a real one, which is stored, if it is
// odd. The counts of the multiplets of odd sum of the multipoles of the legs and
// of the line of sight, which change sign in a mirror, are imaginary, and it is
// their imaginary part that is returned.
//
// The harmonics are normalised to 1 on average over the sphere, sqrt(4 pi)
// times the usual ones, so that the counts of the multiplet 0 are those of the
// n-tuplets; the counts are (4 pi)^((n - 1) / 2) times those of encore.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "args.h"
#include "common.h"
// Count3PbarRecursion.
#include "count3_batch.h"


constexpr int COUNTN_MAX = 6;  // The largest n


// The recursion of count3, over the harmonics as normalised here: that of
// Pbar_ell^m times sqrt(2 ell + 1), and sqrt(2) (-1)^m for m > 0.
inline Count3PbarRecursion make_countn_recursion() {
    auto norm = [](int ell, int m) { return std::sqrt(static_cast<double>((m > 0 ? 2 : 1) * (2 * ell + 1))) * (m % 2 == 0 ? 1. : -1.); };
    Count3PbarRecursion recursion = make_count3_pbar_recursion();
    for (int m = 0; m < MMAX_SIZE; m++) {
        if (m > 0) recursion.diagonal[m] *= norm(m, m) / norm(m - 1, m - 1);
        recursion.first[m] *= norm(m + 1, m) / norm(m, m);
        for (int ell = m + 2; ell < MMAX_SIZE; ell++)
            for (int previous = 0; previous < 2; previous++) recursion.up[ell][m][previous] *= norm(ell, m) / norm(ell - 1 - previous, m);
    }
    return recursion;
}


// The multipoles of a half of one, two or three legs: (ell1), (ell1, ell2,
// ell12) or (ell1, ell2, ell12, ell3, ell123). The last one is its rank.
using CountNChain = std::vector<int>;


// A multiplet: its halves, and the multipole of the line of sight.
struct CountNMultiplet {
    CountNChain chains[2];
    int ell = 0;
};


inline size_t get_countn_nlegs(int n, int ihalf) { return static_cast<size_t>((ihalf == 0) ? n / 2 : n - 1 - n / 2); }

// The multipoles that label a multiplet: those of the first half, of the second one, and of the line of sight.
inline size_t get_countn_nells(int n) { return static_cast<size_t>(2 * n - 3); }

inline CountNMultiplet split_countn_ells(int n, const std::vector<int>& ells) {
    const auto middle = ells.begin() + static_cast<long>(2 * get_countn_nlegs(n, 0) - 1);
    return {{{ells.begin(), middle}, {middle, ells.end() - 1}}, ells.back()};
}


// The couplings of odd sum of a chain, each a factor -i.
inline int get_countn_nodd(const CountNChain& chain) {
    int nodd = 0;
    for (size_t index = 2; index < chain.size(); index += 2) nodd += (chain[index - 2] + chain[index - 1] + chain[index]) % 2;
    return nodd;
}


// The Clebsch-Gordan coefficient <ell1 m1 ell2 m2 | ell m1 + m2>, with the
// formula of Racah.
inline double get_clebsch_gordan(int ell1, int ell2, int ell, int m1, int m2) {
    const int m = m1 + m2;
    if (ell < std::abs(ell1 - ell2) || ell > ell1 + ell2) return 0.;
    if (std::abs(m1) > ell1 || std::abs(m2) > ell2 || std::abs(m) > ell) return 0.;
    auto factorial = [](int number) {
        double value = 1.;
        for (int factor = 2; factor <= number; factor++) value *= factor;
        return value;
    };
    const double triangle = factorial(ell1 + ell2 - ell) * factorial(ell1 - ell2 + ell) * factorial(-ell1 + ell2 + ell) / factorial(ell1 + ell2 + ell + 1);
    const double orders = factorial(ell1 + m1) * factorial(ell1 - m1) * factorial(ell2 + m2) * factorial(ell2 - m2) * factorial(ell + m) * factorial(ell - m);
    double sum = 0.;
    const int kmin = std::max({0, ell2 - ell - m1, ell1 - ell + m2}), kmax = std::min({ell1 + ell2 - ell, ell1 - m1, ell2 + m2});
    for (int k = kmin; k <= kmax; k++) {
        const double term = 1. / (factorial(k) * factorial(ell1 + ell2 - ell - k) * factorial(ell1 - m1 - k) * factorial(ell2 + m2 - k)
                                  * factorial(ell - ell2 + m1 + k) * factorial(ell - ell1 - m2 + k));
        sum += (k % 2 == 0) ? term : -term;
    }
    return std::sqrt(static_cast<double>(2 * ell + 1) * triangle) * std::sqrt(orders) * sum;
}


// One term of a component of a coupled tensor: the component previous of the
// first tensor, times the sum of coefficient times the component leg of the
// second one. Two at most, of orders |M| + m and |M| - m, meet the component previous, of order m.
struct CountNTerm {
    size_t previous;
    size_t leg[2];
    double coefficient[2];
};


// The coupling of two real tensors of ranks ell1 and ell2 into one of rank ell:
// its component is the sum of the terms [start[component], start[component + 1]).
struct CountNCoupling {
    std::vector<size_t> start;
    std::vector<CountNTerm> terms;
};


inline CountNCoupling make_countn_coupling(int ell1, int ell2, int ell) {
    using Complex = std::complex<double>;
    // The components of the order |m|, one or two.
    auto components_begin = [](int m) { return (m == 0) ? 0 : 2 * std::abs(m) - 1; };
    auto components_end = [](int m) { return 2 * std::abs(m) + 1; };
    // The coefficient of the complex harmonic of order m in one of these components.
    auto real_to_complex = [](int component, int m) -> Complex {
        if (m == 0) return 1.;
        const double coefficient = ((m > 0 && m % 2 != 0) ? -1. : 1.) / std::sqrt(2.);
        if (component % 2 == 1) return coefficient;
        return Complex(0., (m > 0) ? -coefficient : coefficient);
    };
    const size_t size1 = static_cast<size_t>(2 * ell1 + 1), size2 = static_cast<size_t>(2 * ell2 + 1), size = static_cast<size_t>(2 * ell + 1);
    const Complex phase = ((ell1 + ell2 + ell) % 2 == 0) ? Complex(1., 0.) : Complex(0., 1.);
    std::vector<double> tensor(size * size1 * size2, 0.);
    for (int m1 = -ell1; m1 <= ell1; m1++) {
        for (int m2 = -ell2; m2 <= ell2; m2++) {
            const int m = m1 + m2;
            const double clebsch_gordan = get_clebsch_gordan(ell1, ell2, ell, m1, m2);
            if (clebsch_gordan == 0.) continue;
            for (int component = components_begin(m); component < components_end(m); component++)
                for (int component1 = components_begin(m1); component1 < components_end(m1); component1++)
                    for (int component2 = components_begin(m2); component2 < components_end(m2); component2++) {
                        const Complex value = phase * clebsch_gordan * real_to_complex(component, m) * std::conj(real_to_complex(component1, m1) * real_to_complex(component2, m2));
                        tensor[(static_cast<size_t>(component) * size1 + static_cast<size_t>(component1)) * size2 + static_cast<size_t>(component2)] += value.real();
                    }
        }
    }
    CountNCoupling coupling;
    coupling.start.push_back(0);
    for (size_t component = 0; component < size; component++) {
        for (size_t component1 = 0; component1 < size1; component1++) {
            CountNTerm term{component1, {0, 0}, {0., 0.}};
            size_t nlegs = 0;
            for (size_t component2 = 0; component2 < size2; component2++) {
                const double coefficient = tensor[(component * size1 + component1) * size2 + component2];
                if (std::abs(coefficient) < 1e-13) continue;
                term.leg[nlegs] = component2;
                term.coefficient[nlegs++] = coefficient;
            }
            if (nlegs > 0) coupling.terms.push_back(term);
        }
        coupling.start.push_back(coupling.terms.size());
    }
    return coupling;
}


// The components of the tensors of the two halves that a multiplet multiplies,
// ncomponents of them from component1 and component2, and the weight of their product in the counts.
struct CountNComponents {
    size_t component1, component2, ncomponents;
    double weight;
};


inline std::vector<CountNComponents> get_countn_components(const CountNMultiplet& multiplet, bool isotropic) {
    const int ell1 = multiplet.chains[0].back(), ell2 = multiplet.chains[1].back();
    // Each coupling (ell1, ell2, ell) of a chain is (-1)^(ell + ell1 - ell2)
    // Clebsch-Gordan coefficients, in the 3j symbols of the functions.
    int phase = 0;
    for (const CountNChain& chain : multiplet.chains)
        for (size_t index = 2; index < chain.size(); index += 2) phase += chain[index] + chain[index - 2] - chain[index - 1];
    // The real tensors leave out -i per odd coupling, and the last one i if it is odd: the counts are the real or the imaginary part of i^power.
    const bool odd = (ell1 + ell2 + multiplet.ell) % 2 != 0;
    const int power = (4 + (odd ? 1 : 0) - get_countn_nodd(multiplet.chains[0]) - get_countn_nodd(multiplet.chains[1])) % 4;
    const double sign = ((phase % 2 == 0) == (power < 2)) ? 1. : -1.;
    if (isotropic) return {{0, 0, static_cast<size_t>(2 * ell1 + 1), sign * ((ell1 % 2 == 0) ? 1. : -1.) / std::sqrt(static_cast<double>(2 * ell1 + 1))}};
    std::vector<CountNComponents> components;
    for (int m = 0; m <= std::min(ell1, ell2); m++) {
        const double weight = sign * (((ell1 - ell2 + m) % 2 == 0) ? 1. : -1.) * get_clebsch_gordan(ell1, ell2, multiplet.ell, m, -m);
        if (std::abs(weight) < 1e-13) continue;
        const size_t cos_m = (m == 0) ? 0 : static_cast<size_t>(2 * m - 1), sin_m = static_cast<size_t>(2 * m);
        if (!odd) components.push_back({cos_m, cos_m, (m == 0) ? size_t{1} : size_t{2}, weight});
        else {
            components.push_back({sin_m, cos_m, 1, weight});
            components.push_back({cos_m, sin_m, 1, -weight});
        }
    }
    return components;
}


// The tensors of a half of the same rank and parity, a matrix: its columns are
// the sets of bins and, for each, the chains, its rows the components of each primary.
struct CountNTensors {
    int ell = 0, odd = 0;
    std::vector<CountNChain> chains;
    // The coupling of the last leg of each chain (CountNPlan::couplings), if it has more than one.
    std::vector<size_t> couplings;
    // Column by column, where the histogram of the last leg is, and the
    // tensor it is coupled with: a histogram for the second leg, a pair of legs for the third one.
    std::vector<size_t> leg, previous;
    // Where they are among the tables, for those that are kept, and the
    // first and last tensors of the first half that they multiply.
    size_t offset = 0;
    size_t first_use = std::numeric_limits<size_t>::max(), last_use = 0;

    size_t ncomponents() const { return static_cast<size_t>(2 * ell + 1); }
};


struct CountNHalf {
    // The sets of bins of its legs (CountNPlan::nbins), and the index of each.
    std::vector<std::vector<int>> sets;
    std::map<std::vector<int>, size_t> sets_index;
    std::vector<CountNTensors> tensors;

    void set_sets(std::vector<std::vector<int>> sorted_sets) {
        sets = std::move(sorted_sets);
        for (size_t iset = 0; iset < sets.size(); iset++) sets_index[sets[iset]] = iset;
    }

    // One matrix per rank and parity of the chains.
    void set_chains(const std::set<CountNChain>& chains) {
        std::map<std::pair<int, int>, CountNTensors> sorted_tensors;
        for (const CountNChain& chain : chains) {
            CountNTensors& matrix = sorted_tensors[{chain.back(), get_countn_nodd(chain) % 2}];
            matrix.ell = chain.back();
            matrix.odd = get_countn_nodd(chain) % 2;
            matrix.chains.push_back(chain);
        }
        for (auto& [key, matrix] : sorted_tensors) tensors.push_back(std::move(matrix));
    }

    // The matrix of a chain, and its place among those of the matrix.
    std::pair<size_t, size_t> find_chain(const CountNChain& chain) const {
        size_t itensors = 0;
        while (tensors[itensors].ell != chain.back() || tensors[itensors].odd != get_countn_nodd(chain) % 2) itensors++;
        const std::vector<CountNChain>& chains = tensors[itensors].chains;
        return {itensors, static_cast<size_t>(std::find(chains.begin(), chains.end(), chain) - chains.begin())};
    }
};


// The sets of bins [first_begin, first_end) of the first half that meet those
// [second_begin, second_end) of the second one; offset counts the entries of the blocks before.
struct CountNBlock {
    size_t first_begin, first_end, second_begin, second_end, offset;
};


// The product of the components [component1, component1 + ncomponents) of the
// tensors first of the first half by those from component2 of the tensors second
// of the second half: the blocks one after the other, from offset.
struct CountNProduct {
    size_t first, second, component1, component2, ncomponents, offset;
};


// The counts of a multiplet: the sum of weights times products, for its chains of the two halves.
struct CountNSum {
    size_t ichain1, ichain2;
    std::vector<std::pair<size_t, double>> products;
};


struct CountNPlan {
    // The histograms, a_lm(b): entry b * nharmonics() + ell^2 + component. The
    // bins of the catalogues follow each other, nbins for each.
    int ellmax = 0;
    bool used[MMAX_SIZE] = {};
    size_t nbins = 0, ncatalogs = 0;

    std::vector<CountNCoupling> couplings;
    CountNHalf halves[2];
    // The first two legs of a first half of three.
    CountNHalf pairs;
    // The entries of the tensors that are kept: the pairs, and the second half if it has two legs.
    size_t ntables = 0;

    std::vector<CountNBlock> blocks;
    std::vector<CountNProduct> products;
    // The entries of all the products.
    size_t size = 0;

    // The multiplets, and the sets of bins: their block, and their sets of the two halves.
    std::vector<CountNSum> sums;
    std::vector<std::array<size_t, 3>> places;

    size_t nharmonics() const { return static_cast<size_t>((ellmax + 1) * (ellmax + 1)); }
    size_t nhistograms() const { return ncatalogs * nbins * nharmonics(); }

    // The entry, in bin 0 of a catalogue, of the cos (0) and sin (1) parts of the order m of each multipole, -1 if it is not used.
    void set_columns(int (&column)[MMAX_SIZE][MMAX_SIZE][2]) const {
        for (int ell = 0; ell < MMAX_SIZE; ell++) {
            for (int m = 0; m < MMAX_SIZE; m++) {
                const bool in_plan = used[ell] && m <= ell;
                column[ell][m][0] = in_plan ? ell * ell + (m > 0 ? 2 * m - 1 : 0) : -1;
                column[ell][m][1] = (in_plan && m > 0) ? ell * ell + 2 * m : -1;
            }
        }
    }
};


inline CountNPlan make_countn_plan(const CountNAttrs& attrs) {
    CountNPlan plan;
    CountNHalf &first = plan.halves[0], &second = plan.halves[1];
    plan.nbins = attrs.battrs.shape[0];
    plan.ncatalogs = attrs.mattrs2.size();
    const size_t nlegs1 = get_countn_nlegs(attrs.n, 0), nlegs2 = get_countn_nlegs(attrs.n, 1);
    const bool isotropic = (attrs.los == LOS_NONE);

    // The chains of the halves.
    std::vector<CountNMultiplet> multiplets;
    std::set<CountNChain> chains[2], pair_chains;
    for (const std::vector<int>& ells : attrs.ells) {
        multiplets.push_back(split_countn_ells(attrs.n, ells));
        for (int ihalf = 0; ihalf < 2; ihalf++) {
            const CountNChain& chain = multiplets.back().chains[ihalf];
            chains[ihalf].insert(chain);
            if (chain.size() == 5) pair_chains.insert({chain.begin(), chain.begin() + 3});
            for (size_t index = 0; index < chain.size(); index += (index == 0) ? 1 : 2) {
                plan.used[chain[index]] = true;
                plan.ellmax = std::max(plan.ellmax, chain[index]);
            }
        }
    }
    for (int ihalf = 0; ihalf < 2; ihalf++) plan.halves[ihalf].set_chains(chains[ihalf]);
    plan.pairs.set_chains(pair_chains);

    // The sets of bins of the halves. Those of the first half each meet the
    // sets of the second one between the first and the last that they need, and
    // follow each other by these, so that the ones that meet the same make a block.
    std::vector<std::vector<int>> sets1, sets2;
    std::set<std::vector<int>> unique_sets2, unique_pairs;
    for (const std::vector<int>& bins : attrs.bins) {
        std::vector<int> columns;
        for (size_t ileg = 0; ileg < bins.size(); ileg++) columns.push_back(attrs.catalogs[ileg] * static_cast<int>(plan.nbins) + bins[ileg]);
        sets1.emplace_back(columns.begin(), columns.begin() + static_cast<long>(nlegs1));
        sets2.emplace_back(columns.begin() + static_cast<long>(nlegs1), columns.end());
        unique_sets2.insert(sets2.back());
        if (nlegs1 == 3) unique_pairs.insert({columns[0], columns[1]});
    }
    second.set_sets({unique_sets2.begin(), unique_sets2.end()});
    plan.pairs.set_sets({unique_pairs.begin(), unique_pairs.end()});
    std::map<std::vector<int>, std::array<size_t, 2>> ranges;
    for (size_t iset = 0; iset < sets1.size(); iset++) {
        const size_t index = second.sets_index.at(sets2[iset]);
        std::array<size_t, 2>& range = ranges.try_emplace(sets1[iset], std::array<size_t, 2>{index, index + 1}).first->second;
        range = {std::min(range[0], index), std::max(range[1], index + 1)};
    }
    std::vector<std::pair<std::array<size_t, 2>, std::vector<int>>> sorted_ranges;
    for (const auto& [set, range] : ranges) sorted_ranges.emplace_back(range, set);
    std::sort(sorted_ranges.begin(), sorted_ranges.end());
    std::vector<std::vector<int>> sorted_sets1;
    size_t nentries = 0;
    for (const auto& [range, set] : sorted_ranges) {
        const size_t index = sorted_sets1.size();
        sorted_sets1.push_back(set);
        if (plan.blocks.empty() || plan.blocks.back().second_begin != range[0] || plan.blocks.back().second_end != range[1])
            plan.blocks.push_back({index, index, range[0], range[1], nentries});
        plan.blocks.back().first_end++;
        nentries += range[1] - range[0];
    }
    first.set_sets(std::move(sorted_sets1));
    for (size_t iset = 0; iset < sets1.size(); iset++) {
        const size_t index = first.sets_index.at(sets1[iset]);
        size_t iblock = 0;
        while (index >= plan.blocks[iblock].first_end) iblock++;
        plan.places.push_back({iblock, index, second.sets_index.at(sets2[iset])});
    }

    // The products, by the tensors of the first half, and what each multiplet takes from them.
    std::map<std::array<size_t, 5>, size_t> products_index;
    auto get_product_key = [&](const CountNMultiplet& multiplet, const CountNComponents& components) {
        return std::array<size_t, 5>{first.find_chain(multiplet.chains[0]).first, second.find_chain(multiplet.chains[1]).first,
                                     components.component1, components.component2, components.ncomponents};
    };
    for (const CountNMultiplet& multiplet : multiplets)
        for (const CountNComponents& components : get_countn_components(multiplet, isotropic)) products_index[get_product_key(multiplet, components)] = 0;
    for (auto& [key, iproduct] : products_index) {
        iproduct = plan.products.size();
        plan.products.push_back({key[0], key[1], key[2], key[3], key[4], plan.size});
        plan.size += nentries * first.tensors[key[0]].chains.size() * second.tensors[key[1]].chains.size();
        CountNTensors& tensors2 = second.tensors[key[1]];
        tensors2.first_use = std::min(tensors2.first_use, key[0]);
        tensors2.last_use = std::max(tensors2.last_use, key[0]);
    }
    for (const CountNMultiplet& multiplet : multiplets) {
        CountNSum sum{first.find_chain(multiplet.chains[0]).second, second.find_chain(multiplet.chains[1]).second, {}};
        for (const CountNComponents& components : get_countn_components(multiplet, isotropic))
            sum.products.emplace_back(products_index.at(get_product_key(multiplet, components)), components.weight);
        plan.sums.push_back(std::move(sum));
    }

    // Where the tensors that are kept are: the pairs, for the whole batch,
    // then those of the second half, each in the place of others that are not needed any more.
    for (CountNTensors& tensors : plan.pairs.tensors) {
        tensors.offset = plan.ntables;
        plan.ntables += plan.pairs.sets.size() * tensors.chains.size() * tensors.ncomponents();
    }
    if (nlegs2 > 1) {
        struct Slot {
            size_t size, last_use;
        };
        std::vector<Slot> slots;
        std::vector<size_t> slot_index;
        // Sorted by rank, as the first half: in the order of their first use.
        for (const CountNTensors& tensors : second.tensors) {
            size_t islot = 0;
            while (islot < slots.size() && slots[islot].last_use >= tensors.first_use) islot++;
            if (islot == slots.size()) slots.push_back({0, 0});
            slots[islot] = {std::max(slots[islot].size, second.sets.size() * tensors.chains.size() * tensors.ncomponents()), tensors.last_use};
            slot_index.push_back(islot);
        }
        std::vector<size_t> slot_offsets;
        for (const Slot& slot : slots) {
            slot_offsets.push_back(plan.ntables);
            plan.ntables += slot.size;
        }
        for (size_t itensors = 0; itensors < second.tensors.size(); itensors++) second.tensors[itensors].offset = slot_offsets[slot_index[itensors]];
    }

    // The columns of the matrices.
    std::map<std::array<int, 3>, size_t> couplings_index;
    auto get_histogram = [&](int column, int ell) { return static_cast<size_t>(column) * plan.nharmonics() + static_cast<size_t>(ell * ell); };
    for (CountNHalf* half : {&plan.pairs, &first, &second}) {
        for (CountNTensors& tensors : half->tensors) {
            for (const CountNChain& chain : tensors.chains) {
                if (chain.size() == 1) continue;
                const auto [coupling, inserted] = couplings_index.try_emplace({chain[chain.size() - 3], chain[chain.size() - 2], chain.back()}, plan.couplings.size());
                if (inserted) plan.couplings.push_back(make_countn_coupling(coupling->first[0], coupling->first[1], coupling->first[2]));
                tensors.couplings.push_back(coupling->second);
            }
            for (const std::vector<int>& set : half->sets) {
                for (const CountNChain& chain : tensors.chains) {
                    tensors.leg.push_back(get_histogram(set.back(), chain[chain.size() == 1 ? 0 : chain.size() - 2]));
                    if (chain.size() == 3) tensors.previous.push_back(get_histogram(set[0], chain[0]));
                    if (chain.size() == 5) {
                        const auto [ipairs, ichain] = plan.pairs.find_chain({chain.begin(), chain.begin() + 3});
                        const CountNTensors& pairs = plan.pairs.tensors[ipairs];
                        tensors.previous.push_back(pairs.offset + (plan.pairs.sets_index.at({set[0], set[1]}) * pairs.chains.size() + ichain) * pairs.ncomponents());
                    }
                }
            }
        }
    }
    return plan;
}


// Adds the entries of the products, summed over the primaries, to the counts,
// of shape (sets of bins, multiplets). In the rows and columns of a product, the chains of a set of
// bins follow each other, or the sets of a chain with consecutive_sets.
inline void countn_add_counts(const CountNPlan& plan, const double* values, double* counts, bool consecutive_sets = false) {
    auto get_index = [&](size_t iset, size_t nsets, size_t ichain, size_t nchains) { return consecutive_sets ? ichain * nsets + iset : iset * nchains + ichain; };
    for (const auto& [iblock, iset1, iset2] : plan.places) {
        const CountNBlock& block = plan.blocks[iblock];
        for (const CountNSum& sum : plan.sums) {
            for (const auto& [iproduct, weight] : sum.products) {
                const CountNProduct& product = plan.products[iproduct];
                const size_t nchains1 = plan.halves[0].tensors[product.first].chains.size(), nchains2 = plan.halves[1].tensors[product.second].chains.size();
                const size_t nsets1 = block.first_end - block.first_begin, nsets2 = block.second_end - block.second_begin;
                const size_t row = get_index(iset1 - block.first_begin, nsets1, sum.ichain1, nchains1), col = get_index(iset2 - block.second_begin, nsets2, sum.ichain2, nchains2);
                *counts += weight * values[product.offset + block.offset * nchains1 * nchains2 + row * nsets2 * nchains2 + col];
            }
            counts++;
        }
    }
}
