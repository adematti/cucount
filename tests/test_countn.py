"""Correctness of the N-point counts, countn, on both backends.

The oracle sums over every n-tuplet the function of its directions, and of the line of sight, computed with the Wigner 3j symbols
and the complex harmonics of scipy, while the kernel couples the histograms of the legs in real harmonics. For a few functions,
the oracle is a closed form in the scalar and triple products of the directions, free of any convention on the harmonics. Every test
runs on the CPU backend, and on the CUDA one where it is built and a GPU is visible; two more compare the backends on inputs too large
for the oracle.
"""

import itertools
from math import factorial, sqrt

import numpy as np
import pytest
from scipy.special import eval_legendre, lpmv, spherical_in

from cucount.numpy import (BinAttrs, MeshAttrs, Particles, SelectionAttrs, SplitAttrs, WeightAttrs,
                           count2, count3, countn, countn_analytic, countn_bins, countn_ells, cpu_available, cpulib)

from cuda_oracle import needs_cuda

pytestmark = pytest.mark.skipif(not cpu_available(), reason='CPU backend not built (-DCUCOUNT_BUILD_CPU=ON)')


@pytest.fixture(params=['cpu', pytest.param('cuda', marks=needs_cuda)])
def backend(request):
    return request.param


BOXSIZE = 100.
EDGES = np.linspace(5., 45., 6)


def catalog(seed, size, boxsize=BOXSIZE):
    """Particles in a box, some at zero or negative weight, as the randoms of a field."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0., boxsize, (size, 3)), rng.choice([-0.7, 0., 1., 1.3], size)


def wigner_3j(ell1, ell2, ell3, m1, m2, m3):
    if m1 + m2 + m3 != 0 or not abs(ell1 - ell2) <= ell3 <= ell1 + ell2 or abs(m1) > ell1 or abs(m2) > ell2 or abs(m3) > ell3: return 0.
    prefactor = factorial(ell1 + ell2 - ell3) * factorial(ell1 - ell2 + ell3) * factorial(-ell1 + ell2 + ell3) / factorial(ell1 + ell2 + ell3 + 1)
    for ell, m in [(ell1, m1), (ell2, m2), (ell3, m3)]: prefactor *= factorial(ell + m) * factorial(ell - m)
    total = sum((-1)**k / (factorial(k) * factorial(ell1 + ell2 - ell3 - k) * factorial(ell1 - m1 - k) * factorial(ell2 + m2 - k)
                           * factorial(ell3 - ell2 + m1 + k) * factorial(ell3 - ell1 - m2 + k))
                for k in range(max(0, ell2 - ell3 - m1, ell1 - ell3 + m2), min(ell1 + ell2 - ell3, ell1 - m1, ell2 + m2) + 1))
    return (-1)**(ell1 - ell2 - m3) * sqrt(prefactor) * total


def harmonics(ell, m, directions):
    """sqrt(4 pi) times the orthonormal harmonics."""
    norm = sqrt((2 * ell + 1) * factorial(ell - abs(m)) / factorial(ell + abs(m)))
    value = norm * lpmv(abs(m), ell, directions[:, 2]) * np.exp(1j * abs(m) * np.arctan2(directions[:, 1], directions[:, 0]))
    return value if m >= 0 else (-1)**m * value.conj()


def couple(chain, directions):
    """The components of the coupled harmonics of the directions, one after the other, for every combination of the lists of directions."""
    tensor = {m: harmonics(chain[0], m, directions[0]) for m in range(-chain[0], chain[0] + 1)}
    rank = chain[0]
    for ell, total, direction in zip(chain[1::2], chain[2::2], directions[1:]):
        leg = {m: harmonics(ell, m, direction) for m in range(-ell, ell + 1)}
        tensor = {m: sum((-1)**(total - m) * sqrt(2 * total + 1) * wigner_3j(rank, ell, total, m1, m - m1, -m) * np.multiply.outer(tensor[m1], leg[m - m1])
                         for m1 in tensor if m - m1 in leg) for m in range(-total, total + 1)}
        rank = total
    return tensor


def multiplet_function(ells, *directions, los=None):
    """The function of the n - 1 directions, and of the line of sight if any, for every combination of the lists of directions."""
    n = len(directions) + 1
    nfirst = 2 * (n // 2) - 1
    if los is None: ells = (*ells, 0) if n == 3 else (*ells, ells[nfirst - 1], 0)
    first, second, pole = ells[:nfirst], ells[nfirst:-1], ells[-1]
    first_tensor, second_tensor = couple(first, directions[:n // 2]), couple(second, directions[n // 2:])
    los_harmonics = {m: harmonics(pole, m, np.array([[0., 0., 1.]] if los is None else [los]))[0] for m in range(-pole, pole + 1)}
    return sum(wigner_3j(first[-1], second[-1], pole, m1, m2, -m1 - m2) * np.multiply.outer(first_tensor[m1], second_tensor[m2]) * los_harmonics[-m1 - m2]
               for m1 in first_tensor for m2 in second_tensor if -m1 - m2 in los_harmonics)


def is_odd(ells, n):
    """Whether the sum of the multipoles of the legs, and of the line of sight if any, is odd."""
    nfirst = 2 * (n // 2) - 1
    pole = ells[-1] if len(ells) == 2 * n - 3 else 0
    second = ells[nfirst:nfirst + 2] if n > 4 else ells[nfirst:nfirst + 1]
    # Without line of sight, the only leg of the second half of n = 4 has the multipole of the first half
    if n == 4 and len(ells) == 3: second = ells[2:]
    return (ells[0] + sum(ells[1:nfirst:2]) + sum(second) + pole) % 2 == 1


def sum_tuplets(catalog1, legs, edges, function, bins, boxsize=None, keep=None):
    """The sum over the n-tuplets, of a particle of each of the catalogues legs around particle 1, of the weights times
    ``function(position1, *directions)``, for each set of bins."""
    toret = [0.] * len(bins)
    for position1, weight1 in zip(*catalog1):
        directions, weights = [], []
        for positions, weights2 in legs:
            separations = positions - position1
            if boxsize is not None: separations = separations - boxsize * np.rint(separations / boxsize)
            distances = np.linalg.norm(separations, axis=-1)
            mask = distances > 0.
            if keep is not None: mask &= keep(position1, positions, distances)
            indices = [np.flatnonzero(mask & (distances >= low) & (distances < high)) for low, high in zip(edges[:-1], edges[1:])]
            directions.append([separations[index] / distances[index][:, None] for index in indices])
            weights.append([weights2[index] for index in indices])
        for iset, ibins in enumerate(bins):
            if not all(len(weights[ileg][ibin]) for ileg, ibin in enumerate(ibins)): continue
            product = weight1
            for ileg, ibin in enumerate(ibins): product = np.multiply.outer(product, weights[ileg][ibin])
            toret[iset] = toret[iset] + np.sum(product * function(position1, *[directions[ileg][ibin] for ileg, ibin in enumerate(ibins)]))
    return np.array(toret)


def get_los(los, position1):
    return {'x': [1., 0., 0.], 'y': [0., 1., 0.], 'z': [0., 0., 1.]}.get(los, position1 / np.linalg.norm(position1)) if los is not None else None


def check_multiplets(got, ells, n, *args, los=None, **kwargs):
    """Compare the counts with the sum over the n-tuplets."""
    for iell, ell in enumerate(ells):
        want = sum_tuplets(*args[:3], lambda position1, *directions: multiplet_function(ell, *directions, los=get_los(los, position1)), *args[3:], **kwargs)
        odd = is_odd(ell, n)
        # The function is real or imaginary
        assert np.abs(want.real if odd else want.imag).max() < 1e-10 * np.abs(want).max()
        check(got[:, iell], want.imag if odd else want.real)


def check(got, want, rtol=1e-11):
    scale = np.abs(want).max()
    assert scale > 0., 'the reference must not be empty'
    assert np.abs(got - want).max() < rtol * scale


# n, size of the catalogues, bins, functions
TUPLETS = {3: (60, EDGES, countn_ells(3, 7)),
           4: (40, EDGES, countn_ells(4, 2, parity='all') + [(7, 7, 1), (5, 3, 7), (6, 7, 6), (4, 0, 4)]),
           5: (18, np.linspace(5., 65., 6), [(0, 0, 0, 0, 0), (1, 1, 0, 1, 1), (1, 1, 1, 1, 1), (1, 1, 2, 2, 2), (1, 2, 2, 1, 2), (2, 1, 2, 1, 1), (2, 2, 4, 2, 2),
                                             (1, 0, 1, 2, 1), (0, 2, 2, 2, 1), (1, 1, 1, 0, 1), (3, 1, 3, 2, 2), (4, 3, 2, 1, 2)]),
           6: (14, np.linspace(5., 77., 7), [(0, 0, 0, 0, 0, 0, 0), (1, 1, 0, 1, 1, 1, 0), (1, 1, 1, 1, 1, 1, 1), (1, 1, 2, 1, 1, 2, 1), (1, 2, 2, 2, 1, 1, 1), (2, 1, 3, 2, 4, 2, 2),
                                             (0, 1, 1, 0, 1, 1, 2), (2, 1, 2, 1, 2, 2, 1), (1, 1, 1, 1, 0, 2, 2), (3, 1, 2, 2, 3, 1, 3)])}


@pytest.mark.parametrize('periodic', [False, True])
@pytest.mark.parametrize('n', [3, 4, 5, 6])
def test_matches_tuplet_sum(n, periodic, backend):
    size, edges, ells = TUPLETS[n]
    # The separations must stay below half of the box
    if periodic: edges = np.linspace(5., 49., len(edges))
    catalogs = [catalog(seed, size if not periodic or n < 6 else 24) for seed in (1, 2)]
    battrs, particles = BinAttrs(s=edges), [Particles(*cat) for cat in catalogs]
    kwargs = dict(mattrs=[MeshAttrs(*particles, boxsize=BOXSIZE, battrs=battrs, periodic=True, backend=backend)] * 2) if periodic else {}
    bins = countn_bins(battrs, n)
    got = countn(*particles, n=n, battrs=battrs, ells=ells, backend=backend, **kwargs)['weight']
    assert got.shape == (len(bins), len(ells))
    check_multiplets(got, ells, n, catalogs[0], [catalogs[1]] * (n - 1), edges, bins, boxsize=BOXSIZE if periodic else None)


# n: functions with a multipole of the line of sight, of both parities, odd multipoles included
POLES = {3: countn_ells(3, 2, parity='all', poles=[0, 1, 2, 3]) + [(7, 5, 4), (6, 7, 3)],
         4: [(0, 0, 0, 0, 0), (1, 1, 0, 2, 2), (1, 1, 2, 2, 2), (1, 1, 1, 1, 2), (2, 1, 2, 1, 1), (2, 2, 3, 2, 2), (1, 2, 3, 3, 4), (0, 1, 1, 2, 1), (3, 2, 2, 0, 2), (2, 2, 2, 2, 3)],
         5: [(0, 0, 0, 0, 0, 0, 0), (1, 1, 2, 1, 1, 0, 2), (1, 1, 1, 1, 1, 1, 2), (2, 1, 2, 1, 1, 2, 2), (1, 0, 1, 2, 1, 2, 1), (2, 2, 3, 1, 2, 2, 4), (1, 1, 1, 2, 1, 3, 2)],
         6: [(0, 0, 0, 0, 0, 0, 0, 0, 0), (1, 1, 2, 1, 1, 1, 1, 1, 2), (1, 1, 1, 1, 2, 2, 1, 2, 2), (1, 1, 1, 1, 1, 0, 1, 1, 1), (1, 2, 1, 1, 2, 1, 1, 0, 2)]}


@pytest.mark.parametrize('los', ['firstpoint', 'x', 'y', 'z'])
@pytest.mark.parametrize('n', [3, 4, 5, 6])
def test_line_of_sight_matches_tuplet_sum(n, los, backend):
    size, edges, _ = TUPLETS[n]
    catalogs = [catalog(seed, size) for seed in (17, 18)]
    catalogs = [(positions + [60., -20., 40.], weights) for positions, weights in catalogs]
    battrs = BinAttrs(s=edges)
    got = countn(*[Particles(*cat) for cat in catalogs], n=n, battrs=battrs, ells=POLES[n], los=los, backend=backend)['weight']
    check_multiplets(got, POLES[n], n, catalogs[0], [catalogs[1]] * (n - 1), edges, countn_bins(battrs, n), los=los)


@pytest.mark.parametrize('legs', [(0, 1), (0, 1, 0), (0, 0, 1), (0, 1, 2), (0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 2, 0), (0, 0, 1, 0, 1)])
@pytest.mark.parametrize('los', [None, 'firstpoint'])
def test_cross_correlations_match_tuplet_sum(legs, los, backend):
    n = len(legs) + 1
    edges = np.linspace(5., 65., {3: 6, 4: 5, 5: 4, 6: 5}[n])
    catalogs = [catalog(seed, size) for seed, size in zip(range(19, 23), [15, 22, 18, 20])]
    catalogs = [(positions + [60., -20., 40.], weights) for positions, weights in catalogs]
    battrs, particles = BinAttrs(s=edges), [Particles(*cat) for cat in catalogs]
    ells = POLES[n][:12] if los else TUPLETS[n][2][:6]
    bins = countn_bins(battrs, n, catalogs=legs)
    got = countn(particles[0], *[particles[1 + leg] for leg in legs], n=n, battrs=battrs, ells=ells, los=los, backend=backend)['weight']
    check_multiplets(got, ells, n, catalogs[0], [catalogs[1 + leg] for leg in legs], edges, bins, los=los)


def test_cross_bins():
    battrs = BinAttrs(s=np.linspace(0., 40., 5))
    assert len(countn_bins(battrs, 4, catalogs=(0, 1, 2))) == 4**3
    assert countn_bins(battrs, 3, catalogs=(0, 1), gap=10.).tolist() == [[0, 2], [0, 3], [1, 3], [2, 0], [3, 0], [3, 1]]
    assert countn_bins(battrs, 4, catalogs=(0, 1, 0)).tolist() == [[first, second, third] for first in range(4) for second in range(4) for third in range(first + 1, 4)]


LEVI_CIVITA = np.linalg.det(np.eye(3)[np.indices((3,) * 3).transpose(1, 2, 3, 0)])


@pytest.mark.parametrize('n, ell, los, closed', [
    (3, (4, 4), None, lambda position1, r1, r2: 3. * eval_legendre(4, r1 @ r2.T)),
    (4, (0, 0, 0), None, lambda position1, r1, r2, r3: np.ones((len(r1), len(r2), len(r3)))),
    (4, (1, 1, 0), None, lambda position1, r1, r2, r3: np.repeat(-sqrt(3.) * (r1 @ r2.T)[..., None], len(r3), axis=-1)),
    # The function is 3 i / sqrt(2) times the triple product of the directions
    (4, (1, 1, 1), None, lambda position1, r1, r2, r3: 3. / sqrt(2.) * np.einsum('ai,bj,ck,ijk->abc', r1, r2, r3, LEVI_CIVITA)),
    # Legendre polynomials of the angle to the line of sight
    (3, (3, 0, 3), 'x', lambda position1, r1, r2: np.repeat(-sqrt(7.) * eval_legendre(3, r1[:, :1]), len(r2), axis=-1)),
    (3, (0, 2, 2), 'firstpoint', lambda position1, r1, r2: np.tile(sqrt(5.) * eval_legendre(2, r2 @ position1 / np.linalg.norm(position1)), (len(r1), 1))),
    # The triple product of the two directions and the line of sight
    (3, (1, 1, 1), 'firstpoint', lambda position1, r1, r2: 3. / sqrt(2.) * np.einsum('ai,bj,k,ijk->ab', r1, r2, position1 / np.linalg.norm(position1), LEVI_CIVITA)),
])
def test_closed_forms(n, ell, los, closed, backend):
    catalogs = [catalog(seed, 40) for seed in (3, 4)]
    battrs = BinAttrs(s=EDGES)
    got = countn(*[Particles(*cat) for cat in catalogs], n=n, battrs=battrs, ells=[ell], los=los, backend=backend)['weight']
    check(got[:, 0], sum_tuplets(catalogs[0], [catalogs[1]] * (n - 1), EDGES, closed, countn_bins(battrs, n)))


def test_three_points_match_count3(backend):
    ellmax = 5
    particles = Particles(*catalog(5, 5000))
    ells = [(ell, ell, m) for ell in range(ellmax + 1) for m in range(ell + 1)]
    battrs = BinAttrs(s=EDGES, pole=(list(range(ellmax + 1)), 'firstpoint'))
    counts3 = count3(particles, particles, particles, battrs12=battrs, battrs13=battrs, ells=ells, backend='cpu')['weight']
    got = countn(particles, particles, n=3, battrs=BinAttrs(s=EDGES), ells=dict(ellmax=ellmax), backend=backend)['weight']
    bins = countn_bins(BinAttrs(s=EDGES), 3)
    for ell in range(ellmax + 1):
        # Legendre polynomials times 2 ell + 1, the orders m and -m of a pair of legs being one entry of count3
        want = sum((1 if m == 0 else 2) * counts3[bins[:, 0], bins[:, 1], ells.index((ell, ell, m))] for m in range(ell + 1))
        check(got[:, ell], (-1)**ell / sqrt(2 * ell + 1) * want, rtol=1e-10)


@pytest.mark.parametrize('los', ['firstpoint', 'y'])
def test_line_of_sight_matches_count3(los, backend):
    particles = [Particles(*catalog(seed, 1000)) for seed in (23, 24, 25)]
    ells = countn_ells(3, 4, poles=[0, 2, 4])
    projections = [(ell1, ell2, m) for ell1 in range(5) for ell2 in range(5) for m in range(min(ell1, ell2) + 1)]
    battrs = BinAttrs(s=EDGES, pole=(list(range(5)), los))
    counts3 = count3(*particles, battrs12=battrs, battrs13=battrs, ells=projections, backend='cpu')['weight']
    got = countn(*particles, n=3, battrs=BinAttrs(s=EDGES), ells=ells, los=los, backend=backend)['weight']
    # The counts of an order m of both legs are those of the order -m
    want = np.stack([sqrt(2 * ell + 1) * sum((1 if m == 0 else 2) * (-1)**m * wigner_3j(ell1, ell2, ell, m, -m, 0) * counts3[..., projections.index((ell1, ell2, m))]
                                             for m in range(min(ell1, ell2) + 1)) for ell1, ell2, ell in ells], axis=-1)
    check(got, want.reshape(got.shape), rtol=1e-10)


@pytest.mark.parametrize('n', [3, 4, 5, 6])
def test_zero_pole_is_isotropic(n, backend):
    particles = Particles(*catalog(26, 300))
    ells = countn_ells(n, 1, parity='all')
    kwargs = dict(n=n, battrs=BinAttrs(s=np.linspace(5., 45., 7)), backend=backend)
    reference = countn(particles, particles, ells=ells, **kwargs)['weight']
    check(countn(particles, particles, ells=dict(ellmax=1, parity='all', poles=[0]), los='firstpoint', **kwargs)['weight'], reference)


@pytest.mark.parametrize('los', [None, 'firstpoint'])
@pytest.mark.parametrize('n', [4, 5, 6])
def test_rotation_and_mirror(n, los, backend):
    # The observer is at the origin
    positions, weights = catalog(6, 400)
    positions = positions - [40., 45., 55.]
    rotation = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))[0]
    rotation *= np.linalg.det(rotation)
    battrs = BinAttrs(s=np.linspace(5., 45., max(n, 6)))
    ells = {parity: countn_ells(n, 2 if n < 6 else 1, parity=parity, poles=None if los is None else [0, 2]) for parity in ['even', 'odd']}

    def count(positions, ells):
        particles = Particles(positions, weights)
        return countn(particles, particles, n=n, battrs=battrs, ells=ells, los=los, backend=backend)['weight']

    for parity, sign in {'even': 1., 'odd': -1.}.items():
        reference = count(positions, ells[parity])
        check(count(positions @ rotation.T, ells[parity]), reference, rtol=1e-10)
        check(count(-positions, ells[parity]), sign * reference, rtol=1e-10)
        # Each function does not depend on the others requested, nor on their order
        check(count(positions, ells['odd'] + ells['even'])[:, [(ells['odd'] + ells['even']).index(ell) for ell in ells[parity]]], reference)
        check(count(positions, ells[parity][3:4])[:, 0], reference[:, 3])


def test_zero_multipoles_count_tuplets(backend):
    # A bin from s = 0: a particle is not a neighbour of itself
    particles = Particles(*catalog(8, 200))
    edges = np.linspace(0., 40., 5)
    battrs = BinAttrs(s=edges)
    got = countn(particles, particles, n=4, battrs=battrs, ells=[(0, 0, 0)], backend=backend)['weight'][:, 0]
    positions, weights = particles.positions, particles.get('weights')[0]
    distances = np.linalg.norm(positions[:, None] - positions, axis=-1)
    neighbours = np.array([((distances > 0.) & (distances >= low) & (distances < high)) @ weights for low, high in zip(edges[:-1], edges[1:])])
    check(got, np.array([np.sum(weights * neighbours[ibin1] * neighbours[ibin2] * neighbours[ibin3]) for ibin1, ibin2, ibin3 in countn_bins(battrs, 4)]))


@pytest.mark.parametrize('name', ['sattrs', 'veto'])
def test_selection_matches_tuplet_sum(name, backend):
    catalogs = [catalog(seed, 60) for seed in (9, 10)]
    catalogs = [(positions + [150., 0., 0.], weights) for positions, weights in catalogs]
    battrs, ell = BinAttrs(s=EDGES), (2, 1, 1)
    # Without a bound on the angle from the selection, the mesh is that of the separations
    limits = (0., 8.)

    def keep(position1, positions2, distances):
        theta = np.degrees(np.arccos(positions2 @ position1 / np.linalg.norm(positions2, axis=-1) / np.linalg.norm(position1)))
        selected = (theta >= limits[0]) & (theta <= limits[1])
        return selected if name == 'sattrs' else ~selected

    particles, selection = [Particles(*cat) for cat in catalogs], {name: SelectionAttrs(theta=limits)}
    got = countn(*particles, n=4, battrs=battrs, ells=[ell], backend=backend, **selection)['weight']
    check_multiplets(got, [ell], 4, catalogs[0], [catalogs[1]] * 3, EDGES, countn_bins(battrs, 4), keep=keep)


def test_tuning_does_not_change_the_counts():
    particles = Particles(*catalog(11, 3000))
    kwargs = dict(n=5, battrs=BinAttrs(s=EDGES), ells=dict(ellmax=2, parity='all'), backend='cpu')
    reference = countn(particles, particles, tuning={'nthreads': 1}, **kwargs)['weight']
    check(countn(particles, particles, tuning={'nthreads': 7}, **kwargs)['weight'], reference)
    for isa in cpulib.available_targets(): check(countn(particles, particles, tuning={'isa': isa}, **kwargs)['weight'], reference)


@needs_cuda
@pytest.mark.parametrize('n, size, ells, los', [
    # More primaries than a batch holds: 65536 of them, or 1 GiB
    (3, 100000, dict(ellmax=5), None),
    (4, 20000, dict(ellmax=5, parity='all'), None),
    (4, 20000, dict(ellmax=3, parity='all', poles=[0, 2]), 'firstpoint'),
    (5, 6000, dict(ellmax=5), None),
    (6, 6000, dict(ellmax=2), None)])
def test_backends_agree(n, size, ells, los):
    rng = np.random.default_rng(27)
    particles = [Particles(rng.uniform(0., 400., (size, 3)), rng.choice([-0.7, 0., 1., 1.3], size)) for _ in range(2)]
    kwargs = dict(n=n, battrs=BinAttrs(s=np.linspace(0., 50., 9)), ells=ells, los=los)
    reference, got = (countn(*particles, backend=backend, **kwargs)['weight'] for backend in ['cpu', 'cuda'])
    # Each function at its own scale
    assert got.shape == reference.shape and np.all(np.abs(reference).max(axis=0) > 0.)
    assert np.all(np.abs(got - reference) < 1e-9 * np.abs(reference).max(axis=0))


@needs_cuda
def test_backends_agree_on_many_bins():
    # More bins than the GPU sorts the pairs by, and several catalogues
    particles = [Particles(*catalog(seed, 3000)) for seed in (28, 29, 30)]
    kwargs = dict(n=3, battrs=BinAttrs(s=np.linspace(0., 45., 301)), ells=dict(ellmax=7))
    reference, got = (countn(*particles, backend=backend, **kwargs)['weight'] for backend in ['cpu', 'cuda'])
    assert np.all(np.abs(got - reference) < 1e-9 * np.abs(reference).max(axis=0))


@pytest.mark.parametrize('edges', [np.geomspace(5., 45., 6), np.array([5., 9., 10., 20., 38., 45.])])
def test_log_and_irregular_bins_match_tuplet_sum(edges, backend):
    catalogs = [catalog(seed, 40) for seed in (12, 13)]
    battrs, ell = BinAttrs(s=edges), (1, 2, 2)
    got = countn(*[Particles(*cat) for cat in catalogs], n=4, battrs=battrs, ells=[ell], backend=backend)['weight'][:, 0]
    check_multiplets(got[:, None], [ell], 4, catalogs[0], [catalogs[1]] * 3, edges, countn_bins(battrs, 4))


def test_gap(backend):
    battrs = BinAttrs(s=np.linspace(20., 160., 19))
    # The binning of the 4-point function of the DESI Y1 LRG, arXiv:2508.09133
    bins = countn_bins(battrs, 4, gap=20.)
    assert len(bins) == 220 and len(countn_bins(battrs, 4)) == 816
    assert len([ells for ells in countn_ells(4, 4, parity='odd')]) == 23
    edges = battrs.edges('s')
    assert np.all(edges[bins[:, 1:], 0] - edges[bins[:, :-1], 1] >= 20. - 1e-6)
    # A gap of a whole number of bins, and its counts among all of them
    battrs = BinAttrs(s=np.linspace(0., 40., 9))
    bins, bins_gap = countn_bins(battrs, 4).tolist(), countn_bins(battrs, 4, gap=10.).tolist()
    assert bins_gap == [ibins for ibins in bins if ibins[1] - ibins[0] >= 3 and ibins[2] - ibins[1] >= 3]
    particles = Particles(*catalog(14, 500))
    kwargs = dict(n=4, battrs=battrs, ells=dict(ellmax=2), backend=backend)
    reference = countn(particles, particles, **kwargs)['weight']
    check(countn(particles, particles, gap=10., **kwargs)['weight'], reference[[bins.index(ibins) for ibins in bins_gap]])


def test_number_of_functions():
    # As encore: 111 x 120 bins = 13320 components of the 4-point function at ellmax = 5, for example
    assert [len(countn_ells(4, 5, parity=parity)) for parity in ['even', 'odd', 'all']] == [69, 42, 111]
    assert len(countn_ells(5, 3)) == 204
    assert countn_ells(3, 2) == [(0, 0), (1, 1), (2, 2)] and countn_ells(3, 2, parity='odd') == []
    # The scalars in the products of k vectors are 1, 0, 1, 1, 3, 6 for k = 0, ..., 5
    assert [len(countn_ells(6, 1, parity=parity)) for parity in ['even', 'odd', 'all']] == [1 + 10 + 5 * 3, 10 + 6, 42]
    assert countn_ells(3, 1, parity='all', poles=[0, 1, 2]) == [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 1, 1), (1, 1, 2)]


@pytest.mark.parametrize('kwargs, error, match', [
    (dict(n=7), ValueError, 'n must be'),
    (dict(los='firstpoint'), ValueError, 'have 5 multipoles'),
    (dict(ells=[(1, 1, 0, 2, 2)]), ValueError, 'have 3 multipoles'),
    (dict(ells=[(1, 1, 0, 2, 4)], los='z'), ValueError, 'triangle'),
    (dict(ells=[(1, 1, 0, 2, 2)], los='midpoint'), ValueError, 'line of sight'),
    (dict(ells=[(1, 1, 3)]), ValueError, 'triangle'),
    (dict(ells=[(8, 8, 0)]), ValueError, 'multipoles implemented'),
    (dict(ells=[(1, 1)]), ValueError, 'have 3 multipoles'),
    (dict(n=3, ells=[(1, 2)]), ValueError, 'triangle'),
    (dict(battrs=BinAttrs(theta=np.linspace(0., 1., 5))), ValueError, 's only'),
    (dict(battrs=BinAttrs(s=EDGES, pole=([0, 2], 'firstpoint'))), ValueError, 's only'),
    (dict(wattrs=WeightAttrs(angular=dict(sep=np.linspace(0., 1., 5), weight=np.ones(5)))), ValueError, 'angular'),
])
def test_unsupported_requests_are_declined(kwargs, error, match, backend):
    particles = Particles(*catalog(15, 10))
    with pytest.raises(error, match=match):
        countn(particles, particles, **{**dict(n=4, battrs=BinAttrs(s=EDGES), ells=[(0, 0, 0)], backend=backend), **kwargs})


def test_number_of_catalogs(backend):
    particles = Particles(*catalog(15, 10))
    with pytest.raises(ValueError, match='takes 2 or n = 4 particles'):
        countn(particles, particles, particles, n=4, battrs=BinAttrs(s=EDGES), ells=[(0, 0, 0)], backend=backend)


def test_empty_requests(backend):
    particles, battrs = Particles(*catalog(16, 10)), BinAttrs(s=EDGES)
    assert countn(particles, particles, n=4, battrs=battrs, ells=[], backend=backend)['weight'].shape == (10, 0)
    assert countn(particles, particles, n=4, battrs=battrs, ells=[(0, 0, 0)], gap=100., backend=backend)['weight'].shape == (0, 1)


def test_analytic(backend):
    """The mean of the counts of uniform particles in a periodic box."""
    boxsize, battrs = 100., BinAttrs(s=np.linspace(0., 45., 6))
    size, nrealizations = 4000, 4
    mattrs = MeshAttrs(boxsize=boxsize, boxcenter=boxsize / 2., battrs=battrs, periodic=True, backend=backend)
    for n, gap, catalogs in [(3, 0., (0, 0)), (4, 9., (0, 0, 0)), (4, 0., (0, 1, 0))]:
        ells = countn_ells(n, 1)
        got = 0.
        for seed in range(nrealizations):
            particles = [Particles(catalog(seed + 100 * index, size, boxsize=boxsize)[0]) for index in range(3)]
            particles = [particles[0], *[particles[1 + index] for index in catalogs]]
            got = got + countn(*particles, n=n, battrs=battrs, ells=ells, gap=gap, mattrs=[mattrs] * n, backend=backend)['weight'] / float(size)**n / nrealizations
        want = countn_analytic(battrs, n, ells, gap=gap, mattrs=mattrs, catalogs=catalogs)
        assert got.shape == want.shape and np.allclose(want[:, 1:], 0.)
        assert np.abs(got[:, 0] / want[:, 0] - 1.).max() < 0.01
        assert (np.abs(got[:, 1:]) / want[:, :1]).max() < 0.03


def test_norm():
    """The sum over the n-tuplets of distinct particles."""
    pytest.importorskip('lsstypes')
    from cucount.types import compute_norm3, compute_normn

    particles1, particles2, particles3 = [Particles(*catalog(seed, 7)) for seed in range(3)]

    def sum_distinct(*particles):
        weights = [particle.get('weights')[0] for particle in particles]
        return sum(np.prod([weight[index] for weight, index in zip(weights, indices)]) for indices in itertools.product(range(7), repeat=len(particles))
                   if all(particles[i] is not particles[j] or indices[i] != indices[j] for i in range(len(particles)) for j in range(i)))

    for n in [3, 4, 5]:
        assert np.allclose(compute_normn(particles1, n=n), sum_distinct(*[particles1] * n))
        assert np.allclose(compute_normn(particles1, particles2, n=n), sum_distinct(particles1, *[particles2] * (n - 1)))
        assert np.allclose(compute_normn(particles1, particles1, n=n), sum_distinct(*[particles1] * n))
    legs = (particles1, particles2, particles3, particles2)
    assert np.allclose(compute_normn(*legs, n=4), sum_distinct(*legs))
    assert np.allclose(compute_normn(particles1, n=3), compute_norm3(particles1))
    assert np.allclose(compute_normn(particles1, n=3, return_sum_weights=True)[1], particles1.get('weights')[0].sum())


def test_lsstypes(backend, tmp_path):
    """The counts in lsstypes format, and the estimator of the correlation function."""
    types = pytest.importorskip('lsstypes')
    if not hasattr(types, 'CountNPoles'): pytest.skip('this lsstypes has no N-point counts')
    from cucount.types import compute_normn, countn as types_countn, countn_analytic as types_countn_analytic

    battrs = BinAttrs(s=EDGES)
    (data_positions, _), (random_positions, _), (positions3, weights3) = [catalog(seed, size) for seed, size in [(20, 300), (21, 600), (22, 200)]]
    data, randoms, particles3 = Particles(data_positions), Particles(random_positions), Particles(positions3, weights3)
    field = Particles.concatenate([Particles(data_positions, np.ones(300)), Particles(random_positions, np.full(600, -0.5))])

    for n, los, gap, particles in [(3, 'z', 5., (data,)), (4, None, 5., (data,)), (4, 'firstpoint', 0., (data, particles3)), (4, None, 5., (data, data, particles3, data)), (5, None, 0., (data,))]:
        ells = countn_ells(n, 2, poles=None if los is None else [0, 2])
        counts = types_countn(*particles, n=n, battrs=battrs, ells=ells, los=los, gap=gap, backend=backend)['weight']
        raw = countn(*(particles * 2 if len(particles) == 1 else particles), n=n, battrs=battrs, ells=ells, los=los, gap=gap, backend=backend)['weight']
        assert isinstance(counts, types.CountNPoles) and counts.ells == ells
        for iell in [0, 3, -1]: check(counts.get(ells[iell]).values('counts'), raw[:, iell])
        assert np.allclose(counts.get(ells[0]).values('norm'), compute_normn(*particles, n=n))
        bins = countn_bins(battrs, n, gap=gap, catalogs=(0, 1, 0) if len(particles) == n else None)
        assert np.allclose(counts.edges('s'), np.column_stack([EDGES[:-1], EDGES[1:]])[bins])
        analytic = types_countn_analytic(battrs, n, ells, gap=gap, mattrs=BOXSIZE, catalogs=(0, 1, 0) if len(particles) == n else None)
        assert np.allclose(analytic.edges('s'), counts.edges('s')) and analytic.ells == ells

    # The normalisation of data minus randoms is that of the data
    kwargs = dict(n=4, battrs=battrs, ells=dict(ellmax=2), backend=backend)
    with pytest.raises(ValueError, match='provide norm'): types_countn(field, **kwargs)
    FFFF = types_countn(field, norm=compute_normn(data, n=4), **kwargs)['weight']
    RRRR = types_countn(randoms, **kwargs)['weight']
    correlation = types.CountNCorrelation(FFFF=FFFF, RRRR=RRRR)
    correlation.write(tmp_path / 'correlation.h5')
    poles = types.read(tmp_path / 'correlation.h5').project()
    assert poles.ells == FFFF.ells and np.allclose(poles.value(), correlation.value().ravel())


@pytest.mark.parametrize('n, ellmax, los', [(3, 3, 'z'), (4, 2, 'z'), (3, 3, 'x')])
def test_edge_correction(n, ellmax, los, backend):
    """A function of the separations, recovered from particles in a cube that is not much larger than these."""
    types = pytest.importorskip('lsstypes')
    if not hasattr(types, 'CountNPoles'): pytest.skip('this lsstypes has no N-point counts')
    from lsstypes.types import build_product_matrixn
    from cucount.types import countn as types_countn

    # With these weights, each n-tuplet has that of the randoms times exp(k . (s_1 + ... + s_{n - 1}))
    positions = catalog(23, 2000)[0]
    wavenumber = 0.01
    exponent = wavenumber * positions[:, 'xyz'.index(los)]
    randoms, legs, primaries = Particles(positions), Particles(positions, np.exp(exponent)), Particles(positions, np.exp(-(n - 1) * exponent))
    # Thin bins, where this function varies little, between the wide ones
    battrs = BinAttrs(s=np.array([10., 11., 19., 20., 29., 30.])[:2 * (n - 1)])
    kwargs = dict(n=n, battrs=battrs, los=los, norm=1., backend=backend)
    # The products of two functions have multipoles up to the sum of theirs
    field = types_countn(primaries, legs, ells=dict(ellmax=ellmax, poles=list(range(2 * ellmax + 1))), **kwargs)['weight']
    random_counts = types_countn(randoms, ells=dict(ellmax=2 * ellmax, poles=list(range(4 * ellmax + 1))), **kwargs)['weight']
    poles = types.CountNCorrelation(**{'F' * n: field, 'R' * n: random_counts}).project()

    # exp(x mu) = sum_ell (2 ell + 1) i_ell(x) L_ell(mu) for each leg, and L_ell(mu) is (-1)^ell / sqrt(2 ell + 1) times the function of the leg and the line of sight
    iset = countn_bins(battrs, n).tolist().index([2 * leg for leg in range(n - 1)])
    separations = poles.get(poles.ells[0]).coords('s')[iset]
    list_ells = {3: [[(ell, 0, ell) for ell in range(4)], [(0, ell, ell) for ell in range(4)]],
                 4: [[(ell, 0, ell, 0, ell) for ell in range(4)], [(0, ell, ell, 0, ell) for ell in range(4)], [(0, 0, 0, ell, ell) for ell in range(4)]]}[n]
    coefficients = [np.array([(-1)**ell * np.sqrt(2. * ell + 1.) * spherical_in(ell, wavenumber * separation) for ell in range(4)]) for separation in separations]
    ells = countn_ells(n, 3, poles=list(range(7)))
    product = np.einsum('kij,i,j->k', build_product_matrixn(n, ells, *list_ells[:2]), *coefficients[:2])
    if n == 4: product = np.einsum('kij,i,j->k', build_product_matrixn(n, ells, ells, list_ells[2]), product, coefficients[2])
    want = np.array([product[ells.index(ell)] for ell in poles.ells])
    got = np.array([poles.get(ell).value()[iset] for ell in poles.ells])
    assert np.abs(got - want).max() < 2e-3
    # The shape of the cube matters: without the correction, the difference is 20 times larger
    raw = np.array([field.get(ell).value()[iset] for ell in poles.ells]) / random_counts.get(random_counts.ells[0]).value()[iset]
    assert np.abs(raw - want).max() > 4e-2
