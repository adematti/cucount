"""Correctness of the portable CPU backend.

Exercised through the public numpy API, so this covers the whole stack --
Particles packing, BinAttrs/MeshAttrs marshalling and the backend shim -- not
just the kernel. Two independent oracles are used: a numpy O(N^2) brute force,
and the CUDA backend (compare_backends of tests/cuda_oracle.py).

Requests are made with backend='cpu' explicitly: the default is 'cuda', so
without it these would pass without ever running the code under test.

The few axes the public API does not expose (scatter strategy, single
precision) are tested against cucountlib.cpu directly at the end.
"""

import concurrent.futures
import itertools

import numpy as np
import pytest

import cucount.numpy
from cucount.numpy import (BinAttrs, MeshAttrs, Particles, SelectionAttrs,
                           SplitAttrs, WeightAttrs, count2, cpu_available,
                           cpulib, cudalib, _to_c_particles)

from cuda_oracle import CUDA, compare_backends, cuda_available, needs_cuda

pytestmark = pytest.mark.skipif(
    not cpu_available(), reason='CPU backend not built (-DCUCOUNT_BUILD_CPU=ON)')


BOX = 1000.0
SMAX = 100.0
MU = np.linspace(-1.0, 1.0, 9)

EDGES = {
    'lin': np.linspace(1.0, SMAX, 21),
    'log': np.geomspace(1.0, SMAX, 21),
    # Deliberately irregular: only the generic bin policy can serve these.
    'edges': np.sort(np.r_[0.0, 3.0, 7.5, 11.0, 23.0, 24.0, 40.0, 61.5, 88.0, SMAX]),
}

# LOS is meaningless without a mu axis, so only one variant is built for 1D.
MATRIX = [c for c in itertools.product(['lin', 'log', 'edges'], [1, 2],
                                       ['z', 'midpoint', 'firstpoint',
                                        'endpoint', 'x'], [False, True])
          if not (c[1] == 1 and c[2] != 'z')]
MATRIX_IDS = [f'{k}-{n}d-{los}-{"per" if p else "nonper"}' for k, n, los, p in MATRIX]


def catalog(seed, n=800):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, BOX, (n, 3)), rng.uniform(0.5, 1.5, n)


def _bin_index(v, edges, closed=False):
    """Half-open [lo, hi) for every bin, matching the kernel; with closed, the
    last bin includes its upper edge, as the mu axis does.

    np.histogram would fold the rightmost edge into the last bin for every axis.
    """
    idx = np.searchsorted(edges, v, side='right') - 1
    upper = (v <= edges[-1]) if closed else (v < edges[-1])
    return np.where(v == edges[-1], len(edges) - 2, idx), (v >= edges[0]) & upper


def brute(pos1, w1, pos2, w2, sedges, muedges=None, los='z', periodic=False):
    d = pos2[None, :, :] - pos1[:, None, :]
    if periodic:
        d -= BOX * np.round(d / BOX)
    s = np.sqrt((d * d).sum(-1))
    w = w1[:, None] * w2[None, :]

    si, sok = _bin_index(s, sedges)
    nb = len(sedges) - 1
    if muedges is None:
        return np.bincount(si[sok], weights=w[sok], minlength=nb)

    if los == 'z':
        num, den = d[..., 2], s
    elif los == 'x':
        num, den = d[..., 0], s
    elif los == 'firstpoint':
        r1 = pos1 / np.linalg.norm(pos1, axis=1, keepdims=True)
        num = (d * r1[:, None, :]).sum(-1)
        den = s
    elif los == 'endpoint':
        r2 = pos2 / np.linalg.norm(pos2, axis=1, keepdims=True)
        num = (d * r2[None, :, :]).sum(-1)
        den = s
    else:  # midpoint: los = p1 + p2
        ell = pos2[None, :, :] + pos1[:, None, :]
        num = (d * ell).sum(-1)
        den = s * np.sqrt((ell * ell).sum(-1))
    with np.errstate(invalid='ignore', divide='ignore'):
        mu = np.where(den > 0, num / np.where(den > 0, den, 1.0), -2.0)
    mu[s == 0] = 0.0

    mi, mok = _bin_index(mu, muedges, closed=True)
    nm = len(muedges) - 1
    ok = sok & mok
    return np.bincount(si[ok] * nm + mi[ok], weights=w[ok],
                       minlength=nb * nm).reshape(nb, nm)


def setup(kind, ndim, los, periodic, seeds=(1, 2)):
    """Public-API objects plus the raw arrays the reference needs."""
    pos1, w1 = catalog(seeds[0])
    pos2, w2 = catalog(seeds[1])
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    sedges = EDGES[kind]
    battrs = (BinAttrs(s=sedges, mu=(MU, los)) if ndim == 2
              else BinAttrs(s=sedges))
    # A periodic run needs the box stated; otherwise MeshAttrs derives an
    # extent from the data, which is what non-periodic callers actually do.
    mattrs = (MeshAttrs(*particles, boxsize=BOX, battrs=battrs, periodic=True)
              if periodic else MeshAttrs(*particles, battrs=battrs))
    return particles, battrs, mattrs, (pos1, w1, pos2, w2), sedges


@pytest.mark.parametrize('kind,ndim,los,periodic', MATRIX, ids=MATRIX_IDS)
def test_matches_brute_force(kind, ndim, los, periodic):
    particles, battrs, mattrs, raw, sedges = setup(kind, ndim, los, periodic)
    got = count2(*particles, battrs=battrs, mattrs=mattrs,
                 backend='cpu')['weight']
    want = brute(*raw, sedges, MU if ndim == 2 else None, los, periodic)
    assert np.allclose(got, want, rtol=1e-9, atol=0)


@needs_cuda
@pytest.mark.parametrize('kind,ndim,los,periodic', MATRIX, ids=MATRIX_IDS)
def test_matches_cuda(kind, ndim, los, periodic):
    """The CPU counts match the CUDA ones."""
    particles, battrs, mattrs, _, _ = setup(kind, ndim, los, periodic)
    compare_backends(count2, *particles, battrs=battrs, mattrs=mattrs)


def test_autocorrelation_self_pairs():
    """Every ordered pair is visited, so s=0 self-pairs land in the first bin."""
    pos, w = catalog(3, n=500)
    p = Particles(pos, w)
    sedges = np.linspace(0.0, SMAX, 11)
    battrs = BinAttrs(s=sedges)
    mattrs = MeshAttrs(p, p, boxsize=BOX, battrs=battrs, periodic=True)
    got = count2(p, p, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    assert np.allclose(got, brute(pos, w, pos, w, sedges, periodic=True), rtol=1e-9)
    assert got[0] >= (w * w).sum() * (1 - 1e-12)


@pytest.mark.parametrize('los', ['z', 'midpoint'])
def test_self_pairs_bin_at_mu_zero(los):
    """Coincident points take mu = 0 in (s, mu) counts, on both backends."""
    pos, w = catalog(4, n=500)
    p = Particles(pos, w)
    sedges = np.linspace(0.0, SMAX, 11)
    battrs = BinAttrs(s=sedges, mu=(MU, los))
    mattrs = MeshAttrs(p, p, boxsize=BOX, battrs=battrs, periodic=True)
    got = count2(p, p, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    want = brute(pos, w, pos, w, sedges, MU, los, periodic=True)
    assert np.allclose(got, want, rtol=1e-9, atol=0)
    imu0 = np.searchsorted(MU, 0.0, side='right') - 1
    assert got[0, imu0] >= (w * w).sum() * (1 - 1e-12)
    # and the CUDA backend agrees on the convention
    if CUDA:
        compare_backends(count2, p, p, battrs=battrs, mattrs=mattrs)


@pytest.mark.parametrize('mubin', ['lin', 'custom'])
def test_pairs_along_the_line_of_sight(mubin):
    """On a lattice, pairs along the line of sight have mu = 1 from one end and
    -1 from the other: the last mu bin includes mu = 1, so that an auto count is
    symmetric in mu, on both backends."""
    # A 10^3 lattice of spacing 100 in the box; no lattice separation or mu
    # falls on an edge other than mu = -1 and 1.
    grid = np.arange(10) * BOX / 10
    pos = np.stack(np.meshgrid(grid, grid, grid, indexing='ij'), axis=-1).reshape(-1, 3)
    w = np.ones(len(pos))
    p = Particles(pos, w)
    sedges = np.linspace(60., 260., 5)
    muedges = np.linspace(-1., 1., 6) if mubin == 'lin' else np.array([-1., -0.6, 0.1, 0.5, 1.])
    battrs = BinAttrs(s=sedges, mu=(muedges, 'z'))
    mattrs = MeshAttrs(p, p, boxsize=BOX, battrs=battrs, periodic=True)
    got = count2(p, p, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    want = brute(pos, w, pos, w, sedges, muedges, 'z', periodic=True)
    assert np.allclose(got, want, rtol=1e-12, atol=0)
    if mubin == 'lin':
        assert np.array_equal(got, got[:, ::-1])
    # Each point has one neighbour at s = 100 along +z (mu = 1), one along -z (mu = -1).
    assert got[0, -1] == got[0, 0] == len(pos)
    if CUDA:
        compare_backends(count2, p, p, battrs=battrs, mattrs=mattrs)


def test_smax_much_smaller_than_box():
    """boxsize/smax = 1000: the mesh must stay O(n) cells, not (box/smax)^3."""
    pos1, w1 = catalog(5)
    rng = np.random.default_rng(6)
    # Pair each point with a nearby partner so counts are nonzero at s < 1.
    pos2 = (pos1 + rng.uniform(-0.4, 0.4, pos1.shape)) % BOX
    w2 = rng.uniform(0.5, 1.5, len(pos2))
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    sedges = np.linspace(0.0, 1.0, 6)
    battrs = BinAttrs(s=sedges)
    mattrs = MeshAttrs(*particles, boxsize=BOX, battrs=battrs, periodic=True)
    got = count2(*particles, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    want = brute(pos1, w1, pos2, w2, sedges, periodic=True)
    assert want.sum() > 0
    assert np.allclose(got, want, rtol=1e-9, atol=0)
    if CUDA:
        compare_backends(count2, *particles, battrs=battrs, mattrs=mattrs)


def test_zero_bins_is_empty_result():
    """A 1-edge array requests zero bins; both backends serve it as empty."""
    pos, w = catalog(7, n=200)
    p = Particles(pos, w)
    for battrs in (BinAttrs(s=np.array([5.0])),
                   BinAttrs(s=EDGES['lin'], mu=(np.array([0.5]), 'z'))):
        mattrs = MeshAttrs(p, p, boxsize=BOX, battrs=battrs, periodic=True)
        got = count2(p, p, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
        assert got.shape == battrs.shape and got.size == 0
        if CUDA:
            compare_backends(count2, p, p, battrs=battrs, mattrs=mattrs)


@pytest.mark.parametrize('los', ['z', 'midpoint'])
def test_single_mu_bin(los):
    """A 2-edge mu array is one linear bin, served rather than declined."""
    pos1, w1 = catalog(1)
    pos2, w2 = catalog(2)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    mu1 = np.array([-1.0, 1.0])
    battrs = BinAttrs(s=EDGES['lin'], mu=(mu1, los))
    mattrs = MeshAttrs(*particles, boxsize=BOX, battrs=battrs, periodic=True)
    got = count2(*particles, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    want = brute(pos1, w1, pos2, w2, EDGES['lin'], mu1, los, periodic=True)
    assert np.allclose(got, want, rtol=1e-9, atol=0)
    if CUDA:
        compare_backends(count2, *particles, battrs=battrs, mattrs=mattrs)


def test_thread_count_invariance(monkeypatch):
    particles, battrs, mattrs, _, _ = setup('lin', 2, 'z', True)
    ref = None
    for nt in (1, 2, 8, 16):
        monkeypatch.setenv('CUCOUNT_CPU_NTHREADS', str(nt))
        got = count2(*particles, battrs=battrs, mattrs=mattrs,
                     backend='cpu')['weight']
        if ref is None:
            ref = got
        else:
            # Reduction order varies with thread count, so this is a
            # floating-point agreement check, not bit-for-bit reproducibility.
            assert np.allclose(got, ref, rtol=1e-12, atol=0)


def test_simd_targets_agree():
    """Every compiled ISA must produce the same answer."""
    particles, battrs, mattrs, _, _ = setup('log', 2, 'midpoint', True)

    reached, results = [], []
    try:
        for name in cpulib.available_targets():
            if cpulib.set_target(name) is None:
                continue
            actual = cpulib.current_target()
            if actual in reached:
                continue  # not compiled in; dispatch fell back to one already seen
            reached.append(actual)
            results.append(count2(*particles, battrs=battrs, mattrs=mattrs,
                                  backend='cpu')['weight'])
    finally:
        cpulib.set_target('')

    if len(reached) < 2:
        pytest.skip(f'only {reached} compiled in (a CUCOUNT_CPU_NATIVE_ONLY build?): nothing to compare')
    for name, res in zip(reached[1:], results[1:]):
        assert np.allclose(res, results[0], rtol=1e-12, atol=0), \
            f'{name} disagrees with {reached[0]}'


def test_irregular_edges_still_served():
    """A near-linear grid perturbed past tolerance must take the generic
    policy (the classification now happens in the C++ lowering)."""
    pos1, w1 = catalog(1)
    pos2, w2 = catalog(2)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    sedges = EDGES['lin'].copy()
    sedges[5] += 1e-3
    battrs = BinAttrs(s=sedges)
    mattrs = MeshAttrs(*particles, boxsize=BOX, battrs=battrs, periodic=True)
    got = count2(*particles, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    want = brute(pos1, w1, pos2, w2, sedges, periodic=True)
    assert np.allclose(got, want, rtol=1e-9, atol=0)


# What neither kernel can serve is a property of the kernels, not of a
# backend, so it is checked once in the frontend before a backend is chosen.
# These tests assert that: the same request is refused the same way whichever
# backend is asked, which is what stops one declining by name while the other
# quietly computes something else.
LIMITS = ['spin components', 'angular weights', 'ell above MAX_POLE',
          'too many ells', 'no line of sight']


def _limit_request(feature, n=200):
    """A fully-formed count2 request that neither kernel can serve."""
    rng = np.random.default_rng(10)
    pos1, w1 = catalog(11, n)
    pos2, w2 = catalog(12, n)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    kw = dict(battrs=BinAttrs(s=EDGES['lin']))

    if feature == 'spin components':
        # Spin itself is served; the projection both kernels share takes 2.
        particles = (Particles(pos1, w1, spin_values=rng.uniform(-1, 1, n)),
                     Particles(pos2, w2))
        match = 'spin'
    elif feature == 'angular weights':
        # 1D is served; count2 has one angle per pair, so nothing else is.
        sep = np.linspace(0.0, 5.0, 11)
        kw['wattrs'] = WeightAttrs(angular=dict(sep=[sep, sep],
                                                weight=np.ones((sep.size, sep.size))))
        match = 'angular'
    elif feature == 'ell above MAX_POLE':
        # The Legendre cache is indexed BY ell, so the largest ell is the
        # bound -- not how many were asked for. A single ell = 10 used to pass
        # every check and write past the cache on both backends.
        kw['battrs'] = BinAttrs(s=EDGES['lin'],
                                pole=(np.array([10]), 'firstpoint'))
        match = 'ell'
    elif feature == 'no line of sight':
        # mu is taken along a line of sight: an empty name is refused, where
        # CUDA and the scalar CPU path used to return mu = 0 for every pair.
        kw['battrs'] = BinAttrs(s=EDGES['lin'], mu=(np.linspace(-1., 1., 11), ''))
        match = 'line of sight'
    else:
        kw['battrs'] = BinAttrs(s=EDGES['lin'],
                                pole=(np.arange(0, 12), 'firstpoint'))
        match = 'multipoles'

    kw.setdefault('mattrs', MeshAttrs(*particles, battrs=kw['battrs']))
    return particles, kw, match


@pytest.mark.parametrize('backend', ['cpu', 'cuda'])
@pytest.mark.parametrize('feature', LIMITS)
def test_kernel_limits_are_declined_on_every_backend(feature, backend):
    """Refused before a backend is chosen, so both refuse identically, even without the CUDA backend built."""
    particles, kw, match = _limit_request(feature)
    with pytest.raises(ValueError, match=match):
        count2(*particles, backend=backend, **kw)


@pytest.mark.parametrize('lib_name', ['cpu', 'cuda'])
@pytest.mark.parametrize('feature', LIMITS)
def test_kernel_limits_are_declined_by_the_extension_itself(feature, lib_name):
    """The same limits, asked of the extension with the shim stepped over.

    The test above never reaches C++: the frontend refuses first, so the
    backstop in each binding's validate() is what nothing exercised. It is not
    decoration -- the Legendre cache is a fixed-size stack array indexed by
    ell, so an ell past MAX_POLE arriving here writes off the end of it, and
    cucountlib is an importable module that any caller can reach directly.
    """
    lib = {'cpu': cpulib, 'cuda': cudalib}[lib_name]
    if lib is None or (lib_name == 'cuda' and not CUDA):
        pytest.skip(f'{lib_name} extension not built')
    particles, kw, match = _limit_request(feature)
    cparticles = [_to_c_particles(p) for p in particles]
    wattrs = kw.get('wattrs') or WeightAttrs()
    with pytest.raises(Exception, match=match):
        lib.count2(*cparticles, kw['mattrs']._to_c(), kw['battrs'],
                   wattrs=wattrs._to_c())


@pytest.mark.parametrize('ells', [[0, 2, 4], [0, 2, 8], list(range(0, 9))])
def test_multipoles_up_to_max_pole_are_served(ells):
    """The bound is ell <= MAX_POLE; everything at or under it must run."""
    particles, kw, raw = _pole_setup(ells)
    got = count2(*particles, backend='cpu', **kw)['weight']
    assert got.shape[-1] == len(ells)
    assert np.any(got)


def test_unbuilt_backend_is_declined(monkeypatch):
    """Requesting cpu without the extension built must name the build flag."""
    pos, w = catalog(13, n=100)
    p = Particles(pos, w)
    battrs = BinAttrs(s=EDGES['lin'])
    mattrs = MeshAttrs(p, p, battrs=battrs)
    monkeypatch.setattr(cucount.numpy, 'cpulib', None)
    with pytest.raises(NotImplementedError, match='not built'):
        count2(p, p, battrs=battrs, mattrs=mattrs, backend='cpu')


def test_rejects_unknown_backend():
    pos, w = catalog(9, n=200)
    p = Particles(pos, w)
    battrs = BinAttrs(s=EDGES['lin'])
    mattrs = MeshAttrs(p, p, boxsize=BOX, battrs=battrs, periodic=True)
    with pytest.raises(ValueError, match='backend must be one of'):
        count2(p, p, battrs=battrs, mattrs=mattrs, backend='gpu')


def test_backend_env_var(monkeypatch):
    """CUCOUNT_BACKEND selects the backend when no keyword is given."""
    particles, battrs, mattrs, raw, sedges = setup('lin', 1, 'z', True)
    monkeypatch.setenv('CUCOUNT_BACKEND', 'cpu')
    got = count2(*particles, battrs=battrs, mattrs=mattrs)['weight']
    assert np.allclose(got, brute(*raw, sedges, periodic=True), rtol=1e-9)


def test_default_backend_follows_visible_gpus(monkeypatch):
    """With no keyword and no CUCOUNT_BACKEND, a process without a GPU runs on the CPU."""
    monkeypatch.delenv('CUCOUNT_BACKEND', raising=False)
    if cuda_available():
        monkeypatch.setattr(cucount.numpy.cudalib, 'device_count', lambda: 0)
    assert cucount.numpy._resolve_backend() == 'cpu'
    particles, battrs, mattrs, raw, sedges = setup('lin', 1, 'z', True)
    got = count2(*particles, battrs=battrs, mattrs=mattrs)['weight']
    assert np.allclose(got, brute(*raw, sedges, periodic=True), rtol=1e-9)
    # and the mesh is sized for the CPU kernel
    assert np.all(MeshAttrs(*particles, battrs=battrs).meshsize
                  == MeshAttrs(*particles, battrs=battrs, backend='cpu').meshsize)
    if cuda_available():
        monkeypatch.setattr(cucount.numpy.cudalib, 'device_count', lambda: 1)
        assert cucount.numpy._resolve_backend() == 'cuda'


# --- axes the public API does not expose -----------------------------------

@pytest.mark.parametrize('kind,ndim', [('lin', 1), ('log', 1), ('edges', 1),
                                       ('lin', 2), ('log', 2)])
def test_scatter_strategies_agree(kind, ndim):
    """Both histogram strategies must give identical answers."""
    pos1, w1 = catalog(1)
    pos2, w2 = catalog(2)
    particles, battrs, mattrs, _, _ = setup(kind, ndim, 'z', True)
    kw = dict(battrs=battrs, mattrs=mattrs, backend='cpu')
    a = count2(*particles, tuning={'scatter': 'scalar', 'nthreads': 4}, **kw)['weight']
    b = count2(*particles, tuning={'scatter': 'binmajor', 'nthreads': 4}, **kw)['weight']
    # Non-triviality first: two dead kernels agree on all-zeros, which is how a
    # stale build once passed this test.
    assert a.sum() > 0
    assert np.allclose(a, b, rtol=1e-12, atol=0)


@pytest.mark.parametrize('ndim', [1, 2])
def test_float32_close_to_double(ndim):
    particles, battrs, mattrs, _, _ = setup('lin', ndim, 'z', True)
    kw = dict(battrs=battrs, mattrs=mattrs, backend='cpu')
    f64 = count2(*particles, tuning={'float32': False, 'nthreads': 4}, **kw)['weight']
    f32 = count2(*particles, tuning={'float32': True, 'nthreads': 4}, **kw)['weight']
    assert f64.sum() > 0  # see test_scatter_strategies_agree
    # Single precision moves pairs across bin edges, so compare loosely and
    # scale the floor to the typical bin population.
    assert np.allclose(f32, f64, rtol=2e-2, atol=1e-2 * f64.mean())


# ---------------------------------------------------------------------------
# Tuning plumbing: flat dict addressed to the selected backend, unknown keys
# rejected by name.
# ---------------------------------------------------------------------------

def test_tuning_unknown_keys_rejected():
    particles, battrs, mattrs, _, _ = setup('lin', 1, 'z', True)
    kw = dict(battrs=battrs, mattrs=mattrs)
    with pytest.raises(ValueError, match='bogus'):
        count2(*particles, backend='cpu', tuning={'bogus': 1}, **kw)
    # The CUDA key check runs before any kernel launch, so it needs no GPU.
    with pytest.raises(ValueError, match='isa'):
        count2(*particles, backend='cuda', tuning={'isa': 'AVX2'}, **kw)


def test_tuning_does_not_change_results():
    particles, battrs, mattrs, _, _ = setup('lin', 2, 'midpoint', True)
    kw = dict(battrs=battrs, mattrs=mattrs, backend='cpu')
    want = count2(*particles, **kw)['weight']
    got = count2(*particles, tuning={'nthreads': 2, 'scatter': 'binmajor'}, **kw)['weight']
    assert np.allclose(got, want, rtol=1e-12, atol=0)


def test_tuning_isa_pins_and_restores():
    particles, battrs, mattrs, _, _ = setup('lin', 1, 'z', True)
    kw = dict(battrs=battrs, mattrs=mattrs, backend='cpu')
    before = cpulib.current_target()
    want = count2(*particles, **kw)['weight']
    # The narrowest attainable target is always compiled in, so it is a safe pin.
    isa = cpulib.available_targets()[-1]
    got = count2(*particles, tuning={'isa': isa}, **kw)['weight']
    assert np.allclose(got, want, rtol=1e-9, atol=0)
    # Automatic selection must be restored after the call, error or not.
    assert cpulib.current_target() == before
    with pytest.raises(ValueError, match='unknown or unavailable'):
        count2(*particles, tuning={'isa': 'NOT_AN_ISA'}, **kw)
    assert cpulib.current_target() == before
    # The extension refuses it too, when called directly
    with pytest.raises(ValueError, match='unknown or unavailable'):
        cpulib.count2(*[_to_c_particles(particle) for particle in particles], mattrs._to_c(), battrs, isa='NOT_AN_ISA')
    assert cpulib.current_target() == before


def test_tuning_isa_pins_among_concurrent_counts():
    """Counts with and without a pinned target, from several threads at once, each give the counts of the automatic
    target, and the automatic choice comes back after them."""
    particles, battrs, mattrs, _, _ = setup('lin', 2, 'midpoint', True)
    kw = dict(battrs=battrs, mattrs=mattrs, backend='cpu')
    before = cpulib.current_target()
    want = count2(*particles, **kw)['weight']
    tunings = [{'nthreads': 2, 'isa': cpulib.available_targets()[-1]}, {'nthreads': 2}] * 4
    with concurrent.futures.ThreadPoolExecutor(4) as executor:
        results = list(executor.map(lambda tuning: count2(*particles, tuning=tuning, **kw)['weight'], tunings))
    for result in results:
        assert np.allclose(result, want, rtol=1e-9, atol=0)
    assert cpulib.current_target() == before


def test_nthreads_keyword_deprecated():
    particles, battrs, mattrs, _, _ = setup('lin', 1, 'z', True)
    with pytest.warns(DeprecationWarning, match='tuning'):
        count2(*particles, battrs=battrs, mattrs=mattrs, backend='cpu', nthreads=2)


# ---------------------------------------------------------------------------
# Spin (galaxy-shear / shear-shear): the SIMD cull is unchanged and surviving
# lanes take the scalar projection shared with CUDA (include/cmath.h).
# ---------------------------------------------------------------------------

def _unit_catalog(seed, n=500):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    w = rng.uniform(0.5, 1.5, n)
    e = rng.normal(0., 0.2, (n, 2))
    return p, w, e


def _spin_projection(r1, r2, components, spin, particle):
    """
    The (plus, cross) components, of shape (n1, n2), of the spins of catalogue ``particle`` (1 or 2), of shape (n, 2).
    By trigonometry, unlike project_spin (include/cmath.h): each spin is rotated by the position angle, at its own
    particle and from north through east, of the direction from particle 1 to particle 2.

    r1 (n1, 3), r2 (n2, 3): unit vectors.
    """
    origin = np.broadcast_to(r1[:, None, :] if particle == 1 else r2[None, :, :], (len(r1), len(r2), 3))
    components = components[:, None, :] if particle == 1 else components[None, :, :]
    diff = r2[None, :, :] - r1[:, None, :]
    east = np.cross(np.array([0., 0., 1.]), origin)
    east /= np.linalg.norm(east, axis=-1, keepdims=True)
    north = np.cross(origin, east)
    # Particles in the same direction have no position angle: 0
    phi = np.where((diff == 0.).all(axis=-1), 0., np.arctan2((diff * east).sum(axis=-1), (diff * north).sum(axis=-1)))
    cos, sin = np.cos(spin * phi), np.sin(spin * phi)
    return -(components[..., 0] * cos + components[..., 1] * sin), components[..., 0] * sin - components[..., 1] * cos


def _brute_multi(pos1, pos2, wmats, sedges, muedges=None, los='z'):
    """Bin several (n1, n2) pair-weight matrices at once (non-periodic)."""
    d = pos2[None, :, :] - pos1[:, None, :]
    s = np.sqrt((d * d).sum(-1))
    si, ok = _bin_index(s, sedges)
    nb = len(sedges) - 1
    shape, idx = (nb,), si
    if muedges is not None:
        if los == 'z':
            num, den = d[..., 2], s
        else:
            ell = pos2[None, :, :] + pos1[:, None, :]
            num = (d * ell).sum(-1)
            den = s * np.sqrt((ell * ell).sum(-1))
        with np.errstate(invalid='ignore', divide='ignore'):
            mu = np.where(den > 0, num / np.where(den > 0, den, 1.0), -2.0)
        mu[s == 0] = 0.0
        mi, mok = _bin_index(mu, muedges, closed=True)
        nm = len(muedges) - 1
        ok = ok & mok
        shape, idx = (nb, nm), si * nm + mi
    return [np.bincount(idx[ok], weights=w[ok],
                        minlength=nb * (shape[1] if muedges is not None else 1)
                        ).reshape(shape) for w in wmats]


def _spin_setup(mode, ndim, seeds=(1, 2), spins=(2, 2)):
    pos1, w1, e1 = _unit_catalog(seeds[0])
    pos2, w2, e2 = _unit_catalog(seeds[1])
    s1, s2 = mode[0] == 's', mode[1] == 's'
    particles = (Particles(pos1, w1, spin_values=e1 if s1 else None),
                 Particles(pos2, w2, spin_values=e2 if s2 else None))
    wattrs = WeightAttrs(spin=(spins[0] if s1 else 0, spins[1] if s2 else 0))
    sedges = np.linspace(0.05, 1.5, 11)
    muedges = np.linspace(-1., 1., 7)
    battrs = (BinAttrs(s=sedges, mu=(muedges, 'z')) if ndim == 2
              else BinAttrs(s=sedges))
    mattrs = MeshAttrs(*particles, battrs=battrs)

    # Reference channels, CUDA add_weight2 formulas (cross*plus included).
    w = w1[:, None] * w2[None, :]
    if s1:
        p1, x1 = _spin_projection(pos1, pos2, e1, spins[0], 1)
    if s2:
        p2, x2 = _spin_projection(pos1, pos2, e2, spins[1], 2)
    if s1 and s2:
        names = ['weight_plus_plus', 'weight_plus_cross', 'weight_cross_cross', 'weight']
        wmats = [w * p1 * p2, w * x1 * p2, w * x1 * x2, w]
    elif s1:
        names, wmats = ['weight_plus', 'weight_cross', 'weight'], [w * p1, w * x1, w]
    else:
        names, wmats = ['weight_plus', 'weight_cross', 'weight'], [w * p2, w * x2, w]
    want = _brute_multi(pos1, pos2, wmats, sedges,
                        muedges if ndim == 2 else None)
    kw = dict(battrs=battrs, mattrs=mattrs, wattrs=wattrs)
    return particles, kw, names, want


@pytest.mark.parametrize('spins', [(2, 2), (1, 3), (4, 2)])
@pytest.mark.parametrize('ndim', [1, 2])
@pytest.mark.parametrize('mode', ['gs', 'sg', 'ss'])
def test_spin_matches_brute_force(mode, ndim, spins):
    particles, kw, names, want = _spin_setup(mode, ndim, spins=spins)
    got = count2(*particles, backend='cpu', **kw)
    assert sorted(got) == sorted(names)
    for name, ref in zip(names, want):
        scale = np.abs(ref).max()
        assert np.allclose(got[name], ref, rtol=1e-9, atol=1e-12 * scale), name


@pytest.mark.parametrize('backend', ['cpu', pytest.param('cuda', marks=needs_cuda)])
@pytest.mark.parametrize('axis', ['s', 'theta'])
def test_spin_of_self_pairs(axis, backend):
    """The pairs of a particle with itself have a position angle of 0."""
    positions, weights, spins = _unit_catalog(3)
    particles = Particles(positions, weights, spin_values=spins)
    # On the sphere, s = 2 sin(theta / 2)
    theta = np.linspace(0., 60., 7)
    edges = 2. * np.sin(np.radians(theta) / 2.)
    battrs = BinAttrs(**({'s': edges} if axis == 's' else {'theta': theta}))
    got = count2(particles, particles, battrs=battrs, wattrs=WeightAttrs(spin=(2, 2)), backend=backend)
    plus1, cross1 = _spin_projection(positions, positions, spins, 2, 1)
    plus2, cross2 = _spin_projection(positions, positions, spins, 2, 2)
    pair_weights = weights[:, None] * weights[None, :]
    want = _brute_multi(positions, positions, [pair_weights * plus1 * plus2, pair_weights * cross1 * plus2, pair_weights * cross1 * cross2, pair_weights], edges)
    for name, reference in zip(['weight_plus_plus', 'weight_plus_cross', 'weight_cross_cross', 'weight'], want):
        assert np.allclose(got[name], reference, rtol=1e-9, atol=1e-12 * np.abs(want[0]).max()), name


@pytest.mark.parametrize('float32', [False, True])
@pytest.mark.parametrize('spin', [2, 1])
@pytest.mark.parametrize('axes', ['s', 'theta', 'smu', 'spole', 'rppi'])
@pytest.mark.parametrize('splits', [None, 'jackknife', 'matrix'])
def test_spin_auto_visits_pairs_once(axes, splits, spin, float32):
    """The same catalogue twice, whose pairs are visited once, gives the counts of two equal catalogues."""
    positions, weights, spins = _unit_catalog(4)
    nsplits = 3
    kwargs = dict(splits=np.arange(weights.size) % nsplits) if splits else {}
    particles = Particles(positions, weights, spin_values=spins, **kwargs)
    s, mu = np.linspace(0., 1.5, 11), np.linspace(-1., 1., 6)
    battrs = {'s': dict(s=s), 'theta': dict(theta=np.linspace(0., 80., 11)), 'smu': dict(s=s, mu=(mu, 'z')),
              'spole': dict(s=s, pole=(np.arange(5), 'z')), 'rppi': dict(rp=(s, 'z'), pi=(1.5 * mu, 'z'))}[axes]
    kwargs = dict(battrs=BinAttrs(**battrs), wattrs=WeightAttrs(spin=(spin, spin)), backend='cpu', tuning=dict(float32=float32))
    if splits: kwargs.update(spattrs=SplitAttrs(mode=splits, nsplits=nsplits))
    got = count2(particles, particles, **kwargs)
    want = count2(particles, particles.clone(), **kwargs)
    assert list(got) == ['weight_plus_plus', 'weight_plus_cross', 'weight_cross_cross', 'weight']
    for name in got:
        assert np.any(want[name])
        np.testing.assert_allclose(got[name], want[name], rtol=0., atol=(1e-4 if float32 else 1e-11) * np.abs(want['weight']).max(), err_msg=name)


@needs_cuda
@pytest.mark.parametrize('spins', [(2, 2), (1, 3)])
@pytest.mark.parametrize('ndim', [1, 2])
@pytest.mark.parametrize('mode', ['gs', 'ss'])
def test_spin_matches_cuda(mode, ndim, spins):
    particles, kw, names, _ = _spin_setup(mode, ndim, spins=spins)
    cpu = count2(*particles, backend='cpu', **kw)
    cuda = count2(*particles, backend='cuda', **kw)
    for name in names:
        # Near-cancelling bins amplify the rounding, which differs between
        # the two; hence the atol scaled to the channel.
        scale = np.abs(cuda[name]).max()
        np.testing.assert_allclose(cpu[name], cuda[name],
                                   rtol=1e-7, atol=1e-10 * scale,
                                   err_msg=name)


# ---------------------------------------------------------------------------
# Bitwise (PIP) and negative weights: the pair weight stops factorizing as
# w1 * w2. The kernel computes it in vectors, as the shared
# pair_bitwise_weight (include/cmath.h) does.
# ---------------------------------------------------------------------------

def _pip_reference(bits1, bits2, bw):
    """(n1, n2) PIP pair weights, mirroring pair_bitwise_weight exactly."""
    from cucount.numpy import popcount
    nb = bw.noffset + sum(popcount(b1[:, None] & b2[None, :])
                          for b1, b2 in zip(bits1, bits2))
    w = bw.nrealizations / np.where(nb == 0, 1, nb)
    if bw.p_correction_nbits is not None:
        c1 = sum(popcount(b) for b in bits1)
        c2 = sum(popcount(b) for b in bits2)
        w = w / np.asarray(bw.p_correction_nbits)[c1[:, None], c2[None, :]]
    return np.where(nb == 0, bw.default_value, w)


def _pip_setup(mode, ndim, seeds=(1, 2), n=400):
    rng = np.random.default_rng(20)
    pos1, w1 = catalog(seeds[0], n)
    pos2, w2 = catalog(seeds[1], n)
    bits1 = [rng.integers(0, 0xffffffff, n, dtype=np.uint64) for _ in range(2)]
    bits2 = [rng.integers(0, 0xffffffff, n, dtype=np.uint64) for _ in range(2)]
    # Small negative weights keep the bins clear of cancellation.
    nw1, nw2 = rng.uniform(0., 0.1, n), rng.uniform(0., 0.1, n)

    extra = [nw1, nw2] if mode == 'pip-negative' else [None, None]
    # A float array after the bitwise ones is read as a negative weight.
    particles = (Particles(pos1, [w1] + bits1 + ([extra[0]] if extra[0] is not None else [])),
                 Particles(pos2, [w2] + bits2 + ([extra[1]] if extra[1] is not None else [])))
    correction = mode != 'pip-nocorrection'
    wattrs = WeightAttrs(bitwise=dict(weights=bits1, p_correction_nbits=correction))

    sedges = EDGES['lin']
    muedges = np.linspace(-1., 1., 5)
    battrs = (BinAttrs(s=sedges, mu=(muedges, 'z')) if ndim == 2
              else BinAttrs(s=sedges))
    mattrs = MeshAttrs(*particles, battrs=battrs)

    w = w1[:, None] * w2[None, :]
    w = w * _pip_reference(bits1, bits2, wattrs.bitwise)
    if mode == 'pip-negative':
        w = w - nw1[:, None] * nw2[None, :]
    want = _brute_multi(pos1, pos2, [w], sedges,
                        muedges if ndim == 2 else None)[0]
    kw = dict(battrs=battrs, mattrs=mattrs, wattrs=wattrs)
    return particles, kw, want


@pytest.mark.parametrize('ndim', [1, 2])
@pytest.mark.parametrize('mode', ['pip', 'pip-nocorrection', 'pip-negative'])
def test_bitwise_matches_brute_force(mode, ndim):
    particles, kw, want = _pip_setup(mode, ndim)
    got = count2(*particles, backend='cpu', **kw)['weight']
    scale = np.abs(want).max()
    assert np.allclose(got, want, rtol=1e-9, atol=1e-12 * scale)


@needs_cuda
@pytest.mark.parametrize('ndim', [1, 2])
@pytest.mark.parametrize('mode', ['pip', 'pip-negative'])
def test_bitwise_matches_cuda(mode, ndim):
    """Popcount math is exact on both sides, so the tight tolerance of compare_backends holds."""
    particles, kw, _ = _pip_setup(mode, ndim)
    compare_backends(count2, *particles, **kw)


# ---------------------------------------------------------------------------
# Angular (PIP) upweights: 1D tables, applied per surviving lane via the
# lookup_angular_weight shared with CUDA (include/cmath.h).
# ---------------------------------------------------------------------------

def _angular_reference(ct, angular):
    """(n1, n2) angular weights, mirroring the shared 1D lookup: linear
    interpolation over sep points, piecewise-constant over edges, 1 outside."""
    state = angular._to_c()  # axes converted to ascending cos(theta)
    wt = state['weight']
    w = np.ones_like(ct)
    if angular.tabulation == 'sep':
        sep = state['sep'][0]
        inside = (ct >= sep[0]) & (ct <= sep[-1])
        w[inside] = np.interp(ct[inside], sep, wt)
    else:
        e = state['edges'][0]
        inside = (ct >= e[0]) & (ct < e[-1])
        idx = np.clip(np.searchsorted(e, ct, side='right') - 1, 0, wt.size - 1)
        w[inside] = wt[idx[inside]]
    return w


@pytest.mark.parametrize('tabulation', ['sep', 'edges'])
def test_angular_matches_brute_force(tabulation):
    pos1, w1, _ = _unit_catalog(1)
    pos2, w2, _ = _unit_catalog(2)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    # Tabulate only to 60 deg so pairs beyond it exercise the weight-1 branch.
    theta = np.linspace(0., 60., 41)
    table = 1. + 0.5 * np.exp(-theta / 20.)
    if tabulation == 'sep':
        wattrs = WeightAttrs(angular=dict(sep=theta, weight=table))
    else:
        wattrs = WeightAttrs(angular=dict(edges=theta, weight=table[:-1]))
    sedges = np.linspace(0.05, 1.5, 11)
    battrs = BinAttrs(s=sedges)
    mattrs = MeshAttrs(*particles, battrs=battrs)

    ct = pos1 @ pos2.T
    w = w1[:, None] * w2[None, :] * _angular_reference(ct, wattrs.angular)
    want = _brute_multi(pos1, pos2, [w], sedges)[0]

    got = count2(*particles, battrs=battrs, mattrs=mattrs, wattrs=wattrs,
                 backend='cpu')['weight']
    scale = np.abs(want).max()
    assert np.allclose(got, want, rtol=1e-9, atol=1e-12 * scale)


@needs_cuda
@pytest.mark.parametrize('tabulation', ['sep', 'edges'])
def test_angular_matches_cuda(tabulation):
    """Both backends run the same shared lookup, so the tolerance of compare_backends holds."""
    pos1, w1, _ = _unit_catalog(1)
    pos2, w2, _ = _unit_catalog(2)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    theta = np.linspace(0., 60., 41)
    table = 1. + 0.5 * np.exp(-theta / 20.)
    kw = dict(sep=theta, weight=table) if tabulation == 'sep' else \
         dict(edges=theta, weight=table[:-1])
    wattrs = WeightAttrs(angular=kw)
    battrs = BinAttrs(s=np.linspace(0.05, 1.5, 11))
    mattrs = MeshAttrs(*particles, battrs=battrs)
    compare_backends(count2, *particles, battrs=battrs, mattrs=mattrs, wattrs=wattrs)


@pytest.mark.parametrize('path', ['kernel', 'generic', pytest.param('cuda', marks=needs_cuda)])
def test_angular_weight_of_self_pairs(path):
    """A particle is at theta = 0 from itself, in a table that starts there, even when the
    dot product of its unit vector with itself rounds above 1."""
    pos, w = catalog(27, 5000)
    unit = pos / np.linalg.norm(pos, axis=-1, keepdims=True)
    assert np.any(np.sum(unit**2, axis=-1) > 1.)
    particles = Particles(pos, w)
    axes = {'s': np.array([0., 1e-6]), 'mu': (np.linspace(-1., 1., 3), 'midpoint')}
    # The order (mu, s) takes the generic path
    battrs = BinAttrs(**{name: axes[name] for name in (['mu', 's'] if path == 'generic' else ['s', 'mu'])})
    backend = 'cuda' if path == 'cuda' else 'cpu'
    got = count2(particles, particles, battrs=battrs, mattrs=MeshAttrs(particles, battrs=battrs, backend=backend, meshsize=10),
                 wattrs=WeightAttrs(angular=dict(sep=np.linspace(0., 3., 30), weight=np.linspace(2., 1., 30))), backend=backend)['weight']
    assert np.allclose(got.sum(), 2. * np.sum(w**2), rtol=1e-9, atol=0)


@needs_cuda
def test_all_weight_schemes_combined_match_cuda():
    """individual + bitwise + angular + negative together, in the CUDA order."""
    rng = np.random.default_rng(30)
    n = 400
    pos1, w1 = catalog(1, n)
    pos2, w2 = catalog(2, n)
    bits1 = [rng.integers(0, 0xffffffff, n, dtype=np.uint64) for _ in range(2)]
    bits2 = [rng.integers(0, 0xffffffff, n, dtype=np.uint64) for _ in range(2)]
    nw1, nw2 = rng.uniform(0., 0.1, n), rng.uniform(0., 0.1, n)
    particles = (Particles(pos1, [w1] + bits1 + [nw1]),
                 Particles(pos2, [w2] + bits2 + [nw2]))
    theta = np.linspace(0., 30., 16)
    wattrs = WeightAttrs(bitwise=dict(weights=bits1),
                         angular=dict(sep=theta, weight=1. + theta / 60.))
    battrs = BinAttrs(s=EDGES['lin'])
    mattrs = MeshAttrs(*particles, battrs=battrs)
    compare_backends(count2, *particles, battrs=battrs, mattrs=mattrs, wattrs=wattrs)


# ---------------------------------------------------------------------------
# Multipole (pole) binning: mu is computed but not binned, and each pair adds
# (2 ell + 1) P_ell(mu) into the nells bins that follow its s bin, using the
# set_legendre shared with CUDA (include/cmath.h).
# ---------------------------------------------------------------------------

def _pole_reference(pos1, w1, pos2, w2, sedges, ells, los='firstpoint'):
    """(nsbins, nells) multipole counts, non-periodic."""
    d = pos2[None, :, :] - pos1[:, None, :]
    s = np.sqrt((d * d).sum(-1))
    if los == 'firstpoint':
        hat = pos1 / np.linalg.norm(pos1, axis=-1, keepdims=True)
        num = np.einsum('ijk,ik->ij', d, hat)
    elif los == 'endpoint':
        hat = pos2 / np.linalg.norm(pos2, axis=-1, keepdims=True)
        num = np.einsum('ijk,jk->ij', d, hat)
    else:  # midpoint
        ell_ = pos2[None, :, :] + pos1[:, None, :]
        num = (d * ell_).sum(-1)
        s = s * 1.0
    with np.errstate(invalid='ignore', divide='ignore'):
        if los == 'midpoint':
            ell_ = pos2[None, :, :] + pos1[:, None, :]
            den = s * np.sqrt((ell_ * ell_).sum(-1))
        else:
            den = s
        mu = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    mu[s == 0] = 0.0

    si, ok = _bin_index(s, sedges)
    w = w1[:, None] * w2[None, :]
    nb = len(sedges) - 1
    out = np.zeros((nb, len(ells)))
    for ill, ell in enumerate(ells):
        c = np.zeros(ell + 1)
        c[ell] = 1.
        leg = np.polynomial.legendre.legval(mu, c)
        out[:, ill] = np.bincount(si[ok], weights=(w * (2 * ell + 1) * leg)[ok],
                                  minlength=nb)
    return out


def _pole_setup(ells, los='firstpoint', n=400):
    pos1, w1 = catalog(1, n)
    pos2, w2 = catalog(2, n)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    sedges = np.linspace(1., 60., 13)
    battrs = BinAttrs(s=sedges, pole=(np.array(ells), los))
    mattrs = MeshAttrs(*particles, battrs=battrs)
    kw = dict(battrs=battrs, mattrs=mattrs)
    return particles, kw, (pos1, w1, pos2, w2, sedges)


@pytest.mark.parametrize('ells', [[0, 2, 4], [0], [1, 2, 3]])
def test_poles_match_brute_force(ells):
    particles, kw, raw = _pole_setup(ells)
    got = count2(*particles, backend='cpu', **kw)['weight']
    want = _pole_reference(*raw, ells)
    assert got.shape == want.shape
    scale = np.abs(want).max()
    assert np.allclose(got, want, rtol=1e-9, atol=1e-12 * scale)


@pytest.mark.parametrize('los', ['firstpoint', 'midpoint'])
@pytest.mark.parametrize('ells', [[0, 2, 4], [0, 1, 2, 3]])
def test_poles_autocorrelation_match_brute_force(los, ells):
    """The same particles on both sides: with the midpoint line of sight, each pair of cells is visited once and counted in both
    orders, the odd multipoles with their sign flipped."""
    particles, kw, (pos1, w1, _, _, sedges) = _pole_setup(ells, los=los)
    particles = (particles[0], particles[0])
    kw['mattrs'] = MeshAttrs(*particles, battrs=kw['battrs'])
    got = count2(*particles, backend='cpu', **kw)['weight']
    want = _pole_reference(pos1, w1, pos1, w1, sedges, ells, los=los)
    scale = np.abs(want).max()
    assert np.allclose(got, want, rtol=1e-9, atol=1e-12 * scale)


@needs_cuda
@pytest.mark.parametrize('los', ['firstpoint', 'endpoint', 'midpoint'])
def test_poles_match_cuda(los):
    """Both backends run the same set_legendre, so the tolerance of compare_backends holds."""
    particles, kw, _ = _pole_setup([0, 2, 4], los=los)
    compare_backends(count2, *particles, **kw)


@needs_cuda
def test_poles_with_weights_match_cuda():
    """Multipoles compose with the bitwise and negative weights."""
    rng = np.random.default_rng(41)
    n = 300
    pos1, w1 = catalog(1, n)
    pos2, w2 = catalog(2, n)
    bits1 = [rng.integers(0, 0xffffffff, n, dtype=np.uint64)]
    bits2 = [rng.integers(0, 0xffffffff, n, dtype=np.uint64)]
    nw1, nw2 = rng.uniform(0., 0.1, n), rng.uniform(0., 0.1, n)
    particles = (Particles(pos1, [w1] + bits1 + [nw1]),
                 Particles(pos2, [w2] + bits2 + [nw2]))
    wattrs = WeightAttrs(bitwise=dict(weights=bits1))
    battrs = BinAttrs(s=np.linspace(1., 60., 13),
                      pole=(np.array([0, 2]), 'firstpoint'))
    mattrs = MeshAttrs(*particles, battrs=battrs)
    compare_backends(count2, *particles, battrs=battrs, mattrs=mattrs, wattrs=wattrs)




# ---------------------------------------------------------------------------
# Pair selections (s, theta): masks on the vector of pairs, in a kernel of their
# own so that the plain one carries no extra compare. Bounds are inclusive on
# both ends, matching is_selected_pair in the CUDA kernel.
# ---------------------------------------------------------------------------

# Unit-sphere catalogues: separations and angular separations then span the
# full range, so a theta cut actually removes pairs. (With points spread over
# a 1000^3 box and s < 80, every pair sits within ~9 deg and any sane theta
# selection is a no-op -- a test that cannot fail.)
SEL_S = (0.5, 1.2)
SEL_THETA = (0., 60.)


def _selection_setup(kind, n=400):
    pos1, w1, _ = _unit_catalog(1, n)
    pos2, w2, _ = _unit_catalog(2, n)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    sedges = np.linspace(0.05, 2.0, 11)
    battrs = BinAttrs(s=sedges)
    if kind == 's':
        sattrs = SelectionAttrs(s=SEL_S)
    elif kind == 'theta':
        sattrs = SelectionAttrs(theta=SEL_THETA)
    else:
        sattrs = SelectionAttrs(s=SEL_S, theta=SEL_THETA)
    # A cartesian mesh: MeshAttrs would switch to the angular mesh if it saw
    # the theta selection, and that mesh is a separate (declined) feature.
    mattrs = MeshAttrs(*particles, battrs=battrs)
    return particles, dict(battrs=battrs, mattrs=mattrs, sattrs=sattrs), \
        (pos1, w1, pos2, w2, sedges)


def _selection_reference(pos1, w1, pos2, w2, sedges, kind):
    """Bounds are INCLUSIVE on both ends, matching is_selected_pair."""
    d = pos2[None, :, :] - pos1[:, None, :]
    s = np.sqrt((d * d).sum(-1))
    keep = np.ones(s.shape, dtype=bool)
    if kind in ('s', 'both'):
        keep &= (s >= SEL_S[0]) & (s <= SEL_S[1])
    if kind in ('theta', 'both'):
        h1 = pos1 / np.linalg.norm(pos1, axis=-1, keepdims=True)
        h2 = pos2 / np.linalg.norm(pos2, axis=-1, keepdims=True)
        ct = h1 @ h2.T
        # cos decreases with theta, so the bounds swap.
        keep &= (ct >= np.cos(np.radians(SEL_THETA[1]))) & \
                (ct <= np.cos(np.radians(SEL_THETA[0])))
    si, ok = _bin_index(s, sedges)
    w = w1[:, None] * w2[None, :]
    sel = np.bincount(si[ok & keep], weights=w[ok & keep],
                      minlength=len(sedges) - 1)
    allp = np.bincount(si[ok], weights=w[ok], minlength=len(sedges) - 1)
    return sel, allp


@pytest.mark.parametrize('kind', ['s', 'theta', 'both'])
def test_selections_match_brute_force(kind):
    particles, kw, raw = _selection_setup(kind)
    got = count2(*particles, backend='cpu', **kw)['weight']
    want, unselected = _selection_reference(*raw, kind)
    # The selection must actually bite, or this test proves nothing.
    assert want.sum() > 0 and want.sum() < 0.95 * unselected.sum()
    assert np.allclose(got, want, rtol=1e-9, atol=0)


@needs_cuda
@pytest.mark.parametrize('kind', ['s', 'theta', 'both'])
def test_selections_match_cuda(kind):
    particles, kw, _ = _selection_setup(kind)
    compare_backends(count2, *particles, **kw)


# ---------------------------------------------------------------------------
# The generic path: theta / rp / pi / k axes, any combination of them but
# (rp, pi), and the angular mesh -- none of which the Highway kernel serves. Each is
# checked against a numpy oracle built from the same definitions add_weight2 uses, and
# the paths are checked against each other where they overlap.
# ---------------------------------------------------------------------------

def sky_catalog(seed, n=400, rmin=1800., rmax=2200.):
    """A catalogue spread over the whole sky, so angles actually vary.

    With points in a 1000^3 box and s < 100 every pair sits within a few
    degrees, and an angular binning or a theta cut is a test that cannot fail.
    """
    rng = np.random.default_rng(seed)
    ct = rng.uniform(-1., 1., n)
    phi = rng.uniform(0., 2 * np.pi, n)
    st = np.sqrt(1. - ct**2)
    r = rng.uniform(rmin, rmax, n)
    pos = np.column_stack([r * st * np.cos(phi), r * st * np.sin(phi), r * ct])
    return pos, rng.uniform(0.5, 1.5, n)


def pair_geometry(pos1, pos2, los):
    """(s, mu, cos theta) per pair, as add_weight2 defines them."""
    d = pos2[None, :, :] - pos1[:, None, :]
    s = np.sqrt((d * d).sum(-1))
    r1 = pos1 / np.linalg.norm(pos1, axis=-1, keepdims=True)
    r2 = pos2 / np.linalg.norm(pos2, axis=-1, keepdims=True)
    if los == 'z':
        num, den = d[..., 2], s
    elif los == 'x':
        num, den = d[..., 0], s
    elif los == 'y':
        num, den = d[..., 1], s
    elif los == 'firstpoint':
        num, den = np.einsum('ijk,ik->ij', d, r1), s
    elif los == 'endpoint':
        num, den = np.einsum('ijk,jk->ij', d, r2), s
    else:  # midpoint: los = p1 + p2
        vlos = pos1[:, None, :] + pos2[None, :, :]
        num = (d * vlos).sum(-1)
        den = s * np.sqrt((vlos * vlos).sum(-1))
    with np.errstate(invalid='ignore', divide='ignore'):
        mu = np.where(den > 0, num / np.where(den > 0, den, 1.), -2.)
    mu = np.where(s == 0, 0., mu)
    return s, mu, np.clip(r1 @ r2.T, -1., 1.)


def var_values(name, s, mu, costheta):
    """One binning variable's per-pair value, matching add_weight2."""
    if name == 's':
        return s
    if name == 'mu':
        return mu
    if name == 'pi':
        return mu * s
    if name == 'rp':
        return np.sqrt(np.maximum(s * s - s * s * mu * mu, 0.))
    if name == 'theta':
        return np.degrees(np.arccos(costheta))
    raise ValueError(f'no reference for {name}')


def binned_reference(pos1, w1, pos2, w2, axes, los='z'):
    """Counts over a list of (varname, edges) axes, in the order given."""
    s, mu, ct = pair_geometry(pos1, pos2, los)
    w = w1[:, None] * w2[None, :]
    shape = tuple(len(edges) - 1 for _, edges in axes)
    flat = np.zeros(s.shape, dtype=np.int64)
    ok = np.ones(s.shape, dtype=bool)
    for (name, edges), nbins in zip(axes, shape):
        idx, good = _bin_index(var_values(name, s, mu, ct), edges, closed=(name == 'mu'))
        flat = flat * nbins + np.where(good, idx, 0)
        ok &= good
    return np.bincount(flat[ok], weights=w[ok],
                       minlength=int(np.prod(shape))).reshape(shape)


def bessel(ell, x):
    """get_bessel: the closed forms above 0.1, the series below."""
    x = np.asarray(x, dtype=float)
    x2 = x * x
    with np.errstate(invalid='ignore', divide='ignore'):
        invx = np.where(x > 0., 1. / np.where(x > 0., x, 1.), 0.)
        invx2, invx3, invx4 = invx**2, invx**3, invx**4
        if ell == 0:
            small = 1. - x2 / 6. + x2**2 / 120. - x2**3 / 5040.
            large = np.sin(x) * invx
        elif ell == 2:
            small = x2 / 15. - x2**2 / 210. + x2**3 / 11340.
            large = (3. * invx2 - 1.) * np.sin(x) * invx - 3. * np.cos(x) * invx2
        elif ell == 4:
            small = x2**2 / 945. - x2**3 / 10395.
            large = (5 * (2 * invx2 - 21 * invx4) * np.cos(x)
                     + (invx - 45 * invx3 + 105 * invx2 * invx3) * np.sin(x))
        else:
            raise ValueError(f'no reference for ell = {ell}')
    return np.where(x < 0.1, small, large)


def legendre(ell, mu):
    c = np.zeros(ell + 1)
    c[ell] = 1.
    return np.polynomial.legendre.legval(mu, c)


THETA_EDGES = np.linspace(0., 90., 10)
RP_EDGES = np.linspace(1., 300., 9)
PI_EDGES = np.linspace(-300., 300., 13)


@pytest.mark.parametrize('los', ['z', 'firstpoint', 'midpoint'])
def test_theta_binning_matches_brute_force(los):
    """theta binning drives MeshAttrs to the angular mesh."""
    pos1, w1 = sky_catalog(21)
    pos2, w2 = sky_catalog(22)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    battrs = BinAttrs(theta=THETA_EDGES)
    mattrs = MeshAttrs(*particles, battrs=battrs)
    assert mattrs.type == 'angular', 'this test means to exercise the angular mesh'
    got = count2(*particles, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    want = binned_reference(pos1, w1, pos2, w2, [('theta', THETA_EDGES)], los)
    assert np.any(want), "the reference must not be empty"
    assert np.allclose(got, want, rtol=1e-9, atol=0)


@pytest.mark.parametrize('float32', [False, True])
@pytest.mark.parametrize('nbins', [1, 5, 32, 33, 300])
@pytest.mark.parametrize('axis', ['s', 'theta'])
def test_number_of_edges(axis, nbins, float32):
    """Irregular bins are found by comparing to all their edges, or for many bins by the cells of these edges."""
    rng = np.random.default_rng(42)
    positions1, positions2 = (rng.normal(size=(size, 3)) for size in (300, 400))
    edges = {'s': 3., 'theta': 170.}[axis] * np.sort(np.append(rng.uniform(0., 1., nbins)**2, 0.))
    if axis == 'theta': values = np.degrees(np.arccos((positions1 / np.linalg.norm(positions1, axis=-1)[:, None]) @ (positions2 / np.linalg.norm(positions2, axis=-1)[:, None]).T))
    else: values = np.linalg.norm(positions1[:, None] - positions2, axis=-1)
    got = count2(Particles(positions1), Particles(positions2), battrs=BinAttrs(**{axis: edges}), backend='cpu', tuning=dict(float32=float32))['weight']
    want = np.histogram(values, bins=edges)[0]
    assert want.sum() > 1000
    # In single precision, a pair can be on the other side of an edge
    assert np.abs(got - want).sum() <= (10 if float32 else 0)


def test_theta_of_particle_at_origin():
    """A particle at the origin has no angle: it is in no bin, and the other particles stay in theirs."""
    positions = _unit_catalog(3)[0]
    battrs = BinAttrs(theta=np.linspace(0., 180., 7))
    # The default mesh is not defined with such a particle
    kwargs = dict(battrs=battrs, mattrs=MeshAttrs(Particles(positions), battrs=battrs, backend='cpu'), backend='cpu')
    want = count2(Particles(positions), Particles(positions), **kwargs)['weight']
    got = count2(Particles(np.append(positions, np.zeros((1, 3)), axis=0)), Particles(positions), **kwargs)['weight']
    np.testing.assert_array_equal(got, want)


def test_auto_counts_from_theta_zero():
    """cucount.types.count2 on one catalogue counts it against itself, then
    subtracts the self pairs from the bin holding theta = 0. That needs every
    self pair binned there: a unit vector dotted with itself can round above
    1, and an unclamped acos dropped ~12% of them as NaN."""
    pytest.importorskip('lsstypes')
    from cucount.types import count2 as types_count2
    rng = np.random.default_rng(45)
    n = 3000
    ra, dec = np.radians(rng.uniform(150., 160., n)), np.radians(rng.uniform(20., 30., n))
    pos = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    w = rng.uniform(0.5, 1.5, n)
    assert np.any(np.einsum('ij,ij->i', pos, pos) > 1.), 'no self dot above 1: the test cannot fail'
    theta_edges = np.linspace(0., 2., 9)
    counts = types_count2(Particles(pos, w), battrs=BinAttrs(theta=theta_edges), backend='cpu')['weight']
    got = np.asarray(counts.value()) * np.asarray(counts.norm)
    theta = np.degrees(np.arccos(np.clip(pos @ pos.T, -1., 1.)))
    ww = w[:, None] * w[None, :]
    ti, ok = _bin_index(theta, theta_edges)
    ok &= ~np.eye(n, dtype=bool)
    want = np.bincount(ti[ok], weights=ww[ok], minlength=len(theta_edges) - 1)
    assert np.allclose(got, want, rtol=1e-9, atol=1e-9 * want.max())


@pytest.mark.parametrize('backend', ['cpu', pytest.param('cuda', marks=needs_cuda)])
@pytest.mark.parametrize('splits', [False, True])
@pytest.mark.parametrize('case', ['mu40', 'mu100', 'mu200', 'mu240', 'mu_float32', 'mu_box', 'rppi', 'rppi_rounded', 'poles', 'selection', 'selection_mesh', 'spin_theta', 'spin_mu'])
def test_types_self_pairs(case, splits, backend):
    """cucount.types.count2 on one catalogue leaves out the self pairs: it gives the sum of the counts of each particle with the others.

    The self pairs have mu = pi = 0, the edge of two bins, which the kernels choose by rounding.
    """
    pytest.importorskip('lsstypes')
    from cucount.types import count2 as types_count2
    if case == 'mu_float32' and backend == 'cuda': pytest.skip('float32 is an option of the CPU backend')
    size, nsplits = 48, 4
    rng = np.random.default_rng(46)
    positions = rng.uniform(0., 1., (size, 3)) + ([-0.5, -0.5, -0.5] if case == 'mu_box' else [2., 0., 0.])
    particles = Particles(positions, rng.uniform(0.5, 1.5, size), spin_values=rng.normal(0., 0.2, (size, 2)) if 'spin' in case else None,
                          splits=np.arange(size) % nsplits if splits else None)
    s, kwargs = np.linspace(0., 1.2, 4), dict(backend=backend)
    if 'rppi' in case:
        # 0 among the edges, or 1e-16 instead
        pi = np.linspace(-0.7, 0.7, 15) if case == 'rppi_rounded' else np.linspace(-1., 1., 41)
        battrs = BinAttrs(rp=(s, 'midpoint'), pi=(pi, 'midpoint'))
    elif case == 'poles': battrs = BinAttrs(s=s, pole=([0, 2, 4], 'midpoint'))
    elif case == 'spin_theta': battrs = BinAttrs(theta=np.linspace(0., 20., 4))
    else: battrs = BinAttrs(s=s, mu=(np.linspace(-1., 1., {'mu40': 41, 'mu200': 201, 'mu240': 241}.get(case, 101)), 'z' if case == 'mu_box' else 'midpoint'))
    if case == 'mu_float32': kwargs.update(tuning=dict(float32=True))
    if case == 'mu_box': kwargs.update(mattrs=MeshAttrs(particles, boxsize=1., boxcenter=0., battrs=battrs, periodic=True))
    if case == 'selection_mesh': kwargs.update(mattrs=MeshAttrs(particles, battrs=battrs))
    if 'selection' in case: kwargs.update(sattrs=SelectionAttrs(theta=(4., 180.)))
    if 'spin' in case: kwargs.update(wattrs=WeightAttrs(spin=(2, 2)))
    got = types_count2(particles, battrs=battrs, **kwargs, **(dict(spattrs=SplitAttrs(mode='jackknife', nsplits=nsplits)) if splits else {}))

    particles = Particles(positions, particles.get('individual_weight')[0], spin_values=particles.get('spin') or None)
    others = ~np.eye(size, dtype=bool)
    want = [count2(particles[~mask], particles[mask], battrs=battrs, **kwargs) for mask in others]
    assert list(got) == list(want[0])
    scale = max(np.abs(want_one['weight']).max() for want_one in want)
    for name, counts in got.items():
        if splits: counts = counts.value(return_type=None)
        reference = sum(want_one[name] for want_one in want)
        assert np.any(reference)
        counts = np.moveaxis([counts.get(ell).values('counts') for ell in counts.ells], 0, -1) if case == 'poles' else counts.values('counts')
        np.testing.assert_allclose(counts, reference, rtol=1e-9, atol=(1e-5 if case == 'mu_float32' else 1e-12) * scale, err_msg=name)


@pytest.mark.parametrize('los', ['z', 'x', 'firstpoint', 'endpoint', 'midpoint'])
def test_rp_pi_binning_matches_brute_force(los):
    pos1, w1 = sky_catalog(23)
    pos2, w2 = sky_catalog(24)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    battrs = BinAttrs(rp=(RP_EDGES, los), pi=(PI_EDGES, los))
    mattrs = MeshAttrs(*particles, battrs=battrs)
    got = count2(*particles, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    want = binned_reference(pos1, w1, pos2, w2,
                            [('rp', RP_EDGES), ('pi', PI_EDGES)], los)
    assert np.any(want), "the reference must not be empty"
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-9, atol=0)


@pytest.mark.parametrize('los, periodic', [('z', True), ('x', True), ('y', False), ('firstpoint', False), ('endpoint', False), ('midpoint', False)])
@pytest.mark.parametrize('kind', ['lin', 'log', 'edges'])
@pytest.mark.parametrize('same', [False, True])
def test_rp_pi_kernel_matches_generic_path(los, periodic, kind, same):
    """The (rp, pi) kernel gives the counts of the generic path, which takes the same axes in the other order."""
    pos1, w1 = catalog(27, 400)
    pos2, w2 = catalog(28, 400)
    first = Particles(pos1, w1)
    second = first if same else Particles(pos2, w2)
    axes = {'rp': (EDGES[kind], los), 'pi': (np.linspace(-80., 80., 9), los)}
    mesh_kwargs = dict(periodic=True, boxsize=BOX) if periodic else {}
    counts = []
    for names in [['rp', 'pi'], ['pi', 'rp']]:
        battrs = BinAttrs(**{name: axes[name] for name in names})
        mattrs = MeshAttrs(first, second, battrs=battrs, backend='cpu', **mesh_kwargs)
        counts.append(count2(first, second, battrs=battrs, mattrs=mattrs, backend='cpu')['weight'])
    kernel, generic = counts
    assert np.any(generic), 'the comparison must not be between two empty results'
    assert np.allclose(kernel, generic.T, rtol=1e-9, atol=0)


@pytest.mark.parametrize('los, same', [('y', True), ('midpoint', True), ('midpoint', False), ('firstpoint', False)])
@pytest.mark.parametrize('weighting', ['pip', 'angular sep', 'angular edges', 'theta cut', 'everything'])
def test_kernel_weights_match_generic_path(weighting, los, same):
    """The selections and the weights that do not factorize, in vectors in the (s, mu) kernel, against the generic path,
    which takes the same axes in the other order."""
    rng = np.random.default_rng(29)
    size = 800
    # Pairs at small angles, with distances of about 300
    columns = []
    for _ in range(1 if same else 2):
        positions = rng.uniform(-30., 30., (size, 3)) + np.array([20., -30., 300.])
        bits = [rng.integers(0, 2**64, size, dtype=np.uint64) for _ in range(2)]
        columns.append((positions, rng.uniform(0.5, 1.5, size), bits, rng.uniform(0., 0.1, size)))
    with_pip, theta = weighting in ['pip', 'everything'], np.geomspace(1e-2, 5., 40)
    table = 1. + np.cos(np.arange(theta.size))
    particles = [Particles(positions, [weights] + (bits if with_pip else []) + ([negative] if weighting == 'everything' else []))
                 for positions, weights, bits, negative in columns]
    first, second = particles[0], particles[-1]
    angular = {'angular sep': dict(sep=theta, weight=table), 'everything': dict(sep=theta, weight=table), 'angular edges': dict(edges=theta, weight=table[:-1])}
    wattrs = WeightAttrs(bitwise=dict(weights=columns[0][2]) if with_pip else None, angular=angular.get(weighting))
    kwargs = dict(sattrs=SelectionAttrs(theta=(0.05, 180.), s=(1., 25.))) if weighting in ['theta cut', 'everything'] else {}
    axes, counts = {'s': np.linspace(0.5, 30., 9), 'mu': (np.linspace(-1., 1., 6), los)}, []
    for names in [['s', 'mu'], ['mu', 's']]:
        battrs = BinAttrs(**{name: axes[name] for name in names})
        mattrs = MeshAttrs(first, second, battrs=battrs, backend='cpu')
        counts.append(count2(first, second, battrs=battrs, mattrs=mattrs, wattrs=wattrs, backend='cpu', **kwargs)['weight'])
    kernel, generic = counts
    assert np.any(generic), 'the comparison must not be between two empty results'
    assert np.allclose(kernel, generic.T, rtol=1e-9, atol=0)


@pytest.mark.parametrize('weighting', ['pip', 'angular', 'negative', 'spin', 'jackknife', 'matrix', 'everything'])
def test_theta_bins_match_kernel_theta_selections(weighting):
    """The counts in bins of theta are those of the (s, ) kernel on a cartesian mesh with a selection of each bin, summed over s."""
    rng = np.random.default_rng(47)
    size, nsplits = 600, 3
    everything = weighting == 'everything'
    bits = [[rng.integers(0, 2**64, size, dtype=np.uint64) for _ in range(2)] for _ in range(2)]
    particles = []
    for catalog_bits in bits:
        positions = rng.uniform(-30., 30., (size, 3)) + np.array([20., -30., 300.])
        columns = [rng.uniform(0.5, 1.5, size)] + (catalog_bits if weighting == 'pip' or everything else [])
        index_value = None
        if weighting == 'negative' or everything:
            columns.append(rng.uniform(0., 0.3, size))
            index_value = dict(individual_weight=1, bitwise_weight=2 if everything else 0, negative_weight=1)
        particles.append(Particles(positions, columns, index_value=index_value, spin_values=rng.normal(0., 0.2, (size, 2)) if weighting == 'spin' or everything else None,
                                   splits=rng.integers(0, nsplits, size) if weighting in ['jackknife', 'matrix', 'everything'] else None))
    separations = np.geomspace(1e-2, 15., 40)
    wattrs = WeightAttrs(spin=(2, 2) if weighting == 'spin' or everything else None, bitwise=dict(weights=bits[0]) if weighting == 'pip' or everything else None,
                         angular=dict(sep=separations, weight=1.5 + np.cos(np.arange(separations.size))) if weighting == 'angular' or everything else None)
    kwargs = dict(wattrs=wattrs, backend='cpu')
    if weighting in ['jackknife', 'matrix', 'everything']: kwargs['spattrs'] = SplitAttrs(mode='jackknife' if weighting == 'jackknife' else 'matrix', nsplits=nsplits)
    edges = np.linspace(0.5, 8., 6)
    got = count2(*particles, battrs=BinAttrs(theta=edges), **kwargs)
    slices = [count2(*particles, battrs=BinAttrs(s=np.linspace(0., 120., 3)), sattrs=SelectionAttrs(theta=limits), **kwargs) for limits in zip(edges[:-1], edges[1:])]
    for name, value in got.items():
        want = np.stack([counts[name].sum(axis=-1) for counts in slices], axis=-1)
        assert np.any(want), 'the comparison must not be between two empty results'
        assert np.allclose(value, want, rtol=1e-9, atol=1e-10 * np.abs(want).max()), name


@pytest.mark.parametrize('axes', ['s', 's, mu', 'mu, s', 'theta'])
def test_spin_splits_match_counts_of_each_label(axes):
    """The matrix splits of the spin channels, in the kernel (s; s, mu) and the generic path, are the counts of the particles of each two labels."""
    nsplits, rng = 3, np.random.default_rng(48)
    values = {'s': np.linspace(0.05, 1.5, 8), 'mu': (np.linspace(-1., 1., 5), 'firstpoint'), 'theta': np.linspace(1., 90., 6)}
    battrs = BinAttrs(**{name: values[name] for name in axes.split(', ')})
    columns = [_unit_catalog(seed, n=300) + (rng.integers(0, nsplits, 300),) for seed in (4, 5)]
    kwargs = dict(battrs=battrs, wattrs=WeightAttrs(spin=(2, 2)), backend='cpu')
    got = count2(*[Particles(positions, weights, spin_values=spins, splits=splits) for positions, weights, spins, splits in columns],
                 spattrs=SplitAttrs(mode='matrix', nsplits=nsplits), **kwargs)
    for split1 in range(nsplits):
        for split2 in range(nsplits):
            selected = []
            for split, (positions, weights, spins, splits) in zip((split1, split2), columns):
                mask = splits == split
                selected.append(Particles(positions[mask], weights[mask], spin_values=spins[mask]))
            for name, want in count2(*selected, **kwargs).items():
                assert np.any(want), 'the comparison must not be between two empty results'
                assert np.allclose(got[name][split1, split2], want, rtol=1e-9, atol=1e-11 * np.abs(want).max()), name


def test_s_theta_binning_matches_brute_force():
    """Two axes of different kinds, to check the index composition order."""
    pos1, w1 = sky_catalog(25)
    pos2, w2 = sky_catalog(26)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    sedges = np.linspace(10., 400., 9)
    battrs = BinAttrs(s=sedges, theta=THETA_EDGES)
    mattrs = MeshAttrs(*particles, battrs=battrs)
    got = count2(*particles, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    want = binned_reference(pos1, w1, pos2, w2,
                            [('s', sedges), ('theta', THETA_EDGES)])
    assert np.any(want), "the reference must not be empty"
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-9, atol=0)


@pytest.mark.parametrize('same', [False, True])
@pytest.mark.parametrize('names', [('s', 'mu'), ('rp', 'pi')])
def test_non_linear_second_axis_matches_brute_force(names, same):
    """Irregular mu or pi edges, which the kernel looks up instead of computing the bin; with same, each pair is visited once."""
    pos1, w1 = catalog(27)
    pos2, w2 = (pos1, w1) if same else catalog(28)
    first = Particles(pos1, w1)
    particles = (first, first if same else Particles(pos2, w2))
    edges = np.array([-1.0, -0.6, -0.1, 0.3, 0.8, 1.0]) * (1. if names[1] == 'mu' else SMAX)
    sedges = EDGES['lin']
    battrs = BinAttrs(**{names[0]: sedges if names[0] == 's' else (sedges, 'midpoint'), names[1]: (edges, 'midpoint')})
    mattrs = MeshAttrs(*particles, battrs=battrs)
    got = count2(*particles, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    want = binned_reference(pos1, w1, pos2, w2, [(names[0], sedges), (names[1], edges)], 'midpoint')
    assert np.any(want), "the reference must not be empty"
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-9, atol=0)


@pytest.mark.parametrize('backend', ['cpu', pytest.param('cuda', marks=needs_cuda)])
@pytest.mark.parametrize('same', [False, True])
@pytest.mark.parametrize('ells', [[0, 2, 4], [0]])
def test_k_pole_matches_brute_force(ells, same, backend):
    """(k, pole) has no separation axis: every pair the mesh forms contributes, with same those of a particle with itself too."""
    pos1, w1 = catalog(29, n=200)
    pos2, w2 = (pos1, w1) if same else catalog(30, n=200)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    kvals = np.linspace(0.01, 0.2, 7)
    battrs = BinAttrs(k=kvals, pole=(np.array(ells), 'firstpoint'))
    mattrs = MeshAttrs(*particles, battrs=battrs)
    got = count2(*particles, battrs=battrs, mattrs=mattrs, backend=backend)['weight']

    s, mu, _ = pair_geometry(pos1, pos2, 'firstpoint')
    w = w1[:, None] * w2[None, :]
    want = np.zeros((len(kvals), len(ells)))
    for ill, ell in enumerate(ells):
        leg = ((-1.) ** (ell // 2)) * (2 * ell + 1) * legendre(ell, mu)
        for ik, k in enumerate(kvals):
            want[ik, ill] = (w * leg * bessel(ell, k * s)).sum()
    assert got.shape == want.shape
    scale = np.abs(want).max()
    assert scale > 0, 'the reference must not be empty'
    assert np.allclose(got, want, rtol=1e-9, atol=1e-12 * scale)


def _split_catalog(seed, n, nsplits):
    pos, w = catalog(seed, n)
    rng = np.random.default_rng(seed + 100)
    return pos, w, rng.integers(0, nsplits, n).astype(np.int64)


@pytest.mark.parametrize('nsplits', [1, 4])
def test_jackknife_matches_brute_force(nsplits):
    """Three blocks per split: the auto pairs, then each side's cross pairs."""
    n = 300
    pos1, w1, sp1 = _split_catalog(31, n, nsplits)
    pos2, w2, sp2 = _split_catalog(32, n, nsplits)
    particles = (Particles(pos1, w1, splits=sp1), Particles(pos2, w2, splits=sp2))
    sedges = EDGES['lin']
    battrs = BinAttrs(s=sedges)
    spattrs = SplitAttrs(mode='jackknife', nsplits=nsplits)
    mattrs = MeshAttrs(*particles, battrs=battrs)
    got = count2(*particles, battrs=battrs, mattrs=mattrs, spattrs=spattrs,
                 backend='cpu')['weight']

    d = pos2[None, :, :] - pos1[:, None, :]
    s = np.sqrt((d * d).sum(-1))
    si, ok = _bin_index(s, sedges)
    w = w1[:, None] * w2[None, :]
    s1 = np.broadcast_to(sp1[:, None], s.shape)
    s2 = np.broadcast_to(sp2[None, :], s.shape)
    same = s1 == s2
    nb = len(sedges) - 1
    want = np.zeros((3 * nsplits, nb))
    for isplit in range(nsplits):
        for block, m in enumerate([ok & same & (s1 == isplit),
                                   ok & ~same & (s1 == isplit),
                                   ok & ~same & (s2 == isplit)]):
            want[block * nsplits + isplit] = np.bincount(
                si[m], weights=w[m], minlength=nb)
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-9, atol=0)


def test_jackknife_blocks_sum_to_the_plain_count():
    """The auto and first-side cross blocks partition every pair exactly once."""
    n = 300
    nsplits = 5
    pos1, w1, sp1 = _split_catalog(33, n, nsplits)
    pos2, w2, sp2 = _split_catalog(34, n, nsplits)
    battrs = BinAttrs(s=EDGES['lin'])
    plain = (Particles(pos1, w1), Particles(pos2, w2))
    mattrs = MeshAttrs(*plain, battrs=battrs)
    want = count2(*plain, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']

    split = (Particles(pos1, w1, splits=sp1), Particles(pos2, w2, splits=sp2))
    got = count2(*split, battrs=battrs, mattrs=mattrs,
                 spattrs=SplitAttrs(mode='jackknife', nsplits=nsplits),
                 backend='cpu')['weight']
    assert np.allclose(got[:2 * nsplits].sum(axis=0), want, rtol=1e-9, atol=0)
    # The third block set re-bins the same cross pairs under the other label.
    assert np.allclose(got[nsplits:2 * nsplits].sum(axis=0),
                       got[2 * nsplits:].sum(axis=0), rtol=1e-9, atol=0)


@pytest.mark.parametrize('second', [{}, {'mu': (np.linspace(-1., 1., 6), 'midpoint')}, {'pole': (np.arange(4), 'firstpoint')}, 'rp, pi'],
                         ids=['s', 's, mu', 's, pole', 'rp, pi'])
@pytest.mark.parametrize('auto', [False, True])
@pytest.mark.parametrize('float32', [False, True])
def test_splits_match_counts_of_each_label(second, auto, float32):
    """The matrix splits are the counts of the particles of each two labels, and the
    jackknife ones sums of these; the pairs of an autocorrelation are visited once."""
    nsplits = 3
    pos1, w1, sp1 = _split_catalog(41, 500, nsplits)
    pos2, w2, sp2 = (pos1, w1, sp1) if auto else _split_catalog(42, 500, nsplits)
    if second == 'rp, pi':
        battrs = BinAttrs(rp=(EDGES['lin'], 'z'), pi=(np.linspace(-SMAX, SMAX, 9), 'z'))
    else:
        battrs = BinAttrs(s=EDGES['lin'], **second)
    particles1 = Particles(pos1, w1, splits=sp1)
    particles = (particles1, particles1 if auto else Particles(pos2, w2, splits=sp2))
    kw = dict(battrs=battrs, mattrs=MeshAttrs(*particles, battrs=battrs), backend='cpu', tuning={'float32': float32})
    want = np.array([[count2(Particles(pos1[sp1 == i1], w1[sp1 == i1]), Particles(pos2[sp2 == i2], w2[sp2 == i2]), **kw)['weight']
                      for i2 in range(nsplits)] for i1 in range(nsplits)])
    assert np.any(want)
    tolerance = dict(rtol=0, atol=(1e-5 if float32 else 1e-11) * np.abs(want).max())
    got = count2(*particles, spattrs=SplitAttrs(mode='matrix', nsplits=nsplits), **kw)['weight']
    assert np.allclose(got, want, **tolerance)
    got = count2(*particles, spattrs=SplitAttrs(mode='jackknife', nsplits=nsplits), **kw)['weight']
    same = want[np.arange(nsplits), np.arange(nsplits)]
    assert np.allclose(got, np.concatenate([same, want.sum(axis=1) - same, want.sum(axis=0) - same]), **tolerance)


@pytest.mark.parametrize('label', [-1, 3])
def test_split_label_out_of_range_is_refused(label):
    pos, w, splits = _split_catalog(43, 100, 3)
    splits[7] = label
    particles = Particles(pos, w, splits=splits)
    with pytest.raises(ValueError, match='split labels'):
        count2(particles, particles, battrs=BinAttrs(s=EDGES['lin']), spattrs=SplitAttrs(mode='jackknife', nsplits=3), backend='cpu')


@pytest.mark.parametrize('kind', ['lin', 'log', 'edges'])
@pytest.mark.parametrize('los', ['z', 'firstpoint', 'midpoint'])
@pytest.mark.parametrize('periodic', [False, True])
def test_generic_and_vectorized_paths_agree(kind, los, periodic):
    """The axes in the order (mu, s) send an otherwise identical request down the generic path.

    This is the sharpest check the two have: same catalogues, same binning,
    same mesh, and the only difference is which path runs. It also covers the
    periodic wrap of both.
    """
    n = 400
    pos1, w1 = catalog(35, n)
    pos2, w2 = catalog(36, n)
    battrs = BinAttrs(s=EDGES[kind], mu=(MU, los))
    plain = (Particles(pos1, w1), Particles(pos2, w2))
    mkw = dict(battrs=battrs, periodic=True, boxsize=BOX) if periodic else dict(battrs=battrs)
    mattrs = MeshAttrs(*plain, **mkw)
    vec = count2(*plain, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    assert np.any(vec), 'the comparison must not be between two empty results'

    gen = count2(*plain, battrs=BinAttrs(mu=(MU, los), s=EDGES[kind]), mattrs=mattrs, backend='cpu')['weight']
    assert np.allclose(gen.T, vec, rtol=1e-9, atol=0)


def test_angular_and_cartesian_mesh_agree():
    """The mesh is an acceleration structure: it must not change the answer."""
    pos1, w1 = sky_catalog(37)
    pos2, w2 = sky_catalog(38)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    battrs = BinAttrs(s=np.linspace(10., 400., 9))
    sattrs = SelectionAttrs(theta=(0., 20.))
    cartesian = MeshAttrs(*particles, battrs=battrs)
    angular = MeshAttrs(*particles, battrs=battrs, sattrs=sattrs)
    assert cartesian.type == 'cartesian' and angular.type == 'angular'
    kw = dict(battrs=battrs, sattrs=sattrs, backend='cpu')
    got = count2(*particles, mattrs=angular, **kw)['weight']
    want = count2(*particles, mattrs=cartesian, **kw)['weight']
    assert np.allclose(got, want, rtol=1e-9, atol=0)


def test_generic_path_thread_count_invariance():
    """The generic path reduces per-thread buffers, like the kernel does."""
    pos1, w1 = sky_catalog(39, n=300)
    pos2, w2 = sky_catalog(40, n=300)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    battrs = BinAttrs(rp=(RP_EDGES, 'midpoint'), pi=(PI_EDGES, 'midpoint'))
    mattrs = MeshAttrs(*particles, battrs=battrs)
    kw = dict(battrs=battrs, mattrs=mattrs, backend='cpu')
    one = count2(*particles, tuning={'nthreads': 1}, **kw)['weight']
    many = count2(*particles, tuning={'nthreads': 8}, **kw)['weight']
    assert np.allclose(one, many, rtol=1e-12, atol=0)


@needs_cuda
@pytest.mark.parametrize('case', ['theta', 'rp-pi', 'k-pole', 'jackknife',
                                  'non-linear mu'])
def test_generic_path_matches_cuda(case):
    """The CPU counts match the CUDA ones on the generic path."""
    if case == 'jackknife':
        n = 300
        pos1, w1, sp1 = _split_catalog(41, n, 4)
        pos2, w2, sp2 = _split_catalog(42, n, 4)
        particles = (Particles(pos1, w1, splits=sp1),
                     Particles(pos2, w2, splits=sp2))
        kw = dict(battrs=BinAttrs(s=EDGES['lin']),
                  spattrs=SplitAttrs(mode='jackknife', nsplits=4))
    elif case == 'non-linear mu':
        particles = (Particles(*catalog(43)), Particles(*catalog(44)))
        kw = dict(battrs=BinAttrs(s=EDGES['lin'],
                                  mu=(np.array([-1., -0.6, -0.1, 0.3, 0.8, 1.]),
                                      'midpoint')))
    else:
        particles = (Particles(*sky_catalog(43)), Particles(*sky_catalog(44)))
        if case == 'theta':
            kw = dict(battrs=BinAttrs(theta=THETA_EDGES))
        elif case == 'rp-pi':
            kw = dict(battrs=BinAttrs(rp=(RP_EDGES, 'midpoint'),
                                      pi=(PI_EDGES, 'midpoint')))
        else:
            kw = dict(battrs=BinAttrs(k=np.linspace(0.01, 0.2, 7),
                                      pole=(np.array([0, 2, 4]), 'firstpoint')))
    kw['mattrs'] = MeshAttrs(*particles, battrs=kw['battrs'],
                             sattrs=kw.get('sattrs'))
    compare_backends(count2, *particles, **kw)


# ---------------------------------------------------------------------------
# The mesh comes from MeshAttrs on both backends. The kernel used to invent its
# own and ignore meshsize/refine outright, which was safe only because its
# candidate sweep was fixed at one cell either way; the sweep now widens with
# the resolution, so any mesh is correct and the caller's choice is honoured.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('periodic', [False, True])
@pytest.mark.parametrize('meshsize', [None, 3, 12, 30])
def test_meshsize_does_not_change_the_result(meshsize, periodic):
    """Every resolution must give the same counts, only a different run time.

    meshsize=30 in a 1000 box with smax=100 puts 3 cells inside smax, so the
    sweep has to reach 3 cells either way; the old fixed +-1 would have dropped
    every pair beyond one cell.
    """
    pos1, w1 = catalog(50)
    pos2, w2 = catalog(51)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    sedges = EDGES['lin']
    battrs = BinAttrs(s=sedges)
    kw = dict(battrs=battrs, periodic=True, boxsize=BOX) if periodic else dict(battrs=battrs)
    if meshsize is not None:
        kw['meshsize'] = meshsize
    mattrs = MeshAttrs(*particles, **kw)
    if meshsize is not None:
        assert np.all(mattrs.meshsize == meshsize), 'the mesh was not the one requested'

    got = count2(*particles, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    want = brute(pos1, w1, pos2, w2, sedges, periodic=periodic)
    assert np.any(want), 'the reference must not be empty'
    assert np.allclose(got, want, rtol=1e-9, atol=0)


@pytest.mark.parametrize('meshsize', [0, -1, (4, 0, 4)])
def test_meshsize_below_one_is_declined(meshsize):
    """A mesh of no cells is refused, not repaired.

    The derived meshsizes are clamped, so only a caller-supplied one can get
    here. It used to reach the CPU kernel, which quietly substituted a
    resolution heuristic of its own; CUDA, with no such fallback, would divide
    by the cell size instead. Refusing in MeshAttrs is what makes the two
    backends meet it the same way.
    """
    particles = (Particles(*catalog(50)), Particles(*catalog(51)))
    with pytest.raises(ValueError, match='meshsize'):
        MeshAttrs(*particles, battrs=BinAttrs(s=EDGES['lin']), meshsize=meshsize)


@pytest.mark.parametrize('refine', [0.5, 1., 4.])
def test_refine_does_not_change_the_result(refine):
    """refine scales the mesh; it used to be silently inert on the kernel."""
    pos1, w1 = catalog(52)
    pos2, w2 = catalog(53)
    particles = (Particles(pos1, w1), Particles(pos2, w2))
    sedges = EDGES['lin']
    battrs = BinAttrs(s=sedges)
    mattrs = MeshAttrs(*particles, battrs=battrs, refine=refine)
    got = count2(*particles, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    want = brute(pos1, w1, pos2, w2, sedges)
    assert np.any(want)
    assert np.allclose(got, want, rtol=1e-9, atol=0)


def test_mesh_resolution_does_not_change_the_result():
    """A fine and a coarse mesh must agree with each other, not just with brute force.

    Note what this cannot check. Since every resolution is correct, which mesh
    the kernel actually ran is not observable in the result -- if it ignored
    meshsize outright both calls would use one mesh and agree trivially. The
    kernel logs its mesh at DEBUG for that reason; what is testable here is
    that the sweep is right at a resolution finer than smax, which is the
    meshsize=30 case of the test above against the brute force.
    """
    pos, w = catalog(54, n=200)
    particles = (Particles(pos, w), Particles(pos, w))
    battrs = BinAttrs(s=EDGES['lin'])
    fine = MeshAttrs(*particles, battrs=battrs, meshsize=30)
    coarse = MeshAttrs(*particles, battrs=battrs, meshsize=3)
    assert np.all(fine.meshsize == 30) and np.all(coarse.meshsize == 3)
    kw = dict(battrs=battrs, backend='cpu', tuning={'nthreads': 1})
    a = count2(*particles, mattrs=fine, **kw)['weight']
    b = count2(*particles, mattrs=coarse, **kw)['weight']
    assert np.any(a)
    assert np.allclose(a, b, rtol=1e-12, atol=0)


@needs_cuda
@pytest.mark.parametrize('meshsize', [3, 30])
def test_meshsize_matches_cuda(meshsize):
    """Both backends take the same mesh from the same MeshAttrs."""
    particles = (Particles(*catalog(55)), Particles(*catalog(56)))
    battrs = BinAttrs(s=EDGES['lin'])
    mattrs = MeshAttrs(*particles, battrs=battrs, meshsize=meshsize)
    compare_backends(count2, *particles, battrs=battrs, mattrs=mattrs)


def test_mesh_without_positions_is_not_one_cell():
    """
    A periodic mesh given its boxsize only (no positions) used to see nparticles = 1, whose O(nparticles) cap
    made it a single cell: correct counts, but the CPU loop over cells then runs on one thread (2e5 particles,
    64 threads: 337 s instead of 0.05 s). Without positions there is no cap; same counts as with them.
    """
    pos, w = catalog(5, n=2000)
    p = Particles(pos, w)
    sedges = np.linspace(0.0, SMAX, 11)
    battrs = BinAttrs(s=sedges)
    mattrs = MeshAttrs(boxsize=BOX, battrs=battrs, periodic=True, backend='cpu')
    assert np.all(mattrs.meshsize > 1)
    got = count2(p, p, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']
    ref = count2(p, p, battrs=battrs, mattrs=MeshAttrs(p, p, boxsize=BOX, battrs=battrs, periodic=True), backend='cpu')['weight']
    assert np.allclose(got, ref, rtol=1e-12)
