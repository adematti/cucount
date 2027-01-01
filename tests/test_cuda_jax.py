"""The JAX FFI entry points of the CUDA backend for the triplet and N-point counts.

The oracle is the numpy frontend on the CPU backend. Beyond the plumbing that
test_cpu_jax.py checks on the CPU, the CUDA handlers take device memory from
a scratch buffer whose size the binding computes beforehand: the cosines of
the theta edges for count3close, and the list of primaries, the histograms of
a batch of them and their products for count3 and countn. These tests run each with
inputs that need it, count3 and countn with more primaries than a batch holds.

JAX preallocates most of the device memory unless told not to; the variable is
set here before jax starts, and must be set in the environment when another
test module starts jax first.
"""

import os

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jax.config.update('jax_enable_x64', True)

from cucount.numpy import BinAttrs, MeshAttrs, Particles, count2, count3, count3close, countn, cpu_available  # noqa: E402

try:
    import cucount.jax as cj
    HAS_FFI_CUDA = cj.ffi_cudalib is not None
except ImportError:
    cj, HAS_FFI_CUDA = None, False

try:
    GPUS = jax.devices('gpu')
except RuntimeError:
    GPUS = []

pytestmark = pytest.mark.skipif(
    not (cpu_available() and HAS_FFI_CUDA and GPUS),
    reason='the CPU backend, the CUDA JAX FFI module and a GPU are all needed')


def sky_catalog(seed, n):
    rng = np.random.default_rng(seed)
    costheta = rng.uniform(-1., 1., n)
    phi = rng.uniform(0., 2 * np.pi, n)
    sintheta = np.sqrt(1. - costheta**2)
    distance = rng.uniform(1800., 2200., n)
    positions = np.column_stack([distance * sintheta * np.cos(phi), distance * sintheta * np.sin(phi), distance * costheta])
    return positions, rng.uniform(0.5, 1.5, n)


def box_catalog(seed, n, boxsize=300., offset=(2000., 0., 0.)):
    rng = np.random.default_rng(seed)
    return np.asarray(offset) + rng.uniform(0., boxsize, (n, 3)), rng.uniform(0.5, 1.5, n)


def assert_matches(got, want, rtol=1e-9):
    got = np.asarray(got)
    assert got.shape == want.shape
    scale = np.abs(want).max()
    assert scale > 0, 'the reference must not be empty'
    assert np.allclose(got, want, rtol=rtol, atol=1e-12 * scale)


@pytest.mark.parametrize('case', ['plain', 'poles', 'batches', 'same-isotropic'])
def test_count3_ffi_matches_numpy(case):
    """count3, with more nonzero primaries (100000) than a batch holds (65536), and with the same catalogue on both legs.

    For the latter, the oracle passes catalogue 3 as an object of its own, so that it takes the general path; the FFI
    computes the isotropic projections of the pipeline's 3PCF from one histogram.
    """
    edges = np.linspace(5., 100., 5)
    if case == 'batches':
        cats = [box_catalog(51, 100000), box_catalog(52, 100), box_catalog(53, 100)]
    else:
        cats = [box_catalog(seed, 400) for seed in (54, 55, 56)]
    projections = None
    if case == 'same-isotropic':
        cats[2] = cats[1]
        projections = [(ell, ell, m) for ell in range(6) for m in range(ell + 1)]
    if case == 'plain':
        battrs12, battrs13 = BinAttrs(s=edges), BinAttrs(s=edges)
    else:
        battrs12 = BinAttrs(s=edges, pole=(np.arange(6), 'firstpoint'))
        battrs13 = BinAttrs(s=edges, pole=(np.arange(6), 'firstpoint'))

    nparticles = [Particles(*cat) for cat in cats]
    mkw = dict(mattrs1=MeshAttrs(*nparticles, battrs=battrs12), mattrs2=MeshAttrs(*nparticles, battrs=battrs12),
               mattrs3=MeshAttrs(*nparticles, battrs=battrs13))
    want = count3(*nparticles, battrs12=battrs12, battrs13=battrs13, ells=projections, backend='cpu', **mkw)['weight']

    with jax.default_device(GPUS[0]):
        jparticles = [cj.Particles(*cat) for cat in cats]
        if case == 'same-isotropic':
            jparticles[2] = jparticles[1]
        jkw = dict(mattrs1=cj.MeshAttrs(*jparticles, battrs=battrs12), mattrs2=cj.MeshAttrs(*jparticles, battrs=battrs12),
                   mattrs3=cj.MeshAttrs(*jparticles, battrs=battrs13))
        got = cj.count3(*jparticles, battrs12=battrs12, battrs13=battrs13, ells=projections, backend='cuda', **jkw)['weight']
    assert_matches(got, want)


@pytest.mark.parametrize('case', ['s', 'theta', 'poles'])
def test_count3close_ffi_matches_numpy(case):
    """count3close, with theta legs on an angular mesh, whose edges' cosines take scratch memory."""
    cats = [sky_catalog(seed, 300) for seed in (57, 58, 59)]
    battrs23 = None
    if case == 'theta':
        edges = np.linspace(1., 20., 5)
        battrs12, battrs13, battrs23 = BinAttrs(theta=edges), BinAttrs(theta=edges), BinAttrs(theta=np.linspace(0.5, 30., 4))
    elif case == 'poles':
        edges = np.linspace(10., 400., 5)
        battrs12 = BinAttrs(s=edges, pole=(np.arange(4), 'firstpoint'))
        battrs13 = BinAttrs(s=edges, pole=(np.arange(4), 'firstpoint'))
    else:
        edges = np.linspace(10., 400., 5)
        battrs12, battrs13, battrs23 = BinAttrs(s=edges), BinAttrs(s=edges), BinAttrs(s=np.linspace(10., 600., 4))

    nparticles = [Particles(*cat) for cat in cats]
    mkw = dict(mattrs1=MeshAttrs(*nparticles, battrs=battrs12), mattrs2=MeshAttrs(*nparticles, battrs=battrs12),
               mattrs3=MeshAttrs(*nparticles, battrs=battrs13))
    want = count3close(*nparticles, battrs12=battrs12, battrs13=battrs13, battrs23=battrs23, backend='cpu', **mkw)['weight']

    with jax.default_device(GPUS[0]):
        jparticles = [cj.Particles(*cat) for cat in cats]
        jkw = dict(mattrs1=cj.MeshAttrs(*jparticles, battrs=battrs12), mattrs2=cj.MeshAttrs(*jparticles, battrs=battrs12),
                   mattrs3=cj.MeshAttrs(*jparticles, battrs=battrs13))
        got = cj.count3close(*jparticles, battrs12=battrs12, battrs13=battrs13, battrs23=battrs23, backend='cuda', **jkw)['weight']
    assert_matches(got, want, rtol=1e-8)


@pytest.mark.parametrize('n, ncatalogs, size, ells, los', [
    (3, 2, 100000, dict(ellmax=5), None), (4, 4, 400, dict(ellmax=2, parity='all'), None), (4, 2, 20000, dict(ellmax=5, poles=[0, 2]), 'firstpoint'),
    (5, 2, 6000, dict(ellmax=5), None), (6, 2, 401, dict(ellmax=1, parity='all'), None)])
def test_countn_ffi_matches_numpy(n, ncatalogs, size, ells, los):
    """countn, with more primaries than a batch holds, 65536 or 1 GiB of them, and with a catalog for each leg."""
    cats = [box_catalog(seed, size if seed == 65 or size < 10000 else 5000) for seed in range(65, 65 + ncatalogs)]
    kw = dict(n=n, battrs=BinAttrs(s=np.linspace(5., 50., 9)), ells=ells, los=los)
    want = countn(*[Particles(*cat) for cat in cats], backend='cpu', **kw)['weight']
    with jax.default_device(GPUS[0]):
        jparticles = [cj.Particles(*cat) for cat in cats]
        assert_matches(cj.countn(*jparticles, backend='cuda', **kw)['weight'], want)


def test_count2_ffi_keeps_its_settings_under_jit():
    """Each call carries its own settings: two binnings traced into one jitted function, and a cached jitted
    function run after a call with other settings, each count with their own edges (see test_cpu_jax.py)."""
    cats = [box_catalog(seed, 2000) for seed in (61, 62)]
    nparticles = [Particles(*cat) for cat in cats]
    all_edges = [np.linspace(1., 100., 11), np.linspace(50., 150., 11)]
    wants = []
    for edges in all_edges:
        battrs = BinAttrs(s=edges)
        wants.append(count2(*nparticles, battrs=battrs, mattrs=MeshAttrs(*nparticles, battrs=battrs), backend='cpu')['weight'])

    with jax.default_device(GPUS[0]):
        jparticles = [cj.Particles(*cat) for cat in cats]
        settings = []
        for edges in all_edges:
            battrs = BinAttrs(s=edges)
            settings.append((battrs, cj.MeshAttrs(*jparticles, battrs=battrs)))

        def run(index):
            battrs, mattrs = settings[index]
            return cj.count2(*jparticles, battrs=battrs, mattrs=mattrs, backend='cuda')['weight']

        both = jax.jit(lambda: (run(0), run(1)))()
        first = jax.jit(lambda: run(0))
        first()
        run(1)
        cached = first()
    assert_matches(both[0], wants[0])
    assert_matches(both[1], wants[1])
    assert_matches(cached, wants[0])


def test_ffi_tuning_on_cuda():
    """The CUDA backend takes nthreads 1, the one GPU of an FFI call, and refuses more GPUs and the CPU keys."""
    cats = [box_catalog(seed, 1000) for seed in (63, 64)]
    battrs = BinAttrs(s=np.linspace(1., 100., 11))
    nparticles = [Particles(*cat) for cat in cats]
    want = count2(*nparticles, battrs=battrs, mattrs=MeshAttrs(*nparticles, battrs=battrs), backend='cpu')['weight']

    with jax.default_device(GPUS[0]):
        jparticles = [cj.Particles(*cat) for cat in cats]
        kw = dict(battrs=battrs, mattrs=cj.MeshAttrs(*jparticles, battrs=battrs), backend='cuda')
        assert_matches(cj.count2(*jparticles, tuning={'nthreads': 1}, **kw)['weight'], want)
        with pytest.raises(ValueError, match='one GPU'):
            cj.count2(*jparticles, tuning={'nthreads': 2}, **kw)
        with pytest.raises(ValueError, match='unknown keys'):
            cj.count2(*jparticles, tuning={'isa': 'AVX2'}, **kw)
