"""The JAX FFI entry points of the CPU backend, including multi-device.

The oracle is the numpy frontend on the same backend: the two go through
different bindings (pybind vs the FFI handler) but the same kernels, so any
disagreement is in the FFI plumbing -- the staged attrs, the value layout or
the output shape -- which is exactly what this file is for.

Multiple CPU devices need XLA told about them before jaxlib initializes, so
that happens at import time here; when another module got to jax first the
sharded test is skipped rather than run against one device.
"""

import os

# Must precede the first jax import. Appended, not assigned: the cosmodesi
# environment sets XLA_FLAGS already and dropping it breaks other things.
if 'xla_force_host_platform_device_count' not in os.environ.get('XLA_FLAGS', ''):
    os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '')
                               + ' --xla_force_host_platform_device_count=4')

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jax.config.update('jax_enable_x64', True)

import cucount.numpy  # noqa: E402
from cucount.numpy import (BinAttrs, MeshAttrs, Particles, SelectionAttrs,  # noqa: E402
                           WeightAttrs, count2, count3, count3close, countn, cpu_available, cpulib)

try:
    import cucount.jax as cj
    HAS_FFI_CPU = cj.ffi_cpulib is not None
except ImportError:
    cj = None
    HAS_FFI_CPU = False

pytestmark = pytest.mark.skipif(
    not (cpu_available() and HAS_FFI_CPU),
    reason='the CPU backend and its JAX FFI module are both needed')

BOX = 1000.
SMAX = 100.
SEDGES = np.linspace(1., SMAX, 11)


def catalog(seed, n=600):
    rng = np.random.default_rng(seed)
    return rng.uniform(0., BOX, (n, 3)), rng.uniform(0.5, 1.5, n)


def sky_catalog(seed, n=80):
    rng = np.random.default_rng(seed)
    ct = rng.uniform(-1., 1., n)
    phi = rng.uniform(0., 2 * np.pi, n)
    st = np.sqrt(1. - ct**2)
    r = rng.uniform(1800., 2200., n)
    pos = np.column_stack([r * st * np.cos(phi), r * st * np.sin(phi), r * ct])
    return pos, rng.uniform(0.5, 1.5, n)


CPU_DEVICES = jax.devices('cpu')


def on_cpu():
    """Place the computation on a jax CPU device.

    Without this the arrays land on whatever the default platform is, and on a
    machine with a GPU that is CUDA -- where the cpu FFI target is not
    registered, by design. XLA reports that as a missing handler rather than
    as a placement problem, so pin it explicitly.
    """
    return jax.default_device(CPU_DEVICES[0])


def cpu_mesh(n=None):
    """A sharding mesh over jax's CPU devices, whatever the default platform."""
    n = len(CPU_DEVICES) if n is None else n
    return jax.make_mesh((n,), ('x',), devices=CPU_DEVICES[:n])


def place(mesh, array, shard=True):
    """Put an array on the mesh, split along its first axis or replicated.

    Particles only places its arrays itself with exchange=True, which is the
    multi-process path; here the placement has to be explicit, and shard_map
    requires the argument's sharding to match the in_specs it is given.
    """
    array = jax.numpy.asarray(array)
    spec = (jax.sharding.PartitionSpec('x', *([None] * (array.ndim - 1))) if shard
            else jax.sharding.PartitionSpec())
    return jax.device_put(array, jax.sharding.NamedSharding(mesh, spec))


def close(got, want, rtol=1e-9):
    got = np.asarray(got)
    scale = np.abs(want).max()
    assert scale > 0, 'the reference must not be empty'
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=rtol, atol=1e-12 * scale)


@pytest.mark.parametrize('battrs_kind', ['s', 's-mu', 's-pole', 'rp-pi'])
def test_count2_ffi_matches_numpy(battrs_kind):
    """The vectorised kernel and the generic path, both through the FFI."""
    pos1, w1 = catalog(1)
    pos2, w2 = catalog(2)
    if battrs_kind == 's':
        battrs = BinAttrs(s=SEDGES)
    elif battrs_kind == 's-mu':
        battrs = BinAttrs(s=SEDGES, mu=(np.linspace(-1., 1., 5), 'midpoint'))
    elif battrs_kind == 's-pole':
        battrs = BinAttrs(s=SEDGES, pole=(np.array([0, 2]), 'firstpoint'))
    else:  # routes to the scalar generic path
        battrs = BinAttrs(rp=(np.linspace(1., 80., 6), 'z'),
                          pi=(np.linspace(-80., 80., 9), 'z'))

    nparticles = (Particles(pos1, w1), Particles(pos2, w2))
    mattrs = MeshAttrs(*nparticles, battrs=battrs)
    want = count2(*nparticles, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']

    with on_cpu():
        jparticles = (cj.Particles(pos1, w1), cj.Particles(pos2, w2))
        got = cj.count2(*jparticles, battrs=battrs,
                        mattrs=cj.MeshAttrs(*jparticles, battrs=battrs),
                        backend="cpu")["weight"]
    close(got, want)


def test_count2_ffi_under_jit():
    pos1, w1 = catalog(3)
    pos2, w2 = catalog(4)
    battrs = BinAttrs(s=SEDGES)
    nparticles = (Particles(pos1, w1), Particles(pos2, w2))
    want = count2(*nparticles, battrs=battrs,
                  mattrs=MeshAttrs(*nparticles, battrs=battrs), backend='cpu')['weight']

    with on_cpu():
        jparticles = (cj.Particles(pos1, w1), cj.Particles(pos2, w2))
        mattrs = cj.MeshAttrs(*jparticles, battrs=battrs)
        # on_cpu() already pins the default device; jit's own device= is
        # deprecated.
        run = jax.jit(lambda: cj.count2(*jparticles, battrs=battrs, mattrs=mattrs,
                                        backend="cpu")["weight"])
        got = run()
    close(got, want)


def test_count2_ffi_keeps_its_settings_under_jit():
    """Each call carries its own settings: two binnings traced into one jitted function, and a cached jitted
    function run after a call with other settings, each count with their own edges.

    The settings used to be staged in module globals at trace time and read at execution time, so both calls
    of the jitted function counted with the edges staged last."""
    pos1, w1 = catalog(31)
    pos2, w2 = catalog(32)
    nparticles = (Particles(pos1, w1), Particles(pos2, w2))
    all_edges = [SEDGES, SEDGES + 0.5 * SMAX]
    wants = []
    for edges in all_edges:
        battrs = BinAttrs(s=edges)
        wants.append(count2(*nparticles, battrs=battrs, mattrs=MeshAttrs(*nparticles, battrs=battrs), backend='cpu')['weight'])

    with on_cpu():
        jparticles = (cj.Particles(pos1, w1), cj.Particles(pos2, w2))
        settings = []
        for edges in all_edges:
            battrs = BinAttrs(s=edges)
            settings.append((battrs, cj.MeshAttrs(*jparticles, battrs=battrs)))

        def run(index):
            battrs, mattrs = settings[index]
            return cj.count2(*jparticles, battrs=battrs, mattrs=mattrs, backend='cpu')['weight']

        both = jax.jit(lambda: (run(0), run(1)))()
        first = jax.jit(lambda: run(0))
        first()
        run(1)
        cached = first()
    close(both[0], wants[0])
    close(both[1], wants[1])
    close(cached, wants[0])


def test_count3close_ffi_keeps_its_settings_under_jit():
    """As for count2: two count3close binnings traced into one jitted function each count with their own."""
    cats = [sky_catalog(s, n=80) for s in (33, 34, 35)]
    nparticles = [Particles(*c) for c in cats]
    b12 = BinAttrs(s=np.linspace(10., 200., 4))
    all_b13 = [BinAttrs(s=np.linspace(10., 400., 5)), BinAttrs(s=np.linspace(100., 500., 5))]
    wants = []
    for b13 in all_b13:
        mkw = dict(mattrs1=MeshAttrs(*nparticles, battrs=b12), mattrs2=MeshAttrs(*nparticles, battrs=b12),
                   mattrs3=MeshAttrs(*nparticles, battrs=b13))
        wants.append(count3close(*nparticles, battrs12=b12, battrs13=b13, backend='cpu', **mkw)['weight'])

    with on_cpu():
        jparticles = [cj.Particles(*c) for c in cats]
        settings = [dict(battrs12=b12, battrs13=b13, mattrs1=cj.MeshAttrs(*jparticles, battrs=b12),
                         mattrs2=cj.MeshAttrs(*jparticles, battrs=b12), mattrs3=cj.MeshAttrs(*jparticles, battrs=b13))
                    for b13 in all_b13]
        both = jax.jit(lambda: tuple(cj.count3close(*jparticles, backend='cpu', **kw)['weight'] for kw in settings))()
    close(both[0], wants[0])
    close(both[1], wants[1])


def test_count2_ffi_with_selection_and_weights():
    """The staged attrs must survive the trip: selection, and a negative weight."""
    pos1, w1 = sky_catalog(5, n=300)
    pos2, w2 = sky_catalog(6, n=300)
    nw1 = np.random.default_rng(7).uniform(0., 0.1, len(w1))
    nw2 = np.random.default_rng(8).uniform(0., 0.1, len(w2))
    bits = [np.random.default_rng(9).integers(0, 0xffffffff, len(w1), dtype=np.uint64)]
    bits2 = [np.random.default_rng(10).integers(0, 0xffffffff, len(w2), dtype=np.uint64)]

    battrs = BinAttrs(s=np.linspace(10., 400., 9))
    sattrs = SelectionAttrs(theta=(0., 30.))
    nparticles = (Particles(pos1, [w1] + bits + [nw1]),
                  Particles(pos2, [w2] + bits2 + [nw2]))
    wattrs = WeightAttrs(bitwise=dict(weights=bits))
    mattrs = MeshAttrs(*nparticles, battrs=battrs, sattrs=sattrs)
    want = count2(*nparticles, battrs=battrs, mattrs=mattrs, sattrs=sattrs,
                  wattrs=wattrs, backend='cpu')['weight']

    with on_cpu():
        jparticles = (cj.Particles(pos1, [w1] + bits + [nw1]),
                      cj.Particles(pos2, [w2] + bits2 + [nw2]))
        got = cj.count2(*jparticles, battrs=battrs,
                        mattrs=cj.MeshAttrs(*jparticles, battrs=battrs, sattrs=sattrs),
                        sattrs=sattrs,
                        wattrs=cj.WeightAttrs(bitwise=dict(weights=bits)),
                        backend="cpu")["weight"]
    close(got, want)


@pytest.mark.parametrize('ells', [None, ([0, 2], [0, 2])])
def test_count3_ffi_matches_numpy(ells):
    cats = [sky_catalog(s, n=80) for s in (11, 12, 13)]
    e12 = np.linspace(10., 400., 5)
    if ells is None:
        b12, b13 = BinAttrs(s=e12), BinAttrs(s=e12)
    else:
        b12 = BinAttrs(s=e12, pole=(np.array(ells[0]), 'firstpoint'))
        b13 = BinAttrs(s=e12, pole=(np.array(ells[1]), 'firstpoint'))

    nparticles = [Particles(*c) for c in cats]
    mkw = dict(mattrs1=MeshAttrs(*nparticles, battrs=b12),
               mattrs2=MeshAttrs(*nparticles, battrs=b12),
               mattrs3=MeshAttrs(*nparticles, battrs=b13))
    want = count3(*nparticles, battrs12=b12, battrs13=b13, backend='cpu', **mkw)['weight']

    with on_cpu():
        jparticles = [cj.Particles(*c) for c in cats]
        jkw = dict(mattrs1=cj.MeshAttrs(*jparticles, battrs=b12),
                   mattrs2=cj.MeshAttrs(*jparticles, battrs=b12),
                   mattrs3=cj.MeshAttrs(*jparticles, battrs=b13))
        got = cj.count3(*jparticles, battrs12=b12, battrs13=b13, backend="cpu",
                        **jkw)["weight"]
    close(got, want)


@pytest.mark.parametrize('same_catalogue', [False, True])
def test_count3_ffi_projection_list_matches_numpy(same_catalogue):
    """A list of projections, and the same catalogue on both legs, staged through the FFI.

    The oracle passes catalogue 3 as an object of its own, so that it takes the general path.
    """
    cats = [sky_catalog(s, n=80) for s in (17, 18, 19)]
    if same_catalogue:
        cats[2] = cats[1]
    b12 = BinAttrs(s=np.linspace(10., 400., 5), pole=(np.arange(3), 'firstpoint'))
    projections = [(2, 2, -1), (0, 0, 0), (2, 0, 0), (1, 1, 1)]

    nparticles = [Particles(*c) for c in cats]
    mkw = dict(mattrs1=MeshAttrs(*nparticles, battrs=b12),
               mattrs2=MeshAttrs(*nparticles, battrs=b12),
               mattrs3=MeshAttrs(*nparticles, battrs=b12))
    want = count3(*nparticles, battrs12=b12, battrs13=b12, ells=projections, backend='cpu', **mkw)['weight']

    with on_cpu():
        jparticles = [cj.Particles(*c) for c in cats]
        if same_catalogue:
            jparticles[2] = jparticles[1]
        jkw = dict(mattrs1=cj.MeshAttrs(*jparticles, battrs=b12),
                   mattrs2=cj.MeshAttrs(*jparticles, battrs=b12),
                   mattrs3=cj.MeshAttrs(*jparticles, battrs=b12))
        got = cj.count3(*jparticles, battrs12=b12, battrs13=b12, ells=projections, backend="cpu",
                        **jkw)["weight"]
    close(got, want)


@pytest.mark.parametrize('third', [False, True])
def test_count3close_ffi_matches_numpy(third):
    cats = [sky_catalog(s, n=40) for s in (14, 15, 16)]
    e12 = np.linspace(10., 400., 5)
    b12, b13 = BinAttrs(s=e12), BinAttrs(s=e12)
    b23 = BinAttrs(s=np.linspace(10., 600., 4)) if third else None

    nparticles = [Particles(*c) for c in cats]
    mkw = dict(mattrs1=MeshAttrs(*nparticles, battrs=b12),
               mattrs2=MeshAttrs(*nparticles, battrs=b12),
               mattrs3=MeshAttrs(*nparticles, battrs=b13))
    want = count3close(*nparticles, battrs12=b12, battrs13=b13, battrs23=b23,
                       backend='cpu', **mkw)['weight']

    with on_cpu():
        jparticles = [cj.Particles(*c) for c in cats]
        jkw = dict(mattrs1=cj.MeshAttrs(*jparticles, battrs=b12),
                   mattrs2=cj.MeshAttrs(*jparticles, battrs=b12),
                   mattrs3=cj.MeshAttrs(*jparticles, battrs=b13))
        got = cj.count3close(*jparticles, battrs12=b12, battrs13=b13, battrs23=b23,
                             backend="cpu", **jkw)["weight"]
    close(got, want)


@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
def test_count3close_ffi_close_pair_on_default_meshes(close_pair):
    """Every close_pair through the jax frontend, with the meshes it builds itself.

    The regression case: this frontend sized the default meshes for close_pair
    whatever the CPU module traversed, so with a module that walked every close
    pair from particle 1, (2, 3) swept windows sized for the (2, 3) leg over the
    (1, 2) and (1, 3) ones and dropped nearly every triplet. The selection must
    be tighter than the binning, and the catalogues dense enough that the
    default mesh is finer than the shortfall, or the bug does not show.
    """
    cats = [sky_catalog(s, n=3000) for s in (21, 22, 23)]
    e12 = np.linspace(10., 400., 5)
    b12, b13 = BinAttrs(s=e12), BinAttrs(s=e12)
    kw = dict(battrs12=b12, battrs13=b13)
    kw[f'sattrs{close_pair[0]:d}{close_pair[1]:d}'] = SelectionAttrs(s=(0., 60.))
    nparticles = [Particles(*c) for c in cats]
    want = count3close(*nparticles, backend='cpu', close_pair=(1, 2), **kw)['weight']
    with on_cpu():
        jparticles = [cj.Particles(*c) for c in cats]
        got = cj.count3close(*jparticles, backend='cpu', close_pair=close_pair, **kw)['weight']
    close(got, want)


# n, number of catalogs, functions, line of sight
COUNTN_CASES = [(3, 2, dict(ellmax=5), None), (4, 4, dict(ellmax=2, parity='all'), None), (4, 2, dict(ellmax=2, poles=[0, 2]), 'firstpoint'),
                (5, 2, dict(ellmax=1, parity='all'), None), (6, 2, dict(ellmax=1), None)]


@pytest.mark.parametrize('n, ncatalogs, ells, los', COUNTN_CASES)
def test_countn_ffi_matches_numpy(n, ncatalogs, ells, los):
    cats = [catalog(seed, n=500) for seed in range(41, 41 + ncatalogs)]
    kw = dict(n=n, battrs=BinAttrs(s=np.linspace(10., 400., 7)), ells=ells, los=los, backend='cpu')
    want = countn(*[Particles(*c) for c in cats], **kw)['weight']
    with on_cpu():
        jparticles = [cj.Particles(*c) for c in cats]
        close(cj.countn(*jparticles, **kw)['weight'], want)


def test_countn_ffi_keeps_its_settings_under_jit():
    """As for count2: two requests, of different n, traced into one jitted function."""
    cats = [catalog(seed, n=500) for seed in (45, 46)]
    settings = [dict(n=3, battrs=BinAttrs(s=np.linspace(10., 400., 7)), ells=dict(ellmax=2), backend='cpu'),
                dict(n=4, battrs=BinAttrs(s=np.linspace(50., 300., 6)), ells=dict(ellmax=1), gap=20., backend='cpu')]
    wants = [countn(*[Particles(*c) for c in cats], **kw)['weight'] for kw in settings]
    with on_cpu():
        jparticles = [cj.Particles(*c) for c in cats]
        mattrs = [[cj.MeshAttrs(particle, battrs=kw['battrs']) for particle in jparticles] for kw in settings]
        both = jax.jit(lambda: tuple(cj.countn(*jparticles, mattrs=mattr, **kw)['weight'] for kw, mattr in zip(settings, mattrs)))()
    for got, want in zip(both, wants): close(got, want)


@pytest.mark.skipif(len(CPU_DEVICES) < 2, reason='jax started before this module, with a single CPU device')
def test_countn_sharded_matches_numpy():
    """The first catalog split over the devices, the others replicated."""
    cats = [catalog(seed, n=100 * len(CPU_DEVICES)) for seed in (47, 48)]
    kw = dict(n=4, battrs=BinAttrs(s=np.linspace(10., 400., 7)), ells=dict(ellmax=2, parity='all'), backend='cpu')
    nparticles = [Particles(*c) for c in cats]
    want = countn(*nparticles, **kw)['weight']
    sharding_mesh = cpu_mesh()
    with on_cpu():
        jparticles = [cj.Particles(place(sharding_mesh, positions, shard=shard), place(sharding_mesh, weights, shard=shard))
                      for (positions, weights), shard in zip(cats, [True, False])]
        mattrs = [cj.MeshAttrs(cj.Particles(*c), battrs=kw['battrs']) for c in cats]
        close(cj.countn(*jparticles, mattrs=mattrs, sharding_mesh=sharding_mesh, **kw)['weight'], want)


def test_countn_lsstypes_matches_numpy():
    """The counts in lsstypes format, from particles of jax and numpy."""
    types = pytest.importorskip('lsstypes')
    if not hasattr(types, 'CountNPoles'): pytest.skip('this lsstypes has no N-point counts')
    from cucount.types import countn as types_countn

    cats = [catalog(seed, n=500) for seed in (49, 50)]
    kw = dict(n=4, battrs=BinAttrs(s=np.linspace(10., 400., 7)), ells=dict(ellmax=2, poles=[0, 2]), los='firstpoint', backend='cpu')
    want = types_countn(*[Particles(*c) for c in cats], **kw)['weight']
    with on_cpu(): got = types_countn(*[cj.Particles(*c) for c in cats], **kw)['weight']
    assert isinstance(got, types.CountNPoles) and got.ells == want.ells
    for ell in want.ells[:4]:
        for name in ['counts', 'norm']: close(np.asarray(got.get(ell).values(name)), want.get(ell).values(name))


@pytest.mark.parametrize('sharded', [False, pytest.param(True, marks=pytest.mark.skipif(len(CPU_DEVICES) < 2, reason='a single CPU device'))])
def test_count2_lsstypes_self_pairs(sharded):
    """The auto-counts in lsstypes format leave out the self pairs as with the particles of numpy, over several devices too."""
    pytest.importorskip('lsstypes')
    from cucount.types import count2 as types_count2
    positions, weights = catalog(51, n=100 * len(CPU_DEVICES))
    battrs = BinAttrs(s=np.linspace(0., SMAX, 5), mu=(np.linspace(-1., 1., 101), 'midpoint'))
    kwargs = dict(battrs=battrs, mattrs=MeshAttrs(Particles(positions, weights), battrs=battrs), backend='cpu')
    want = types_count2(Particles(positions, weights), **kwargs)['weight'].values('counts')
    assert np.all(want >= -1e-9 * weights.sum())

    with on_cpu():
        kwargs.update(mattrs=cj.MeshAttrs(cj.Particles(positions, weights), battrs=battrs, backend='cpu'))
        if sharded:
            # As cj.create_sharding_mesh, over the CPU devices
            sharding_mesh = jax.make_mesh((len(CPU_DEVICES),), ('x',), devices=CPU_DEVICES, axis_types=(jax.sharding.AxisType.Auto,))
            particles = cj.Particles(*[place(sharding_mesh, array) for array in (positions, weights)])
            with sharding_mesh: got = types_count2(particles, **kwargs)['weight'].values('counts')
        else:
            got = types_count2(cj.Particles(positions, weights), **kwargs)['weight'].values('counts')
    close(got, want)


def test_unknown_backend_is_rejected():
    pos, w = catalog(17, n=100)
    battrs = BinAttrs(s=SEDGES)
    p = (cj.Particles(pos, w), cj.Particles(pos, w))
    mattrs = cj.MeshAttrs(*p, battrs=battrs)
    with pytest.raises(ValueError, match='backend must be one of'):
        cj.count2(*p, battrs=battrs, mattrs=mattrs, backend='gpu')


def test_cpu_nthreads_default_and_override(monkeypatch):
    """Without set_cpu_nthreads, each call gets the process's CPUs shared among its jax CPU devices.

    The FFI used to stage 1 thread unless told otherwise, so a pipeline that
    never called set_cpu_nthreads ran single-threaded without a word.
    """
    staged = []
    real = cj.ffi_cpulib.count2_request
    monkeypatch.setattr(cj.ffi_cpulib, 'count2_request',
                        lambda *args, **kwargs: (staged.append(kwargs['nthreads']), real(*args, **kwargs))[1])
    pos, w = catalog(23, n=100)
    battrs = BinAttrs(s=SEDGES)
    ndevices = len(jax.local_devices(backend='cpu'))

    def run():
        with on_cpu():
            p = (cj.Particles(pos, w), cj.Particles(pos, w))
            return cj.count2(*p, battrs=battrs, mattrs=cj.MeshAttrs(*p, battrs=battrs), backend='cpu')['weight']

    try:
        cj.set_cpu_nthreads(None)
        monkeypatch.setenv('CUCOUNT_CPU_NTHREADS', str(4 * ndevices))
        want = run()
        assert staged[-1] == cj.get_cpu_nthreads() == 4
        monkeypatch.delenv('CUCOUNT_CPU_NTHREADS')
        run()
        assert staged[-1] == max(len(os.sched_getaffinity(0)) // ndevices, 1)
        cj.set_cpu_nthreads(3)
        close(run(), want)
        assert staged[-1] == 3
    finally:
        cj.set_cpu_nthreads(None)


def test_default_backend_follows_jax_platform(monkeypatch):
    """With no keyword and no CUCOUNT_BACKEND, arrays on a jax CPU device run the CPU kernel on a CPU-sized mesh."""
    monkeypatch.delenv('CUCOUNT_BACKEND', raising=False)
    pos1, w1 = catalog(24)
    pos2, w2 = catalog(25)
    battrs = BinAttrs(s=SEDGES)
    nparticles = (Particles(pos1, w1), Particles(pos2, w2))
    want = count2(*nparticles, battrs=battrs, mattrs=MeshAttrs(*nparticles, battrs=battrs, backend='cpu'),
                  backend='cpu')['weight']
    with on_cpu():
        assert cj._resolve_backend() == 'cpu'
        jparticles = (cj.Particles(pos1, w1), cj.Particles(pos2, w2))
        assert np.all(cj.MeshAttrs(*jparticles, battrs=battrs).meshsize
                      == MeshAttrs(*nparticles, battrs=battrs, backend='cpu').meshsize)
        close(cj.count2(*jparticles, battrs=battrs)['weight'], want)
        # the variable still wins over the platform
        monkeypatch.setenv('CUCOUNT_BACKEND', 'cuda')
        assert cj._resolve_backend() == 'cuda'


NDEVICES = len(jax.devices('cpu')) if jax is not None else 0


@pytest.mark.skipif(NDEVICES < 2, reason='needs at least 2 jax CPU devices')
@pytest.mark.parametrize('battrs_kind', ['s', 'rp-pi'])
def test_count2_sharded_over_cpu_devices(battrs_kind):
    """shard_map splits catalogue 1 across devices and psums the counts.

    The result must not depend on the device count, for the vectorised kernel
    and for the generic path alike.
    """
    pos1, w1 = catalog(18)
    pos2, w2 = catalog(19)
    if battrs_kind == 's':
        battrs = BinAttrs(s=SEDGES)
    else:
        battrs = BinAttrs(rp=(np.linspace(1., 80., 6), 'z'),
                          pi=(np.linspace(-80., 80., 9), 'z'))

    nparticles = (Particles(pos1, w1), Particles(pos2, w2))
    want = count2(*nparticles, battrs=battrs,
                  mattrs=MeshAttrs(*nparticles, battrs=battrs), backend='cpu')['weight']

    mesh = cpu_mesh()
    with mesh:
        # Catalogue 1 is split across devices, catalogue 2 replicated: that is
        # the in_specs count2 builds its shard_map with.
        jparticles = (cj.Particles(place(mesh, pos1), place(mesh, w1),
                                   sharding_mesh=mesh),
                      cj.Particles(place(mesh, pos2, shard=False),
                                   place(mesh, w2, shard=False), sharding_mesh=mesh))
        mattrs = cj.MeshAttrs(*jparticles, battrs=battrs)
        got = cj.count2(*jparticles, battrs=battrs, mattrs=mattrs, backend="cpu",
                        sharding_mesh=mesh)["weight"]
    close(got, want)


@pytest.mark.skipif(NDEVICES < 2, reason='needs at least 2 jax CPU devices')
@pytest.mark.parametrize('same_catalogue', [False, True])
def test_count3_sharded_over_cpu_devices(same_catalogue):
    """Catalogue 1 sharded; with same_catalogue, catalogue 2 is catalogue 3 too, replicated, binned once."""
    cats = [sky_catalog(s, n=80) for s in (20, 21, 22)]
    if same_catalogue:
        cats[2] = cats[1]
    e12 = np.linspace(10., 400., 5)
    b12, b13 = BinAttrs(s=e12), BinAttrs(s=e12)

    nparticles = [Particles(*c) for c in cats]
    want = count3(*nparticles, battrs12=b12, battrs13=b13, backend='cpu',
                  mattrs1=MeshAttrs(*nparticles, battrs=b12),
                  mattrs2=MeshAttrs(*nparticles, battrs=b12),
                  mattrs3=MeshAttrs(*nparticles, battrs=b13))['weight']

    mesh = cpu_mesh()
    with mesh:
        # shard_particle defaults to 1, so only catalogue 1 is split.
        jparticles = [cj.Particles(place(mesh, pos, shard=(i == 0)),
                                   place(mesh, w, shard=(i == 0)), sharding_mesh=mesh)
                      for i, (pos, w) in enumerate(cats)]
        if same_catalogue:
            jparticles[2] = jparticles[1]
        got = cj.count3(*jparticles, battrs12=b12, battrs13=b13, backend='cpu',
                        mattrs1=cj.MeshAttrs(*jparticles, battrs=b12),
                        mattrs2=cj.MeshAttrs(*jparticles, battrs=b12),
                        mattrs3=cj.MeshAttrs(*jparticles, battrs=b13),
                        sharding_mesh=mesh)['weight']
    close(got, want)


def narrowest_isa():
    """The narrowest attainable Highway target: always compiled in, so a safe pin."""
    return cpulib.available_targets()[-1]


@pytest.mark.parametrize('key', ['nthreads', 'isa', 'scatter', 'float32'])
def test_count2_ffi_tuning_matches_numpy(key):
    """Each tuning key of the CPU backend gives the counts of the numpy frontend with the same key."""
    tuning = {key: {'nthreads': 2, 'isa': narrowest_isa(), 'scatter': 'binmajor', 'float32': True}[key]}
    pos1, w1 = catalog(41)
    pos2, w2 = catalog(42)
    battrs = BinAttrs(s=SEDGES, mu=(np.linspace(-1., 1., 5), 'midpoint'))
    nparticles = (Particles(pos1, w1), Particles(pos2, w2))
    want = count2(*nparticles, battrs=battrs, mattrs=MeshAttrs(*nparticles, battrs=battrs), backend='cpu',
                  tuning=tuning)['weight']

    with on_cpu():
        jparticles = (cj.Particles(pos1, w1), cj.Particles(pos2, w2))
        got = cj.count2(*jparticles, battrs=battrs, mattrs=cj.MeshAttrs(*jparticles, battrs=battrs), backend='cpu',
                        tuning=tuning)['weight']
    close(got, want)


@pytest.mark.parametrize('name', ['count3', 'count3close'])
def test_triplet_ffi_tuning_matches_numpy(name):
    """The tuning keys of the triplet counts, the threads and the Highway target, as for count2."""
    tuning = {'nthreads': 2, 'isa': narrowest_isa()}
    cats = [sky_catalog(seed, n=60) for seed in (43, 44, 45)]
    b12 = b13 = BinAttrs(s=np.linspace(10., 400., 5))
    nparticles = [Particles(*cat) for cat in cats]
    want = getattr(cucount.numpy, name)(*nparticles, battrs12=b12, battrs13=b13, backend='cpu', tuning=tuning,
                                        mattrs1=MeshAttrs(*nparticles, battrs=b12), mattrs2=MeshAttrs(*nparticles, battrs=b12),
                                        mattrs3=MeshAttrs(*nparticles, battrs=b13))['weight']

    with on_cpu():
        jparticles = [cj.Particles(*cat) for cat in cats]
        got = getattr(cj, name)(*jparticles, battrs12=b12, battrs13=b13, backend='cpu', tuning=tuning,
                                mattrs1=cj.MeshAttrs(*jparticles, battrs=b12), mattrs2=cj.MeshAttrs(*jparticles, battrs=b12),
                                mattrs3=cj.MeshAttrs(*jparticles, battrs=b13))['weight']
    close(got, want)


def test_ffi_tuning_is_refused_as_by_numpy():
    """An unknown key, a count2 key on a triplet count and an unknown ISA are refused before the call."""
    pos, w = catalog(46, n=100)
    battrs = BinAttrs(s=SEDGES)
    with on_cpu():
        particles = (cj.Particles(pos, w), cj.Particles(pos, w))
        kw = dict(battrs=battrs, mattrs=cj.MeshAttrs(*particles, battrs=battrs), backend='cpu')
        with pytest.raises(ValueError, match='unknown keys'):
            cj.count2(*particles, tuning={'nblocks': 4}, **kw)
        with pytest.raises(ValueError, match='unknown or unavailable'):
            cj.count2(*particles, tuning={'isa': 'NOT_AN_ISA'}, **kw)
        with pytest.raises(ValueError, match='unknown keys'):
            cj.count3(*particles, particles[0], battrs12=battrs, battrs13=battrs, backend='cpu',
                      tuning={'scatter': 'binmajor'})


def test_ffi_handler_refuses_an_unknown_isa(monkeypatch):
    """With the frontend check stepped over, the handler refuses the ISA it cannot pin, as the numpy binding does."""
    monkeypatch.setattr(cucount.numpy.cpulib, 'available_targets', lambda: ['NOT_AN_ISA'])
    pos, w = catalog(47, n=100)
    battrs = BinAttrs(s=SEDGES)
    with on_cpu():
        particles = (cj.Particles(pos, w), cj.Particles(pos, w))
        with pytest.raises(Exception, match='unknown or unavailable'):
            counts = cj.count2(*particles, battrs=battrs, mattrs=cj.MeshAttrs(*particles, battrs=battrs), backend='cpu',
                               tuning={'isa': 'NOT_AN_ISA'})
            counts['weight'].block_until_ready()


@pytest.mark.skipif(NDEVICES < 2, reason='needs at least 2 jax CPU devices')
def test_count2_sharded_with_a_pinned_isa():
    """One FFI call per device, each pinning the Highway target: the pins take turns."""
    pos1, w1 = catalog(48)
    pos2, w2 = catalog(49)
    battrs = BinAttrs(s=SEDGES)
    nparticles = (Particles(pos1, w1), Particles(pos2, w2))
    want = count2(*nparticles, battrs=battrs, mattrs=MeshAttrs(*nparticles, battrs=battrs), backend='cpu')['weight']

    mesh = cpu_mesh()
    with mesh:
        jparticles = (cj.Particles(place(mesh, pos1), place(mesh, w1), sharding_mesh=mesh),
                      cj.Particles(place(mesh, pos2, shard=False), place(mesh, w2, shard=False), sharding_mesh=mesh))
        got = cj.count2(*jparticles, battrs=battrs, mattrs=cj.MeshAttrs(*jparticles, battrs=battrs), backend='cpu',
                        tuning={'isa': narrowest_isa()}, sharding_mesh=mesh)['weight']
    close(got, want)
