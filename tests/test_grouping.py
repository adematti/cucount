"""The groups of particles, and the counts of groups against those of the particles.

The counts of groups are those of the particles in expectation only. Most catalogs here are therefore made of tight clumps, far
apart: as long as no cell holds two clumps, the counts of groups are those of the particles, for any binning, weight and backend,
up to the size of the clumps.
"""

import logging
import os
import re

# Several CPU devices for the sharded counts, before the first jax import, as in test_cpu_jax.py
if 'xla_force_host_platform_device_count' not in os.environ.get('XLA_FLAGS', ''):
    os.environ['XLA_FLAGS'] = os.environ.get('XLA_FLAGS', '') + ' --xla_force_host_platform_device_count=4'

import numpy as np
import pytest

import cucount.numpy
from cucount.numpy import BinAttrs, GroupAttrs, MeshAttrs, Particles, SelectionAttrs, SplitAttrs, WeightAttrs, count2, count3, count3close
from cuda_oracle import needs_cuda

BACKENDS = [pytest.param('cpu', marks=pytest.mark.skipif(not cucount.numpy.cpu_available(), reason='the CPU backend is needed')),
            pytest.param('cuda', marks=needs_cuda)]
BOX, CLUMP = 1000., 8
OFFSET = np.array([1500., 300., 200.])
SEDGES = np.array([0., 60., 140., 230., 330., 500.])
THETA = np.array([0.5, 4., 8., 12., 20.])


def catalog(seed, offset=OFFSET, spin=False, splits=None, sky=False):
    """Clumps of CLUMP particles on a distorted lattice, more than 100 apart in space, or 1.5 degrees on the sky."""
    rng = np.random.default_rng(seed)
    shape, step = ((1, 11, 11), (300., 100., 100.)) if sky else ((5, 5, 5), (200., 200., 200.))
    centers = np.stack(np.meshgrid(*[np.arange(size) for size in shape], indexing='ij'), axis=-1).reshape(-1, 3) + 0.5
    centers = (centers + rng.uniform(-0.2, 0.2, centers.shape)) * step
    centers = np.repeat(centers, CLUMP, axis=0)
    positions = centers + rng.uniform(-1e-6, 1e-6, centers.shape) + offset
    order = rng.permutation(len(positions))
    kwargs = {}
    if spin: kwargs['spin_values'] = rng.normal(0.2, 1., (len(positions), 2))
    if splits: kwargs['splits'] = rng.integers(0, splits, len(positions))
    return Particles(positions, rng.uniform(0.5, 1.5, len(positions)), **kwargs)[order]


def assert_grouped(caplog):
    """Check that some counts were those of groups."""
    messages = [record.getMessage() for record in caplog.records if record.getMessage().startswith('Grouping')]
    assert any('cells of' in message for message in messages), messages


def assert_same(counts, reference, rtol=1e-6):
    assert counts.keys() == reference.keys()
    for name in reference:
        assert np.shape(counts[name]) == np.shape(reference[name])
        scale = np.abs(np.asarray(reference['weight'])).max()
        np.testing.assert_allclose(np.asarray(counts[name]), np.asarray(reference[name]), rtol=0., atol=rtol * scale, err_msg=name)


@pytest.mark.parametrize('kwargs', [dict(s=150.), dict(s=150., boxsize=300.), dict(s=150., boxsize=(300., 400., 350.)), dict(theta=12.), dict(theta=80.)])
@pytest.mark.parametrize('splits', [None, 3])
def test_group_sums(kwargs, splits):
    """Each group holds the particles of a cell, split label and sign of weight, at the position of one of them."""
    rng = np.random.default_rng(0)
    size = 4000
    positions, weights = rng.uniform(-400., 400., (size, 3)), rng.normal(size=size)
    weights[::50] = 0.
    labels = None if splits is None else rng.integers(0, splits, size)
    particles = Particles(positions, weights, splits=labels)
    groups = particles.group(**kwargs)
    group_weights, = groups.get('individual_weight')
    assert 1 < groups.size < size / 2 and np.all(group_weights != 0.)

    # The particles that the groups are drawn from
    drawn = np.array([np.flatnonzero(np.all(positions == position, axis=-1)).item() for position in groups.positions])
    assert np.unique(drawn).size == groups.size and np.array_equal(np.sign(group_weights), np.sign(weights[drawn]))
    group_positions = groups.positions
    if 'theta' in kwargs:
        positions, group_positions = [array / np.sqrt(np.sum(array**2, axis=-1, keepdims=True)) for array in [positions, group_positions]]
        # Largest distance in a cell, for a side of 90 degrees over a power of 2
        extent = np.sqrt(2.) * np.radians(90. / 2**np.ceil(np.log2(90. / kwargs['theta'])))
    else:
        if 'boxsize' in kwargs: positions, group_positions = [array % np.array(kwargs['boxsize']) for array in [positions, group_positions]]
        extent = np.sqrt(3.) * kwargs['s']
    if splits is None: labels, group_labels = np.zeros(size, dtype='i8'), np.zeros(groups.size, dtype='i8')
    else:
        group_labels, = groups.get('split')
        assert np.array_equal(group_labels, labels[drawn])
    for label in np.unique(labels):
        for sign in [-1., 1.]:
            mask, group_mask = (labels == label) & (sign * weights > 0.), (group_labels == label) & (sign * group_weights > 0.)
            np.testing.assert_allclose(group_weights[group_mask].sum(), weights[mask].sum(), rtol=1e-12)
            # Each particle is near a group
            distances = np.sqrt(np.sum((positions[mask][:, None] - group_positions[group_mask])**2, axis=-1)).min(axis=-1)
            assert distances.max() < extent


@pytest.mark.parametrize('kwargs', [dict(s=150.), dict(theta=20.)])
def test_group_draws(kwargs):
    """The groups have the distribution of the particles on average over the draws, which differ from a seed to another."""
    rng = np.random.default_rng(4)
    positions, weights = rng.uniform(-400., 400., (3000, 3)), rng.uniform(0., 2., 3000)**2
    particles = Particles(positions, weights)
    draws = [particles.group(**kwargs, seed=seed) for seed in range(400)]
    assert not np.array_equal(draws[0].positions, draws[1].positions)
    assert np.array_equal(draws[1].positions, particles.group(**kwargs, seed=1).positions)
    # The weights in narrow slices, that cut the cells
    edges = np.linspace(-400., 400., 41)
    slices = np.array([np.histogram(groups.positions[:, 0], bins=edges, weights=groups.get('individual_weight')[0])[0] for groups in draws])
    errors = (slices.mean(axis=0) - np.histogram(positions[:, 0], bins=edges, weights=weights)[0]) / (slices.std(axis=0) / len(draws)**0.5)
    assert np.abs(errors).max() < 4.5 and 0.6 < np.mean(errors**2) < 1.7


def test_group_nested_and_threads():
    """The groups of large cells are made of whole groups of small ones, and do not depend on the number of threads."""
    rng = np.random.default_rng(1)
    particles = Particles(rng.uniform(-400., 400., (40000, 3)), rng.uniform(0.5, 1.5, 40000), spin_values=rng.normal(size=(40000, 2)))
    for name, cellsizes in [('s', (20., 40.)), ('theta', (3., 6.))]:
        groups = [particles.group(**{name: cellsizes[1]}, backend='cpu', nthreads=nthreads) for nthreads in [1, 7]]
        assert np.array_equal(groups[0].positions, groups[1].positions)
        assert all(np.array_equal(*values) for values in zip(*[group.values for group in groups]))
        regrouped = particles.group(**{name: cellsizes[0]}).group(**{name: cellsizes[1]})
        assert regrouped.size == groups[0].size
        np.testing.assert_allclose(*[np.sort(group.get('individual_weight')[0]) for group in [regrouped, groups[0]]], rtol=1e-12)


@needs_cuda
@pytest.mark.parametrize('frontend', ['numpy', 'jax', 'jax-sharded'])
@pytest.mark.parametrize('size', [0, 1, 3000, 200000])
@pytest.mark.parametrize('kwargs', [dict(s=7.), dict(s=300.), dict(s=20., boxsize=300.), dict(s=20., boxsize=(300., 400., 350.)), dict(theta=0.5), dict(theta=80.)])
def test_group_backends(kwargs, size, frontend):
    """The GPU makes the groups of the CPU, in the same order, and groups of groups too."""
    rng = np.random.default_rng(5)
    # Cells of very different numbers of particles, and particles of zero weight, as those that pad the catalogs of several devices
    positions, weights = rng.normal(0., 1., (size, 3)) * rng.choice([1., 30., 400.], (size, 1)) + [100., 200., -50.], rng.normal(0.5, 1., size)
    weights[rng.uniform(size=size) < 0.4] = 0.
    bitwise = [rng.integers(-2**62, 2**62, size) for _ in range(2)]
    particles = Particles(positions, [weights] + bitwise, spin_values=rng.normal(size=(size, 2)), splits=rng.integers(-2, 5, size))
    if frontend == 'numpy': device_particles = particles
    else:
        jax = pytest.importorskip('jax')
        jax.config.update('jax_enable_x64', True)
        import cucount.jax as cj
        if jax.default_backend() != 'gpu': pytest.skip('jax must run on the GPU')
        device_particles = cj.Particles(positions, [weights] + bitwise, spin_values=particles.get('spin'), splits=particles.get('split')[0])
    kwargs = dict(kwargs, spin=2, seed=3)

    def group(*args, **kwargs):
        if frontend != 'jax-sharded': return device_particles.group(*args, **kwargs)
        with cj.create_sharding_mesh(): return device_particles.group(*args, **kwargs)

    groups, device_groups = particles.group(**kwargs, backend='cpu'), group(**kwargs, backend='cuda')
    for _ in range(2):
        npad = device_groups.size - groups.size
        assert 0 <= npad < (len(jax.devices()) if frontend == 'jax-sharded' else 1)
        assert np.array_equal(np.asarray(device_groups.positions)[:groups.size], groups.positions)
        assert np.all(np.asarray(device_groups.get('individual_weight')[0])[groups.size:] == 0.)
        for name in ['individual_weight', 'split', 'bitwise_weight']:
            assert all(np.array_equal(np.asarray(value)[:groups.size], reference) for value, reference in zip(device_groups.get(name), groups.get(name), strict=True))
        for value, reference in zip(device_groups.get('spin'), groups.get('spin'), strict=True):
            # The sums of the spins come close to cancel out between weights of different spins
            np.testing.assert_allclose(np.asarray(value)[:groups.size], reference, rtol=1e-9, atol=1e-9)
        # The groups of the larger cells that the counts take next
        name = next(iter(kwargs))
        kwargs[name] *= 2.
        groups, device_particles = groups.group(**kwargs, backend='cpu'), device_groups
        device_groups = group(**kwargs, backend='cuda')


@pytest.mark.parametrize('spin', [1, 2])
@pytest.mark.parametrize('dec', [0., 60., 89.95])
def test_group_spin(spin, dec):
    """The spin of a group projects, for a distant particle, as the mean of those of its particles, next to a pole too."""
    rng = np.random.default_rng(2)
    size = 500
    ra = (359.99 + rng.uniform(-0.05, 0.05, size) / np.cos(np.radians(dec))) % 360.
    particles = Particles([ra, dec + rng.uniform(-0.04, 0.04, size)], rng.uniform(0.5, 1.5, size), spin_values=rng.normal(0.3, 1., (size, 2)), positions_type='rd')
    groups = particles.group(theta=10., spin=spin)
    assert groups.size <= 4
    distant = Particles([np.array([40.]), np.array([dec - 30.])], np.ones(1), positions_type='rd')
    counts, reference = [count2(particle, distant, battrs=BinAttrs(theta=np.array([1., 90.])), wattrs=WeightAttrs(spin=(spin, 0))) for particle in [groups, particles]]
    assert_same(counts, reference, rtol=2e-3)


def test_group_refusals():
    particles = catalog(0)
    for kwargs in [dict(), dict(s=1., theta=1.)]:
        with pytest.raises(ValueError, match='either'): particles.group(**kwargs)
    with pytest.raises(ValueError, match='positive'): particles.group(s=0.)
    with pytest.raises(ValueError, match='too many cells'): particles.group(s=1e-12)
    ones = np.ones(particles.size)
    with pytest.raises(ValueError, match='negative'): Particles(particles.positions, [ones, ones.astype('i8'), ones]).group(s=1.)
    # Beyond 1 / sqrt(3), the two particles of a pair can be in the same cell
    for fraction in [0.6, 0., -0.1]:
        with pytest.raises(ValueError, match='fraction'): GroupAttrs(fraction=fraction)
    with pytest.raises(ValueError, match='without k'):
        count2(particles, particles, battrs=BinAttrs(k=np.linspace(0.01, 0.1, 3), pole=(np.array([0, 2]), 'firstpoint')), gattrs=GroupAttrs(fraction=0.1, min_size=1))


COUNT2 = {
    's': dict(battrs=dict(s=SEDGES)),
    's-mu': dict(battrs=dict(s=SEDGES, mu=(np.linspace(-1., 1., 5), 'midpoint'))),
    'mu-s': dict(battrs=dict(mu=(np.linspace(-1., 1., 5), 'midpoint'), s=SEDGES)),
    's-pole': dict(battrs=dict(s=SEDGES, pole=(np.arange(5), 'firstpoint'))),
    'rp-pi': dict(battrs=dict(rp=(SEDGES, 'midpoint'), pi=(np.linspace(-400., 400., 3), 'midpoint'))),
    'theta': dict(battrs=dict(theta=THETA)),
    'theta-s': dict(battrs=dict(theta=THETA, s=np.array([50., 400., 900.]))),
    'theta-selection': dict(battrs=dict(s=SEDGES), sattrs=dict(theta=(4., 180.))),
    's-selection': dict(battrs=dict(theta=THETA), sattrs=dict(s=(30., 400.))),
    'angular': dict(battrs=dict(s=SEDGES), angular=dict(edges=np.array([4., 6., 10.]), weight=np.array([1.5, 1.2]))),
    'angular-theta': dict(battrs=dict(theta=THETA), angular=dict(edges=np.array([0.1, 6., 10.]), weight=np.array([1.5, 1.2]))),
}


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('same', [False, True])
@pytest.mark.parametrize('case', COUNT2)
def test_count2(case, same, backend, caplog):
    kwargs = dict(COUNT2[case])
    kwargs['battrs'] = BinAttrs(**kwargs['battrs'])
    if 'sattrs' in kwargs: kwargs['sattrs'] = SelectionAttrs(**kwargs['sattrs'])
    kwargs['wattrs'] = WeightAttrs(angular=kwargs.pop('angular', None))
    particles = [catalog(seed, sky='theta' in case) for seed in range(2)]
    if same: particles = particles[:1] * 2
    reference = count2(*particles, **kwargs, backend=backend)
    with caplog.at_level(logging.INFO, logger='cucount'):
        counts = count2(*particles, **kwargs, backend=backend, gattrs=GroupAttrs(fraction=0.1, min_size=1))
    assert_grouped(caplog)
    assert_same(counts, reference)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('mode', ['jackknife', 'matrix'])
def test_count2_splits(mode, backend, caplog):
    particles = [catalog(0, splits=2), catalog(1, splits=2)]
    kwargs = dict(battrs=BinAttrs(s=SEDGES, pole=(np.arange(3), 'firstpoint')), spattrs=SplitAttrs(mode=mode, nsplits=2), backend=backend)
    reference = count2(*particles, **kwargs)
    with caplog.at_level(logging.INFO, logger='cucount'): counts = count2(*particles, **kwargs, gattrs=GroupAttrs(fraction=0.1, min_size=1))
    assert_grouped(caplog)
    assert_same(counts, reference)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('axis', ['theta', 's'])
@pytest.mark.parametrize('spins', [(0, 2), (2, 0), (2, 2), (1, 2), 'auto'])
def test_count2_spins(spins, axis, backend, caplog):
    if spins == 'auto': spins, particles = (2, 2), [catalog(0, spin=True, sky=axis == 'theta')] * 2
    else: particles = [catalog(seed, spin=bool(spin), sky=axis == 'theta') for seed, spin in enumerate(spins)]
    kwargs = dict(battrs=BinAttrs(**{axis: {'theta': THETA, 's': SEDGES}[axis]}), wattrs=WeightAttrs(spin=spins), backend=backend)
    reference = count2(*particles, **kwargs)
    with caplog.at_level(logging.INFO, logger='cucount'): counts = count2(*particles, **kwargs, gattrs=GroupAttrs(fraction=0.1, min_size=1))
    assert_grouped(caplog)
    assert_same(counts, reference)


@pytest.mark.parametrize('backend', BACKENDS)
def test_count2_periodic(backend, caplog):
    particles = [catalog(seed, offset=-250.) for seed in range(2)]
    battrs = BinAttrs(s=SEDGES, mu=(np.linspace(-1., 1., 5), 'z'))
    mattrs = MeshAttrs(*particles, battrs=battrs, boxsize=BOX, periodic=True, backend=backend)
    kwargs = dict(battrs=battrs, mattrs=mattrs, backend=backend)
    reference = count2(*particles, **kwargs)
    with caplog.at_level(logging.INFO, logger='cucount'): counts = count2(*particles, **kwargs, gattrs=GroupAttrs(fraction=0.1, min_size=1))
    assert_grouped(caplog)
    assert_same(counts, reference)


def test_count2_negative_weights(caplog):
    """The data minus the randoms: particles of both signs in the same clumps."""
    particles = [catalog(seed) for seed in range(2)]
    particles[1] = particles[1].clone(weights=np.random.default_rng(5).choice([-1., 1.], particles[1].size) * particles[1].get('individual_weight')[0])
    kwargs = dict(battrs=BinAttrs(s=SEDGES, pole=(np.arange(3), 'firstpoint')))
    reference = count2(*particles, **kwargs)
    with caplog.at_level(logging.INFO, logger='cucount'): counts = count2(*particles, **kwargs, gattrs=GroupAttrs(fraction=0.1, min_size=1))
    assert_grouped(caplog)
    assert_same(counts, reference)


@pytest.mark.parametrize('axis', ['theta', 's'])
def test_error_decreases_with_the_cells(axis):
    """On particles without clumps, the counts of groups tend to those of the particles, and keep the first bin exact."""
    rng = np.random.default_rng(3)
    particles = Particles(rng.uniform(0., 300., (20000, 3)) + OFFSET, rng.uniform(0.5, 1.5, 20000))
    edges = {'theta': np.linspace(0., 5., 6), 's': np.linspace(0., 150., 6)}[axis]
    reference = count2(particles, particles, battrs=BinAttrs(**{axis: edges}))['weight']
    counts = {fraction: count2(particles, particles, battrs=BinAttrs(**{axis: edges}), gattrs=GroupAttrs(fraction=fraction, min_size=1))['weight'] for fraction in [0.15, 0.5]}
    errors = {fraction: np.abs(counts[fraction] / reference - 1.) for fraction in counts}
    assert np.all(errors[0.15] < 1e-2) and np.all(errors[0.5] < 0.1) and errors[0.5].max() > 2. * errors[0.15].max()
    assert all(error[0] < 1e-12 for error in errors.values())


@pytest.mark.parametrize('axis', ['s', 'theta'])
def test_first_edge_close_to_zero(axis, caplog):
    """The bins that start next to 0 would need more cells than can be numbered: they are counted with the particles."""
    caplog.set_level(logging.INFO)
    particles = [catalog(seed, sky=axis == 'theta') for seed in [0, 1]]
    edges = {'s': SEDGES, 'theta': THETA}[axis].copy()
    edges[0] = 1e-8
    kwargs = dict(battrs=BinAttrs(**{axis: edges}), backend='cpu')
    assert_same(count2(*particles, **kwargs, gattrs=GroupAttrs(fraction=0.2, min_size=1)), count2(*particles, **kwargs))
    assert_grouped(caplog)


def test_min_size(caplog):
    """The cells stop growing with the separation before a catalog has less than min_size groups: the noise at large separations is lower."""
    rng = np.random.default_rng(9)
    particles = [Particles(rng.uniform(0., BOX, (20000, 3)), np.ones(20000)) for _ in range(2)]
    kwargs = dict(battrs=BinAttrs(s=np.linspace(0., 1000., 51)), backend='cpu')
    exact, errors = count2(*particles, **kwargs)['weight'], {}
    for min_size in [1, 2000]:
        caplog.clear()
        with caplog.at_level(logging.INFO, logger='cucount'): counts = [count2(*particles, **kwargs, gattrs=GroupAttrs(fraction=0.3, min_size=min_size, seed=seed))['weight'] for seed in range(4)]
        assert_grouped(caplog)
        sizes = [int(size) for record in caplog.records for size in re.findall(r'(\d+) groups', record.getMessage())]
        assert min_size <= min(sizes) and (min(sizes) < 1000) == (min_size == 1)
        errors[min_size] = np.sqrt(np.mean((np.array(counts) / exact - 1.)[:, 25:45]**2))
    assert errors[2000] < errors[1] / 4., errors
    # Catalogs too small are not grouped
    np.testing.assert_allclose(count2(*particles, **kwargs, gattrs=GroupAttrs(fraction=0.3, min_size=10001))['weight'], exact, rtol=1e-12)


def test_selection_bounds_the_cells(caplog):
    """The upper limit of a selection bounds the side of the cells, as the separations of the bins do."""
    rng = np.random.default_rng(10)
    size, distance, fraction, theta_max = 40000, 800., 0.2, 3.
    particles = Particles(np.column_stack([rng.uniform(distance, distance + 200., size), rng.uniform(-100., 100., (size, 2))]), np.ones(size))
    kwargs = dict(battrs=BinAttrs(s=np.linspace(100., 150., 3)), backend='cpu')
    sides = {}
    for theta in [180., theta_max]:
        caplog.clear()
        sattrs = SelectionAttrs(theta=(0., theta))
        with caplog.at_level(logging.INFO, logger='cucount'):
            counts = count2(particles, particles, **kwargs, sattrs=sattrs, gattrs=GroupAttrs(fraction=fraction, min_size=1))['weight']
        assert_grouped(caplog)
        sides[theta] = max(float(side) for record in caplog.records for side in re.findall(r'groups in cells of ([\d.]+)', record.getMessage()))
        np.testing.assert_allclose(counts, count2(particles, particles, **kwargs, sattrs=sattrs)['weight'], rtol=0.03)
    assert sides[180.] == pytest.approx(fraction * 100.)
    assert sides[theta_max] <= 1.001 * fraction * 2. * np.sin(np.radians(theta_max / 2.)) * distance


def test_nothing_to_group():
    """No cell holds enough particles: the counts are exactly those of the particles."""
    particles = [catalog(seed)[::CLUMP] for seed in range(2)]
    kwargs = dict(battrs=BinAttrs(s=SEDGES))
    assert_same(count2(*particles, **kwargs, gattrs=GroupAttrs(fraction=0.01, min_size=1)), count2(*particles, **kwargs), rtol=1e-12)


COUNT3 = {
    's': dict(battrs12=dict(s=SEDGES), battrs13=dict(s=SEDGES[1:])),
    'theta': dict(battrs12=dict(theta=THETA), battrs13=dict(theta=THETA)),
    's-theta': dict(battrs12=dict(s=SEDGES), battrs13=dict(theta=THETA)),
    's-pole': dict(battrs12=dict(s=SEDGES, pole=(np.arange(3), 'firstpoint')), battrs13=dict(s=SEDGES[1:], pole=(np.arange(2), 'firstpoint'))),
    'selections': dict(battrs12=dict(s=SEDGES), battrs13=dict(s=SEDGES), sattrs12=dict(theta=(3., 180.)), veto13=dict(theta=(0., 4.))),
}


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('same', [False, True])
@pytest.mark.parametrize('case', COUNT3)
def test_count3(case, same, backend, caplog):
    kwargs = {name: (BinAttrs if name.startswith('battrs') else SelectionAttrs)(**value) for name, value in COUNT3[case].items()}
    particles = [catalog(seed, sky=case == 'theta') for seed in range(3)]
    if same: particles[2] = particles[1]
    reference = count3(*particles, **kwargs, backend=backend)
    with caplog.at_level(logging.INFO, logger='cucount'): counts = count3(*particles, **kwargs, backend=backend, gattrs=GroupAttrs(fraction=0.1, min_size=1))
    assert_grouped(caplog)
    assert_same(counts, reference)


@pytest.mark.parametrize('backend', BACKENDS)
def test_count3_splits(backend, caplog):
    particles = [catalog(seed, splits=2) for seed in range(3)]
    kwargs = dict(battrs12=BinAttrs(s=SEDGES), battrs13=BinAttrs(s=SEDGES[1:]), spattrs=SplitAttrs(mode='matrix', nsplits=2), backend=backend)
    reference = count3(*particles, **kwargs)
    with caplog.at_level(logging.INFO, logger='cucount'): counts = count3(*particles, **kwargs, gattrs=GroupAttrs(fraction=0.1, min_size=1))
    assert_grouped(caplog)
    assert_same(counts, reference)


POLES = (np.arange(3), 'firstpoint')
COUNT3CLOSE = {
    's': dict(battrs12=dict(s=SEDGES), battrs13=dict(s=SEDGES)),
    's-third': dict(battrs12=dict(s=SEDGES), battrs13=dict(s=SEDGES), battrs23=dict(s=SEDGES)),
    'poles': dict(battrs12=dict(s=SEDGES, pole=POLES), battrs13=dict(s=SEDGES, pole=POLES)),
    'nearer': dict(battrs12=dict(s=SEDGES), battrs13=dict(s=SEDGES), nearer=True),
    'theta': dict(battrs12=dict(theta=THETA), battrs13=dict(theta=THETA), battrs23=dict(theta=THETA)),
    'angular': dict(battrs12=dict(theta=THETA), battrs13=dict(theta=THETA), angular=dict(edges=[np.array([0.1, 3., 12.])] * 3, weight=np.linspace(1., 2., 8).reshape(2, 2, 2))),
}


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
@pytest.mark.parametrize('case', COUNT3CLOSE)
def test_count3close(case, close_pair, backend, caplog):
    kwargs = {name: BinAttrs(**value) if name.startswith('battrs') else value for name, value in COUNT3CLOSE[case].items()}
    kwargs['wattrs'] = WeightAttrs(angular=kwargs.pop('angular', None))
    name = 'theta' if 'theta' in kwargs['battrs12'].varnames else 's'
    close = ''.join(map(str, close_pair))
    kwargs[f'sattrs{close}'] = SelectionAttrs(**{name: {'s': (0., 150.), 'theta': (0., 4.5)}[name]})
    # A veto on the other legs of the close pair, which the cells have to resolve
    for leg in ['12', '13', '23']:
        if leg != close: kwargs[f'veto{leg}'] = SelectionAttrs(**{name: {'s': (0., 120.), 'theta': (0., 3.)}[name]})
    particles = [catalog(seed, sky=name == 'theta') for seed in range(3)]
    reference = count3close(*particles, **kwargs, close_pair=close_pair, backend=backend)
    with caplog.at_level(logging.INFO, logger='cucount'):
        counts = count3close(*particles, **kwargs, close_pair=close_pair, backend=backend, gattrs=GroupAttrs(fraction=0.1, min_size=1))
    assert_grouped(caplog)
    assert_same(counts, reference)


def get_draws(count, particles, fraction, **kwargs):
    """The counts for 100 draws of the positions of the groups."""
    return np.array([count(*particles, **kwargs, gattrs=GroupAttrs(fraction=fraction, min_size=1, seed=seed))['weight'] for seed in range(100)])


def assert_unbiased(draws, reference):
    """Check that the mean of the counts is the reference, within its error."""
    std = draws.std(axis=0, ddof=1) / len(draws)**0.5
    scale = np.abs(reference).max()
    assert std.max() > 1e-6 * scale
    assert np.all(np.abs(draws.mean(axis=0) - reference) < 4. * std + 1e-9 * scale), (draws.mean(axis=0) - reference) / np.maximum(std, 1e-9 * scale)


@pytest.mark.parametrize('case', ['bins', 'selection', 'angular', 'bitwise', 'jackknife', 'matrix'])
def test_count2_unbiased(case):
    """The cells cut by bins, selections and angular weights make a noise, not a bias, for each split too."""
    rng = np.random.default_rng(7)
    weights = [rng.uniform(0., 2., 1500)**2]
    if case == 'bitwise': weights.append(rng.integers(0, 2**62, 1500) & rng.integers(0, 2**62, 1500))
    positions, splits = rng.uniform(0., 300., (1500, 3)) + OFFSET, None
    # Compact splits, whose limits cut the cells, and random ones
    if case == 'jackknife': splits = (positions[:, 0] > positions[:, 0].mean()).astype('i8')
    if case == 'matrix': splits = rng.integers(0, 2, 1500)
    particles = [Particles(positions, weights, splits=splits)] * 2
    kwargs = dict(battrs=BinAttrs(s=np.linspace(50., 200., 31)))
    if case == 'selection': kwargs['sattrs'] = SelectionAttrs(theta=(2., 180.))
    if case == 'angular': kwargs['wattrs'] = WeightAttrs(angular=dict(edges=np.linspace(0.1, 4., 5), weight=np.array([3., 2., 1.5, 1.2])))
    if splits is not None: kwargs['spattrs'] = SplitAttrs(mode=case, nsplits=2)
    if case == 'bitwise': kwargs['wattrs'] = WeightAttrs(bitwise=dict(weights=particles[0].get('bitwise_weight')))
    assert_unbiased(get_draws(count2, particles, **kwargs, fraction=0.5), count2(*particles, **kwargs)['weight'])


def test_count3_unbiased():
    """Particles 2 and 3 are drawn independently, although both can be of the same cell."""
    rng = np.random.default_rng(8)
    particles = [Particles(rng.uniform(0., 300., (600, 3)) + OFFSET, rng.uniform(0., 2., 600)**2)] * 3
    battrs = BinAttrs(s=np.linspace(100., 200., 21))
    kwargs = dict(battrs12=battrs, battrs13=battrs)
    assert_unbiased(get_draws(count3, particles, **kwargs, fraction=0.5), count3(*particles, **kwargs)['weight'])


@pytest.mark.parametrize('name', ['count3', 'count3close'])
def test_triplets_of_the_same_particles_unbiased(name):
    """Particles 2 and 3 of the same clump, the same particle or not: the veto of the latter holds in expectation."""
    particles = [catalog(0)] * 3
    kwargs = dict(battrs12=BinAttrs(s=SEDGES), battrs13=BinAttrs(s=SEDGES))
    if name == 'count3close': kwargs.update(sattrs12=SelectionAttrs(theta=(0., 3.)), veto23=SelectionAttrs(s=(0., 1e-9)))
    count = getattr(cucount.numpy, name)
    draws, reference = get_draws(count, particles, **kwargs, fraction=0.3), count(*particles, **kwargs)['weight']
    if name == 'count3close': assert_unbiased(draws, reference)
    # The clumps are smaller than all the separations at play
    else: np.testing.assert_allclose(draws, np.broadcast_to(reference, draws.shape), rtol=0., atol=1e-6 * reference.max())


@pytest.mark.parametrize('sharded', [False, True])
@pytest.mark.parametrize('name', ['count2', 'count2-spin', 'count2-periodic', 'count3', 'count3close'])
def test_jax(name, sharded, caplog):
    """The counts of cucount.jax, on several devices too."""
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    import cucount.jax as cj
    from jax.sharding import NamedSharding, PartitionSpec
    ndevices = len(jax.devices())
    if sharded and ndevices == 1: pytest.skip('several devices are needed')
    poles = BinAttrs(s=SEDGES, pole=(np.arange(3), 'firstpoint'))
    nparticles = 3 if name.startswith('count3') else 2
    if name == 'count2': kwargs = dict(battrs=poles)
    elif name == 'count2-spin': kwargs = dict(battrs=BinAttrs(theta=THETA), wattrs=WeightAttrs(spin=(2, 2)))
    elif name == 'count2-periodic': kwargs = dict(battrs=BinAttrs(s=SEDGES))
    elif name == 'count3': kwargs = dict(battrs12=poles, battrs13=poles)
    else: kwargs = dict(battrs12=poles, battrs13=poles, sattrs12=SelectionAttrs(s=(0., 150.)))
    particles = [catalog(seed, spin='spin' in name, sky='spin' in name) for seed in range(nparticles)]
    if 'periodic' in name: kwargs['mattrs'] = MeshAttrs(*particles, battrs=kwargs['battrs'], boxsize=BOX, periodic=True)
    function = name.split('-')[0]
    reference = getattr(cucount.numpy, function)(*particles, **kwargs)
    jax_particles = [cj.Particles(p.positions, p.get('individual_weight')[0], spin_values=p.get('spin') or None) for p in particles]
    with caplog.at_level(logging.INFO, logger='cucount'):
        if sharded:
            with cj.create_sharding_mesh() as sharding_mesh:
                sharding = NamedSharding(sharding_mesh, PartitionSpec(sharding_mesh.axis_names))
                assert jax_particles[0].size % ndevices == 0
                jax_particles = [jax.device_put(p, sharding) for p in jax_particles]
                counts = getattr(cj, function)(*jax_particles, **kwargs, gattrs=GroupAttrs(fraction=0.1, min_size=1))
        else:
            counts = getattr(cj, function)(*jax_particles, **kwargs, gattrs=GroupAttrs(fraction=0.1, min_size=1))
    assert_grouped(caplog)
    assert_same(counts, reference)


def test_types(caplog):
    """The lsstypes counts keep the norm and the subtraction of the self pairs."""
    pytest.importorskip('lsstypes')
    from cucount.types import count2
    particles = catalog(0)
    kwargs = dict(battrs=BinAttrs(s=SEDGES))
    reference = count2(particles, **kwargs)['weight']
    with caplog.at_level(logging.INFO, logger='cucount'): counts = count2(particles, **kwargs, gattrs=GroupAttrs(fraction=0.1, min_size=1))['weight']
    assert_grouped(caplog)
    np.testing.assert_allclose(counts.value(), reference.value(), rtol=1e-9)
