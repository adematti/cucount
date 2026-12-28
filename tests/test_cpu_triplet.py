"""Correctness of the triplet counts, count3 and count3close, on both backends.

The oracle is a direct sum over every triplet (i1, i2, i3). That is
deliberately not the shape the backends compute: count3 histograms each leg
separately, multiplies the histograms of batches of primaries and contracts the
products over m, and count3close lists close partners and pairs them with a
sweep of the third catalogue, so summing the triplets explicitly checks the
factorization, the batching and the angle-addition identity behind them, not
just the port. Every oracle test runs on the CPU backend, and on the CUDA one
where it is built and a GPU is visible; a few more compare the two backends
directly on inputs too large for the oracle.
"""

import numpy as np
import pytest
from scipy.special import factorial, lpmv

from cucount.numpy import (BinAttrs, MeshAttrs, Particles, SelectionAttrs, SplitAttrs, WeightAttrs,
                           cpu_available, cpulib, count3, count3close)

from cuda_oracle import compare_backends, needs_cuda

pytestmark = pytest.mark.skipif(
    not cpu_available(), reason='CPU backend not built (-DCUCOUNT_BUILD_CPU=ON)')


BACKENDS = ['cpu', pytest.param('cuda', marks=needs_cuda)]

E12 = np.linspace(10., 400., 5)
E13 = np.linspace(10., 400., 5)
E23 = np.linspace(10., 600., 4)
# Multipoles of the legs (1, 2) and (1, 3): equal, asymmetric, evenly spaced with gaps, not evenly spaced, up to the kernel's
# ELLMAX = 7.
POLES = [([0, 2], [0, 2]), ([0], [0]), ([1, 2], [0, 3]), (list(range(6)), list(range(6))), (list(range(8)), list(range(8))),
         ([0, 2, 4, 6], [1, 3, 5, 7]), ([0, 4, 5], [0, 4, 5])]
LEGS = ([0, 1, 2], [0, 1, 2])
# The isotropic projections (ell, ell, m) up to ell = 5, those of the 3PCF of the pipeline.
ISOTROPIC5 = [(ell, ell, m) for ell in range(6) for m in range(ell + 1)]


def sky_catalog(seed, n, rmin=1800., rmax=2200.):
    rng = np.random.default_rng(seed)
    costheta = rng.uniform(-1., 1., n)
    phi = rng.uniform(0., 2 * np.pi, n)
    sintheta = np.sqrt(1. - costheta**2)
    distance = rng.uniform(rmin, rmax, n)
    positions = np.column_stack([distance * sintheta * np.cos(phi), distance * sintheta * np.sin(phi), distance * costheta])
    return positions, rng.uniform(0.5, 1.5, n)


def ball_catalog(seed, n, radius=60., center=(2000., 0., 0.)):
    """Particles uniform in a ball: every pair is close, every cell is crowded."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    positions = np.asarray(center) + radius * rng.uniform(0., 1., n)[:, None]**(1. / 3.) * direction
    return positions, rng.uniform(0.5, 1.5, n)


def box_catalog(seed, n, boxsize, offset=(0., 0., 0.)):
    rng = np.random.default_rng(seed)
    return np.asarray(offset) + rng.uniform(0., boxsize, (n, 3)), rng.uniform(0.5, 1.5, n)


def pbar(ell, m, x):
    """Normalized associated Legendre function sqrt((ell - m)! / (ell + m)!) P_ell^m(x), Condon-Shortley phase."""
    return np.sqrt(factorial(ell - m) / factorial(ell + m)) * lpmv(m, ell, x)


def build_los_frame(r1hat, los='firstpoint'):
    """The (ez, ex, ey) frame the projection uses, per build_los_frame."""
    if los == 'x':
        return np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    if los == 'y':
        return np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    if los == 'z':
        return np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    # firstpoint / endpoint / midpoint: an orthonormal frame with ez = r1hat
    ref = np.array([0., 0., 1.]) if abs(r1hat[2]) < 0.9 else np.array([1., 0., 0.])
    ez = r1hat
    tmp = ref - ref.dot(ez) * ez
    ex = tmp / np.linalg.norm(tmp)
    ey = np.cross(ez, ex)
    return np.array([ez, ex, ey])


def separation(positions1, positions2, boxsize=None):
    """The separation vectors positions2 - positions1, nearest image in a periodic box."""
    diff = positions2 - positions1
    if boxsize is not None:
        diff = diff - boxsize * np.rint(diff / boxsize)
    return diff


def angle(positions1, positions2):
    """The angle (degrees) between the directions of positions1 and positions2."""
    unit1 = positions1 / np.linalg.norm(positions1, axis=-1, keepdims=True)
    unit2 = positions2 / np.linalg.norm(positions2, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(unit1 * unit2, axis=-1), -1., 1.)))


def leg_geometry(position1, frame, positions2, boxsize=None):
    """(r, mu, phi) of every secondary seen from a primary in its frame."""
    diff = separation(position1, positions2, boxsize=boxsize)
    r = np.linalg.norm(diff, axis=-1)
    rhat = np.where(r[:, None] > 0., diff / np.where(r[:, None] > 0., r[:, None], 1.), frame[0][None, :])
    mu = np.clip(rhat @ frame[0], -1., 1.)
    x = rhat @ frame[1]
    y = rhat @ frame[2]
    rho = np.sqrt(np.maximum(0., x * x + y * y))
    cphi = np.where(rho > 1e-12, x / np.where(rho > 1e-12, rho, 1.), 1.)
    sphi = np.where(rho > 1e-12, y / np.where(rho > 1e-12, rho, 1.), 0.)
    return r, mu, np.arctan2(sphi, cphi)


def bin_index(values, edges):
    index = np.searchsorted(edges, values, side='right') - 1
    return index, (values >= edges[0]) & (values < edges[-1])


def proj_slots(ells1, ells2):
    """(ell1, ell2, m, is_imaginary, slot) for the flattened projection axis."""
    out, iproj = [], 0
    for ell1 in ells1:
        for ell2 in ells2:
            mmax = min(ell1, ell2)
            out.append((ell1, ell2, 0, False, iproj))
            for m in range(1, mmax + 1):
                out.append((ell1, ell2, m, False, iproj + m))
                out.append((ell1, ell2, m, True, iproj + mmax + m))
            iproj += 2 * mmax + 1
    return out, iproj


def projection_columns(ells1, ells2, projections):
    """The slots of proj_slots that a list of projections (ell1, ell2, m) selects, in its order, m < 0 for the sin parts."""
    slots, _ = proj_slots(ells1, ells2)
    index = {(ell1, ell2, m, imag): slot for ell1, ell2, m, imag, slot in slots}
    return [index[(ell1, ell2, abs(m), m < 0)] for ell1, ell2, m in projections]


def keep_all(distance):
    return np.ones(np.shape(distance), dtype=bool)


def triplet_reference(cats, e12, e13, ells=None, los='firstpoint', var='s', boxsize=None,
                      keep12=keep_all, keep13=keep_all, keep_on='s'):
    """Direct sum over every (i1, i2, i3), with no factorization.

    ``var`` bins both legs in 's' or 'theta' (degrees); ``keep12`` and ``keep13``
    select the pairs by their separation, in ``keep_on``, 's' or 'theta' (degrees).
    """
    (positions1, weights1), (positions2, weights2), (positions3, weights3) = cats
    nbin12, nbin13 = len(e12) - 1, len(e13) - 1
    if ells is None:
        out = np.zeros((nbin12, nbin13))
    else:
        slots, nprojs = proj_slots(*ells)
        out = np.zeros((nbin12, nbin13, nprojs))
    r1hat = positions1 / np.linalg.norm(positions1, axis=-1, keepdims=True)

    for i1 in range(len(positions1)):
        if weights1[i1] == 0.: continue
        frame = build_los_frame(r1hat[i1], los)
        r2, mu2, phi2 = leg_geometry(positions1[i1], frame, positions2, boxsize=boxsize)
        r3, mu3, phi3 = leg_geometry(positions1[i1], frame, positions3, boxsize=boxsize)
        angle2, angle3 = angle(positions1[i1], positions2), angle(positions1[i1], positions3)
        bin2, ok2 = bin_index(r2 if var == 's' else angle2, e12)
        bin3, ok3 = bin_index(r3 if var == 's' else angle3, e13)
        ok2 &= keep12(r2 if keep_on == 's' else angle2)
        ok3 &= keep13(r3 if keep_on == 's' else angle3)

        # Every (i2, i3) combination, weighted; no per-leg histogram.
        weights = weights1[i1] * weights2[:, None] * weights3[None, :]
        pair_ok = ok2[:, None] & ok3[None, :]
        flat = np.where(pair_ok, bin2[:, None] * nbin13 + bin3[None, :], 0)[pair_ok]

        if ells is None:
            out += np.bincount(flat, weights=weights[pair_ok], minlength=nbin12 * nbin13).reshape(nbin12, nbin13)
            continue

        dphi = phi2[:, None] - phi3[None, :]
        for ell1, ell2, m, imag, slot in slots:
            norm = np.sqrt((2 * ell1 + 1) * (2 * ell2 + 1))
            phase = np.sin(m * dphi) if imag else np.cos(m * dphi)
            term = weights * pbar(ell1, m, mu2)[:, None] * pbar(ell2, m, mu3)[None, :] * phase * norm
            out[..., slot] += np.bincount(flat, weights=term[pair_ok], minlength=nbin12 * nbin13).reshape(nbin12, nbin13)
    return out


def assert_matches(got, want, rtol=1e-9):
    got = np.asarray(got)
    assert got.shape == want.shape
    scale = np.abs(want).max()
    assert scale > 0, 'the reference must not be empty'
    assert np.allclose(got, want, rtol=rtol, atol=1e-12 * scale)


def _setup(n=60, seeds=(1, 2, 3), ells=None, los='firstpoint', cats=None, e12=E12, e13=E13, same_catalogue=False):
    """With same_catalogue, catalogue 2 is catalogue 3 too, the same Particles object."""
    if cats is None:
        cats = [sky_catalog(seed, n) for seed in seeds]
    particles = [Particles(*cat) for cat in cats]
    if same_catalogue:
        cats = [cats[0], cats[1], cats[1]]
        particles[2] = particles[1]
    if ells is None:
        battrs12, battrs13 = BinAttrs(s=e12), BinAttrs(s=e13)
    else:
        battrs12 = BinAttrs(s=e12, pole=(np.array(ells[0]), los))
        battrs13 = BinAttrs(s=e13, pole=(np.array(ells[1]), los))
    # One box for every leg, so the candidate window cannot clip a valid pair
    # and make the all-pairs reference disagree for a reason that is not a bug.
    kw = dict(battrs12=battrs12, battrs13=battrs13,
              mattrs1=MeshAttrs(*particles, battrs=battrs12),
              mattrs2=MeshAttrs(*particles, battrs=battrs12),
              mattrs3=MeshAttrs(*particles, battrs=battrs13))
    return particles, kw, cats


@pytest.mark.parametrize('backend', BACKENDS)
def test_plain_matches_triplet_sum(backend):
    particles, kw, cats = _setup()
    got = count3(*particles, backend=backend, **kw)['weight']
    assert_matches(got, triplet_reference(cats, E12, E13))


@pytest.mark.parametrize('backend', BACKENDS)
def test_log_and_irregular_legs_match_triplet_sum(backend):
    ells = ([0, 1, 2], [0, 2])
    e12, e13 = np.geomspace(10., 400., 6), np.array([0., 50., 70., 200., 210., 400.])
    particles, kw, cats = _setup(ells=ells, e12=e12, e13=e13)
    got = count3(*particles, backend=backend, **kw)['weight']
    assert_matches(got, triplet_reference(cats, e12, e13, ells=ells))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('ells', POLES)
def test_poles_match_triplet_sum(ells, backend):
    """The m-contraction must reproduce the explicit cos(m dphi) sum, whatever the multipoles of the legs."""
    particles, kw, cats = _setup(ells=ells)
    got = count3(*particles, backend=backend, **kw)['weight']
    assert_matches(got, triplet_reference(cats, E12, E13, ells=ells))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('los', ['x', 'y', 'z', 'firstpoint'])
def test_pole_los_matches_triplet_sum(los, backend):
    ells = ([0, 1, 2], [0, 2])
    particles, kw, cats = _setup(ells=ells, los=los)
    got = count3(*particles, backend=backend, **kw)['weight']
    assert_matches(got, triplet_reference(cats, E12, E13, ells=ells, los=los))


@pytest.mark.parametrize('backend', BACKENDS)
def test_theta_legs_match_triplet_sum(backend):
    """Both legs binned in angle, on angular meshes."""
    edges = np.linspace(1., 25., 5)
    cats = [sky_catalog(seed, 120) for seed in (4, 5, 6)]
    particles = [Particles(*cat) for cat in cats]
    battrs12, battrs13 = BinAttrs(theta=edges), BinAttrs(theta=edges)
    kw = dict(battrs12=battrs12, battrs13=battrs13,
              mattrs1=MeshAttrs(*particles, battrs=battrs12),
              mattrs2=MeshAttrs(*particles, battrs=battrs12),
              mattrs3=MeshAttrs(*particles, battrs=battrs13))
    assert kw['mattrs2'].type == 'angular'
    got = count3(*particles, backend=backend, **kw)['weight']
    assert_matches(got, triplet_reference(cats, edges, edges, var='theta'))


@pytest.mark.parametrize('backend', BACKENDS)
def test_selection_and_veto_match_triplet_sum(backend):
    """An s selection on one leg and a veto on the other must change the answer, and match the oracle."""
    ells = ([0, 2], [0, 2])
    particles, kw, cats = _setup(n=200, ells=ells)
    full = count3(*particles, backend=backend, **kw)['weight']
    got = count3(*particles, backend=backend, sattrs12=SelectionAttrs(s=(10., 200.)),
                 veto13=SelectionAttrs(s=(0., 150.)), **kw)['weight']
    assert not np.allclose(full, got), 'the selection removed nothing'
    want = triplet_reference(cats, E12, E13, ells=ells, keep12=lambda distance: (distance >= 10.) & (distance <= 200.),
                             keep13=lambda distance: ~((distance >= 0.) & (distance <= 150.)))
    assert_matches(got, want)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('same_catalogue', [False, True])
@pytest.mark.parametrize('selected', ['both', 'veto13'])
def test_theta_selection_and_veto_match_triplet_sum(selected, same_catalogue, backend):
    """A theta selection on one leg and a theta veto on the other, or the veto alone, both legs binned in s, must change the answer,
    and match the oracle.

    With the same catalogue on both legs, the legs share one mesh, which must carry the positions on the sphere for the veto alone.
    """
    ells = ([0, 2], [0, 2])
    particles, kw, cats = _setup(n=200, ells=ells, same_catalogue=same_catalogue)
    full = count3(*particles, backend=backend, **kw)['weight']
    selections = dict(veto13=SelectionAttrs(theta=(0., 4.)))
    keep12 = keep_all
    if selected == 'both':
        selections['sattrs12'] = SelectionAttrs(theta=(1., 8.))
        keep12 = lambda theta: (theta >= 1.) & (theta <= 8.)
    got = count3(*particles, backend=backend, **selections, **kw)['weight']
    assert not np.allclose(full, got), 'the selection removed nothing'
    want = triplet_reference(cats, E12, E13, ells=ells, keep_on='theta', keep12=keep12, keep13=lambda theta: ~(theta <= 4.))
    assert_matches(got, want)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('angular_legs', [(True, False), (False, True), (True, True)])
def test_mesh_types_do_not_change_the_result(angular_legs, backend):
    """Each of the four mesh-type combinations of the legs (1, 2) and (1, 3), against the oracle.

    A theta selection wide enough to remove nothing makes MeshAttrs build an angular mesh for its leg.
    """
    ells = ([0, 2], [0, 2])
    particles, kw, cats = _setup(ells=ells)
    wide = SelectionAttrs(theta=(0., 179.))
    for leg, imesh, angular in [('12', 2, angular_legs[0]), ('13', 3, angular_legs[1])]:
        if not angular: continue
        kw[f'sattrs{leg}'] = wide
        kw[f'mattrs{imesh:d}'] = MeshAttrs(*particles, battrs=kw[f'battrs{leg}'], sattrs=wide)
    assert [kw[name].type for name in ['mattrs2', 'mattrs3']] == [('angular' if angular else 'cartesian') for angular in angular_legs]
    got = count3(*particles, backend=backend, **kw)['weight']
    assert_matches(got, triplet_reference(cats, E12, E13, ells=ells))


@pytest.mark.parametrize('backend', BACKENDS)
def test_zero_and_negative_weights_match_triplet_sum(backend):
    """Primaries of zero weight are skipped, negative weights keep their sign.

    Catalogue 1 is larger than a block of the CUDA kernels that list the primaries, so the zeros fall in several blocks.
    """
    rng = np.random.default_rng(42)
    cats = [sky_catalog(seed, n) for seed, n in [(7, 700), (8, 60), (9, 60)]]
    for cat in cats:
        cat[1][rng.uniform(size=cat[1].size) < 0.3] *= -1.
    cats[0][1][rng.uniform(size=cats[0][1].size) < 0.5] = 0.
    ells = ([0, 1, 2], [0, 2])
    particles, kw, cats = _setup(ells=ells, cats=cats)
    got = count3(*particles, backend=backend, **kw)['weight']
    assert_matches(got, triplet_reference(cats, E12, E13, ells=ells))


@pytest.mark.parametrize('backend', BACKENDS)
def test_periodic_box_matches_triplet_sum(backend):
    """Separations to the nearest image in a periodic box, along a fixed line of sight."""
    boxsize = 400.
    edges = np.linspace(5., 120., 5)
    cats = [box_catalog(seed, 150, boxsize) for seed in (21, 22, 23)]
    particles = [Particles(*cat) for cat in cats]
    ells = ([0, 1, 2], [0, 2])
    battrs12 = BinAttrs(s=edges, pole=(np.array(ells[0]), 'z'))
    battrs13 = BinAttrs(s=edges, pole=(np.array(ells[1]), 'z'))
    mattrs = MeshAttrs(*particles, boxsize=boxsize, boxcenter=boxsize / 2., battrs=battrs12, periodic=True)
    got = count3(*particles, battrs12=battrs12, battrs13=battrs13, mattrs1=mattrs, mattrs2=mattrs, mattrs3=mattrs,
                 backend=backend)['weight']
    assert_matches(got, triplet_reference(cats, edges, edges, ells=ells, los='z', boxsize=boxsize))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('same_catalogue', [False, True])
def test_split_products_match_triplet_sum(same_catalogue, backend):
    """Enough primaries that the CUDA products are split along the batch (count3_gemm_nparts > 1).

    With the same catalogue on both legs, the split products leave out the tiles below their diagonal.
    """
    cats = [sky_catalog(10, 1500), sky_catalog(11, 60), sky_catalog(12, 60)]
    ells = ([0, 1, 2], [0, 1, 2])
    particles, kw, cats = _setup(ells=ells, cats=cats, same_catalogue=same_catalogue)
    got = count3(*particles, backend=backend, **kw)['weight']
    assert_matches(got, triplet_reference(cats, E12, E13, ells=ells))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('same_catalogue', [False, True])
@pytest.mark.parametrize('case', ['plain', 'poles', 'isotropic', 'theta'])
def test_matrix_splits_match_counts_of_each_label(case, same_catalogue, backend):
    """One histogram per triplet of labels: the counts of the particles of these labels alone.

    A label that no particle 1 has, or only particles 1 of zero weight, gives zeros. There are enough
    primaries of some label that the CUDA products are split along the batch.
    """
    nsplits, rng = 5, np.random.default_rng(51)
    cats = [box_catalog(seed, n, 300., offset=(2000., 0., 0.)) for seed, n in [(52, 1500), (53, 80), (54, 70)]]
    splits = [rng.choice([0, 1, 1, 1, 3, 4], cats[0][1].size)] + [rng.integers(0, nsplits, cat[1].size) for cat in cats[1:]]
    cats[0][1][splits[0] == 3] = 0.
    cats[0][1][rng.uniform(size=cats[0][1].size) < 0.2] = 0.
    if same_catalogue: cats[2], splits[2] = cats[1], splits[1]
    particles = [Particles(*cat, splits=split) for cat, split in zip(cats, splits)]
    if same_catalogue: particles[2] = particles[1]
    edges, projections = np.linspace(10., 200., 6), {'isotropic': [(ell, ell, m) for ell in range(3) for m in range(ell + 1)]}.get(case, None)
    pole = {'pole': (np.array([0, 1, 2]), 'firstpoint')} if case in ['poles', 'isotropic'] else {}
    battrs = BinAttrs(theta=np.linspace(0., 8., 6)) if case == 'theta' else BinAttrs(s=edges, **pole)
    kw = dict(battrs12=battrs, battrs13=battrs, ells=projections, backend=backend, **{f'mattrs{i}': MeshAttrs(*particles, battrs=battrs) for i in [1, 2, 3]})
    got = count3(*particles, spattrs=SplitAttrs(mode='matrix', nsplits=nsplits), **kw)['weight']
    assert got.shape[:3] == (nsplits,) * 3
    want = np.zeros_like(got)
    for labels in np.ndindex(*got.shape[:3]):
        selected = [Particles(positions[split == label], weights[split == label]) for (positions, weights), split, label in zip(cats, splits, labels)]
        if selected[0].size: want[labels] = count3(*selected, **kw)['weight']
    assert_matches(got, want)
    assert not np.any(got[[2, 3]]) and all(np.any(got[label]) for label in [0, 1, 4])


@pytest.mark.parametrize('backend', BACKENDS)
def test_several_batches_add_up(backend):
    """More nonzero primaries than a batch holds (65536): the counts are linear in catalogue 1.

    The two halves of catalogue 1 each fit in one batch; the whole of it takes two.
    """
    rng = np.random.default_rng(3)
    nprimaries = 100000
    cat1 = box_catalog(31, nprimaries, 300., offset=(2000., 0., 0.))
    cat1[1][rng.uniform(size=nprimaries) < 0.2] = 0.
    assert np.sum(cat1[1] != 0.) > 65536
    cats = [cat1, box_catalog(32, 100, 300., offset=(2000., 0., 0.)), box_catalog(33, 100, 300., offset=(2000., 0., 0.))]
    edges = np.linspace(5., 100., 5)
    ells = ([0, 1, 2], [0, 2])
    particles, kw, cats = _setup(ells=ells, cats=cats, e12=edges, e13=edges)
    whole = count3(*particles, backend=backend, **kw)['weight']
    half = nprimaries // 2
    halves = [count3(Particles(cat1[0][sl], cat1[1][sl]), *particles[1:], backend=backend, **kw)['weight']
              for sl in [slice(0, half), slice(half, None)]]
    assert_matches(whole, halves[0] + halves[1], rtol=1e-11)


@needs_cuda
@pytest.mark.parametrize('case', ['separate', 'same', 'same-isotropic'])
def test_many_bins_match_cpu(case):
    """The binning of the pipeline's 3PCF, 160 bins of 1 Mpc/h and ell <= 5: products of many tiles, not split.

    With the same catalogue on both legs, every product is symmetric; with the isotropic projections, there is one per block.
    """
    cats = [box_catalog(seed, 1500, 200., offset=(2000., 0., 0.)) for seed in (41, 42, 43)]
    ells = (list(range(6)), list(range(6)))
    edges = np.linspace(0., 160., 161)
    projections = ISOTROPIC5 if case == 'same-isotropic' else None
    particles, kw, _ = _setup(ells=ells, cats=cats, e12=edges, e13=edges, same_catalogue=case != 'separate')
    cpu = count3(*particles, backend='cpu', ells=projections, **kw)['weight']
    cuda = count3(*particles, backend='cuda', ells=projections, **kw)['weight']
    assert_matches(cuda, cpu)


@needs_cuda
def test_cuda_out_of_memory_raises_and_frees():
    """A count3close whose block histograms do not fit on the GPU raises, and the counts after it run.

    count3close keeps one histogram per block, with at least one block per multiprocessor: 500^3 bins take 1 GB on the
    host, and more than 80 GB on any GPU of 80 multiprocessors or more. The CUDA extension used to end the process there.
    """
    particles = [Particles(*box_catalog(seed, 20, 50.)) for seed in (44, 45, 46)]
    edges = np.linspace(1., 50., 501)
    with pytest.raises(RuntimeError, match='out of memory'):
        count3close(*particles, battrs12=BinAttrs(s=edges), battrs13=BinAttrs(s=edges), battrs23=BinAttrs(s=edges),
                    backend='cuda')
    edges = np.linspace(1., 50., 6)
    kw = dict(battrs12=BinAttrs(s=edges), battrs13=BinAttrs(s=edges), battrs23=BinAttrs(s=edges))
    assert_matches(count3close(*particles, backend='cuda', **kw)['weight'], count3close(*particles, backend='cpu', **kw)['weight'])


def test_thread_count_invariance():
    particles, kw, _ = _setup(n=80, ells=([0, 2], [0, 2]))
    one = count3(*particles, backend='cpu', tuning={'nthreads': 1}, **kw)['weight']
    many = count3(*particles, backend='cpu', tuning={'nthreads': 8}, **kw)['weight']
    assert np.allclose(one, many, rtol=1e-12, atol=0)


UNSUPPORTED3 = ['rp binning', 'pole on one leg', 'ell above 7']


def _unsupported3(feature):
    particles = [Particles(*sky_catalog(seed, 60)) for seed in (1, 2, 3)]
    battrs12, battrs13 = BinAttrs(s=E12), BinAttrs(s=E13)
    if feature == 'rp binning':
        battrs12 = BinAttrs(rp=(E12, 'z'))
        match = 'rp'
    elif feature == 'pole on one leg':
        battrs12 = BinAttrs(s=E12, pole=(np.array([0, 2]), 'firstpoint'))
        match = 'multipole axis on one'
    else:
        battrs12 = BinAttrs(s=E12, pole=(np.array([0, 8]), 'firstpoint'))
        battrs13 = BinAttrs(s=E13, pole=(np.array([0, 8]), 'firstpoint'))
        match = 'ell'
    return particles, dict(battrs12=battrs12, battrs13=battrs13), match


@pytest.mark.parametrize('feature', UNSUPPORTED3)
def test_unsupported_triplets_are_declined(feature):
    particles, kw, match = _unsupported3(feature)
    with pytest.raises((NotImplementedError, AssertionError, ValueError), match=match):
        count3(*particles, backend='cpu', **kw)


@needs_cuda
@pytest.mark.parametrize('ells', [None, ([0, 2], [0, 2])])
def test_matches_cuda(ells):
    particles, kw, _ = _setup(n=120, ells=ells)
    compare_backends(count3, *particles, **kw)


@needs_cuda
def test_matches_cuda_with_selection():
    particles, kw, _ = _setup(n=120)
    compare_backends(count3, *particles, sattrs12=SelectionAttrs(s=(10., 200.)),
                     veto13=SelectionAttrs(s=(0., 50.)), **kw)


# ---------------------------------------------------------------------------
# count3 of a list of projections, and of the same catalogue on both legs,
# which count3 bins once, its products symmetric.
# ---------------------------------------------------------------------------

# Lists of projections of the legs: one of real and imaginary parts of several blocks, among them (2, 0, 0) without (0, 2, 0);
# the isotropic one; every projection in reverse order, so that every block is needed; and one of legs of different multipoles.
PROJECTION_LISTS = {
    'mixed': (LEGS, [(2, 2, -2), (0, 0, 0), (1, 1, 1), (1, 1, -1), (2, 0, 0), (2, 1, 1)]),
    'isotropic': (LEGS, [(ell, ell, m) for ell in range(3) for m in range(ell + 1)]),
    'reversed': (LEGS, [(ell1, ell2, -m if imag else m) for ell1, ell2, m, imag, slot in proj_slots(*LEGS)[0]][::-1]),
    'asymmetric': (([1, 2], [0, 3]), [(2, 3, 2), (1, 0, 0), (2, 3, -1), (1, 3, 1)]),
}


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('name', list(PROJECTION_LISTS))
def test_projection_list_matches_triplet_sum(name, backend):
    """ells=[(ell1, ell2, m)]: the listed projections only, in their order, m < 0 for the sin parts."""
    legs, projections = PROJECTION_LISTS[name]
    particles, kw, cats = _setup(ells=legs)
    got = count3(*particles, backend=backend, ells=projections, **kw)['weight']
    want = triplet_reference(cats, E12, E13, ells=legs)[..., projection_columns(*legs, projections)]
    assert_matches(got, want)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('nbins', [4, 64])
@pytest.mark.parametrize('case', ['plain', 'poles', 'mixed', 'isotropic'])
def test_same_catalogue_on_both_legs_matches_triplet_sum(case, nbins, backend):
    """Catalogue 2 passed as catalogue 3 too, negative weights included; at 64 bins the CUDA products span several tiles.

    The same catalogue as two Particles objects takes the general path, and must give the same counts.
    """
    rng = np.random.default_rng(5)
    cats = [sky_catalog(seed, 80) for seed in (61, 62, 63)]
    for cat in cats:
        cat[1][rng.uniform(size=cat[1].size) < 0.3] *= -1.
    edges = np.linspace(10., 400., nbins + 1)
    legs = None if case == 'plain' else LEGS
    projections = PROJECTION_LISTS[case][1] if case in PROJECTION_LISTS else None
    particles, kw, cats = _setup(ells=legs, cats=cats, e12=edges, e13=edges, same_catalogue=True)
    got = count3(*particles, backend=backend, ells=projections, **kw)['weight']
    want = triplet_reference(cats, edges, edges, ells=legs)
    if projections is not None:
        want = want[..., projection_columns(*legs, projections)]
    assert_matches(got, want)
    separate = count3(*particles[:2], Particles(*cats[2]), backend=backend, ells=projections, **kw)['weight']
    assert_matches(got, separate, rtol=1e-12)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('projections', [None, ISOTROPIC5])
def test_same_catalogue_many_bins_matches_separate_catalogues(projections, backend):
    """160 bins and ell <= 5: products wide enough that the CPU leaves out its blocks below their diagonal too."""
    cats = [box_catalog(seed, 600, 200., offset=(2000., 0., 0.)) for seed in (44, 45, 46)]
    ells = (list(range(6)), list(range(6)))
    edges = np.linspace(0., 160., 161)
    particles, kw, cats = _setup(ells=ells, cats=cats, e12=edges, e13=edges, same_catalogue=True)
    got = count3(*particles, backend=backend, ells=projections, **kw)['weight']
    separate = count3(*particles[:2], Particles(*cats[2]), backend=backend, ells=projections, **kw)['weight']
    assert_matches(got, separate, rtol=1e-12)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('difference', ['edges', 'multipoles', 'selection'])
def test_same_catalogue_with_different_legs_matches_triplet_sum(difference, backend):
    """Catalogue 2 passed as catalogue 3 too, but legs that differ: each leg is binned on its own."""
    e13 = np.linspace(10., 300., 4) if difference == 'edges' else E13
    legs = ([0, 1, 2], [0, 2]) if difference == 'multipoles' else LEGS
    particles, kw, cats = _setup(ells=legs, e13=e13, same_catalogue=True)
    selection, keep13 = {}, keep_all
    if difference == 'selection':
        selection = dict(sattrs13=SelectionAttrs(s=(10., 200.)))
        keep13 = lambda distance: (distance >= 10.) & (distance <= 200.)
    got = count3(*particles, backend=backend, **selection, **kw)['weight']
    assert_matches(got, triplet_reference(cats, E12, e13, ells=legs, keep13=keep13))


@pytest.mark.parametrize('projections, match', [([(3, 0, 0)], 'not among'), ([(1, 1, 2)], 'not among'),
                                                ([(1, 1, 1), (0, 0, 0), (1, 1, 1)], 'given twice')])
def test_invalid_projection_lists_are_declined(projections, match):
    particles, kw, _ = _setup(ells=LEGS)
    with pytest.raises(ValueError, match=match):
        count3(*particles, backend='cpu', ells=projections, **kw)


def test_projection_list_needs_multipoles():
    particles, kw, _ = _setup()
    with pytest.raises(ValueError, match='needs the multipoles'):
        count3(*particles, backend='cpu', ells=[(0, 0, 0)], **kw)


def test_lsstypes_projection_list():
    """cucount.types.count3 with ells keeps the listed poles of the full counts."""
    pytest.importorskip('lsstypes')
    from cucount.types import count3 as types_count3
    projections = [(2, 2, 1), (0, 0, 0), (2, 0, 0)]
    particles, kw, _ = _setup(ells=LEGS)
    full = types_count3(*particles, backend='cpu', **kw)['weight']
    listed = types_count3(*particles, backend='cpu', ells=projections, **kw)['weight']
    for projection in projections:
        assert np.allclose(listed.get(ells=projection).value(), full.get(ells=projection).value(), rtol=1e-12, atol=0)


# ---------------------------------------------------------------------------
# Close triplet counts: every (1, 2, 3) triplet formed and binned, with an
# optional (2, 3) axis and the 3-dimensional angular upweight. The oracle is
# again the direct triple sum.
# ---------------------------------------------------------------------------


def close_reference(cats, e12, e13, e23=None, ells=None, los='firstpoint', var='s', angular=None,
                    keep12=keep_all, keep13=keep_all, keep23=keep_all, keep_on='s', nearer=None, boxsize=None):
    """Direct sum over every (i1, i2, i3), with no search structure at all.

    ``var`` bins every leg in 's' or 'theta' (degrees); ``keep12``, ``keep13`` and ``keep23`` select the pairs
    by their separation, in ``keep_on``, 's' or 'theta' (degrees); ``nearer`` is the close pair of
    :func:`count3close`'s ``nearer`` rule, if any.
    """
    (positions1, weights1), (positions2, weights2), (positions3, weights3) = cats
    nbin12, nbin13 = len(e12) - 1, len(e13) - 1
    nbin23 = len(e23) - 1 if e23 is not None else 1
    if ells is not None and e23 is None:
        slots, nprojs = proj_slots(*ells)
        out = np.zeros((nbin12, nbin13, nprojs))
    else:
        slots = None
        out = np.zeros((nbin12, nbin13) + ((nbin23,) if e23 is not None else ()))

    # The (2, 3) legs, which do not depend on particle 1.
    distance23 = np.linalg.norm(separation(positions2[:, None], positions3[None, :], boxsize=boxsize), axis=-1)
    angle23 = angle(positions2[:, None], positions3[None, :])
    ok23 = keep23(distance23 if keep_on == 's' else angle23)
    bin23 = np.zeros(distance23.shape, dtype='i8')
    if e23 is not None:
        bin23, binned23 = bin_index(distance23 if var == 's' else angle23, e23)
        ok23 &= binned23
    r1hat = positions1 / np.linalg.norm(positions1, axis=-1, keepdims=True)

    for i1 in range(len(positions1)):
        frame = build_los_frame(r1hat[i1], los)
        r2, mu2, phi2 = leg_geometry(positions1[i1], frame, positions2, boxsize=boxsize)
        r3, mu3, phi3 = leg_geometry(positions1[i1], frame, positions3, boxsize=boxsize)
        angle12, angle13 = angle(positions1[i1], positions2), angle(positions1[i1], positions3)
        bin2, ok2 = bin_index(r2 if var == 's' else angle12, e12)
        bin3, ok3 = bin_index(r3 if var == 's' else angle13, e13)
        ok = (ok2 & keep12(r2 if keep_on == 's' else angle12))[:, None] & (ok3 & keep13(r3 if keep_on == 's' else angle13))[None, :] & ok23
        if nearer == (1, 2): ok &= r3[None, :] <= distance23
        elif nearer == (1, 3): ok &= r2[:, None] <= distance23
        elif nearer == (2, 3): ok &= r2[:, None] <= r3[None, :]
        weights = weights1[i1] * weights2[:, None] * weights3[None, :]
        if angular is not None:
            weights = weights * angular((np.broadcast_to(angle12[:, None], ok.shape), np.broadcast_to(angle13[None, :], ok.shape), angle23))
        flat = (bin2[:, None] * nbin13 + bin3[None, :]) * nbin23 + bin23
        flat = flat[ok]
        if slots is None:
            out += np.bincount(flat, weights=weights[ok], minlength=out.size).reshape(out.shape)
            continue
        # exp(+i m dphi), dphi = phi12 - phi13: the phase of Y_{ell1 m}(rhat12) conj(Y_{ell2 m}(rhat13)),
        # which is what count3's m-contraction produces.
        dphi = phi2[:, None] - phi3[None, :]
        for ell1, ell2, m, imag, slot in slots:
            norm = np.sqrt((2 * ell1 + 1) * (2 * ell2 + 1))
            phase = np.sin(m * dphi) if imag else np.cos(m * dphi)
            term = weights * norm * pbar(ell1, m, mu2)[:, None] * pbar(ell2, m, mu3)[None, :] * phase
            out[..., slot] += np.bincount(flat, weights=term[ok], minlength=nbin12 * nbin13).reshape(nbin12, nbin13)
    return out


def _close_setup(n=35, seeds=(11, 12, 13), ells=None, e23=None, los='firstpoint', angular_mesh=False, cats=None,
                 e12=E12, e13=E13, var='s', meshsize=None):
    """Objects for a close-triplet count, plus the raw catalogues.

    ``angular_mesh`` puts a wide theta selection on the (1, 2) leg so
    MeshAttrs builds an angular mesh for it (up to 180 degrees, it would not
    bound the leg, and the mesh would be cartesian). Both backends dispatch on
    the mesh's own type. The selection is wide enough to remove nothing, so the
    two setups must give the same answer.

    mattrs3 reaches the (2, 3) leg as well as the (1, 3) one, as close_pair
    (2, 3) walks catalogue 3 from each particle 2: nothing else bounding it,
    the (2, 3) leg is as long as the (1, 2) and (1, 3) legs together.
    """
    if cats is None:
        cats = [sky_catalog(seed, n) for seed in seeds]
    particles = [Particles(*cat) for cat in cats]
    if ells is None:
        battrs12, battrs13 = BinAttrs(**{var: e12}), BinAttrs(**{var: e13})
    else:
        battrs12 = BinAttrs(**{var: e12}, pole=(np.array(ells[0]), los))
        battrs13 = BinAttrs(**{var: e13}, pole=(np.array(ells[1]), los))
    battrs23 = BinAttrs(**{var: e23}) if e23 is not None else None
    sattrs12 = SelectionAttrs(theta=(0., 179.)) if angular_mesh else None
    mesh_kw = {} if meshsize is None else dict(meshsize=meshsize)
    kw = dict(battrs12=battrs12, battrs13=battrs13, battrs23=battrs23,
              mattrs1=MeshAttrs(*particles, battrs=battrs12, sattrs=sattrs12, **mesh_kw),
              mattrs2=MeshAttrs(*particles, battrs=battrs12, sattrs=sattrs12, **mesh_kw),
              mattrs3=MeshAttrs(*particles, sattrs=SelectionAttrs(**{var: (0., e12[-1] + e13[-1])}), **mesh_kw))
    if sattrs12 is not None:
        kw['sattrs12'] = sattrs12
    return particles, kw, cats


@pytest.mark.parametrize('backend', BACKENDS)
def test_close_plain_matches_triplet_sum(backend):
    particles, kw, cats = _close_setup()
    got = count3close(*particles, backend=backend, **kw)['weight']
    assert_matches(got, close_reference(cats, E12, E13))


@pytest.mark.parametrize('backend', BACKENDS)
def test_close_with_third_axis_matches_triplet_sum(backend):
    """A (2, 3) axis switches off the projection and adds a third bin axis."""
    particles, kw, cats = _close_setup(e23=E23)
    got = count3close(*particles, backend=backend, **kw)['weight']
    assert_matches(got, close_reference(cats, E12, E13, e23=E23))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('ells', POLES)
def test_close_poles_match_triplet_sum(ells, backend):
    particles, kw, cats = _close_setup(ells=ells)
    got = count3close(*particles, backend=backend, **kw)['weight']
    assert_matches(got, close_reference(cats, E12, E13, ells=ells), rtol=1e-8)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('third', [False, True])
def test_close_theta_legs_match_triplet_sum(third, backend):
    """Every leg binned in angle, looked up from cos(theta) against the cosines of the edges."""
    edges = np.linspace(1., 25., 5)
    particles, kw, cats = _close_setup(n=80, seeds=(14, 15, 16), e12=edges, e13=edges,
                                       e23=np.linspace(0.5, 40., 4) if third else None, var='theta')
    got = count3close(*particles, backend=backend, **kw)['weight']
    assert_matches(got, close_reference(cats, edges, edges, e23=np.linspace(0.5, 40., 4) if third else None, var='theta'))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
def test_close_theta_pole_legs_match_triplet_sum(close_pair, backend):
    """Every leg binned in angle, with a multipole axis: the legs then take an arccosine, in every walk.

    Monopoles only: a leg binned in angle has no direction of its own (the backends project it along the line of sight).
    The (2, 3) leg is close, as in the pipeline, and the meshes are the frontend's, sized for each walk.
    """
    edges = np.linspace(1., 25., 5)
    ells = ([0], [0])
    particles, kw, cats = _close_setup(n=80, seeds=(14, 15, 16), e12=edges, e13=edges, ells=ells, var='theta')
    for name in ['mattrs1', 'mattrs2', 'mattrs3']: kw.pop(name)
    got = count3close(*particles, backend=backend, close_pair=close_pair, sattrs23=SelectionAttrs(theta=(0., 10.)), **kw)['weight']
    want = close_reference(cats, edges, edges, ells=ells, var='theta', keep23=lambda theta: theta <= 10., keep_on='theta')
    assert_matches(got, want, rtol=1e-8)


@pytest.mark.parametrize('backend', BACKENDS)
def test_close_pair_23_with_nothing_bounding_23(backend):
    """close_pair (2, 3) with neither a binning nor a selection on the (2, 3) leg.

    The (1, 2) and (1, 3) legs bound it together, by the triangle inequality, so the default meshes reach that far.
    A hand-built mesh3 sized for the (1, 3) leg alone, which the frontend used to accept, dropped the triplets of a
    wider (2, 3) side and came back 0.4% low; it is refused.
    """
    edges = np.linspace(1., 25., 5)
    ells = ([0], [0])
    particles, kw, cats = _close_setup(n=80, seeds=(14, 15, 16), e12=edges, e13=edges, ells=ells, var='theta')
    for name in ['mattrs1', 'mattrs2', 'mattrs3']: kw.pop(name)
    got = count3close(*particles, backend=backend, close_pair=(2, 3), **kw)['weight']
    assert_matches(got, close_reference(cats, edges, edges, ells=ells, var='theta'), rtol=1e-8)
    narrow = MeshAttrs(*particles, battrs=kw['battrs13'])
    with pytest.raises(ValueError, match='too narrow'):
        count3close(*particles, backend=backend, close_pair=(2, 3), mattrs3=narrow, **kw)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('ells', [None, ([0, 1, 2], [0, 2])], ids=['plain', 'poles'])
@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
@pytest.mark.parametrize('tabulation', ['sep', 'edges'])
def test_close_3d_angular_weights_match_triplet_sum(tabulation, close_pair, ells, backend):
    """The 3-dimensional angular table, indexed by the triangle's three angles, interpolated or binned, each axis with its own points."""
    particles, kw, cats = _close_setup(ells=ells)
    rng = np.random.default_rng(7)
    if tabulation == 'sep':
        sep = [np.linspace(0., 180., npoints) for npoints in (7, 5, 9)]
        table = rng.uniform(0.5, 1.5, [points.size for points in sep])
        wattrs = WeightAttrs(angular=dict(sep=sep, weight=table))
    else:
        edges = [np.linspace(0., 180., nedges) for nedges in (8, 6, 10)]
        table = rng.uniform(0.5, 1.5, [axis_edges.size - 1 for axis_edges in edges])
        wattrs = WeightAttrs(angular=dict(edges=edges, weight=table))
    got = count3close(*particles, backend=backend, close_pair=close_pair, wattrs=wattrs, **kw)['weight']
    plain = count3close(*particles, backend=backend, close_pair=close_pair, **kw)['weight']
    assert not np.allclose(got, plain), 'the angular table changed nothing'
    assert_matches(got, close_reference(cats, E12, E13, ells=ells, angular=wattrs.angular), rtol=1e-8)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
def test_close_log_and_irregular_legs_match_triplet_sum(close_pair, backend):
    e12, e13, e23 = np.geomspace(10., 400., 6), np.array([0., 50., 70., 200., 210., 400.]), np.geomspace(1., 600., 5)
    particles, kw, cats = _close_setup(e12=e12, e13=e13, e23=e23)
    got = count3close(*particles, backend=backend, close_pair=close_pair, **kw)['weight']
    assert_matches(got, close_reference(cats, e12, e13, e23=e23))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
def test_close_negative_weights_match_triplet_sum(close_pair, backend):
    """The product of the negative weights of a triplet is subtracted from that of its weights."""
    ells, rng = ([0, 1, 2], [0, 2]), np.random.default_rng(8)
    _, kw, cats = _close_setup(ells=ells)
    negative = [(positions, rng.uniform(0.2, 0.8, weights.size)) for positions, weights in cats]
    particles = [Particles(positions, [weights, negative_weights], index_value=dict(individual_weight=1, negative_weight=1))
                 for (positions, weights), (_, negative_weights) in zip(cats, negative)]
    got = count3close(*particles, backend=backend, close_pair=close_pair, **kw)['weight']
    assert_matches(got, close_reference(cats, E12, E13, ells=ells) - close_reference(negative, E12, E13, ells=ells), rtol=1e-8)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
def test_close_periodic_box_matches_triplet_sum(close_pair, backend):
    """The three legs to the nearest image in a periodic box, along a fixed line of sight."""
    boxsize, ells = 400., ([0, 1, 2], [0, 2])
    edges = np.linspace(5., 95., 5)
    cats = [box_catalog(seed, 100, boxsize) for seed in (27, 28, 29)]
    particles = [Particles(*cat) for cat in cats]
    battrs12, battrs13 = [BinAttrs(s=edges, pole=(np.array(leg_ells), 'z')) for leg_ells in ells]
    mattrs = MeshAttrs(*particles, boxsize=boxsize, boxcenter=boxsize / 2., sattrs=SelectionAttrs(s=(0., 2. * edges[-1])), periodic=True)
    got = count3close(*particles, battrs12=battrs12, battrs13=battrs13, mattrs1=mattrs, mattrs2=mattrs, mattrs3=mattrs,
                      close_pair=close_pair, backend=backend)['weight']
    assert_matches(got, close_reference(cats, edges, edges, ells=ells, los='z', boxsize=boxsize), rtol=1e-8)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('mesh', ['default', 'coarse', 'fine', 'angular'])
@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
def test_close_crowded_matches_triplet_sum(close_pair, mesh, backend):
    """Every pair close: more close partners per centre than the CUDA list holds (32), taken in several passes.

    The coarse mesh puts more than 32 particles in a cell, the fine one more than 32 cells in a window.
    """
    ells = ([0, 1, 2], [0, 2])
    cats = [ball_catalog(seed, 90) for seed in (17, 18, 19)]
    meshsize = {'coarse': np.full(3, 2), 'fine': np.full(3, 64)}.get(mesh, None)
    particles, kw, cats = _close_setup(ells=ells, cats=cats, angular_mesh=(mesh == 'angular'), meshsize=meshsize)
    got = count3close(*particles, backend=backend, close_pair=close_pair, **kw)['weight']
    assert_matches(got, close_reference(cats, E12, E13, ells=ells), rtol=1e-8)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
def test_close_nearer_matches_triplet_sum(close_pair, backend):
    """nearer keeps the triplets whose third particle is at least as near the first particle of the close pair as the second."""
    ells = ([0, 2], [0, 2])
    cats = [ball_catalog(seed, 60, radius=150.) for seed in (24, 25, 26)]
    particles, kw, cats = _close_setup(ells=ells, cats=cats)
    got = count3close(*particles, backend=backend, close_pair=close_pair, nearer=True, **kw)['weight']
    full = count3close(*particles, backend=backend, close_pair=close_pair, **kw)['weight']
    assert not np.allclose(got, full), 'the nearer rule removed nothing'
    assert_matches(got, close_reference(cats, E12, E13, ells=ells, nearer=close_pair), rtol=1e-8)


@pytest.mark.parametrize('backend', BACKENDS)
def test_close_projection_list_matches_triplet_sum(backend):
    """ells=[(ell1, ell2, m)]: the listed projections only, in their order, m < 0 for the sin parts."""
    legs = ([0, 1, 2], [0, 1, 2])
    projections = [(2, 2, -2), (0, 0, 0), (1, 1, 1), (1, 1, -1), (2, 0, 0), (2, 1, 1)]
    particles, kw, cats = _close_setup(ells=legs)
    got = count3close(*particles, backend=backend, ells=projections, **kw)['weight']
    want = close_reference(cats, E12, E13, ells=legs)[..., projection_columns(*legs, projections)]
    assert_matches(got, want, rtol=1e-8)


@pytest.mark.parametrize('backend', BACKENDS)
def test_close_selections_and_vetoes_match_triplet_sum(backend):
    """A selection and a veto on every leg."""
    particles, kw, cats = _close_setup(n=60, e23=E23)
    selections = dict(sattrs12=SelectionAttrs(s=(10., 350.)), sattrs13=SelectionAttrs(s=(20., 400.)), sattrs23=SelectionAttrs(s=(0., 500.)),
                      veto12=SelectionAttrs(s=(100., 150.)), veto13=SelectionAttrs(s=(0., 60.)), veto23=SelectionAttrs(s=(200., 250.)))
    got = count3close(*particles, backend=backend, **selections, **kw)['weight']

    def keep(selection, veto):
        return lambda distance: (distance >= selection[0]) & (distance <= selection[1]) & ~((distance >= veto[0]) & (distance <= veto[1]))

    want = close_reference(cats, E12, E13, e23=E23, keep12=keep((10., 350.), (100., 150.)), keep13=keep((20., 400.), (0., 60.)),
                           keep23=keep((0., 500.), (200., 250.)))
    assert not np.allclose(got, close_reference(cats, E12, E13, e23=E23)), 'the selections removed nothing'
    assert_matches(got, want)


def test_close_thread_count_invariance():
    particles, kw, _ = _close_setup(n=40, ells=([0, 2], [0, 2]))
    one = count3close(*particles, backend='cpu', tuning={'nthreads': 1}, **kw)['weight']
    many = count3close(*particles, backend='cpu', tuning={'nthreads': 8}, **kw)['weight']
    assert np.allclose(one, many, rtol=1e-12, atol=0)


@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
def test_close_pair_choice_does_not_change_the_result(close_pair):
    """close_pair is a performance hint; every choice must give one answer."""
    particles, kw, _ = _close_setup()
    ref = count3close(*particles, backend='cpu', close_pair=(1, 2), **kw)['weight']
    got = count3close(*particles, backend='cpu', close_pair=close_pair, **kw)['weight']
    assert np.allclose(got, ref, rtol=1e-12, atol=0)


@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
def test_close_pair_choice_does_not_change_the_result_on_default_meshes(close_pair):
    """The same, with the meshes the frontend picks rather than explicit ones.

    This is the regression case. close_pair names a search strategy, and each
    strategy bounds a different leg, so the default meshes used to be sized
    for the close pair itself. This backend has one traversal, centred on
    particle 1, so a mesh sized for the (2, 3) leg left it sweeping a window
    narrower than the (1, 2) and (1, 3) separations it walks over: it dropped
    triplets instead of rejecting them and came back ~0.7% low. Every other
    close-triplet test here passes mattrs1/2/3 explicitly, which is what kept
    it hidden.

    Two things the catalogue has to supply for the bug to show at all. A
    selection tighter than the binning, or every strategy sizes its meshes
    from the same binning; and enough particles that the default mesh is
    finer than the shortfall, or the swept cells cover the missing window by
    accident. At n = 35 both fail and the reverted code still passes.
    """
    cats = [sky_catalog(seed, 4000) for seed in (11, 12, 13)]
    particles = [Particles(*cat) for cat in cats]
    kw = dict(battrs12=BinAttrs(s=E12), battrs13=BinAttrs(s=E13), battrs23=None)
    kw[f'sattrs{close_pair[0]:d}{close_pair[1]:d}'] = SelectionAttrs(s=(0., E12[len(E12) // 2]))
    ref = count3close(*particles, backend='cpu', close_pair=(1, 2), **kw)['weight']
    got = count3close(*particles, backend='cpu', close_pair=close_pair, **kw)['weight']
    assert np.any(ref), 'the comparison must not be between two empty results'
    assert np.allclose(got, ref, rtol=1e-12, atol=0)


@pytest.mark.parametrize('close_pair', [(1, 2), (2, 3)])
def test_close_default_meshes_match_triplet_sum(close_pair):
    """The default meshes against a brute-force sum, not against each other.

    The default meshes are built from one catalogue each, so the particles of
    another catalogue walked over them can sit outside their box; their cell
    index used to be wrapped there, as on a periodic mesh, which put the
    window on the far side of the box and lost 0.1-0.2% of the triplets. The
    test above compared two strategies that lost the same ones, and passed.
    """
    cats = [sky_catalog(seed, 4000) for seed in (11, 12, 13)]
    particles = [Particles(*cat) for cat in cats]
    smax23 = E12[len(E12) // 2]
    kw = dict(battrs12=BinAttrs(s=E12), battrs13=BinAttrs(s=E12), sattrs23=SelectionAttrs(s=(0., smax23)))
    got = count3close(*particles, backend='cpu', close_pair=close_pair, **kw)['weight']
    (positions1, weights1), (positions2, weights2), (positions3, weights3) = cats
    i2, i3 = np.nonzero(np.linalg.norm(positions2[:, None] - positions3[None], axis=-1) <= smax23)
    distance12 = np.linalg.norm(positions1[:, None] - positions2[None, i2], axis=-1)
    distance13 = np.linalg.norm(positions1[:, None] - positions3[None, i3], axis=-1)
    ok = (distance12 >= E12[0]) & (distance12 < E12[-1]) & (distance13 >= E12[0]) & (distance13 < E12[-1])
    want = np.sum(ok * (weights1[:, None] * (weights2[i2] * weights3[i3])[None]))
    assert want > 0
    assert np.isclose(np.sum(got), want, rtol=1e-12, atol=0)


def test_close_declines_a_mesh_too_narrow_for_the_leg_it_walks():
    """A hand-built mesh gets the check the defaults no longer need.

    Sizing mattrs2 for a short (2, 3) selection is exactly what the frontend
    used to do by itself. Walked over the (1, 2) leg it would drop triplets
    quietly, so it has to be refused rather than counted.
    """
    particles, kw, _ = _close_setup()
    narrow = SelectionAttrs(s=(0., E12[1]))
    # close_pair (2, 3) walks the (1, 2) leg on mattrs1 from each particle 2
    kw['mattrs1'] = MeshAttrs(*particles, battrs=None, sattrs=narrow)
    with pytest.raises(ValueError, match='too narrow'):
        count3close(*particles, backend='cpu', close_pair=(2, 3), sattrs23=narrow, **kw)


def test_close_mesh_type_does_not_change_the_result():
    """The mesh is an acceleration structure; cartesian and angular must agree."""
    particles, cartesian, _ = _close_setup()
    _, angular, _ = _close_setup(angular_mesh=True)
    assert cartesian['mattrs2'].type == 'cartesian'
    assert angular['mattrs2'].type == 'angular'
    got_cartesian = count3close(*particles, backend='cpu', **cartesian)['weight']
    got_angular = count3close(*particles, backend='cpu', **angular)['weight']
    assert np.any(got_cartesian), 'the comparison must not be between two empty results'
    assert np.allclose(got_cartesian, got_angular, rtol=1e-9, atol=0)


@needs_cuda
@pytest.mark.parametrize('angular_mesh', [False, True])
@pytest.mark.parametrize('case', ['plain', 'third-axis', 'poles', 'angular3d'])
def test_close_matches_cuda(case, angular_mesh):
    """Both mesh types, on both backends.

    angular_mesh=False is the regression case: the CUDA kernel used to fix the
    close pair's candidate window to the angular one and exit the process on a
    cartesian mesh, so a close-triplet count with no theta selection anywhere
    could not run at all.
    """
    kwargs = {}
    if case == 'third-axis':
        particles, kw, _ = _close_setup(n=60, e23=E23, angular_mesh=angular_mesh)
    elif case == 'poles':
        particles, kw, _ = _close_setup(n=60, ells=([0, 2], [0, 2]), angular_mesh=angular_mesh)
    elif case == 'angular3d':
        particles, kw, _ = _close_setup(n=60, angular_mesh=angular_mesh)
        sep = np.linspace(0., 180., 7)
        rng = np.random.default_rng(7)
        kwargs['wattrs'] = WeightAttrs(angular=dict(sep=[sep, sep, sep], weight=rng.uniform(0.5, 1.5, (sep.size,) * 3)))
    else:
        particles, kw, _ = _close_setup(n=60, angular_mesh=angular_mesh)
    compare_backends(count3close, *particles, **kw, **kwargs)


@needs_cuda
@pytest.mark.parametrize('close_pair', [(1, 2), (1, 3), (2, 3)])
def test_close_pair_choice_matches_cuda(close_pair):
    """Every close_pair, on a cartesian mesh: all three used to exit."""
    particles, kw, _ = _close_setup(n=60)
    compare_backends(count3close, *particles, close_pair=close_pair, **kw)


@pytest.mark.parametrize('backend', BACKENDS)
def test_count3_and_count3close_agree_on_every_coefficient(backend):
    """count3 is the factorized form of count3close, so the two must agree.

    The imaginary coefficients used to come out exactly negated: add_weight3
    took sin(dphi) from the cross product of the two transverse parts the
    other way round, giving sin(phi13 - phi12), while count3's m-contraction
    forms Z12 conj(Z13) and so produces sin(phi12 - phi13). The real ones
    never showed it, cos being even. Both backends carried the flipped sign,
    so this test checks the two entry points really are interchangeable now,
    and the imaginary assertion is the one that regresses.
    """
    ells = ([0, 1, 2, 3], [0, 2, 3])
    particles, kw, _ = _close_setup(n=40, ells=ells)
    factorized = count3(*particles, backend=backend, **{name: value for name, value in kw.items() if name != 'battrs23'})['weight']
    close = count3close(*particles, backend=backend, **kw)['weight']

    slots, _ = proj_slots(*ells)
    checked_imag = 0
    for ell1, ell2, m, imag, slot in slots:
        assert_matches(close[..., slot], factorized[..., slot])
        checked_imag += imag
    assert checked_imag > 0, 'no imaginary coefficient was exercised'
