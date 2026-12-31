from pathlib import Path

import numpy as np
import pytest


dirname = Path(__file__).parent


def generate_ellipticities(size, sigma_e=0.3, seed=42):
    """Generate random galaxy ellipticities e1, e2."""
    rng = np.random.RandomState(seed=seed)
    # Random orientation angles (0 to pi)
    phi = rng.uniform(0, np.pi, size)
    e_mag = rng.normal(0, sigma_e, size)
    e_mag = np.clip(np.abs(e_mag), 0, 0.9)
    # Compute components
    e1 = e_mag * np.cos(2 * phi)
    e2 = e_mag * np.sin(2 * phi)
    return e1, e2


def generate_catalogs(size=100, limits=((0., 10.), (0., 10.)), n_individual_weights=1, n_bitwise_weights=0, seed=42):
    rng = np.random.RandomState(seed=seed)
    toret = []
    for i in range(2):
        # Uniform in RA
        ra = rng.uniform(*limits[0], size)
        # Uniform in sin(Dec)
        sin_dec = rng.uniform(*np.sin(np.array(limits[1]) * np.pi / 180.), size)
        dec = np.arcsin(sin_dec)
        positions = [ra, dec]
        ellipticies = list(generate_ellipticities(size, seed=seed))
        weights = []
        # weights = utils.pack_bitarrays(*[rng.randint(0, 2, size) for i in range(64 * n_bitwise_weights)], dtype=np.uint64)
        # weights = utils.pack_bitarrays(*[rng.randint(0, 2, size) for i in range(33)], dtype=np.uint64)
        # weights = [rng.randint(0, 0xffffffff, size, dtype=np.uint64) for i in range(n_bitwise_weights)]
        weights += [rng.uniform(0.5, 1., size) for i in range(n_individual_weights)]
        toret.append(positions + ellipticies + weights)
    return toret


def get_catalogs(write=False):
    fns = [dirname / f'catalog_{i:d}.txt' for i in range(2)]
    if write:
        catalogs = generate_catalogs(seed=42, size=10000)
        for i in range(len(fns)):
            np.savetxt(fns[i], np.column_stack(catalogs[i]))
    else:
        catalogs = [np.loadtxt(fns[i], unpack=True) for i in range(len(fns))]
    return catalogs


def test(backend='numpy', write=False):
    if backend == 'jax':
        from jax import config
        config.update('jax_enable_x64', True)
        from cucount.jax import BinAttrs, WeightAttrs, Particles, count2
    else:
        from cucount.numpy import BinAttrs, WeightAttrs, Particles, count2

    def get_cartesian(ra, dec):
        """Convert RA/Dec to unit sphere Cartesian coordinates"""
        conv = np.pi / 180.
        theta, phi = dec * conv, ra * conv
        x = np.cos(theta) * np.cos(phi)
        y = np.cos(theta) * np.sin(phi)
        z = np.sin(theta)
        return np.column_stack([x, y, z])

    def create_cucount_particles(catalog, with_spin=False):
        ra, dec, e1, e2, weights = catalog
        # Convert to 3D unit sphere Cartesian coordinates
        positions = get_cartesian(ra, dec)
        kwargs = dict()
        if with_spin:
            kwargs.update(spin_values=-np.column_stack([e1, e2]))
        return Particles(positions, weights, **kwargs)

    edges = np.logspace(-3., -1., 30)
    battrs = BinAttrs(theta=edges)
    catalogs = get_catalogs(write=write)

    # gg
    particles = [create_cucount_particles(catalog, with_spin=False) for catalog in catalogs]
    counts_ref = counts = counts_gg = count2(*particles, battrs=battrs)['weight']
    fn = dirname / 'counts_gg.txt'
    if write: np.savetxt(fn, counts)
    else: counts_ref = np.loadtxt(fn)
    assert np.allclose(counts, counts_ref)

    # gs
    particles = [create_cucount_particles(catalogs[0], with_spin=False),
                create_cucount_particles(catalogs[1], with_spin=True)]
    wattrs = WeightAttrs(spin=(0, 2))
    counts = count2(*particles, battrs=battrs, wattrs=wattrs)
    # The pair weights, those of the counts without spin
    assert np.allclose(counts.pop('weight'), counts_gg)
    counts_ref = counts = np.column_stack(list(counts.values()))
    fn = dirname / 'counts_gs.txt'
    if write: np.savetxt(fn, counts)
    else: counts_ref = np.loadtxt(fn)
    assert np.allclose(counts, counts_ref)
    particle = particles[1].clone(spin_values=None)
    assert not particle.get('spin')

    # ss
    particles = [create_cucount_particles(catalog, with_spin=True) for catalog in catalogs]
    wattrs = WeightAttrs(spin=(2, 2))
    counts = count2(*particles, battrs=battrs, wattrs=wattrs)
    assert np.allclose(counts.pop('weight'), counts_gg)
    counts_ref = counts = np.column_stack(list(counts.values()))
    fn = dirname / 'counts_ss.txt'
    if write: np.savetxt(fn, counts)
    else: counts_ref = np.loadtxt(fn)
    assert np.allclose(counts, counts_ref)


@pytest.mark.parametrize('dec', [(0., 10.), (55., 65.), (-85., -75.)])
def test_treecorr(dec):
    """The pair counts, galaxy-shear and shear-shear sums are those of TreeCorr's brute-force counts, far from the equator too."""
    from cucount.numpy import BinAttrs, WeightAttrs, Particles, count2
    treecorr = pytest.importorskip('treecorr')

    edges = np.geomspace(0.1, 5., 11)
    catalogs = generate_catalogs(size=1000, limits=((0., 10. / np.cos(np.radians(np.mean(dec)))), dec))
    # Not the same ellipticities in both
    catalogs[1][2:4] = generate_ellipticities(1000, seed=43)
    particles = [Particles([ra, dec], weights, positions_type='rd') for ra, dec, _, _, weights in catalogs]
    # The two ellipticity components are of the opposite sign convention to TreeCorr's
    particles_with_spin = [particle.clone(spin_values=-np.column_stack(catalog[2:4])) for particle, catalog in zip(particles, catalogs)]
    treecorr_catalogs = [treecorr.Catalog(ra=ra, dec=dec, w=weights, g1=e1, g2=e2, ra_units='deg', dec_units='deg') for ra, dec, e1, e2, weights in catalogs]
    # brute: bin_slop = 0 alone still approximates the angles of the pairs, to angle_slop
    config = dict(min_sep=edges[0], max_sep=edges[-1], nbins=edges.size - 1, sep_units='deg', metric='Arc', brute=True)

    def check(counts, reference, weight):
        assert np.any(reference)
        # TreeCorr stores the weights and the shears in single precision
        assert np.all(np.abs(counts - reference) < 1e-8 * weight)

    battrs = BinAttrs(theta=edges)
    nn = treecorr.NNCorrelation(**config)
    nn.process(*treecorr_catalogs)
    check(count2(*particles, battrs=battrs)['weight'], nn.weight, nn.weight)

    ng = treecorr.NGCorrelation(**config)
    ng.process(*treecorr_catalogs)
    counts = count2(particles[0], particles_with_spin[1], battrs=battrs, wattrs=WeightAttrs(spin=(0, 2)))
    check(counts['weight_plus'], ng.xi * ng.weight, ng.weight)
    check(counts['weight_cross'], ng.xi_im * ng.weight, ng.weight)
    check(counts['weight'], ng.weight, ng.weight)

    gg = treecorr.GGCorrelation(**config)
    gg.process(*treecorr_catalogs)
    counts = count2(*particles_with_spin, battrs=battrs, wattrs=WeightAttrs(spin=(2, 2)))
    check(counts['weight_plus_plus'], (gg.xip + gg.xim) / 2. * gg.weight, gg.weight)
    # cross of particle 1 times plus of particle 2
    check(counts['weight_plus_cross'], (gg.xip_im + gg.xim_im) / 2. * gg.weight, gg.weight)
    check(counts['weight_cross_cross'], (gg.xip - gg.xim) / 2. * gg.weight, gg.weight)
    check(counts['weight'], gg.weight, gg.weight)


if __name__ == '__main__':

    #test(write=True)
    test(backend='numpy')
    #test_jax()