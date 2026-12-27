"""
Angular clustering, galaxy-shear and shear-shear correlations on the sky.

A toy sky (positions in right ascension and declination, degrees, in a cap near the equator):

- halos, uniform;
- galaxies around them, offset by a Gaussian of dispersion sigma (an angular Thomas process),
  so that the angular correlation function of the galaxies is known;
- background sources, uniform, each with an intrinsic ellipticity plus a tangential shear
  gamma_t(theta) = gamma0 exp(-theta^2 / (2 theta0^2)) from every halo at angle theta.

Measured, with angular separations theta in degrees (``BinAttrs(theta=...)``):

- w(theta) of the galaxies, Landy-Szalay with randoms;
- the tangential and cross shear of the sources around the halos, from the spin-(0, 2)
  counts, minus the same around randoms: gamma_t = gamma0 exp(-theta^2 / (2 theta0^2)), gamma_x = 0;
- the shear-shear correlations xi_+ and xi_- of the sources, from the spin-(2, 2) counts.

Spin counts take the two ellipticity components of each particle, ``Particles(..., spin_values=...)``,
and ``WeightAttrs(spin=(spin1, spin2))``, 0 for a catalogue without spin. Each pair then
contributes its weight times the components projected onto the frame of the separation,
in channels named 'weight_plus', 'weight_cross' (one spinning catalogue) or 'weight_plus_plus',
'weight_plus_cross', 'weight_cross_cross' (two). With (e1, e2) = |e| (cos 2 beta, sin 2 beta),
beta the position angle of the major axis from north through east, a tangential ellipticity
projects onto +|e|. TreeCorr's (g1, g2) are -(e1, e2).

With ``--treecorr``, the same quantities are computed with TreeCorr, if installed, and compared.

Run it with::

    python examples/angular_shear.py [--backend cpu|cuda] [--treecorr] [--plot angular_shear.png]
"""
import argparse
import time

import numpy as np
from scipy import spatial

from cucount.numpy import BinAttrs, Particles, WeightAttrs, count2, sky_to_cartesian

from mocks import bin_average


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--backend', choices=['cpu', 'cuda'], default=None, help='default: cuda if a GPU is visible, else cpu')
parser.add_argument('--treecorr', action='store_true', help='compare with TreeCorr')
parser.add_argument('--plot', default=None, help='file to save the figure to')
args = parser.parse_args()

rng = np.random.default_rng(42)
radius = 5.  # radius of the cap, in degrees


def cap_area(radius):
    """Area, in square degrees, of a cap of ``radius`` degrees."""
    return 2. * np.pi * (1. - np.cos(np.radians(radius))) * (180. / np.pi)**2


area = cap_area(radius)


def uniform_cap(size, radius=radius):
    """Right ascension and declination of ``size`` points uniform in the cap of ``radius`` (degrees) around (0, 0)."""
    # Uniform on the sphere around the x axis, within the cap
    cos_angle = rng.uniform(np.cos(np.radians(radius)), 1., size)
    azimuth = rng.uniform(0., 2. * np.pi, size)
    sin_angle = np.sqrt(1. - cos_angle**2)
    x, y, z = cos_angle, sin_angle * np.cos(azimuth), sin_angle * np.sin(azimuth)
    return np.degrees(np.arctan2(y, x)), np.degrees(np.arcsin(z))


def in_cap(ra, dec):
    x, y, z = sky_to_cartesian([ra, dec, np.ones_like(ra)])
    return np.degrees(np.arccos(np.clip(x, -1., 1.))) < radius


def tangent_offsets(ra, dec, ra_center, dec_center):
    """East and north offsets (degrees) of (ra, dec) from (ra_center, dec_center), in the small-angle limit."""
    return ((ra - ra_center + 180.) % 360. - 180.) * np.cos(np.radians(dec_center)), dec - dec_center


# Halos, and galaxies offset from them by a Gaussian of dispersion sigma in each direction. The halos fill a wider cap,
# so that the galaxies and the shear near the edge of the cap have their full share of halos.
density_halos, nchildren, sigma = 30., 10., 0.05  # per square degree, per halo, degrees
halos_radius = radius + 0.5
halos_ra, halos_dec = uniform_cap(rng.poisson(density_halos * cap_area(halos_radius)), radius=halos_radius)
counts = rng.poisson(nchildren, halos_ra.size)
offsets = rng.normal(0., sigma, (counts.sum(), 2))
galaxies_dec = np.repeat(halos_dec, counts) + offsets[:, 1]
galaxies_ra = np.repeat(halos_ra, counts) + offsets[:, 0] / np.cos(np.radians(galaxies_dec))
mask = in_cap(galaxies_ra, galaxies_dec)
galaxies_ra, galaxies_dec = galaxies_ra[mask], galaxies_dec[mask]
randoms_ra, randoms_dec = uniform_cap(5 * galaxies_ra.size)

# Sources, each sheared by the halos within 5 theta0
density_sources, gamma0, theta0, sigma_e = 1000., 0.05, 0.05, 0.25
sources_ra, sources_dec = uniform_cap(rng.poisson(density_sources * area))
ellipticities = rng.normal(0., sigma_e, (sources_ra.size, 2))
sources_xyz = np.column_stack(sky_to_cartesian([sources_ra, sources_dec, np.ones_like(sources_ra)]))
halos_xyz = np.column_stack(sky_to_cartesian([halos_ra, halos_dec, np.ones_like(halos_ra)]))
chord = 2. * np.sin(np.radians(5. * theta0) / 2.)
for ihalo, isources in enumerate(spatial.cKDTree(sources_xyz).query_ball_point(halos_xyz, r=chord)):
    isources = np.array(isources, dtype='i8')
    east, north = tangent_offsets(halos_ra[ihalo], halos_dec[ihalo], sources_ra[isources], sources_dec[isources])
    # Position angle of the halo seen from the source, from north through east
    angle = np.arctan2(east, north)
    gamma_t = gamma0 * np.exp(-(east**2 + north**2) / (2. * theta0**2))
    # Tangential: the major axis is perpendicular to the direction of the halo, beta = angle + pi / 2
    ellipticities[isources] -= gamma_t[:, None] * np.column_stack([np.cos(2. * angle), np.sin(2. * angle)])
print(f'{halos_ra.size:d} halos, {galaxies_ra.size:d} galaxies, {randoms_ra.size:d} randoms, {sources_ra.size:d} sources over {area:.0f} deg^2')

# positions_type='rd' takes (ra, dec) in degrees, and places them on the unit sphere
halos = Particles([halos_ra, halos_dec], positions_type='rd')
galaxies = Particles([galaxies_ra, galaxies_dec], positions_type='rd')
randoms = Particles([randoms_ra, randoms_dec], positions_type='rd')
sources = Particles([sources_ra, sources_dec], spin_values=ellipticities, positions_type='rd')
# Particles with spin values always give the spin channels: the plain pair counts need them removed
sources_without_spin = sources.clone(spin_values=None)

theta_edges = np.geomspace(0.01, 0.5, 16)
battrs = BinAttrs(theta=theta_edges)
theta = np.sqrt(theta_edges[:-1] * theta_edges[1:])
kwargs = dict(battrs=battrs, backend=args.backend)

t0 = time.time()
# Angular clustering, Landy-Szalay; the auto-correlations pass the same instance twice and include
# the self pairs at theta = 0, outside the bins here. Counts are normalized by the number of pairs.
norm = {'DD': galaxies.size * (galaxies.size - 1.), 'DR': galaxies.size * randoms.size, 'RR': randoms.size * (randoms.size - 1.)}
DD = count2(galaxies, galaxies, **kwargs)['weight'] / norm['DD']
DR = count2(galaxies, randoms, **kwargs)['weight'] / norm['DR']
RR = count2(randoms, randoms, **kwargs)['weight'] / norm['RR']
w = (DD - 2. * DR + RR) / RR
w_theory = bin_average(lambda theta: np.exp(-theta**2 / (4. * sigma**2)) / (density_halos * 4. * np.pi * sigma**2), theta_edges, power=1)
print(f'w(theta) in {time.time() - t0:.2f} s')

t0 = time.time()
# Galaxy-shear: the spin-(0, 2) channels, divided by the plain pair counts
shear = {}
for name, lenses in {'halos': halos, 'randoms': randoms}.items():
    spin_counts = count2(lenses, sources, wattrs=WeightAttrs(spin=(0, 2)), **kwargs)
    pair_counts = count2(lenses, sources_without_spin, **kwargs)['weight']
    shear[name] = np.array([spin_counts['weight_plus'], spin_counts['weight_cross']]) / pair_counts
gamma_t, gamma_x = shear['halos'] - shear['randoms']
gamma_t_theory = bin_average(lambda theta: gamma0 * np.exp(-theta**2 / (2. * theta0**2)), theta_edges, power=1)
print(f'Galaxy-shear in {time.time() - t0:.2f} s')

t0 = time.time()
# Shear-shear: (++, x+, xx) channels; xi_+ = <++> + <xx>, xi_- = <++> - <xx>
spin_counts = count2(sources, sources, wattrs=WeightAttrs(spin=(2, 2)), **kwargs)
pair_counts = count2(sources_without_spin, sources_without_spin, **kwargs)['weight']
xi_plus = (spin_counts['weight_plus_plus'] + spin_counts['weight_cross_cross']) / pair_counts
xi_minus = (spin_counts['weight_plus_plus'] - spin_counts['weight_cross_cross']) / pair_counts
print(f'Shear-shear in {time.time() - t0:.2f} s')

print(f'\n{"theta":>7} {"w":>8} {"theory":>8} {"gamma_t":>9} {"theory":>9} {"gamma_x":>9} {"xi_+":>10} {"xi_-":>10}')
for index in range(len(theta)):
    print(f'{theta[index]:7.4f} {w[index]:8.3f} {w_theory[index]:8.3f} {gamma_t[index]:9.5f} {gamma_t_theory[index]:9.5f} '
          f'{gamma_x[index]:9.5f} {xi_plus[index]:10.2e} {xi_minus[index]:10.2e}')

if args.treecorr:
    import treecorr

    def catalog(ra, dec, ellipticities=None):
        kw = {} if ellipticities is None else dict(g1=-ellipticities[:, 0], g2=-ellipticities[:, 1])
        return treecorr.Catalog(ra=ra, dec=dec, ra_units='deg', dec_units='deg', **kw)

    config = dict(min_sep=theta_edges[0], max_sep=theta_edges[-1], nbins=len(theta), sep_units='deg', bin_slop=0.)
    nn = treecorr.NNCorrelation(**config)
    nn.process(catalog(galaxies_ra, galaxies_dec))
    # TreeCorr's auto-correlation counts each pair once
    print(f'\nTreeCorr: galaxy pair counts, max relative difference {np.max(np.abs(2. * nn.npairs / (DD * norm["DD"]) - 1.)):.2e}')
    # Differences in units of the shape noise of each bin: sigma_e / sqrt(pairs) for the shear,
    # sqrt(2) sigma_e^2 / sqrt(distinct pairs) for xi_+ and xi_-
    ng = treecorr.NGCorrelation(**config)
    ng.process(catalog(halos_ra, halos_dec), catalog(sources_ra, sources_dec, ellipticities))
    noise = sigma_e / np.sqrt(ng.npairs)
    print(f'TreeCorr: shear around halos, max difference over noise {np.max(np.abs(ng.xi - shear["halos"][0]) / noise):.2e} (tangential), '
          f'{np.max(np.abs(ng.xi_im - shear["halos"][1]) / noise):.2e} (cross)')
    gg = treecorr.GGCorrelation(**config)
    gg.process(catalog(sources_ra, sources_dec, ellipticities))
    noise = np.sqrt(2.) * sigma_e**2 / np.sqrt(gg.npairs)
    print(f'TreeCorr: max difference over noise {np.max(np.abs(gg.xip - xi_plus) / noise):.2e} (xi_+), {np.max(np.abs(gg.xim - xi_minus) / noise):.2e} (xi_-)')

if args.plot:
    from matplotlib import pyplot as plt

    fig, lax = plt.subplots(1, 3, figsize=(14, 4))
    lax[0].loglog(theta, w, marker='.', linestyle='', label='measured')
    lax[0].loglog(theta, w_theory, color='k', linestyle=':', label='theory')
    lax[0].set_ylabel(r'$w(\theta)$')
    lax[1].semilogx(theta, gamma_t, marker='.', linestyle='', label=r'$\gamma_t$')
    lax[1].semilogx(theta, gamma_x, marker='.', linestyle='', label=r'$\gamma_\times$')
    lax[1].semilogx(theta, gamma_t_theory, color='k', linestyle=':', label='theory')
    lax[2].semilogx(theta, xi_plus, marker='.', linestyle='', label=r'$\xi_+$')
    lax[2].semilogx(theta, xi_minus, marker='.', linestyle='', label=r'$\xi_-$')
    for ax in lax:
        ax.set_xlabel(r'$\theta$ [deg]')
        ax.legend()
    fig.savefig(args.plot, bbox_inches='tight')
    print(f'Figure saved to {args.plot}')
