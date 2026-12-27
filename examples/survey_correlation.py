"""
Landy-Szalay correlation function multipoles of a survey, with jackknife errors.

Data and randoms fill a cap of the sky between two comoving distances (see mocks.py).
The pair counts DD, DR, RD and RR, each normalized by its sum of weights, give the
Landy-Szalay estimator

    xi(s, mu) = (DD - DR - RD + RR) / RR,

with mu measured from the direction of the pair midpoint, the line of sight of galaxy
surveys. lsstypes forms the estimator and projects it onto multipoles.

For the errors, the sky is cut into patches of equal area and every particle carries
the label of its patch (``Particles(..., splits=labels)``). Given ``SplitAttrs``, one
count returns the pairs between each patch and the others; lsstypes then forms the
jackknife realizations, each leaving one patch out, and their covariance.

Run it with::

    python examples/survey_correlation.py [--backend cpu|cuda] [--plot survey_correlation.png]
"""
import argparse
import time

import numpy as np
import lsstypes as types

from cucount.numpy import BinAttrs, Particles, SplitAttrs
from cucount.types import count2

from mocks import cartesian_to_sky, sky_patches, survey_catalogs, thomas_xi


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--backend', choices=['cpu', 'cuda'], default=None, help='default: cuda if a GPU is visible, else cpu')
parser.add_argument('--plot', default=None, help='file to save the figure to')
args = parser.parse_args()

density_parents, sigma = 4e-5, 8.
data_positions, randoms_positions = survey_catalogs(radius=20., density_parents=density_parents, sigma=sigma)

# Jackknife patches: 6 x 6 in right ascension and declination, with as many randoms each
nsplits = 36
data_ra, data_dec, _ = cartesian_to_sky(data_positions)
randoms_ra, randoms_dec, _ = cartesian_to_sky(randoms_positions)
data = Particles(data_positions, splits=sky_patches(data_ra, data_dec, randoms_ra, randoms_dec, nra=6, ndec=6))
randoms = Particles(randoms_positions, splits=sky_patches(randoms_ra, randoms_dec, randoms_ra, randoms_dec, nra=6, ndec=6))
print(f'{data.size:d} data and {randoms.size:d} randoms, in {nsplits:d} jackknife patches')

s_edges = np.linspace(0., 80., 41)
battrs = BinAttrs(s=s_edges, mu=(np.linspace(-1., 1., 101), 'midpoint'))
kwargs = dict(battrs=battrs, spattrs=SplitAttrs(mode='jackknife', nsplits=nsplits), backend=args.backend)

counts = {}
for name, particles in {'DD': (data,), 'DR': (data, randoms), 'RD': (randoms, data), 'RR': (randoms,)}.items():
    t0 = time.time()
    # One Particles instance for an auto-correlation, two for a cross-correlation
    counts[name] = count2(*particles, **kwargs)['weight']
    print(f'{name} counted in {time.time() - t0:.2f} s')

ells = [0, 2, 4]
correlation = types.Count2JackknifeCorrelation(estimator='landyszalay', **counts)
# With kw_covariance, project also returns the jackknife covariance of the multipoles
poles, covariance = correlation.project(ells=ells, kw_covariance={})
std = covariance.std().reshape(len(ells), -1)

s = poles.get(ells=0).coords('s')
xi_theory = thomas_xi(s_edges, density_parents=density_parents, sigma=sigma)
print(f'\n{"s":>6} {"xi0":>9} {"theory":>9} {"pull":>6} {"xi2":>9} {"pull":>6} {"xi4":>9} {"pull":>6}')
for index in range(1, len(s), 4):
    xi = [poles.get(ells=ell).value()[index] for ell in ells]
    pulls = [(xi[0] - xi_theory[index]) / std[0, index], xi[1] / std[1, index], xi[2] / std[2, index]]
    print(f'{s[index]:6.1f} {xi[0]:9.4f} {xi_theory[index]:9.4f} {pulls[0]:6.2f} {xi[1]:9.4f} {pulls[1]:6.2f} {xi[2]:9.4f} {pulls[2]:6.2f}')

if args.plot:
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    for ill, ell in enumerate(ells):
        ax.errorbar(s, s**2 * poles.get(ells=ell).value(), s**2 * std[ill], color=f'C{ill:d}', linestyle='', marker='.',
                    label=rf'$\ell = {ell:d}$')
    ax.plot(s, s**2 * xi_theory, color='k', linestyle=':', label='theory')
    ax.set_xlabel(r'$s$ [$\mathrm{Mpc}/h$]')
    ax.set_ylabel(r'$s^2 \xi_\ell(s)$ [$(\mathrm{Mpc}/h)^2$]')
    ax.legend()
    fig.savefig(args.plot, bbox_inches='tight')
    print(f'Figure saved to {args.plot}')
