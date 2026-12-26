"""
Two-point correlation function of a periodic box, compared with its analytic value.

The catalogue is a Thomas process (see mocks.py), whose correlation function is known.
In a periodic box the random pair counts are analytic, so no random catalogue is needed:
:func:`cucount.types.count2_analytic` gives them, and the natural estimator
xi = DD / RR - 1 follows. Three binnings are shown:

- (s, mu), with mu the cosine of the angle between the separation and the line of
  sight z, then projected onto Legendre multipoles;
- (s, pole), which accumulates the multipoles directly, pair by pair;
- (rp, pi), separations transverse and parallel to the line of sight, integrated
  over pi into the projected correlation function w_p(r_p).

The Thomas process is isotropic: the quadrupole and hexadecapole are zero up to noise.

Run it with::

    python examples/box_correlation.py [--backend cpu|cuda] [--plot box_correlation.png]
"""
import argparse
import time

import numpy as np
import lsstypes as types
from scipy import special

from cucount.numpy import BinAttrs, MeshAttrs, Particles
from cucount.types import count2, count2_analytic

from mocks import bin_average, thomas_process, thomas_xi


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--backend', choices=['cpu', 'cuda'], default=None, help='default: cuda if a GPU is visible, else cpu')
parser.add_argument('--plot', default=None, help='file to save the figure to')
args = parser.parse_args()

boxsize, density_parents, sigma = 1000., 4e-5, 8.
# Particles takes positions of shape (N, 3); without weights, each particle has weight 1
data = Particles(thomas_process(boxsize=boxsize, density_parents=density_parents, sigma=sigma))
print(f'{data.size:d} particles in a periodic box of side {boxsize:.0f} Mpc/h')

ells = [0, 2, 4]
s_edges, rp_edges, pi_max = np.linspace(0., 60., 31), np.linspace(0., 40., 21), 40.
list_battrs = {'s, mu': BinAttrs(s=s_edges, mu=(np.linspace(-1., 1., 101), 'z')),
               's, pole': BinAttrs(s=s_edges, pole=(ells, 'z')),
               'rp, pi': BinAttrs(rp=(rp_edges, 'z'), pi=(np.linspace(-pi_max, pi_max, 81), 'z'))}

correlations = {}
for name, battrs in list_battrs.items():
    # periodic=True: separations are measured between nearest periodic images
    mattrs = MeshAttrs(data, boxsize=boxsize, boxcenter=0., battrs=battrs, periodic=True)
    t0 = time.time()
    # A single Particles instance makes an auto-correlation: cucount.types removes the self pairs
    # and normalizes the counts by the number of distinct pairs
    DD = count2(data, battrs=battrs, mattrs=mattrs, backend=args.backend)['weight']
    RR = count2_analytic(battrs=battrs, mattrs=mattrs)
    correlations[name] = types.Count2Correlation(estimator='natural', DD=DD, RR=RR)
    print(f'DD({name}) counted in {time.time() - t0:.2f} s')

poles = {name: correlations[name].project(ells=ells) for name in ['s, mu', 's, pole']}
wp = correlations['rp, pi'].project(mode='wp')

s = poles['s, mu'].get(ells=0).coords('s')
xi_theory = thomas_xi(s_edges, density_parents=density_parents, sigma=sigma)
print(f'\n{"s":>6} {"xi0 (s, mu)":>12} {"xi0 (s, pole)":>14} {"xi0 theory":>11} {"xi2 (s, mu)":>12} {"xi4 (s, mu)":>12}')
for index in range(1, len(s), 3):
    values = [poles['s, mu'].get(ells=0).value()[index], poles['s, pole'].get(ells=0).value()[index], xi_theory[index],
              poles['s, mu'].get(ells=2).value()[index], poles['s, mu'].get(ells=4).value()[index]]
    print(f'{s[index]:6.1f} ' + ' '.join(f'{value:{width}.4f}' for value, width in zip(values, [12, 14, 11, 12, 12])))

# w_p(r_p) is the integral of xi over -pi_max < pi < pi_max; uniform pairs weight r_p by r_p in a bin


def wp_function(rp):
    return np.exp(-rp**2 / (4. * sigma**2)) * special.erf(pi_max / (2. * sigma)) / (density_parents * 4. * np.pi * sigma**2)


wp_theory = bin_average(wp_function, rp_edges, power=1)
print(f'\n{"rp":>6} {"wp":>9} {"wp theory":>10}')
for index in range(1, len(wp_theory), 3):
    print(f'{wp.coords("rp")[index]:6.1f} {wp.value()[index]:9.3f} {wp_theory[index]:10.3f}')

if args.plot:
    from matplotlib import pyplot as plt

    fig, lax = plt.subplots(1, 2, figsize=(10, 4))
    for ell in ells:
        for name, linestyle in zip(poles, ['-', '--']):
            pole = poles[name].get(ells=ell)
            lax[0].plot(pole.coords('s'), pole.coords('s')**2 * pole.value(), color=f'C{ell // 2:d}', linestyle=linestyle,
                        label=rf'$\ell = {ell:d}$, ({name})')
    lax[0].plot(s, s**2 * xi_theory, color='k', linestyle=':', label='theory')
    lax[0].set_xlabel(r'$s$ [$\mathrm{Mpc}/h$]')
    lax[0].set_ylabel(r'$s^2 \xi_\ell(s)$ [$(\mathrm{Mpc}/h)^2$]')
    lax[0].legend()
    lax[1].plot(wp.coords('rp'), wp.value(), label='measured')
    lax[1].plot(wp.coords('rp'), wp_theory, color='k', linestyle=':', label='theory')
    lax[1].set_xlabel(r'$r_p$ [$\mathrm{Mpc}/h$]')
    lax[1].set_ylabel(r'$w_p(r_p)$ [$\mathrm{Mpc}/h$]')
    lax[1].legend()
    fig.savefig(args.plot, bbox_inches='tight')
    print(f'Figure saved to {args.plot}')
