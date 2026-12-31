"""
Faster counts at large separations, with groups of particles.

The window function of a survey is made of the counts of its randoms, pairs for the power spectrum and
triplets for the bispectrum, up to the size of the survey: nearly all of them are at large separations, where
the exact position of each particle hardly matters. With ``gattrs=GroupAttrs(fraction=0.2)``, the counts are those
of groups of particles, in cells of side at most 0.2 times the lower edge of each separation bin. The smallest
separations are still counted with the particles themselves, and the cells stop growing at the largest ones, for each catalog to have
at least ``min_size`` groups, 10000 by default.

A group has the total weight of its particles, at the position of one of them, drawn in proportion to its
weight. The counts are therefore exact in expectation, whatever the bins, and differ from the exact ones by a noise
that decreases with ``fraction``, and with the number of groups in the survey. The scatter of the counts between
seeds, ``GroupAttrs(fraction=0.2, seed=1)``, measures it without the exact counts. This noise is too large for the correlation function
of the data, a small difference of counts: there, count the particles.

This script counts the randoms of the toy survey of mocks.py, first exactly, then with groups, and compares the time and the counts:

- pairs, multipoles with respect to the first particle, from 10 to 400 Mpc/h;
- triplets, multipoles of each leg with respect to the first particle, from 20 to 400 Mpc/h.

``count3close`` and the counts of ``cucount.jax`` and ``cucount.types`` take ``gattrs`` too. For shear, whose bins are
often narrower, start from ``fraction=0.05``.

Run it with::

    python examples/grouping.py [--backend cpu|cuda] [--plot grouping.png]
"""
import argparse
import time

import numpy as np

from cucount.numpy import BinAttrs, GroupAttrs, Particles, count2, count3

from mocks import survey_catalogs


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--backend', choices=['cpu', 'cuda'], default=None, help='default: cuda if a GPU is visible, else cpu')
parser.add_argument('--plot', default=None, help='file to save the figure to')
args = parser.parse_args()

_, positions = survey_catalogs(radius=10.)
rng = np.random.default_rng(42)
randoms = Particles(positions, rng.uniform(0.5, 1.5, len(positions)))

# The counts do the grouping by themselves. Particles.group shows what it is made of, in cells of 40 Mpc/h:
groups = randoms.group(s=40.)
print(f'{randoms.size:d} randoms, of total weight {randoms.get("individual_weight")[0].sum():.1f}; '
      f'{groups.size:d} groups in cells of 40 Mpc/h, of total weight {groups.get("individual_weight")[0].sum():.1f}')

ells = [0, 2, 4]
s_edges = {'pairs': np.linspace(10., 400., 40), 'triplets': np.linspace(20., 400., 20)}
battrs = {name: BinAttrs(s=edges, pole=(np.array(ells), 'firstpoint')) for name, edges in s_edges.items()}
# Multipoles are the last axis of the counts; for the triplets, every combination that the two legs allow, (0, 0) first
functions = {'pairs': lambda **kwargs: count2(randoms, randoms, battrs=battrs['pairs'], **kwargs)['weight'],
             'triplets': lambda **kwargs: count3(randoms, randoms, randoms, battrs12=battrs['triplets'], battrs13=battrs['triplets'], **kwargs)['weight']}
nseeds = 4

# A first call, on few particles, for the times not to include the start of the backend
count2(randoms[:1000], randoms[:1000], battrs=battrs['pairs'], backend=args.backend)

counts, errors = {}, {}
for name, function in functions.items():
    print(f'\n{name}\n{"fraction":>9} {"time [s]":>9} {"rms error of the monopole":>26} {"same, from the seeds":>21} {"other multipoles":>17}')
    for fraction in [None, 0.4, 0.2]:
        t0 = time.time()
        counts[name, fraction] = function(gattrs=None if fraction is None else GroupAttrs(fraction=fraction), backend=args.backend)
        elapsed = time.time() - t0
        if fraction is None:
            print(f'{"None":>9} {elapsed:9.2f} {"exact":>26}')
            continue
        # Relative to the monopole of the same separations
        exact = counts[name, None]
        errors[name, fraction] = error = (counts[name, fraction] - exact) / exact[..., :1]
        rms = [np.sqrt(np.mean(error[..., columns]**2)) for columns in [slice(0, 1), slice(1, None)]]
        monopoles = np.array([function(gattrs=GroupAttrs(fraction=fraction, seed=seed), backend=args.backend)[..., 0] for seed in range(1, 1 + nseeds)])
        scatter = np.sqrt(np.mean(np.var(monopoles, axis=0, ddof=1) / np.mean(monopoles, axis=0)**2))
        print(f'{fraction:9.1f} {elapsed:9.2f} {rms[0]:26.1e} {scatter:21.1e} {rms[1]:17.1e}')

if args.plot:
    from matplotlib import pyplot as plt

    fig, lax = plt.subplots(1, 2, figsize=(10, 4))
    s = (s_edges['pairs'][:-1] + s_edges['pairs'][1:]) / 2.
    for ill, ell in enumerate(ells):
        lax[0].plot(s, counts['pairs', None][:, ill] / counts['pairs', None][:, 0], color=f'C{ill:d}', label=rf'$\ell = {ell:d}$')
        lax[0].plot(s, counts['pairs', 0.2][:, ill] / counts['pairs', None][:, 0], color=f'C{ill:d}', linestyle='', marker='.')
    lax[0].set_ylabel(r'$RR_\ell(s) / RR_0(s)$')
    lax[0].set_title('lines: exact, points: fraction = 0.2')
    for fraction, color in zip([0.4, 0.2], ['C1', 'C0']):
        lax[1].plot(s, errors['pairs', fraction][:, 0], color=color, label=f'fraction = {fraction}')
    lax[1].axhline(0., color='k', linestyle=':')
    lax[1].set_ylabel(r'relative error of $RR_0(s)$')
    for ax in lax:
        ax.set_xlabel(r'$s$ [$\mathrm{Mpc}/h$]')
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.plot, bbox_inches='tight')
    print(f'Figure saved to {args.plot}')
