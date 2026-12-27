"""
Three-point correlation function multipoles of a periodic box, compared with the analytic value.

For each primary particle 1, :func:`count3` bins the secondaries 2 in the separation s12 and
the secondaries 3 in s13, and expands the dependence on the directions of the two separations
in spherical harmonics with respect to the line of sight (``BinAttrs(s=..., pole=(ells, los))``).
This gives the coefficients zeta_{ell1 ell2}^m(s1, s2) of the Slepian-Eisenstein basis, for
ell1 in the multipoles of the (1, 2) leg, ell2 in those of the (1, 3) leg and 0 <= m <= min(ell1, ell2),
at a cost linear in the number of triplets' primaries rather than in the number of triplets.

The Landy-Szalay estimator combines the triplet counts of data (D) and randoms (R),
DDD - DDR - DRD - RDD + DRR + RDR + RRD - RRR, over RRR; in a periodic box RRR is analytic.

An isotropic three-point function, zeta(s1, s2, mu12) = sum_ell zeta_ell(s1, s2) L_ell(mu12),
with mu12 the cosine of the angle between the two separations, has zeta_{ell1 ell2}^m = 0 for ell1 != ell2,
and the sum over m of zeta_{ell ell}^m is zeta_ell. The catalogue is a Thomas process (see mocks.py),
whose zeta_ell is known; the measured zeta_ell scatter around it by a few percent at these scales,
the sample variance of this volume (try other seeds in mocks.py). The diagonal bins s1 = s2 include
the degenerate triplets in which particles 2 and 3 are the same, which the factorized count keeps:
the comparison is off the diagonal.

Last, :func:`count3close` counts the triplets one by one, which lets it bin the third side s23 too
(``battrs23``) and select on it; summed over s23, these counts are those of :func:`count3`.

Run it with::

    python examples/three_point.py [--backend cpu|cuda] [--plot three_point.png]
"""
import argparse
import time

import numpy as np
import lsstypes as types

from cucount import numpy as cucount_numpy
from cucount.numpy import BinAttrs, MeshAttrs, Particles
from cucount.types import count3, count3_analytic

from mocks import thomas_process, thomas_zeta_poles, uniform_box


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--backend', choices=['cpu', 'cuda'], default=None, help='default: cuda if a GPU is visible, else cpu')
parser.add_argument('--plot', default=None, help='file to save the figure to')
args = parser.parse_args()

boxsize, density_parents, sigma = 1000., 4e-5, 8.
data = Particles(thomas_process(boxsize=boxsize, density_parents=density_parents, sigma=sigma))
randoms = Particles(uniform_box(2 * data.size, boxsize=boxsize))
print(f'{data.size:d} data and {randoms.size:d} randoms in a periodic box of side {boxsize:.0f} Mpc/h')

# Multipoles up to ell = 4 on both legs, with respect to the line of sight z
ellmax = 4
s_edges = np.linspace(5., 45., 9)
battrs = BinAttrs(s=s_edges, pole=(list(range(ellmax + 1)), 'z'))
mattrs = MeshAttrs(data, boxsize=boxsize, boxcenter=0., battrs=battrs, periodic=True)
kwargs = dict(battrs12=battrs, battrs13=battrs, mattrs1=mattrs, mattrs2=mattrs, mattrs3=mattrs, backend=args.backend)

counts = {}
for name in ['DDD', 'DDR', 'DRD', 'RDD', 'DRR', 'RDR', 'RRD']:
    t0 = time.time()
    particles = [{'D': data, 'R': randoms}[letter] for letter in name]
    # The same instance three times is an auto-correlation: pass it once, for cucount.types to normalize
    # the counts by the number of distinct triplets
    if name == 'DDD': particles = particles[:1]
    counts[name] = count3(*particles, **kwargs)['weight']
    print(f'{name} counted in {time.time() - t0:.2f} s')
counts['RRR'] = count3_analytic(battrs12=battrs, battrs13=battrs, mattrs=mattrs)
correlation = types.Count3Correlation(estimator='landyszalay', **counts)
poles = correlation.project()

ells = list(range(ellmax + 1))
zeta = np.array([sum(poles.get((ell, ell, m)).value() for m in range(ell + 1)) for ell in ells])
zeta_theory = thomas_zeta_poles(ells, s_edges, density_parents=density_parents, sigma=sigma)
# The coefficients with ell1 != ell2 vanish up to noise; off the diagonal s1 = s2
s = (s_edges[:-1] + s_edges[1:]) / 2.
mask = ~np.eye(len(s), dtype='?')
largest = np.max([np.abs(poles.get(label).value()[mask]) for label in poles.ells if label[0] != label[1]])
print(f'\nlargest |zeta_{{ell1 ell2}}^m| with ell1 != ell2: {largest:.4f}, for zeta_0 up to {np.max(zeta[0][mask]):.4f}')

off_diagonal = [(0, 1), (1, 2), (1, 3), (2, 4), (3, 5)]
print(f'{"s1":>5} {"s2":>5} ' + ' '.join(f'{f"zeta_{ell:d}":>9} {"theory":>9}' for ell in ells))
for index1, index2 in off_diagonal:
    print(f'{s[index1]:5.1f} {s[index2]:5.1f} '
          + ' '.join(f'{zeta[ill, index1, index2]:9.4f} {zeta_theory[ill, index1, index2]:9.4f}' for ill in range(len(ells))))

# count3close bins the third side too; without multipoles, and summed over s23, it gives count3.
# These are raw counts of the cucount.numpy functions, on a non-periodic mesh (their default).
t0 = time.time()
battrs = BinAttrs(s=np.linspace(5., 20., 4))
close = cucount_numpy.count3close(data, data, data, battrs12=battrs, battrs13=battrs, battrs23=BinAttrs(s=np.linspace(0., 40., 9)),
                                  backend=args.backend)['weight']
factorized = cucount_numpy.count3(data, data, data, battrs12=battrs, battrs13=battrs, backend=args.backend)['weight']
print(f'\ncount3close (s12, s13, s23) of shape {close.shape} in {time.time() - t0:.2f} s, with count3: '
      f'summed over s23, max relative difference {np.max(np.abs(close.sum(axis=-1) / factorized - 1.)):.2e}')

if args.plot:
    from matplotlib import pyplot as plt

    fig, lax = plt.subplots(1, len(ells), figsize=(3.5 * len(ells), 3.5), sharey=False)
    for ill, ell in enumerate(ells):
        for index1, color in zip([1, 3], ['C0', 'C1']):
            mask = np.arange(len(s)) != index1
            lax[ill].plot(s[mask], zeta[ill, index1, mask], color=color, marker='.', linestyle='', label=rf'$s_1 = {s[index1]:.1f}$')
            lax[ill].plot(s, zeta_theory[ill, index1], color=color, linestyle=':')
        lax[ill].set_title(rf'$\ell = {ell:d}$')
        lax[ill].set_xlabel(r'$s_2$ [$\mathrm{Mpc}/h$]')
    lax[0].set_ylabel(r'$\zeta_\ell(s_1, s_2)$')
    lax[0].legend()
    fig.savefig(args.plot, bbox_inches='tight')
    print(f'Figure saved to {args.plot}')
