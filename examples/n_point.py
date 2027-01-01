"""
N-point correlation function of a survey, for n = 4 to 6, corrected for its shape, and its connected part, compared with the analytic value.

Data and randoms fill a cap of the sky between two comoving distances (see mocks.py). :func:`countn` counts the
n-tuplets of a single field, the data and the randoms with negative weights, around each of its particles: n - 1
separations s1 < s2 < ..., and the isotropic functions of their directions, labelled by multipoles, (ell1, ell2, ell3) for n = 4.
Three steps lead to the connected correlation function:

- the survey mixes these functions: lsstypes inverts this mixing, computed from the multipoles of the n-tuplets of the randoms.
  Those are counted up to larger multipoles than the field, and only the multipoles of the field below the largest ones are kept;
- the n-point function contains products of lower-order ones. For n = 4, these are products of two 2-point functions, which even a Gaussian
  field has: of point 1 and another one, xi(s1), and of the two others, xi(|s3 - s2|). For n = 5, a 2-point function multiplies a 3-point one.
  The group of points that contains point 1 is counted as usual, and the others around the randoms: triplets of a random and two particles
  of the field (RFF) for xi(|s3 - s2|). All are multipoles with respect to the line of sight, as their product remains after averaging over it;
- the difference is the connected part.

The catalogue is a Thomas process (see mocks.py), whose connected correlation functions are known. The measured one scatters around it
by the sample variance of this volume. The particles 2 to n are in different separation bins.

Run it with::

    python examples/n_point.py [--n 4] [--backend cpu|cuda] [--plot n_point.png]
"""
import argparse
import time

import numpy as np
import lsstypes as types
from lsstypes.types import compute_disconnectedn

from cucount.numpy import BinAttrs, Particles, countn_bins, countn_ells
from cucount.types import compute_normn, count2, countn

from mocks import survey_catalogs, thomas_zetan_poles


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--n', type=int, choices=[4, 5, 6], default=4, help='number of points')
parser.add_argument('--backend', choices=['cpu', 'cuda'], default=None, help='default: cuda if a GPU is visible, else cpu')
parser.add_argument('--seed', type=int, default=42, help='seed of the catalogues')
parser.add_argument('--plot', default=None, help='file to save the figure to')
args = parser.parse_args()
n = args.n

density_parents, sigma = 4e-5, 8.
data_positions, randoms_positions = survey_catalogs(radius=20., density_parents=density_parents, sigma=sigma, seed=args.seed)
data, randoms = Particles(data_positions), Particles(randoms_positions)
# The data minus the randoms, of zero total weight
field = Particles.concatenate([data.clone(weights=np.ones(data.size)), randoms.clone(weights=np.full(randoms.size, -data.size / randoms.size))])
print(f'{data.size:d} data and {randoms.size:d} randoms')

s_edges = np.linspace(5., 35., 7)
battrs = BinAttrs(s=s_edges)
# One more multipole than those of interest for the field, and twice as many for the randoms
ellmax = {4: 3, 5: 3, 6: 2}[n]
ells = countn_ells(n, ellmax - 1)
counts = {}


def run(name, count, *particles, **kwargs):
    if name not in counts:
        t0 = time.time()
        counts[name] = count(*particles, backend=args.backend, **kwargs)['weight']
        print(f'{name} counted in {time.time() - t0:.2f} s')
    return counts[name]


def correlate(n, center='F', poles=None, ells=None):
    """Correlation function of n - 1 points of the field around those of the field (center 'F') or of the randoms ('R'), corrected for the shape of the survey."""
    los = None if poles is None else 'firstpoint'
    # The field is normalized as the data
    particles, norm = {'F': ([field], compute_normn(data, n=n)), 'R': ([randoms, field], compute_normn(randoms, data, n=n))}[center]
    name = center + 'F' * (n - 1)
    field_counts = run(name, countn, *particles, n=n, battrs=battrs, ells=dict(ellmax=ellmax, poles=poles), los=los, norm=norm)
    poles = None if poles is None else list(range(0, 2 * max(poles) + 1, 2))
    random_counts = run('R' * n, countn, randoms, n=n, battrs=battrs, ells=dict(ellmax=2 * ellmax, poles=poles), los=los)
    return types.CountNCorrelation(**{name: field_counts, 'R' * n: random_counts}).project(ells=ells)


zeta = correlate(n, ells=ells)
for name, particles in {'DD': (data,), 'DR': (data, randoms), 'RD': (randoms, data), 'RR': (randoms,)}.items():
    run(name, count2, *particles, battrs=BinAttrs(s=s_edges, pole=([0, 2, 4], 'firstpoint')))
xi = types.Count2Correlation(estimator='landyszalay', **{name: counts[name] for name in ['DD', 'DR', 'RD', 'RR']}).project(ells=[0, 2])
# The correlation functions of 2 to n - 2 points, FF, FFF, ... with point 1, and RFF, RFFF, ... without it, as functions of the separations to a random position
correlations = {'FF': xi}
for npoints in range(3, n - 1): correlations['F' * npoints] = correlate(npoints, poles=[0, 2])
for npoints in range(2, n - 1): correlations['R' + 'F' * npoints] = correlate(npoints + 1, center='R', poles=[0, 2])
t0 = time.time()
disconnected = compute_disconnectedn(zeta, **correlations)
print(f'Disconnected part computed in {time.time() - t0:.2f} s')

zeta_values, disconnected_values = [np.array([poles.get(ell).value() for ell in ells]) for poles in [zeta, disconnected]]
connected = zeta_values - disconnected_values
theory = thomas_zetan_poles(n, ells, s_edges, countn_bins(battrs, n), density_parents=density_parents, sigma=sigma)

# The functions with the largest connected part
indices = np.argsort(-np.abs(theory).max(axis=-1), kind='stable')[:6]
s = zeta.get(ells[0]).coords('s')
print(f'\n{"ells":>{3 * len(ells[0])}}' + ''.join(f' {f"s{leg + 1:d}":>5}' for leg in range(n - 1)) + ''.join(f' {name:>9}' for name in ['zeta', 'disconn.', 'connected', 'theory']))
for ill in indices:
    for iset in range(0, len(s), (len(s) + 3) // 4):
        print(str(ells[ill]) + ''.join(f' {separation:5.1f}' for separation in s[iset])
              + ''.join(f' {value[ill, iset]:9.4f}' for value in [zeta_values, disconnected_values, connected, theory]))

if args.plot:
    from matplotlib import pyplot as plt

    fig, lax = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    scale = s.prod(axis=-1) / 10.**(n - 1)
    for ax, ill in zip(lax.flat, indices):
        ax.plot(scale * zeta_values[ill], color='0.6', label='total')
        ax.plot(scale * disconnected_values[ill], color='0.6', linestyle='--', label='disconnected')
        ax.plot(scale * connected[ill], color='C0', marker='.', linestyle='', label='connected')
        ax.plot(scale * theory[ill], color='C0', linestyle=':', label='connected, theory')
        ax.set_title(f'multipoles {ells[ill]}')
    for ax in lax[:, 0]: ax.set_ylabel(rf'$s_1 \cdots s_{n - 1:d} \, \zeta$ [$(10 \, \mathrm{{Mpc}}/h)^{n - 1:d}$]')
    for ax in lax[1]: ax.set_xlabel('set of separation bins')
    lax[0, 0].legend()
    fig.tight_layout()
    fig.savefig(args.plot, bbox_inches='tight')
    print(f'Figure saved to {args.plot}')
