"""
Pairwise-inverse-probability (PIP) and angular upweighting of an incomplete sample.

The parent sample is the toy survey of mocks.py. A toy fibre assignment observes only
part of it: two objects closer than ``theta_collision`` on the sky collide, and of two
colliding objects only the one of higher (random) priority is observed in a pass. The
northern half of the cap (declination > 0) gets a second pass over the objects not yet
observed, so there colliding pairs can be observed both; in the southern half they never are.

The assignment is run 1 + 64 times with different priorities: the first run is the data,
the 64 others give each observed object a 64-bit integer, bit r set if run r observes it.
Then (with the data run counted, as BitwiseWeight's default noffset=1 does)

- each observed object gets the inverse of its probability of being observed (IIP),
  65 / (1 + its number of bits set), used for the pairs with randoms;
- each pair of observed objects gets the inverse of the probability of observing both (PIP),
  65 / (1 + the number of bits set in both), computed on the fly by cucount from the integers;
- pairs that are never observed both (here, colliding pairs in the south) are made up for by
  angular upweights: the ratio, in bins of angle theta, of the parent pair counts to the PIP-weighted
  pair counts of the observed objects. In a survey, the parent is the target sample, whose angular
  positions are all known.

The projected correlation function w_p(r_p) of the parent sample is compared with that of the
observed objects, without weights, with PIP weights, and with PIP and angular weights. Below the
collision scale (about 1.3 Mpc/h at these distances), only the northern half carries the pairs, so
there the corrected w_p is noisier than the parent's, by about 10 at r_p = 0.6 Mpc/h.

Run it with::

    python examples/pip_weights.py [--backend cpu|cuda] [--plot pip_weights.png]
"""
import argparse
import time

import numpy as np
import lsstypes as types
from scipy import spatial

from cucount.numpy import BinAttrs, Particles, WeightAttrs, count2
from cucount import types as cucount_types

from mocks import cartesian_to_sky, survey_catalogs


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--backend', choices=['cpu', 'cuda'], default=None, help='default: cuda if a GPU is visible, else cpu')
parser.add_argument('--plot', default=None, help='file to save the figure to')
args = parser.parse_args()

parent_positions, randoms_positions = survey_catalogs(radius=20.)
size = len(parent_positions)
ra, dec, _ = cartesian_to_sky(parent_positions)

# All colliding pairs (i, j), from the angle between the directions
theta_collision = 0.05  # degrees
directions = parent_positions / np.linalg.norm(parent_positions, axis=-1)[:, None]
pairs = spatial.cKDTree(directions).query_pairs(r=2. * np.sin(np.radians(theta_collision) / 2.), output_type='ndarray')
index1, index2 = pairs.T
print(f'{size:d} parent objects, {len(pairs):d} colliding pairs')

rng = np.random.default_rng(42)


def assign():
    """Return whether each parent object is observed in one run of the toy fibre assignment."""
    observed = np.zeros(size, dtype='?')
    for eligible in [np.ones(size, dtype='?'), dec > 0.]:
        candidates = eligible & ~observed
        priority = rng.uniform(size=size)
        # Of two colliding candidates, the one of lower priority loses
        conflict = candidates[index1] & candidates[index2]
        first_loses = conflict & (priority[index1] < priority[index2])
        loses = np.zeros(size, dtype='?')
        loses[index1[first_loses]] = True
        loses[index2[conflict & ~first_loses]] = True
        observed |= candidates & ~loses
    return observed


observed = assign()
bitweights = np.zeros(size, dtype='u8')
for irun in range(64):
    bitweights |= assign().astype('u8') << np.uint64(irun)
print(f'{observed.sum():d} observed objects ({observed.mean():.1%}, {observed[dec > 0.].mean():.1%} in the north)')

# Integer weights are bitwise weights; WeightAttrs(bitwise=...) turns them into PIP weights
data = Particles(parent_positions[observed], weights=bitweights[observed])
bitwise = dict(weights=data.get('bitwise_weight'))
# The IIP weights are those of the objects on their own
data_iip = Particles(parent_positions[observed], weights=WeightAttrs(bitwise=bitwise)(data))
unweighted = Particles(parent_positions[observed])
parent = Particles(parent_positions)
randoms = Particles(randoms_positions)

# Angular upweights: parent over PIP-weighted pair counts, as a function of the angle (degrees)
t0 = time.time()
theta_edges = np.geomspace(0.002, 0.5, 25)
battrs = BinAttrs(theta=theta_edges)
parent_counts = count2(parent, parent, battrs=battrs, backend=args.backend)['weight']
pip_counts = count2(data, data, battrs=battrs, wattrs=WeightAttrs(bitwise=bitwise), backend=args.backend)['weight']
angular_weight = np.where(pip_counts > 0., parent_counts / np.where(pip_counts > 0., pip_counts, 1.), 1.)
print(f'Angular upweights in {time.time() - t0:.2f} s')
print(f'{"theta":>8} {"weight":>7}')
for index in range(0, len(theta_edges) - 1, 4):
    print(f'{np.sqrt(theta_edges[index] * theta_edges[index + 1]):8.4f} {angular_weight[index]:7.3f}')

# w_p(r_p) with the Landy-Szalay estimator; cucount.types normalizes each count by its sum of weights
t0 = time.time()
battrs = BinAttrs(rp=(np.geomspace(0.5, 30., 13), 'midpoint'), pi=(np.linspace(-40., 40., 41), 'midpoint'))
kwargs = dict(battrs=battrs, backend=args.backend)
RR = cucount_types.count2(randoms, **kwargs)['weight']
variants = {'parent': (parent, parent, WeightAttrs()),
            'observed': (unweighted, unweighted, WeightAttrs()),
            'PIP': (data, data_iip, WeightAttrs(bitwise=bitwise)),
            'PIP + angular': (data, data_iip, WeightAttrs(bitwise=bitwise, angular=dict(edges=theta_edges, weight=angular_weight)))}
wp = {}
for name, (data_pairs, data_randoms, wattrs) in variants.items():
    DD = cucount_types.count2(data_pairs, wattrs=wattrs, **kwargs)['weight']
    DR = cucount_types.count2(data_randoms, randoms, **kwargs)['weight']
    RD = cucount_types.count2(randoms, data_randoms, **kwargs)['weight']
    wp[name] = types.Count2Correlation(estimator='landyszalay', DD=DD, DR=DR, RD=RD, RR=RR).project(mode='wp')
print(f'w_p(r_p) of the {len(variants):d} variants in {time.time() - t0:.2f} s')

rp = wp['parent'].coords('rp')
print(f'\n{"rp":>6} ' + ' '.join(f'{name:>14}' for name in wp))
for index in range(len(rp)):
    print(f'{rp[index]:6.2f} ' + ' '.join(f'{wp[name].value()[index]:14.2f}' for name in wp))

if args.plot:
    from matplotlib import pyplot as plt

    fig, lax = plt.subplots(2, 1, figsize=(5, 6), sharex=True, gridspec_kw=dict(height_ratios=(2, 1)))
    for name in wp:
        lax[0].semilogx(rp, wp[name].value(), label=name)
        lax[1].semilogx(rp, wp[name].value() / wp['parent'].value() - 1., label=name)
    lax[0].set_ylabel(r'$w_p(r_p)$ [$\mathrm{Mpc}/h$]')
    lax[1].set_ylabel('relative difference')
    lax[1].set_xlabel(r'$r_p$ [$\mathrm{Mpc}/h$]')
    lax[0].legend()
    fig.savefig(args.plot, bbox_inches='tight')
    print(f'Figure saved to {args.plot}')
