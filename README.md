# cucount: pair, triplet and N-point counts

**cucount** counts pairs, triplets and n-tuplets of particles as a function of their separations, on GPUs (CUDA) and on CPUs,
from NumPy or JAX arrays. These counts give the correlation functions of galaxy surveys and simulations, and the window functions of surveys.

| Function | Counts | As a function of |
|---|---|---|
| [`count2`](#pair-counts) | pairs, of positions and of spins (shear) | any of s, mu, rp, pi, theta, multipoles |
| [`count3`](#triplet-counts) | triplets, in the time of pair counts | the separations of particles 2 and 3 to particle 1, multipoles of their directions |
| [`count3close`](#triplet-counts) | triplets, one by one, for close particles | the same, and the separation of particles 2 and 3 |
| [`countn`](#n-point-counts) | n-tuplets for n = 3 to 6, in the time of pair counts | the separations of the other particles to particle 1, multipoles of their directions |

`cucount.numpy` and `cucount.jax` return these counts as arrays. `cucount.types` normalizes them, and returns
[lsstypes](https://github.com/adematti/lsstypes) objects that give the [correlation functions](#correlation-functions).

**Contents:** [Installation](#installation) · [Quick start](#quick-start) · [Inputs](#inputs) · [Pair counts](#pair-counts) ·
[Triplet counts](#triplet-counts) · [N-point counts](#n-point-counts) · [Correlation functions](#correlation-functions) ·
[Splits](#splits) · [Grouping](#grouping) · [Backends](#backends) · [JAX](#jax) · [Examples and notebooks](#examples-and-notebooks) ·
[Development](#development)

## Installation

```bash
pip install git+https://github.com/adematti/cucount.git
```

This builds the CUDA and CPU backends, and the JAX interface. Without the CUDA compiler, build the CPU backend only:

```bash
pip install git+https://github.com/adematti/cucount.git -C cmake.define.CUCOUNT_BUILD_CUDA=OFF
```

`cucount.types` needs lsstypes: `pip install git+https://github.com/adematti/lsstypes.git`.

## Quick start

The two-point correlation function of particles in a periodic box, and its multipoles:

```python
import numpy as np
import lsstypes as types
from cucount.numpy import BinAttrs, MeshAttrs, Particles
from cucount.types import count2, count2_analytic

boxsize = 1000.
positions = np.random.default_rng(42).uniform(0., boxsize, (50000, 3))  # or your own, of shape (N, 3)
data = Particles(positions)

# Separation s, and cosine mu of its angle with the line of sight z
battrs = BinAttrs(s=np.linspace(0., 100., 21), mu=(np.linspace(-1., 1., 101), 'z'))
mattrs = MeshAttrs(data, boxsize=boxsize, battrs=battrs, periodic=True)

DD = count2(data, battrs=battrs, mattrs=mattrs)['weight']
RR = count2_analytic(battrs=battrs, mattrs=mattrs)
correlation = types.Count2Correlation(estimator='natural', DD=DD, RR=RR)
poles = correlation.project(ells=[0, 2, 4])
poles.get(0).coords('s'), poles.get(0).value()  # separations and monopole
```

The next sections describe the inputs, then each of the counts, then the correlation functions of boxes and surveys.
Their code can be run from top to bottom.

## Inputs

All the counts take the same objects: particles, bins, and optional weights, selections and meshes.

### Particles

`Particles` holds the positions of a catalog, and optionally weights, spin values and labels:

```python
import numpy as np
from cucount.numpy import Particles

rng = np.random.default_rng(42)
size = 20000
positions = rng.uniform(0., 300., (size, 3)) + [1000., 0., 0.]
weights = rng.uniform(0.5, 1.5, size)
ra, dec = rng.uniform(0., 10., size), rng.uniform(-5., 5., size)
ellipticities = rng.normal(0., 0.3, (size, 2))

particles = Particles(positions, weights)                                                # cartesian positions, of shape (N, 3)
sky = Particles([ra, dec], weights, positions_type='rd')                                 # on the sky, in degrees
sources = Particles([ra, dec], weights, spin_values=ellipticities, positions_type='rd')  # with a spin, such as the shear
```

- **Positions.** `positions_type` is `'pos'` by default, for an array of shape (N, 3). It can be `'xyz'` for a list of three arrays, `'rdd'` for
  right ascension, declination (degrees) and distance, or `'rd'` for the first two.
- **Weights.** Floating-point arrays multiply each other. Integer arrays are bitwise weights, see [fibre assignment](#fibre-assignment).
- **Labels.** `splits` gives an integer to each particle, for jackknife errors or counts per label, see [splits](#splits).

### Bins

`BinAttrs` takes one argument for each axis of the counts, which can be combined. Edges are an array, or `(min, max, step)`.

| Axis | Meaning | Example |
|---|---|---|
| `s` | separation | `s=np.linspace(0., 200., 41)` |
| `mu` | cosine of the angle between the separation and the line of sight | `mu=(np.linspace(-1., 1., 101), 'midpoint')` |
| `rp`, `pi` | separations transverse and parallel to the line of sight | `rp=(np.geomspace(0.1, 30., 21), 'midpoint')` |
| `theta` | angle on the sky, in degrees | `theta=np.geomspace(0.01, 1., 21)` |
| `pole` | Legendre multipoles with respect to the line of sight | `pole=([0, 2, 4], 'firstpoint')` |
| `k` | wavenumbers: with `pole`, the pairs are summed with the spherical Bessel function of each multipole, up to 4, as in a power spectrum | `k=np.linspace(0.01, 0.2, 20)` |

The line of sight is the direction of the middle of the pair (`'midpoint'`), of its first (`'firstpoint'`) or second particle (`'endpoint'`),
or an axis of the box (`'x'`, `'y'`, `'z'`).

### Selections

`SelectionAttrs` keeps the pairs in a range of separation or angle, for example to study close pairs on the sky:

```python
from cucount.numpy import SelectionAttrs

sattrs = SelectionAttrs(theta=(0., 0.05))  # in degrees
```

### Periodic boxes

`MeshAttrs` describes the mesh that finds the neighbours of each particle. Its resolution only changes the computing time, and by default it is chosen
from the bins. It has to be given for periodic boxes, as in the [quick start](#quick-start): `MeshAttrs(data, boxsize=boxsize, battrs=battrs, periodic=True)`.

## Pair counts

`count2` sums the product of the weights of the pairs in each bin. The two catalogs can be the same one, given twice:

```python
from cucount.numpy import BinAttrs, count2

battrs = BinAttrs(s=np.linspace(0., 100., 21), mu=(np.linspace(-1., 1., 101), 'midpoint'))
counts = count2(particles, particles, battrs=battrs)['weight']
# counts[i, j]: bin i in s, bin j in mu
```

- **Same catalog.** Each pair is counted twice, in its two orders, and the pairs of a particle with itself are counted at s = 0.
  `cucount.types` removes the latter.
- **Multipoles.** `pole` computes the multipoles pair by pair. This is faster than many bins in mu, and has no binning effect.

### Fibre assignment

Bitwise weights, or pairwise inverse probability (PIP) weights, correct for the pairs that the fibre assignment misses, but could have observed.
Each bit tells whether the particle is observed in one realization of the assignment. Angular weights multiply the pairs as a function of their angle
on the sky, in degrees, to account for those that are never observed:

```python
from cucount.numpy import WeightAttrs

bitwise_weights = rng.integers(0, 2**63, size, dtype='u8')  # 64 realizations
observed = Particles(positions, [weights, bitwise_weights])

theta = np.linspace(0., 0.1, 101)
wattrs = WeightAttrs(bitwise=dict(weights=observed.get('bitwise_weight')),
                     angular=dict(sep=theta, weight=1. + np.exp(-theta / 0.02)))
counts = count2(observed, observed, battrs=battrs, wattrs=wattrs)['weight']
```

Angular weights are interpolated between the angles `sep`, or constant in bins given by `edges` instead. They are 1 outside. They can be used on their own.

### Shear

`WeightAttrs(spin=...)` gives the spin of each catalog, 0 for positions and 2 for ellipticities, which are projected on the direction of the pair:

```python
battrs_theta = BinAttrs(theta=np.geomspace(0.05, 1., 11))
galaxy_shear = count2(sky, sources, battrs=battrs_theta, wattrs=WeightAttrs(spin=(0, 2)))
shear_shear = count2(sources, sources, battrs=battrs_theta, wattrs=WeightAttrs(spin=(2, 2)))
list(galaxy_shear)  # 'weight_plus' and 'weight_cross', and the pair counts 'weight'
list(shear_shear)   # 'weight_plus_plus', 'weight_plus_cross', 'weight_cross_cross' and 'weight'
```

The plus component is tangential, and the cross one is at 45 degrees. See [examples/angular_shear.py](examples/angular_shear.py) for the sign convention
of the ellipticities.

## Triplet counts

`count3` takes the particles 2 and 3 around each particle 1, in bins of their separations to it, and projects their directions on spherical harmonics.
It sums these around each particle 1 before multiplying them, so that its time is that of pair counts
([Slepian & Eisenstein 2015](https://arxiv.org/abs/1506.02040)):

```python
from cucount.numpy import count3, count3close, poles_to_ells

battrs12 = battrs13 = BinAttrs(s=np.linspace(10., 50., 5), pole=([0, 1, 2], 'firstpoint'))
counts = count3(particles, particles, particles, battrs12=battrs12, battrs13=battrs13)['weight']
# counts[i, j, k]: bins i and j of the separations (1, 2) and (1, 3), multipoles (ell1, ell2, m) = labels[k]
labels = poles_to_ells(battrs12, battrs13)
```

- **Multipoles.** `ell1` and `ell2` are those of the directions of the two separations, and `m` is their common order with respect to the line of sight.
  Each label starts with 1 for the real part, or 1j for the imaginary part. Without `pole`, the directions are averaged over.
- **Third side.** `count3close` counts the triplets one by one. It can bin the separation of particles 2 and 3 (`battrs23`) and select on it (`sattrs23`),
  but its time grows as the number of triplets. Use it for small separations.
- **Selections.** `sattrs12` and `sattrs13` keep the pairs in a range, `veto12` and `veto13` remove them.
- **Same particle twice.** Particles 2 and 3 can be the same one when `battrs12` and `battrs13` have a common bin.

## N-point counts

`countn` generalizes this to n = 3 to 6 points. Around each particle 1, it takes one particle for each of the n - 1 others, called the *legs*, in bins of its
separation to particle 1. The directions of the legs are projected on functions that do not change when they are all rotated
([Cahn & Slepian 2020](https://arxiv.org/abs/2010.14418), [Philcox et al. 2021](https://arxiv.org/abs/2105.08722)):

```python
from cucount.numpy import countn, countn_bins, countn_ells

battrs_s = BinAttrs(s=np.linspace(10., 50., 5))
ells = countn_ells(4, ellmax=2)  # (ell1, ell2, ell3), up to 2
counts = countn(particles, particles, n=4, battrs=battrs_s, ells=ells)['weight']
# counts[i, j]: bins of the three separations countn_bins(battrs_s, 4)[i], function ells[j]
```

- **Functions.** They are labelled by the multipoles of the legs, and for n > 4 by intermediate ones. The first function is 1, so that its counts are those of
  the n-tuplets. `parity='odd'` gives the functions that change sign in a mirror. Their number increases steeply: for `ellmax=5`, there are
  6, 69 and 1406 of even parity for n = 3, 4 and 5.
- **Line of sight.** With `los='firstpoint'`, `'x'`, `'y'` or `'z'`, the functions also depend on the line of sight, whose multipole is the last one
  of the labels: `countn_ells(4, ellmax=2, poles=[0, 2])`.
- **Same particle twice.** The legs of a same catalog are in different bins, so that no particle is counted twice. `gap` sets a minimum distance between
  these bins, hence between the particles.
- **Cross-correlations.** Give n catalogs, one for each point, instead of two.
- **n = 3.** These counts are combinations of those of `count3`, which also takes different bins for the two legs, bins in theta,
  [splits](#splits) and [grouping](#grouping). Prefer `count3` for three-point functions.

## Correlation functions

`cucount.types` has the same functions as `cucount.numpy`, with the same arguments. It divides the counts by the total weight of the pairs, triplets or n-tuplets
of different particles, and returns lsstypes objects, with their bins, that can be saved and combined into correlation functions.
For the counts of a catalog with itself, **give this catalog once**.

| Counts | Random counts of a periodic box | Correlation function (lsstypes) |
|---|---|---|
| `count2` | `count2_analytic` | `Count2Correlation`, `Count2JackknifeCorrelation` |
| `count3`, `count3close` | `count3_analytic` | `Count3Correlation` |
| `countn` | `countn_analytic` | `CountNCorrelation` |

The [quick start](#quick-start) shows a periodic box. A survey needs a random catalog, which fills its volume:

```python
data = Particles(positions, weights)
randoms = Particles(rng.uniform(0., 300., (2 * size, 3)) + [1000., 0., 0.])
```

### Two points

The Landy-Szalay estimator is (DD - DR - RD + RR) / RR:

```python
from cucount.types import count2

DD = count2(data, battrs=battrs)['weight']
DR = count2(data, randoms, battrs=battrs)['weight']
RD = count2(randoms, data, battrs=battrs)['weight']
RR = count2(randoms, battrs=battrs)['weight']
correlation = types.Count2Correlation(estimator='landyszalay', DD=DD, DR=DR, RD=RD, RR=RR)
correlation.write('correlation.h5')  # read with types.read('correlation.h5')
poles = correlation.project(ells=[0, 2, 4])
```

- **Projected correlation function.** With bins in `rp` and `pi`, use `correlation.project(mode='wp')`.
- **Other estimators.** `estimator` can be any formula of the counts, such as `'PP / DD'` for [angular weights](nb/fibre_assignment.ipynb), or
  `'DS / DN - RS / RN'` for the [shear](nb/angular_shear.ipynb).
- **Errors.** `types.cov([poles1, poles2, ...])` gives the covariance of several measurements. Jackknife errors are described [below](#splits).

### Three points

The estimator is (D - R)^3 / RRR, which makes eight counts:

```python
from cucount.types import count3

kwargs = dict(battrs12=battrs12, battrs13=battrs13)
catalogs = {'D': data, 'R': randoms}
counts = {name: count3(*[catalogs[letter] for letter in name], **kwargs)['weight'] for name in ['DDR', 'DRD', 'RDD', 'DRR', 'RDR', 'RRD']}
counts.update(DDD=count3(data, **kwargs)['weight'], RRR=count3(randoms, **kwargs)['weight'])
correlation = types.Count3Correlation(estimator='landyszalay', **counts)
zeta = correlation.project()
zeta.get((1, 1, 0)).value()  # multipoles (ell1, ell2, m), in bins of the two separations
```

The shape of the survey mixes the multipoles. lsstypes corrects for it, with the multipoles of RRR.

### N points

Here the data and the randoms make a single catalog, the field F, where the randoms have negative weights. Two counts are then enough:

```python
from cucount.types import compute_normn, countn

alpha = weights.sum() / randoms.size
field = Particles.concatenate([data, randoms.clone(weights=np.full(randoms.size, -alpha))])

# The total weight of the field is zero, so its counts are normalized by those of the data
FFFF = countn(field, n=4, battrs=battrs_s, ells=dict(ellmax=2), norm=compute_normn(data, n=4))['weight']
RRRR = countn(randoms, n=4, battrs=battrs_s, ells=dict(ellmax=4))['weight']
correlation = types.CountNCorrelation(FFFF=FFFF, RRRR=RRRR)
zeta = correlation.project(ells=countn_ells(4, ellmax=1))
zeta.get((1, 1, 0)).value()  # multipoles (ell1, ell2, ell3), for the sets of bins zeta.get((1, 1, 0)).edges('s')
```

- **Shape of the survey.** As for three points, lsstypes corrects for it. Large multipoles of the randoms mix small ones of the field, so count
  the randoms up to twice the multipoles of the field. The largest multipoles of the field are less accurate, so count one more than needed.
- **Periodic boxes.** `countn_analytic(battrs_s, n=4, ells=dict(ellmax=2), mattrs=mattrs)` replaces `RRRR`. The field still needs randoms.
- **Connected part.** The n-point function contains products of lower-order ones, two 2-point functions for n = 4. `lsstypes.types.compute_disconnectedn`
  computes them for n = 4 to 6, see [examples/n_point.py](examples/n_point.py).

## Splits

`SplitAttrs` returns separate counts according to the labels of the particles, integers in `[0, nsplits)`, in a single call.

**Jackknife errors.** The labels are those of regions of the survey. For each of them, the counts are those of the pairs within the region, and between the region
and the others. lsstypes forms the correlation function without each region, and the covariance:

```python
from cucount.numpy import SplitAttrs

nsplits = 8
regions = [np.ravel_multi_index(((catalog.positions - [1000., 0., 0.]) // 150.).astype(int).T, (2, 2, 2)) for catalog in [data, randoms]]
data_regions, randoms_regions = data.clone(splits=regions[0]), randoms.clone(splits=regions[1])

kwargs = dict(battrs=battrs, spattrs=SplitAttrs(mode='jackknife', nsplits=nsplits))
counts = {name: count2(*catalogs, **kwargs)['weight']
          for name, catalogs in {'DD': [data_regions], 'DR': [data_regions, randoms_regions], 'RD': [randoms_regions, data_regions], 'RR': [randoms_regions]}.items()}
correlation = types.Count2JackknifeCorrelation(estimator='landyszalay', **counts)
poles, covariance = correlation.project(ells=[0, 2, 4], kw_covariance={})
```

**Counts per pair or triplet of labels.** The labels can also be those of a property, such as bins of halo mass. Weights that depend on the label only can then be
changed after the count, for example to vary a halo occupation model:

```python
from cucount.numpy import count2

labels = rng.integers(0, 3, size)
halos = Particles(positions, splits=labels)
counts = count2(halos, halos, battrs=battrs, spattrs=SplitAttrs(mode='matrix', nsplits=3))['weight']
# counts[i, j]: pairs of a particle of label i and a particle of label j
label_weights = np.array([0.5, 1., 2.])
weighted = np.einsum('i,j,ij...->...', label_weights, label_weights, counts)  # the counts with weights label_weights[labels]
```

Jackknife splits are for `count2`. Counts per label are for `count2`, and for `count3` of `cucount.numpy`, with one more axis.

## Grouping

Most pairs are at large separations, where the exact positions hardly matter. With `GroupAttrs`, `count2`, `count3` and `count3close` count groups of particles,
in cells whose side is at most a fraction of the separation:

```python
from cucount.numpy import GroupAttrs, count2

counts = count2(randoms, randoms, battrs=battrs, gattrs=GroupAttrs(fraction=0.2))['weight']
```

- **Error.** The counts are exact on average, with a noise that decreases with `fraction`. The scatter between values of `GroupAttrs(..., seed=...)` measures it.
  For 3.6 million randoms up to 200 Mpc/h, with `fraction=0.2`, the error is 1e-4 of the pair counts, for a time 15 times shorter.
- **When to use it.** It suits window functions, angular weights and, with `fraction=0.05`, shear. It does not suit the clustering of data, which is a small
  difference of counts: the noise can exceed the statistical errors.

See [examples/grouping.py](examples/grouping.py) to measure the time and the error, and [cpu/README.md](cpu/README.md#grouping) for other timings.

## Backends

All the counts run on both backends, with the same results:

```python
from cucount.numpy import count2

counts = count2(particles, particles, battrs=battrs, backend='cpu', tuning={'nthreads': 8})
```

- **Choice.** `backend` is `'cuda'` or `'cpu'`. By default, it is the environment variable `CUCOUNT_BACKEND`, else `'cuda'` if there is a GPU, else `'cpu'`.
- **CUDA.** `tuning={'nthreads': 4}` runs on 4 GPUs of the node.
- **CPU.** `nthreads` is the number of threads, all those available by default. Other options are described in [cpu/README.md](cpu/README.md).
  The code is vectorized, and adapts to the processor when it runs.

## JAX

`cucount.jax` has the same classes and functions, for JAX arrays. Prefer it if your code uses JAX: arrays stay on the GPU, JAX keeps control of its memory,
and the counts can be part of jitted functions. Double precision is required:

```python
import jax
jax.config.update('jax_enable_x64', True)
from jax import numpy as jnp
from cucount import jax as cucount_jax

particles_jax = cucount_jax.Particles(jnp.asarray(positions), jnp.asarray(weights))
counts = cucount_jax.count2(particles_jax, particles_jax, battrs=battrs)['weight']
```

Within a sharding mesh, the first catalog is split between the devices, of one or several nodes:

```python
# With several processes, call jax.distributed.initialize() first
with cucount_jax.create_sharding_mesh():
    # exchange=True distributes the particles of each process over its devices
    particles_jax = cucount_jax.Particles(positions, weights, exchange=True)
    counts = cucount_jax.count2(particles_jax, particles_jax, battrs=battrs)['weight']
```

- **Backend.** It is that of the JAX devices, or `backend=`.
- **CPU.** `XLA_FLAGS=--xla_force_host_platform_device_count=8`, set before JAX starts, makes 8 devices out of the CPU.
  `cucount.jax.set_cpu_nthreads(nthreads)` sets the number of threads of each of them.
- **cucount.types** takes these particles too.

## Examples and notebooks

The notebooks of [nb/](nb/) explain each measurement step by step, on toy catalogs whose correlation functions are known. The scripts of [examples/](examples/)
make the same measurements from the command line.

| Measurement | Notebook | Script |
|---|---|---|
| 2-point function of a box and of a survey, jackknife errors | [two_point.ipynb](nb/two_point.ipynb) | [box_correlation.py](examples/box_correlation.py), [survey_correlation.py](examples/survey_correlation.py) |
| Bitwise and angular weights | [fibre_assignment.ipynb](nb/fibre_assignment.ipynb) | [pip_weights.py](examples/pip_weights.py) |
| Angular clustering and shear | [angular_shear.ipynb](nb/angular_shear.ipynb) | [angular_shear.py](examples/angular_shear.py) |
| 3-point function | [three_point.ipynb](nb/three_point.ipynb) | [three_point.py](examples/three_point.py) |
| 4-point function and its connected part, 5 and 6 points with the script | [n_point.ipynb](nb/n_point.ipynb) | [n_point.py](examples/n_point.py) |
| Grouping: time and error | | [grouping.py](examples/grouping.py) |
| JAX, on one or several devices | | [jax_counts.py](examples/jax_counts.py) |

## Development

- [cuda/](cuda/) and [cpu/](cpu/) hold the two backends, each with its README. `-DCUCOUNT_BUILD_CUDA=OFF` or `-DCUCOUNT_BUILD_CPU=OFF` skips one of them.
- [include/](include/) and [src/](src/) hold what they share: the description of the counts, the checks, and the functions of each pair.
- [cucount/](cucount/) is the Python package, with the `numpy`, `jax` and `types` modules.
- [tests/](tests/) compares the counts to direct sums over the pairs, triplets and n-tuplets, and the backends to each other.

To report a problem or ask for a feature, please open an issue.

Special thanks to **François Lanusse** for valuable advice on the Python-JAX bindings, which use the [JAX FFI](https://docs.jax.dev/en/latest/ffi.html).
