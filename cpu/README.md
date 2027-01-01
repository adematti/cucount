# CPU backend

The CPU backend of cucount: `count2`, `count3`, `count3close` and `countn` on the same
attrs and meshes as the CUDA backend, built with
[Google Highway](https://github.com/google/highway) multi-ISA compilation and
runtime dispatch, compile-time binning specialisation, `Float` templating, and
SIMD traversal.

It is additive and deletable: the CUDA build is unchanged when
`-DCUCOUNT_BUILD_CPU=OFF` is passed. Conversely, `-DCUCOUNT_BUILD_CUDA=OFF`
builds this backend (plus the CUDA-free `cucountlib.attrs` extension) without
nvcc, and `cucount.numpy` then serves `backend='cpu'` end to end.

## Build

Standalone (no nvcc needed):

```bash
cmake -S cpu -B build/cpu
cmake --build build/cpu -j
```

Or as part of the root project: `cmake -S . -B build -DCUCOUNT_BUILD_CPU=ON`.

Either way the module lands in a build-tree `cucountlib/` — a namespace
package that merges with an installed one — so the freshly built kernel is
importable without reinstalling:

```bash
PYTHONPATH=build/cpu:$PYTHONPATH python -c "from cucountlib import cpu"
```

One caveat: an *editable* install (`pip install -e .`) plants a
scikit-build-core finder that pins its own built extensions first regardless
of `PYTHONPATH`; run `python -s` (or set `PYTHONNOUSERSITE=1`) to let the
build tree win over a user-site editable install.

## Use

`cucountlib.cpu.count2` mirrors `cucountlib.cuda.count2`: it takes the same
`Particles`, `MeshAttrs`, `BinAttrs`, `WeightAttrs`, ... objects (from any of
the extensions -- pybind's foreign module_local loading casts them across) and
returns the same dict of named, shaped channels. The lowering to the kernel
(bin-policy classification, LOS mapping, packed-value columns) happens in C++
in `count2` (`src/count2.cpp`):

```python
from cucountlib import cpu
counts = cpu.count2(particles1, particles2, mattrs, battrs,
                         nthreads=16,           # CPU threads
                         isa='',                # Highway target, '' for automatic
                         float32=False,
                         scatter='scalar',      # 'scalar' | 'binmajor'
                         symmetric=False)       # True if particles1 and particles2 are the same
# counts is {'weight': array} -- with the spin channels before it, named as CUDA names them
```

Every ordered pair is counted, matching the CUDA backend: an autocorrelation
counts each pair twice and includes self-pairs. With `symmetric=True`, which
`cucount.numpy` and `cucount.jax` set when they are given the same `Particles`
instance twice, the vectorised kernel visits the pairs of particles in different
cells once and adds them at `mu` and `-mu` (`pi` and `-pi`): same counts, in about half the time.
It applies to `s`, `theta`, `(s, mu)`, `(s, pole)` and `(rp, pi)` binning with the midpoint, x, y or
z line of sight, with spins of the same order or none, and with `scatter='scalar'`, and is
ignored otherwise.

`cpu.set_target('AVX2')` pins Highway to one ISA (`''` restores automatic
selection); `available_targets()` and `current_target()` report what is
reachable. This is how the tests check that every compiled ISA agrees and how
the benchmark measures SIMD-width scaling.

## Using it from the normal cucount API

Once built, `cucount.numpy.count2` can route to the CPU backend without any
change to calling code. Select with `CUCOUNT_BACKEND` or a `backend=` keyword:

| mode | behaviour |
|---|---|
| `cuda` | CUDA backend |
| `cpu` | CPU backend, raising a precise reason if it cannot serve the request |

With neither, `cucount.numpy` picks `cuda` when the build has it and the
process sees a GPU (asked of the driver, no context created), else
`cpu`. `cucount.jax` instead follows the platform jax places arrays on, since
each FFI target is registered for one platform only. Either way the default
`MeshAttrs` is sized for the backend that will run, so a CPU node needs no
setting at all.

The tests check the CPU backend against a numpy brute force and, where a GPU
is visible, against the CUDA backend: `compare_backends` of
`tests/cuda_oracle.py` runs the same count on both and asserts that they agree.

Each count logs the time of its two phases at the `DEBUG` level:

```
DEBUG  cpu backend: mesh 40.7 ms, count 53.9 ms
```

Enable with `cucount.numpy.setup_logging(logging.DEBUG)`. Note the first CUDA
call of a process includes context creation, which can add ~100 ms; warm it up
before comparing timings.

Per-call tuning goes through the `tuning={...}` keyword of every count, of
`cucount.numpy` and `cucount.jax` alike, addressed to the selected backend:
the CPU backend accepts `nthreads` (CPU threads), `isa` (pin one Highway
target for the call), `scatter`, and `float32` (run the geometry in single
precision, for twice the lanes per vector; the accumulators stay double, and
count2 alone serves it). Defaults remain `CUCOUNT_CPU_NTHREADS` (else the
affinity mask), automatic ISA selection, `'scalar'` and double precision.
Both extensions take these keys, `cpu.count2(..., isa=, scatter=, float32=)`
and the FFI request builders alike, and pin the target in C++ for the count
only: the target is process-wide, so a pinned count waits for the counts in
flight and holds back the next ones until it ends.

This backend declines nothing the other serves. What cannot be served --
N-dimensional angular weights for `count2`, spin with other than two
components, multipoles above `MAX_POLE` -- is a limit of both kernels alike,
so it is checked once in the backend-neutral frontend before a backend is
chosen. Ask for it on `cuda` or `cpu` and you get the same refusal;
`tests/test_cpu.py` asserts that on both.

Two paths sit behind that one entry point, both vectorised. The Highway kernel
serves the shapes worth a kernel of their own: `s`, `(s, mu)`, `(s, pole)` and
`(rp, pi)` binning on a cartesian mesh, with any weights, spins, splits and
edges, and `theta` binning on an angular mesh, as bins in the distance
`2 sin(theta / 2)` between the points on the unit sphere. Everything else — `k` axes, `rp`, `pi` or `theta` in any other
combination, `theta` bins with a selection in `s` — goes to the generic path in
[src/count2.cpp](src/count2.cpp), whose one sweep bins and weights the pairs
along any axes. It leaves to the scalar code of the CUDA backend
(`include/weight2.h`) only the few pairs so close to the edge of a bin that
rounding could move them. The choice is made in `count2` (`src/count2.cpp`) and
is invisible from Python: same call, same result, only slower. `tuning={'isa': ...}`, `'scatter'` and
`'float32'` are kernel knobs and have no effect on the generic path.

## Mesh

Both backends take their mesh from `MeshAttrs`, so `meshsize=` and `refine=`
mean the same thing on either. The kernel sweeps
`ceil(smax / boxsize * meshsize)` cells each way, so every resolution gives the
same counts and the choice is purely one of run time.

How fine it should be differs by backend, which is what `MeshAttrs(backend=)`
selects. Finer cells fit the swept volume to the sphere of radius `smax` more
tightly -- at 6 cells per `smax`, 41% of the candidates examined lie within it,
against 15% at 1 -- but leave fewer particles per cell for the inner loop to
vectorise over. CUDA wants the tight fit; this kernel wants full SIMD vectors.

The CPU default is 4 cells per `smax`, or fewer such that a cell holds about
5 particles or more, averaged over the box; an integer, since the window is a whole
number of cells (2.4 cells per `smax` sweeps 3 each way). Kernel times in seconds on the DR3 LRG at
0.4 < z < 0.6 (data and twice as many randoms; 32 cores, 64 threads), against
the number `c` of cells per `smax`:

| random points | `smax` | c = 1 | c = 2 | c = 3 | c = 4 | c = 6 | default |
|---|---|---|---|---|---|---|---|
| 2.0e6 | 180 | | | 4.77 | 4.44 | 4.39 | 4 |
| 3.9e5 | 180 | 0.36 | 0.24 | 0.23 | 0.25 | 0.33 | 4 |
| 2.0e6 | 80 | 0.89 | 0.69 | 0.70 | 0.82 | 1.37 | 3 |
| 2.0e6 | 30 | 0.18 | 0.32 | 0.75 | 1.36 | 3.53 | 1 |

Each particle is compared with the box that bounds the particles of a cell, and
skips the cell if all of it is beyond `smax`, so finer cells save more than the
window alone. The angular value is untested and keeps the CUDA one.

## Grouping

With `GroupAttrs`, `count2`, `count3` and `count3close` count groups of particles at large separations.
The separation bins are counted by ranges, each with the largest cells they allow, down to the
particles themselves for the first bins and wherever the cells do not hold enough of them. The
cells stop growing with the separation before a catalog has fewer than `min_size` groups, 10000 by
default: a few hundred groups would be too few for the counts at the size of the survey. A group has the total weight of
its particles, at the position of one of them, drawn in proportion to its weight. Particles with
different split labels are never in the same group. Spin values are averaged, once carried along great
circles to the position of the group. On 16 cores:

| Counts | exact | grouped | rms difference |
|---|---|---|---|
| randoms x randoms, 3.6e6 each, multipoles to 8, s < 200 | 261 s | 18 s with `fraction=0.2` | 1e-4 of RR for the monopole, 2e-4 and 7e-4 for ell = 2 and 4 |
| randoms, triplets, 3.6e5 each, multipoles to 2, s < 500 | 121 s | 20 s with `fraction=0.2` | 2e-4 of RRR |
| shear x shear, 4e5 sources at 18.5 per arcmin^2, 0.5 to 80 arcmin | 21 s | 1.5 s with `fraction=0.05` | 0.4 of the shape noise |

`Particles.group` returns the groups for a given size of the cells, in space (`s=`) or on the sky (`theta=`, in degrees).
The backend of the counts makes the groups, the same ones on the GPU as on the CPU. For a catalog that the
memory of the GPU cannot hold, `GroupAttrs(..., backend='cpu')` leaves this to the CPU. In the JAX API, grouping has to
be called outside of jitted functions, as the number of groups depends on the positions.

## Verify

```bash
pytest tests/test_cpu.py -q                       # correctness
```

Performance regressions across kernel changes are checked with
[bench.py](bench.py) (kernel-only timings on fixed synthetic catalogues;
run once per build and compare the JSONs):

```bash
python cpu/bench.py --save base.json      # on the baseline build
python cpu/bench.py --against base.json   # on the candidate build
```

The BinMajor row doubles as the control: it shows the noise floor of the
measurement on that node.

`tests/test_cpu.py` drives the backend through the public numpy API, checking
the full config matrix against both a numpy O(N^2) reference and the CUDA
backend, plus thread-count invariance, cross-ISA agreement, and the scatter
and precision axes.

## Scope

Covered: `s`, `theta`, `(s, mu)` and `(rp, pi)` binning; linear, log and arbitrary edges; every
LOS (`z`, `x`, `y`, midpoint, firstpoint, endpoint); periodic and
non-periodic; `float`/`double`; per-object weights;
spin/shear (galaxy-shear and shear-shear channels), bitwise (PIP),
negative and 1D angular weights, a vector of pairs at a time, as the shared
`set_spin_weights`, `pair_bitwise_weight` and
`lookup_angular_weight` compute them. The position angle of a pair of particles
in the same direction, undefined, is 0. In single
precision, `cos(theta) - 1` is computed from the distance between the points on
the sphere, as `cos(theta)` does not resolve small angles.

Multipoles: `(s, pole)` binning, with mu computed but not binned and
`(2 ell + 1) P_ell(mu)` accumulated into the pole axis (the fastest one),
through the `set_legendre` shared with CUDA. Pair selections on `s` and
`theta` are masks on the vector of pairs.

Covered by the generic path: every remaining
binning variable (`theta` with another one, `rp`, `pi`, `k`) in any combination and order the
`BinAttrs` constructor accepts, including `(k, pole)`, with the Bessel functions
of the shared `get_bessel`; and the weights, spins and
splits of these requests, the splits adding the leading `3 * nsplits` (or
`nsplits * nsplits`) output axis. The mesh it walks is the
CUDA one — same cell index, same `meshsize` from `MeshAttrs`, and the same
rule that a particle carrying a zero individual weight is dropped — so the
two backends form exactly the same candidate pairs.

Triplet counts: both `count3` (factorized -- each leg histogrammed against
the primary, then the outer product, with the real spherical-harmonic
projection contracted over m when both legs carry a multipole axis) and
`count3close` (every triplet formed and binned, with an optional (2, 3) axis
and the 3-dimensional angular upweight). They share the mesh and the candidate
walk with the pair counts, through
[include/mesh.h](include/mesh.h), and the local frame
and the normalized associated Legendre functions with CUDA, through
`include/cmath.h`. Legs bin in `s` or `theta`, with multipoles up to
`ELLMAX` (7). `close_pair` picks the search strategy, as on CUDA; all
strategies enumerate the same triplets, and the meshes must be sized for the
one chosen (see `include/count3close.h`). In `count3close`, one vectorised kernel
selects and bins the three legs, and others compute the weights and the
multipoles of the triplets. The multipoles factorize in the azimuths of the
legs (1, 2) and (1, 3), so the strategies (1, 2) and (1, 3), which walk from particle 1,
sum those of the third particles bin by bin for each close pair: with
multipoles, they are 3 to 6 times faster than (2, 3).

N-point counts, n = 3 to 6: `countn` fills the histograms of the spherical
harmonics around each primary with the sweep of `count3` (`sweep_leg`), then
couples them in two halves, of one to three legs each. The counts are the
products of the two halves, summed over the primaries: matrix products again.
`include/countn_plan.h` describes the method, and decides which tensors are computed and
multiplied for the functions and the bins requested; `src/countn.cpp` runs this plan
on batches of primaries, stored such that each SIMD lane is a primary. With 10 bins
of 16 Mpc/h and multipoles up to 5, on 16 cores of an AMD Milan CPU, 531,000 points
at the density of a galaxy survey take 3 s for n = 3, 4 s for n = 4 and 10 s for n = 5 (functions of even parity).
`tests/test_countn.py` compares the counts to sums over the n-tuplets.

JAX: [src/ffi_bind.cpp](src/ffi_bind.cpp) builds `cucountlib.ffi_cpu`, the
same FFI entry points the CUDA arm provides, registered on the `cpu`
platform as `count2_cpu` / `count3_cpu` / `count3close_cpu` / `countn_cpu`. `cucount.jax`
takes a `backend=` keyword ('cuda' or 'cpu', or `CUCOUNT_BACKEND`, else jax's
platform) and picks the target; each target carries its backend suffix
(`count2_cuda`, `count2_cpu`, ...). The handlers take no stream, and the scratch buffer
the CUDA handlers carve device allocations out of is accepted and ignored. The CUDA module sizes that buffer
(`count2_scratch_size`, `count3close_scratch_size`, `count3_scratch_size`, `countn_scratch_size`); the CPU one gives it one value.

Multi-device works through the existing `shard_map` path: catalogue 1 is split
across devices and the counts are `psum`ed, so it is the device count that
changes, not the code. Run jax with several CPU devices
(`XLA_FLAGS=--xla_force_host_platform_device_count=N`) and pass a
`sharding_mesh`. `cucount.jax.set_cpu_nthreads` sets the threads each FFI call
uses without `tuning={'nthreads': ...}`, which is per device -- N devices at M
threads occupy N * M cores. Left unset, each call gets what `cucount.numpy.cpu_nthreads()` gives
(`CUCOUNT_CPU_NTHREADS`, else the affinity mask) divided by the number of local
jax CPU devices, so `srun -n 4 -c 64` runs every rank on its own 64 CPUs.

Not covered: nothing in `count2`, `count3`, `count3close` or `countn` that the CUDA
backend serves, apart from the deliberate limits above (spin needs exactly two
components; triplet legs bin in s or theta with multipoles up to `ELLMAX` (7)).

`count3` and `count3close` are the factorized and direct forms of one
quantity, and agree coefficient for coefficient. Both take the phase of the
azimuthal separation to be `exp(+i m (phi12 - phi13))`, so that a projection
is `Y_{ell1 m}(rhat12) conj(Y_{ell2 m}(rhat13))` summed over m.
`tests/test_cpu_triplet.py` checks the two entry points against each other and
against an independent triple sum.

## Shared structures

What the two backends hold in common lives in `include/`, so neither can drift:

| | shared header | used by |
|---|---|---|
| descriptors | `common.h` — `Particles`, `Mesh`, `BinAttrs`, `MeshAttrs`, `WeightAttrs`, `SelectionAttrs`, `SplitAttrs`, `IndexValue` | both |
| request | `args.h` — `Count2Attrs`, `Count3Attrs`, `CountNAttrs` | both |
| output layout | `layout.h` — `CountLayout` | both bindings |
| multipole layout | `layout.h` — `Count2PoleLayout`, `Count3PoleLayout`, `fill_ells` | both kernels |
| per-pair math | `cmath.h` | both kernels |
| pair weighting | `weight2.h` — `add_weight2`: the pair's bins, jackknife split targets, pair weight and spin channels, and the plain, multipole and (k, multipole) accumulations, over an add and a Bessel function each backend passes | CUDA count2, CPU generic count2 near the edges of bins |
| N-point plan | `countn_plan.h` — the functions, the coupling of the legs, the matrix products to compute and the counts they make | both `countn` |
| checks | `validate.h` — what both backends implement, checked by every binding | all bindings |
| cell meshes | `mesh_math.h` — cell index, `mesh_ncells`, the particles of a `Mesh` (`mesh_position`, `mesh_sposition`, `mesh_value`), the window of cells around a particle and its walk (`get_cell_window`, `for_each_window_cell`, `get_window_cell`), pair geometry | both |

`Count2Attrs` and `Count3Attrs` are what an entry point is asked to count. Each
backend adds what it needs to *run* it: this one takes `Count2Args` /
`Count3Args` (particles, the bundle, a thread count, where to write), CUDA
takes an already-built mesh plus a device buffer and stream. One `Count3Args`
serves both triplet entry points, because `count3` is `count3close` without a
(2, 3) axis and simply leaves those members default.

The one structure with no counterpart is `Count2KernelArgs`: the Highway kernel
is re-compiled per SIMD target and wants plain pointers and scalars, so
`count2` flattens the attrs into it, all but the `MeshAttrs`. CUDA passes the attrs straight through --
they are already POD and copy to the device by value.

One mesh, `Mesh` in `common.h`: `set_mesh` builds it on either backend, in
the same cells, the particles of cell `icell` being `cumnparticles[icell]` to
`cumnparticles[icell + 1]`; CUDA frees it with `free_device_mesh`, the CPU with
`free_mesh`. Both walk the same window of cells around a particle, in the same
order. `cpu::VectorMesh<Float>` in `mesh.h` is a working copy of it, SoA, for
the Highway kernels: it is what lets the candidate loop load whole vectors of
`x`, then `y`, then `z` without a gather. The count2 kernel builds its copy
straight from the catalogue, with `set_vector_mesh`, in the same cells and with
the same rule that a particle of zero weight stays out, and walks the window of
each cell (`get_cell_window` of a cell index), cell by cell.

## Layout and names

Each CUDA source and header has a CPU one of the same name, holding the same
entry point:

| CUDA | CPU | what |
|---|---|---|
| `cuda/src/bind.cu`, `cuda/src/ffi_bind.cu` | `src/bind.cpp`, `src/ffi_bind.cpp` | the pybind11 and JAX FFI modules |
| `cuda/src/common.cu` | `src/common.cpp` | the release of a mesh (`free_device_mesh` / `free_mesh`); on the CPU, the SIMD target queries |
| `cuda/src/mesh.cu`, `cuda/include/mesh.h` | `src/mesh.cpp`, `include/mesh.h` | `set_mesh`; on the CPU, `VectorMesh` and `set_vector_mesh` |
| `cuda/src/count2.cu`, `cuda/include/count2.h` | `src/count2.cpp`, `include/count2.h` (+ `include/count2-inl.h`) | `count2`, and the walk over the cells within reach of a particle |
| `cuda/src/count3.cu`, `cuda/include/count3.h` | `src/count3.cpp`, `include/count3.h` | `count3` |
| `cuda/src/count3close.cu`, `cuda/include/count3close.h` | `src/count3close.cpp`, `include/count3close.h` | `count3close` |
| `cuda/src/countn.cu`, `cuda/include/countn.h` | `src/countn.cpp`, `include/countn.h` | `countn` |
| `cuda/include/sweep.h`, `cuda/src/gemm.cu`, `cuda/include/gemm.h` | `src/count3.cpp`, `include/count3.h` | what `count3` and `countn` share: the histograms around a primary and the matrix products |
| `cuda/include/cucount.h` | `include/cucount.h` | what the bindings share on top of the kernels |

A source holds both its entry point, compiled once, and its Highway kernels,
compiled once per SIMD target: `foreach_target.h` re-includes it per target,
and the code outside `HWY_NAMESPACE` sits under `#if HWY_ONCE`.
`src/count2.cpp` is compiled in two roles: with `CUCOUNT_COUNT2_PART`, one part
of the Highway count2 kernel (one per precision, shape and s binning, so that
they build in parallel); without, the generic path and `count2`, with
`-ffp-contract=off` (see `CMakeLists.txt`). `include/count2-inl.h` is the
vectorised binning, weights and spins of the pairs, per target, which the
count2 kernel, its generic sweep and the triplet counts share.

Functions compiled once per SIMD target, inside `HWY_NAMESPACE`, are CamelCase,
as Highway's own (`SweepLeg`, `Count3ClosePairs`); every other function is
snake_case, as on CUDA, and takes the CUDA name where it does the same job
(`count2`, `count3`, `count3close`, `set_mesh`, `sweep_leg`).
The meshes of catalogues 1, 2 and 3 are `mesh1`, `mesh2`
and `mesh3` on both.
