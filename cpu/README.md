# CPU backend

A small, self-contained CPU `count2` used to prove out the mechanisms a full
CPU+CUDA cucount would need: [Google Highway](https://github.com/google/highway)
multi-ISA compile with runtime dispatch, compile-time binning specialisation,
`Float` templating, and SIMD traversal with scatter-accumulate.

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
in `src/bind.cpp`:

```python
from cucountlib import cpu
counts = cpu.count2(particles1, particles2, mattrs, battrs,
                         nthreads=16,           # CPU threads
                         float32=False,
                         scatter='scalar',      # 'scalar' | 'binmajor'
                         symmetric=False)       # True if particles1 and particles2 are the same
# counts is {'weight': array} -- or the spin channels, named as CUDA names them
```

Every ordered pair is counted, matching the CUDA backend: an autocorrelation
counts each pair twice and includes self-pairs. With `symmetric=True`, which
`cucount.numpy` and `cucount.jax` set when they are given the same `Particles`
instance twice, the vectorised kernel visits the pairs of particles in different
cells once and adds them at `mu` and `-mu`: same counts, in about half the time.
It applies to `s` and `(s, mu)` binning with the midpoint, x, y or z line of
sight and the plain `w1 * w2` weighting, and is ignored otherwise.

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
| `compare` | run both and raise if they disagree |

With neither, `cucount.numpy` picks `cuda` when the build has it and the
process sees a GPU (asked of the driver, no context created), else
`cpu`. `cucount.jax` instead follows the platform jax places arrays on, since
each FFI target is registered for one platform only. Either way the default
`MeshAttrs` is sized for the backend that will run, so a CPU node needs no
setting at all.

```bash
CUCOUNT_BACKEND=compare pytest tests/   # differential-test the CPU backend
CUCOUNT_BACKEND=cpu pytest tests/       # report what it cannot yet serve
```

`compare` turns the existing suite into a differential test against CUDA with
no test edits. It also logs wall-clock for both backends:

```
INFO   compare: cpu 0.0970 s, cuda 0.0417 s -- cpu 2.32x slower
DEBUG  cpu backend: mesh 40.7 ms, pairs 53.9 ms
DEBUG  Time elapsed: 31.1 ms.          <- CUDA kernel only, from the C++ side
```

Enable with `cucount.numpy.setup_logging(logging.INFO)` (or `DEBUG` for the
per-phase split). Note the first CUDA call of a process includes context
creation, which can add ~100 ms; warm it up before reading the ratio.

Per-call tuning goes through `count2(..., tuning={...})`, addressed to the
selected backend: the CPU backend accepts `nthreads` (CPU threads), `isa`
(pin one Highway target for the call), `scatter`, and `float32` (run the
geometry in single precision, for twice the lanes per vector; the
accumulators stay double, and count2 alone serves it). Defaults remain
`CUCOUNT_CPU_NTHREADS` (else the affinity mask), automatic ISA selection,
`'scalar'` and double precision. In `compare` mode the dict nests per backend:
`tuning={'cpu': {...}, 'cuda': {...}}`.

This backend declines nothing the other serves. What cannot be served --
N-dimensional angular weights for `count2`, spin with other than two
components, multipoles above `MAX_POLE` -- is a limit of both kernels alike,
so it is checked once in the backend-neutral frontend before a backend is
chosen. Ask for it on `cuda`, `cpu` or `compare` and you get the same refusal;
`tests/test_cpu.py` asserts that across all three.

That used to be one-sided: the CPU adapter reported these by name while CUDA
went ahead, which meant a one-sided multipole projection was silently dropped
and `ell > MAX_POLE` indexed the Legendre cache out of bounds on both.

Two paths sit behind that one entry point. The Highway kernel serves the
shapes worth vectorising: `s`, `(s, mu)` and `(s, pole)` binning on a
cartesian mesh, and jackknife splits for `s` and `(s, mu)` with the plain
`w1 * w2` weighting. Everything else — `theta`, `rp`, `pi`, `k` axes in any
combination, non-linear `mu` edges, the angular mesh — goes to the generic
path in [src/count2.cpp](src/count2.cpp): a vectorised sweep bins the pairs,
and the CUDA backend's own weighting (`include/weight2.h`) weights them, one
pair at a time. The choice is made in the binding and is invisible
from Python: same call, same result, only slower. `tuning={'isa': ...}`,
`'scatter'` and `'float32'` are kernel knobs and have no effect on the
generic path.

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
measurement on that node. The dead-branch lesson is worth keeping: a
never-taken runtime branch in the inner loop cost the plain path 2-8%
until it became the compile-time ScalarTail split.

`tests/test_cpu.py` drives the backend through the public numpy API, checking
the full config matrix against both a numpy O(N^2) reference and the CUDA
backend, plus thread-count invariance, cross-ISA agreement, and the scatter
and precision axes that the public API does not expose.

## Scope

Covered: `s` and `(s, mu)` binning; linear, log and arbitrary edges; every
LOS (`z`, `x`, `y`, midpoint, firstpoint, endpoint); periodic and
non-periodic; `float`/`double`; per-object weights;
spin/shear (galaxy-shear and shear-shear channels, via the scalar projection
shared with CUDA in `include/cmath.h` — the SIMD distance cull is
unchanged and surviving lanes take the shared per-pair math); bitwise (PIP),
negative and 1D angular weights (same scalar-tail pattern, via the shared
`pair_bitwise_weight` and `lookup_angular_weight`; the bit patterns ride
double storage whatever the working precision).

Multipoles: `(s, pole)` binning, with mu computed but not binned and
`(2 ell + 1) P_ell(mu)` accumulated into the pole axis (the fastest one),
through the `set_legendre` shared with CUDA. Pair selections on `s` and
`theta` ride the same scalar tail as a per-pair veto.

Covered by the generic path, at one pair per iteration: every remaining
binning variable (`theta`, `rp`, `pi`, `k`) in any combination and order the
`BinAttrs` constructor accepts, including `(k, pole)` through the shared
`get_bessel`; non-linear `mu` edges; the angular mesh, whose `(cos theta, phi)`
candidate window is a port of `set_angular_bounds`; and the jackknife splits,
which add the leading `3 * nsplits` output axis, of the requests that the
kernel does not take with splits. The mesh it walks is the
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
`ell = 5`; `close_pair` is accepted and ignored, because all of the CUDA
backend's search strategies enumerate the same triplets and the choice is a
performance hint.

JAX: [src/ffi_bind.cpp](src/ffi_bind.cpp) builds `cucountlib.ffi_cpu`, the
same three FFI entry points the CUDA arm provides, registered on the `cpu`
platform as `count2_cpu` / `count3_cpu` / `count3close_cpu`. `cucount.jax`
takes a `backend=` keyword ('cuda' or 'cpu', or `CUCOUNT_BACKEND`, else jax's
platform) and picks the target; the CUDA targets keep their unqualified names, so anything already
lowered still resolves. The handlers take no stream, and the scratch buffer
the CUDA handlers carve device allocations out of is accepted and ignored.

Multi-device works through the existing `shard_map` path: catalogue 1 is split
across devices and the counts are `psum`ed, so it is the device count that
changes, not the code. Run jax with several CPU devices
(`XLA_FLAGS=--xla_force_host_platform_device_count=N`) and pass a
`sharding_mesh`. `cucount.jax.set_cpu_nthreads` sets the threads each FFI call
uses, which is per device -- N devices at M threads occupy N * M cores. Left
unset, each call gets what `cucount.numpy.cpu_nthreads()` gives
(`CUCOUNT_CPU_NTHREADS`, else the affinity mask) divided by the number of local
jax CPU devices, so `srun -n 4 -c 64` runs every rank on its own 64 CPUs.

Not covered: nothing in `count2`, `count3` or `count3close` that the CUDA
backend serves, apart from the deliberate limits above (spin needs exactly two
components; triplet legs bin in s or theta with multipoles to ell = 5).

`count3` and `count3close` are the factorized and direct forms of one
quantity, and agree coefficient for coefficient. Both take the phase of the
azimuthal separation to be `exp(+i m (phi12 - phi13))`, so that a projection
is `Y_{ell1 m}(rhat12) conj(Y_{ell2 m}(rhat13))` summed over m. `add_weight3`
used to orient its cross product the other way and so returned the conjugate:
the real coefficients were unaffected, cos being even, and every imaginary one
came back negated. Both backends carried it, and both are fixed;
`tests/test_cpu_triplet.py` checks the two entry points against each other and
against an independent triple sum.

## Shared structures

What the two backends hold in common lives in `include/`, so neither can drift:

| | shared header | used by |
|---|---|---|
| descriptors | `common.h` — `Particles`, `Mesh`, `BinAttrs`, `MeshAttrs`, `WeightAttrs`, `SelectionAttrs`, `SplitAttrs`, `IndexValue` | both |
| request | `args.h` — `Count2Attrs`, `Count3Attrs` | both |
| output layout | `layout.h` — `Count2Layout`, `Count3Layout` | both bindings |
| multipole layout | `layout.h` — `Count2PoleLayout`, `Count3PoleLayout`, `fill_ells` | both kernels |
| per-pair math | `cmath.h` | both kernels |
| pair weighting | `weight2.h` — `add_weight2`: the pair's bins, jackknife split targets, pair weight and spin channels, and the plain, multipole and (k, multipole) accumulations, over an add and a Bessel function each backend passes | CUDA count2, CPU generic count2 |
| checks | `validate.h` — what both backends implement, checked by every binding | all bindings |
| cell meshes | `mesh_math.h` — cell index, `mesh_ncells`, the particles of a `Mesh` (`mesh_position`, `mesh_sposition`, `mesh_value`), the window of cells around a particle and its walk (`get_cell_window`, `for_each_window_cell`, `get_window_cell`), pair geometry | both |

`Count2Attrs` and `Count3Attrs` are what an entry point is asked to count. Each
backend adds what it needs to *run* it: this one takes `Count2Args` /
`Count3Args` (particles, the bundle, a thread count, where to write), CUDA
takes an already-built mesh plus a device buffer and stream. One `Count3Args`
serves both triplet entry points, because `count3` is `count3close` without a
(2, 3) axis and simply leaves those members default.

The one structure with no counterpart is `Count2KernelArgs`: the Highway kernel
is re-compiled per SIMD target and wants plain pointers and scalars, so the
binding flattens the attrs into it, all but the `MeshAttrs`. CUDA passes the attrs straight through --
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
| `cuda/src/common.cu` | `src/common.cpp` | `free_mesh`; on the CPU, the SIMD target queries |
| `cuda/src/mesh.cu`, `cuda/include/mesh.h` | `src/mesh.cpp`, `include/mesh.h` | `set_mesh`; on the CPU, `VectorMesh` and `set_vector_mesh` |
| `cuda/src/count2.cu`, `cuda/include/count2.h` | `src/count2.cpp`, `include/count2.h` (+ `include/count2-inl.h`) | `count2`, and the walk over the cells within reach of a particle |
| `cuda/src/count3.cu`, `cuda/include/count3.h` | `src/count3.cpp`, `include/count3.h` | `count3`; on the CPU, `sweep_leg` and the matrix products |
| `cuda/src/count3close.cu`, `cuda/include/count3close.h` | `src/count3close.cpp`, `include/count3close.h` | `count3close` |
| `cuda/include/cucount.h` | `include/cucount.h` | what the bindings share on top of the kernels |

A source holds both its entry point, compiled once, and its Highway kernels,
compiled once per SIMD target: `foreach_target.h` re-includes it per target,
and the code outside `HWY_NAMESPACE` sits under `#if HWY_ONCE`.
`src/count2.cpp` is compiled in two roles: with `CUCOUNT_COUNT2_PART`, one part
of the Highway count2 kernel (one per precision, shape and s binning, so that
they build in parallel); without, the generic path and `count2`, with
`-ffp-contract=off` (see `CMakeLists.txt`). `include/count2-inl.h` is the
vectorised binning of an axis, per target, which the generic count2 sweep and
the count3 fill share.

Functions compiled once per SIMD target, inside `HWY_NAMESPACE`, are CamelCase,
as Highway's own (`SweepLeg`, `Count3CloseThirdLegs`); every other function is
snake_case, as on CUDA, and takes the CUDA name where it does the same job
(`count2`, `count3`, `count3close`, `set_mesh`, `sweep_leg`, `make_leg`,
`get_triplet_weight`). The meshes of catalogues 1, 2 and 3 are `mesh1`, `mesh2`
and `mesh3` on both.
