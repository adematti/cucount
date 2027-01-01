
from collections.abc import Callable
import functools
from functools import partial
import logging
import math
import os

import numpy as np
import jax
from jax import numpy as jnp
from jax import tree_util
from jax.sharding import PartitionSpec as P

try:
    from jax import shard_map
except ImportError:  # jax < 0.6, before shard_map left jax.experimental
    from jax.experimental.shard_map import shard_map

# One FFI module per backend, same entry points on both. Either may be absent:
# -DCUCOUNT_BUILD_CUDA=OFF drops ffi_cuda, -DCUCOUNT_BUILD_CPU=OFF drops
# ffi_cpu, and a build without jax's headers drops both.
try:
    from cucountlib import ffi_cuda as ffi_cudalib
except ImportError:
    ffi_cudalib = None
try:
    from cucountlib import ffi_cpu as ffi_cpulib
except ImportError:
    ffi_cpulib = None
# _make_list_weights is not used here: jaxpower imports it from cucount.jax (particle2.convert_particles, particle3).
from cucount.numpy import (BinAttrs, GroupAttrs, SelectionAttrs, SplitAttrs, _format_positions, _format_values, _make_list_weights, _stack_values,
                           count2_analytic, countn_analytic, countn_bins, countn_ells, setup_logging)
from cucount import numpy


BACKENDS = ('cuda', 'cpu')
"""Backend selection, via a backend= keyword or the CUCOUNT_BACKEND variable.

With neither given, see _resolve_backend().
"""


def _resolve_backend(backend=None):
    """Return the backend to run: the argument, else $CUCOUNT_BACKEND, else the one matching jax's platform.

    That is the platform jax places arrays on (the default device if one is
    set, else jax's default backend): each FFI target is registered for one
    platform only, so any other choice would fail as a missing handler.
    """
    backend = backend or os.environ.get('CUCOUNT_BACKEND')
    if backend:
        return backend.lower()
    device = jax.config.jax_default_device
    platform = getattr(device, 'platform', device) or jax.default_backend()
    backends = {'cpu': 'cpu', 'gpu': 'cuda', 'cuda': 'cuda'}
    if platform not in backends:
        raise ValueError(f'no cucount backend for jax platform {platform!r}; pass backend=')
    return backends[platform]


# One FFI target per (entry point, backend), named {entry point}_{backend}, e.g. count2_cuda and count2_cpu.
# The module and the XLA platform of each backend.
_FFI_BACKENDS = {'cuda': (ffi_cudalib, 'CUDA'), 'cpu': (ffi_cpulib, 'cpu')}

for _name in ('count2', 'count3', 'count3close', 'countn', 'group'):
    for _mode, (_module, _platform) in _FFI_BACKENDS.items():
        # The groups of the CPU backend are made on the host, without jax
        if _module is None or (_name, _mode) == ('group', 'cpu'):
            continue
        jax.ffi.register_ffi_target(f'{_name}_{_mode}', getattr(_module, _name)(), platform=_platform)
del _name, _mode, _module, _platform


def _get_ffi_module(mode):
    """Return the FFI module of the backend ``mode``, with the log level of the cucount logger."""
    if mode not in BACKENDS:
        raise ValueError(f'backend must be one of {BACKENDS}, got {mode!r}')
    ffi_module = _FFI_BACKENDS[mode][0]
    if ffi_module is None:
        raise NotImplementedError(
            f'the {mode} JAX FFI module is not built; it needs the matching backend '
            f'(-DCUCOUNT_BUILD_{mode.upper()}=ON) and jax\'s FFI headers at build time')
    # Each FFI module keeps its own copy of the log level, so the one that runs takes that of the cucount logger
    ffi_module.setup_logging(logging.getLevelName(numpy.logger.getEffectiveLevel()).lower())
    return ffi_module


def _dispatch(backend, name, args, kwargs, tuning, *particles):
    """Run the count ``name`` on ``particles`` with the FFI module of ``backend``, and return its named counts.

    ``args`` and ``kwargs`` go to the request builder of the count (that of count3 for count3close), with the value
    layouts of the particles and the keys of ``tuning``, checked as by :mod:`cucount.numpy`.
    """
    mode = _resolve_backend(backend)
    ffi_module = _get_ffi_module(mode)
    cuda_tuning, cpu_tuning = numpy._resolve_tuning(mode, tuning, count2=name == 'count2')
    if cuda_tuning.get('nthreads', 1) != 1:
        raise ValueError("CUDA backend tuning: an FFI call runs on one GPU; shard the particles over several "
                         "with sharding_mesh instead of tuning={'nthreads': ...}")
    # The settings travel with the call, as its 'request' attribute: each call, jitted or not, keeps its own
    build_request = getattr(ffi_module, f"{name.removesuffix('close')}_request")
    nthreads = (cpu_tuning.get('nthreads') or get_cpu_nthreads()) if mode == 'cpu' else 1
    request, names, shape = build_request(*args, [particle.index_value._to_c() for particle in particles], **kwargs,
                                          **{**cpu_tuning, 'nthreads': nthreads})
    size = math.prod(shape)
    # The scratch buffer is the device memory the CUDA handler carves its allocations out of
    bufsize = getattr(ffi_module, f'{name}_scratch_size')(request, [particle.positions.shape[0] for particle in particles])
    call = jax.ffi.ffi_call(f'{name}_{mode}', (jax.ShapeDtypeStruct((len(names) * size,), jnp.float64),
                                               jax.ShapeDtypeStruct((bufsize,), jnp.float64)))
    counts = call(*sum(([particle.positions, _stack_values(particle.values, np=jnp)] for particle in particles), start=[]),
                  request=request)[0]
    return {count_name: counts[icount * size:(icount + 1) * size].reshape(shape) for icount, count_name in enumerate(names)}


_cpu_nthreads = None


def set_cpu_nthreads(nthreads: int = None):
    """CPU threads each FFI call uses.

    This is per device, so under shard_map over N jax CPU devices there are N
    such calls in flight and the machine sees N * nthreads threads.

    ``None`` restores the default, which is what :func:`cucount.numpy.cpu_nthreads`
    gives (``CUCOUNT_CPU_NTHREADS``, else the CPUs this process may run on)
    shared evenly among the process's local jax CPU devices.
    """
    global _cpu_nthreads
    if ffi_cpulib is None:
        raise NotImplementedError('the cpu JAX FFI module is not built')
    _cpu_nthreads = None if nthreads is None else int(nthreads)


def get_cpu_nthreads():
    """CPU threads each FFI call uses without ``tuning={'nthreads': ...}``: the value set by :func:`set_cpu_nthreads`,
    else the default."""
    if _cpu_nthreads is not None:
        return _cpu_nthreads
    return max(numpy.cpu_nthreads() // len(jax.local_devices(backend='cpu')), 1)


def create_sharding_mesh(device_mesh_shape=None):
    if device_mesh_shape is None:
        count = len(jax.devices())
        device_mesh_shape = (count,)
    device_mesh_shape = tuple(s for s in device_mesh_shape if s > 1)
    return jax.make_mesh(device_mesh_shape, axis_names=list('xyz'[:len(device_mesh_shape)]), axis_types=(jax.sharding.AxisType.Auto,) * len(device_mesh_shape))


def get_sharding_mesh():
    from jax._src import mesh as mesh_lib
    return mesh_lib.thread_resources.env.physical_mesh


def default_sharding_mesh(func: Callable):

    @functools.wraps(func)
    def wrapper(*args, sharding_mesh=None, **kwargs):
        if sharding_mesh is None:
            sharding_mesh = get_sharding_mesh()
        return func(*args, sharding_mesh=sharding_mesh, **kwargs)

    return wrapper


@default_sharding_mesh
def make_array_from_process_local_data(per_host_array, per_host_size=None, pad=0., sharding_mesh: jax.sharding.Mesh=None):

    if not len(sharding_mesh.axis_names):
        return per_host_array

    nlocal = len(jax.local_devices())
    sharding = jax.sharding.NamedSharding(sharding_mesh, P(sharding_mesh.axis_names,))

    sizes = None
    def get_sizes():
        return jax.make_array_from_process_local_data(sharding, np.repeat(per_host_array.shape[0], nlocal))

    if not callable(pad):
        if isinstance(pad, str):
            if pad == 'global_mean':
                if sizes is None:
                    sizes = get_sizes()
                per_host_sum = np.repeat(per_host_array.sum(axis=0, keepdims=True), nlocal, axis=0)
                pad = jax.make_array_from_process_local_data(sharding, per_host_sum).sum(axis=0, keepdims=True) / sizes.sum()[None, ...]
            elif pad == 'mean':
                pad = np.mean(per_host_array, axis=0)[None, ...]
            else:
                raise ValueError('mean or global_mean supported only')
        constant_values = pad
        pad = lambda array, pad_width: np.concatenate([array, np.repeat(np.asarray(constant_values, dtype=array.dtype), pad_width[0][1], axis=0)], dtype=array.dtype, axis=0)

    if per_host_size is None:
        if sizes is None: sizes = get_sizes()
        per_host_size = (sizes.max().item() + nlocal - 1) // nlocal * nlocal

    pad_width = [(0, per_host_size - per_host_array.shape[0])] + [(0, 0)] * (per_host_array.ndim - 1)
    per_host_array = pad(per_host_array, pad_width=pad_width)
    return jax.make_array_from_process_local_data(sharding, per_host_array)


@tree_util.register_pytree_node_class
class AngularWeight(numpy.AngularWeight):

    # Keeps numpy arrays: with _np = jnp, building the table raises "ValueError: array is not writeable"
    pass


@tree_util.register_pytree_node_class
class BitwiseWeight(numpy.BitwiseWeight):

    _np = jnp


@tree_util.register_pytree_node_class
class WeightAttrs(numpy.WeightAttrs):

    def __init__(self, spin=None, angular=None, bitwise=None):
        self.spin = spin
        self.angular = AngularWeight(**angular) if isinstance(angular, dict) else angular
        self.bitwise = BitwiseWeight(**bitwise) if isinstance(bitwise, dict) else bitwise


@tree_util.register_pytree_node_class
class MeshAttrs(numpy.MeshAttrs):

    def __init__(self, *positions, backend=None, **kwargs):
        # Size the mesh for the kernel this frontend will run, which follows jax's platform
        super().__init__(*positions, backend=_resolve_backend(backend), **kwargs)


@tree_util.register_pytree_node_class
class IndexValue(numpy.IndexValue):

    pass



@default_sharding_mesh
@partial(jax.jit, static_argnames=['axis', 'sharding_mesh'])
def _local_concatenate(arrays, axis=0, sharding_mesh: jax.sharding.Mesh=None):

    def f(arrays):
        return jnp.concatenate(arrays, axis=axis)

    if sharding_mesh.axis_names:
        f = shard_map(f, mesh=sharding_mesh, in_specs=P(sharding_mesh.axis_names), out_specs=P(sharding_mesh.axis_names))

    return f(arrays)


@tree_util.register_pytree_node_class
class Particles(numpy.Particles):

    _np = jnp

    @default_sharding_mesh
    def __init__(self, positions, weights=None, spin_values=None, splits=None, positions_type='pos', index_value=None, exchange=False, sharding_mesh=None):
        self.positions = _format_positions(positions, positions_type=positions_type, np=jnp)
        with_sharding = bool(sharding_mesh.axis_names)
        self.values, index_value = _format_values(weights=weights, spin_values=spin_values, splits=splits, index_value=index_value, np=jnp)
        self.index_value = IndexValue(**index_value)
        if not self.index_value('individual_weight'):
            # The kernels always take an individual weight; it goes after the split label and spin columns
            nleading = len(self.index_value('split')) + len(self.index_value('spin'))
            self.values = self.values[:nleading] + [jnp.ones_like(self.positions, shape=self.positions.shape[0])] + self.values[nleading:]
            index_value['individual_weight'] = 1
            self.index_value = IndexValue(**index_value)
        if with_sharding and exchange:
            self.positions = make_array_from_process_local_data(self.positions, pad='mean', sharding_mesh=sharding_mesh)
            self.values = [make_array_from_process_local_data(value, pad=0, sharding_mesh=sharding_mesh) for value in self.values]

    @classmethod
    def concatenate(cls, others, local=True):
        """Concatenate particles."""
        new = cls.__new__(cls)
        new.index_value = others[0].index_value.clone()

        def _concatenate(values):
            if local: value = _local_concatenate(values, axis=0)
            else: value = jnp.concatenate(values, axis=0)
            return value

        new.values = [_concatenate(values) for values in zip(*[other.values for other in others])]
        new.positions = _concatenate([other.positions for other in others])
        return new


    @default_sharding_mesh
    def group(self, *args, sharding_mesh=None, **kwargs):
        """
        Return the particles grouped in cells, as :meth:`cucount.numpy.Particles.group`.

        In the context of a sharding mesh, the particles of all the devices are grouped together, and each device holds all the
        groups, with particles of zero weight added for their number to be a multiple of that of the devices.
        """
        with sharding_mesh:
            return super().group(*args, **kwargs)

    @default_sharding_mesh
    def _group(self, backend, nthreads, sharding_mesh=None, **kwargs):
        """Return the positions and the list of values of the groups, on all the devices of ``sharding_mesh``, else of the particles."""
        mode = _resolve_backend(backend)
        # The positions have no sharding if they are a numpy array
        sharding = getattr(self.positions, 'sharding', None)
        if not sharding_mesh.axis_names and isinstance(sharding, jax.sharding.NamedSharding): sharding_mesh = sharding.mesh
        # The size of a mesh without axes is 0
        ndevices = max(sharding_mesh.size, 1)
        # Each process, or each GPU, groups its own copy of all the particles, with the same result
        if mode == 'cpu':
            particles, put = self, jnp.asarray
            if sharding_mesh.axis_names:
                replicated = jax.sharding.NamedSharding(sharding_mesh, spec=P())
                particles = jax.jit(lambda particles: particles, out_shardings=replicated)(self)
                put = partial(jax.make_array_from_process_local_data, replicated)
            positions, values = numpy.Particles._group(jax.tree.map(np.asarray, particles), mode, nthreads, **kwargs)
            npad = -len(positions) % ndevices
            return put(np.pad(positions, ((0, npad), (0, 0)), mode='edge')), [put(np.pad(value, (0, npad))) for value in values]
        ffi_module = _get_ffi_module(mode)
        request = ffi_module.group_request(self.index_value._to_c(), **kwargs)
        # XLA does not run sharded functions of empty arrays
        if self.size == 0: return jnp.asarray(self.positions), list(self.values)
        positions, values, size = _run_group(self.positions, self.values, request.tobytes(), ffi_module.group_scratch_size(self.size), sharding_mesh)
        size = int(size)
        return _format_groups(positions, values, size, -size % ndevices, tuple(value.dtype for value in self.values))


# The groups of a catalog have their own number, hence their own shape: in two functions, they take two compilations rather than one per operation.

@partial(jax.jit, static_argnames=['request', 'bufsize', 'sharding_mesh'])
def _run_group(positions, values, request, bufsize, sharding_mesh):
    """Return the positions and stacked values of the groups, in arrays as long as the particles, and their number, with the CUDA backend."""
    values = _stack_values(values, np=jnp)
    # The last array is the device memory the handler carves its allocations out of
    call = jax.ffi.ffi_call('group_cuda', [jax.ShapeDtypeStruct(positions.shape, jnp.float64), jax.ShapeDtypeStruct(values.shape, jnp.float64),
                                           jax.ShapeDtypeStruct((), jnp.int64), jax.ShapeDtypeStruct((bufsize,), jnp.float64)])
    run = lambda positions, values: call(positions, values, request=np.frombuffer(request, dtype=np.uint8))[:3]
    if sharding_mesh.axis_names: run = shard_map(run, mesh=sharding_mesh, in_specs=P(), out_specs=P())
    return run(positions, values)


@partial(jax.jit, static_argnames=['size', 'npad', 'dtypes'])
def _format_groups(positions, values, size, npad, dtypes):
    """Return the positions and the list of values of the first ``size`` groups, followed by ``npad`` ones of zero weight."""
    positions = jnp.pad(positions[:size], ((0, npad), (0, 0)), mode='edge')
    values = jnp.pad(values[:size], ((0, npad), (0, 0)))
    # The labels and bitwise weights are integers, stored bit for bit
    return positions, [values[:, icolumn].view(dtype) for icolumn, dtype in enumerate(dtypes)]


symmetrize_poles = partial(numpy.symmetrize_poles, np=jnp)


@default_sharding_mesh
def count2(*particles: Particles, battrs: BinAttrs, wattrs: WeightAttrs = None, sattrs: SelectionAttrs = None,
           spattrs: SplitAttrs = None, mattrs: MeshAttrs = None, backend=None, tuning: dict = None, gattrs: GroupAttrs = None, sharding_mesh=None):
    """
    Perform two-point pair counts with the CUDA or CPU FFI backend, following jax's platform.

    Parameters
    ----------
    *particles : Particles
        Exactly two Particles instances to correlate (positions, optional weights/spin/bitwise).
        For an auto-correlation, pass the same instance twice: the CPU backend then visits each pair once,
        for the same counts.
    battrs : BinAttrs
        Binning specification (edges/shape) for the pair counts.
    wattrs : WeightAttrs, optional
        Weight attributes (spin, angular, bitwise). If None, a default WeightAttrs()
        (no weights) is used.
    sattrs : SelectionAttrs, optional
        Selection attributes to restrict pairs. If None, defaults to SelectionAttrs().
    spattrs : SplitAttrs, optional
        Split attributes (for jackknife). If None, defaults to SplitAttrs().
    mattrs : MeshAttrs, optional
        Mesh attributes (periodic, cellsize). If None, defaults to MeshAttrs().
    backend : str, optional
        'cuda' or 'cpu' (default: the CUCOUNT_BACKEND variable, else the backend of jax's platform).
    tuning : dict, optional
        Tuning options for the selected backend, as for :func:`cucount.numpy.count2`, except that an FFI call runs on
        one GPU: the CUDA backend takes ``nthreads`` 1 only, and several GPUs are reached by sharding.
        The CPU threads default to :func:`get_cpu_nthreads`.
    gattrs : GroupAttrs, optional
        Group attributes, to count groups of particles rather than the particles, as in :func:`cucount.numpy.count2`. Not in a jitted function.

    Returns
    -------
    result : dict
        Output of the native count2 call. A dict of named arrays: weight, preceded for particles with spin by
        weight_plus, weight_cross (one spinning catalogue) or weight_plus_plus, weight_plus_cross, weight_cross_cross (two).

    Note
    ----
    Computation is distributed if in the context of a sharding mesh:

    ```
    with create_sharding_mesh() as mesh:

        counts = count2(...)
    ```
    """
    assert jax.config.read("jax_enable_x64"), "for cucount you have to enable float64"
    assert len(particles) == 2
    numpy._check_count2(particles, battrs, wattrs, spattrs)
    if wattrs is None:
        wattrs = WeightAttrs()
    if sattrs is None:
        sattrs = SelectionAttrs()
    if spattrs is None:
        spattrs = SplitAttrs()
    wattrs.check(*particles)
    spattrs.check(*particles)
    if gattrs is not None:
        return numpy._count_grouped(count2, *particles, gattrs=gattrs, battrs=battrs, wattrs=wattrs, sattrs=sattrs, spattrs=spattrs, mattrs=mattrs,
                                    backend=backend, tuning=tuning, sharding_mesh=sharding_mesh)
    if mattrs is None:
        mattrs = MeshAttrs(*particles, sattrs=sattrs, battrs=battrs, backend=backend)
    count = partial(_dispatch, backend, 'count2', (mattrs._to_c(), battrs),
                    dict(wattrs=wattrs._to_c(), sattrs=sattrs, spattrs=spattrs, symmetric=particles[0] is particles[1]), tuning)
    if not sharding_mesh.axis_names:
        return count(*particles)
    return shard_map(lambda *particles: jax.lax.psum(count(*particles), sharding_mesh.axis_names), mesh=sharding_mesh,
                     in_specs=(P(sharding_mesh.axis_names), P(None)), out_specs=P(None))(*particles)


@default_sharding_mesh
def count3close(
    *particles: Particles,
    battrs12: BinAttrs,
    battrs13: BinAttrs,
    battrs23: BinAttrs = None,
    wattrs: WeightAttrs = None,
    sattrs12: SelectionAttrs = None,
    sattrs13: SelectionAttrs = None,
    sattrs23: SelectionAttrs = None,
    veto12: SelectionAttrs = None,
    veto13: SelectionAttrs = None,
    veto23: SelectionAttrs = None,
    close_pair: tuple[int, int] = (1, 2),
    nearer: bool = False,
    ells: list = None,
    mattrs1: MeshAttrs = None,
    mattrs2: MeshAttrs = None,
    mattrs3: MeshAttrs = None,
    backend=None,
    tuning: dict = None,
    gattrs: GroupAttrs = None,
    sharding_mesh=None,
    shard_particle: int = 1,
):
    """
    Perform close-triplet counts with the CUDA or CPU FFI backend, following jax's platform.

    The arguments are those of :func:`cucount.numpy.count3close`, without ``nthreads``; ``tuning`` is as for
    :func:`count2`. No ``gattrs`` in a jitted function.

    Parameters
    ----------
    sharding_mesh : optional
        JAX sharding mesh used for distributed execution.
    shard_particle : int, default=1
        Which particle catalog to shard across devices (1, 2, or 3).

    Returns
    -------
    dict
        Output of the native ``count3close`` call, typically ``{"weight": array}``.
    """
    assert jax.config.read("jax_enable_x64"), "for cucount you have to enable float64"
    assert len(particles) == 3
    assert shard_particle in (1, 2, 3)
    assert close_pair in [(1, 2), (1, 3), (2, 3)]
    numpy._check_count3(particles, battrs12, battrs13, battrs23, wattrs, close=True)

    if wattrs is None: wattrs = WeightAttrs()
    wattrs.check(*particles)
    if gattrs is not None:
        return numpy._count_grouped(count3close, *particles, gattrs=gattrs, battrs12=battrs12, battrs13=battrs13, battrs23=battrs23, wattrs=wattrs,
                                    sattrs12=sattrs12, sattrs13=sattrs13, sattrs23=sattrs23, veto12=veto12, veto13=veto13, veto23=veto23,
                                    close_pair=close_pair, nearer=nearer, ells=ells, mattrs1=mattrs1, mattrs2=mattrs2, mattrs3=mattrs3,
                                    backend=backend, tuning=tuning, sharding_mesh=sharding_mesh, shard_particle=shard_particle)
    # An unset selection keeps every pair, an unset veto drops none
    sattrs12, sattrs13, sattrs23, veto12, veto13, veto23 = [SelectionAttrs() if attrs is None else attrs
                                                           for attrs in (sattrs12, sattrs13, sattrs23, veto12, veto13, veto23)]
    mattrs1, mattrs2, mattrs3 = numpy._close_meshes(particles, (mattrs1, mattrs2, mattrs3), (sattrs12, sattrs13, sattrs23),
                                                    (battrs12, battrs13, battrs23), close_pair, backend=_resolve_backend(backend))

    count = partial(_dispatch, backend, 'count3close', (mattrs1._to_c(), mattrs2._to_c(), mattrs3._to_c(), battrs12, battrs13),
                    dict(battrs23=battrs23, wattrs=wattrs._to_c(), sattrs12=sattrs12, sattrs13=sattrs13, sattrs23=sattrs23,
                         veto12=veto12, veto13=veto13, veto23=veto23, close_pair=close_pair, nearer=nearer,
                         ells=[] if ells is None else ells), tuning)
    if not sharding_mesh.axis_names:
        return count(*particles)
    in_specs = [P(None)] * 3
    in_specs[shard_particle - 1] = P(sharding_mesh.axis_names)
    return shard_map(lambda *particles: jax.lax.psum(count(*particles), sharding_mesh.axis_names), mesh=sharding_mesh,
                     in_specs=tuple(in_specs), out_specs=P(None))(*particles)


@default_sharding_mesh
def count3(
    *particles: Particles,
    battrs12: BinAttrs,
    battrs13: BinAttrs,
    wattrs: WeightAttrs = None,
    sattrs12: SelectionAttrs = None,
    sattrs13: SelectionAttrs = None,
    veto12: SelectionAttrs = None,
    veto13: SelectionAttrs = None,
    mattrs1: MeshAttrs = None,
    mattrs2: MeshAttrs = None,
    mattrs3: MeshAttrs = None,
    ells: list = None,
    backend=None,
    tuning: dict = None,
    gattrs: GroupAttrs = None,
    sharding_mesh=None,
    shard_particle: int = 1,
):
    """
    Compute factorized 3-point counts around each primary catalog D1.

    For each primary particle :math:`D_1(\\vec{r}_1)`:

    - particles in :math:`D_2` are binned as a function of
      :math:`r_{12} = |\\vec{r}_2 - \\vec{r}_1|` to obtain
      :math:`w_2(r_{12})`
    - particles in :math:`D_3` are binned as a function of
      :math:`r_{13} = |\\vec{r}_3 - \\vec{r}_1|` to obtain
      :math:`w_3(r_{13})`
    - the total contribution

      .. math::

          w_1 \\, w_2(r_{12}) \\, w_3(r_{13})

      is accumulated

    Unlike :func:`count3close`, there is no binning or selection in
    :math:`r_{23}`. The count is therefore factorized into two independent
    pair counts around the same primary object.

    If ``battrs12`` and ``battrs13`` include a ``pole`` dimension
    (``VAR_POLE``), local-frame spherical harmonic projections are computed
    using the LOS of the primary particle as the local z-axis, following the
    same convention as :func:`count3close`.

    When ``D2`` and ``D3`` are the same ``Particles`` object, unsharded or
    with ``shard_particle=1``, and both legs share their binning, selection,
    veto and mesh, ``D2`` is binned once and serves both legs.

    Parameters
    ----------
    particles : Particles
        Three particle catalogs ``(D1, D2, D3)``.
    battrs12 : BinAttrs
        Binning definition for the ``(1, 2)`` pair.
    battrs13 : BinAttrs
        Binning definition for the ``(1, 3)`` pair.
    wattrs : WeightAttrs, optional
        Weight definitions (individual, bitwise, angular, etc.).
    sattrs12 : SelectionAttrs, optional
        Pair selection for the ``(1, 2)`` pair.
    sattrs13 : SelectionAttrs, optional
        Pair selection for the ``(1, 3)`` pair.
    veto12 : SelectionAttrs, optional
        Pair veto for the ``(1, 2)`` pair.
    veto13 : SelectionAttrs, optional
        Pair veto for the ``(1, 3)`` pair.
    mattrs1, mattrs2, mattrs3 : MeshAttrs, optional
        Mesh construction attributes for each catalog. If not provided,
        reasonable defaults are inferred from the corresponding binning and
        selection attributes.
    ells : list of tuples, optional
        Projections :math:`(\\ell_1, \\ell_2, m)` to compute, as in :func:`cucount.numpy.count3`.
        If ``None``, all the projections.
    backend : str, optional
        'cuda' or 'cpu' (default: the CUCOUNT_BACKEND variable, else the backend of jax's platform).
    tuning : dict, optional
        Tuning options for the selected backend, as for :func:`count2`.
    gattrs : GroupAttrs, optional
        Group attributes, to count groups of particles rather than the particles, as in :func:`cucount.numpy.count3`. Not in a jitted function.
    sharding_mesh : optional
        JAX sharding mesh used for distributed execution.
    shard_particle : int, default=1
        Which particle catalog to shard across devices (1, 2, or 3).

    Returns
    -------
    dict
        Output of the native ``count3`` call, typically ``{"weight": array}``.
    """
    assert jax.config.read("jax_enable_x64"), "for cucount you have to enable float64"
    assert len(particles) == 3
    assert shard_particle in (1, 2, 3)
    numpy._check_count3(particles, battrs12, battrs13, None, wattrs, close=False)

    if wattrs is None: wattrs = WeightAttrs()
    wattrs.check(*particles)
    if gattrs is not None:
        return numpy._count_grouped(count3, *particles, gattrs=gattrs, battrs12=battrs12, battrs13=battrs13, wattrs=wattrs, sattrs12=sattrs12, sattrs13=sattrs13,
                                    veto12=veto12, veto13=veto13, mattrs1=mattrs1, mattrs2=mattrs2, mattrs3=mattrs3, ells=ells,
                                    backend=backend, tuning=tuning, sharding_mesh=sharding_mesh, shard_particle=shard_particle)
    # An unset selection keeps every pair, an unset veto drops none
    sattrs12, sattrs13, veto12, veto13 = [SelectionAttrs() if attrs is None else attrs for attrs in (sattrs12, sattrs13, veto12, veto13)]
    if mattrs1 is None: mattrs1 = MeshAttrs(particles[0], sattrs=sattrs12, battrs=battrs12, backend=backend)
    if mattrs2 is None: mattrs2 = MeshAttrs(particles[1], sattrs=sattrs12, battrs=battrs12, backend=backend)
    if mattrs3 is None: mattrs3 = MeshAttrs(particles[2], sattrs=sattrs13, battrs=battrs13, backend=backend)

    # A shard of D2 or D3 is no longer the other catalog
    count = partial(_dispatch, backend, 'count3', (mattrs1._to_c(), mattrs2._to_c(), mattrs3._to_c(), battrs12, battrs13),
                    dict(wattrs=wattrs._to_c(), sattrs12=sattrs12, sattrs13=sattrs13, veto12=veto12, veto13=veto13,
                         ells=[] if ells is None else ells,
                         symmetric=particles[1] is particles[2] and (not sharding_mesh.axis_names or shard_particle == 1)),
                    tuning)
    if not sharding_mesh.axis_names:
        return count(*particles)
    in_specs = [P(None)] * 3
    in_specs[shard_particle - 1] = P(sharding_mesh.axis_names)
    return shard_map(lambda *particles: jax.lax.psum(count(*particles), sharding_mesh.axis_names), mesh=sharding_mesh,
                     in_specs=tuple(in_specs), out_specs=P(None))(*particles)


@default_sharding_mesh
def countn(*particles: Particles, n: int, battrs: BinAttrs, ells: list | dict, los: str = None, gap: float = 0., wattrs: WeightAttrs = None,
           sattrs: SelectionAttrs = None, veto: SelectionAttrs = None, mattrs: list = None, backend=None, tuning: dict = None, sharding_mesh=None):
    """
    Perform N-point counts on multipoles, for n = 3 to 6, with the CUDA or CPU FFI backend, following jax's platform.

    The arguments and the functions are those of :func:`cucount.numpy.countn`; ``tuning`` is as for :func:`count2`.

    Parameters
    ----------
    sharding_mesh : optional
        JAX sharding mesh used for distributed execution: the first catalog is split over the devices, the others are
        whole on each of them.

    Returns
    -------
    dict
        ``{"weight": array}``, of shape (sets of bins of :func:`cucount.numpy.countn_bins`, functions).
    """
    assert jax.config.read("jax_enable_x64"), "for cucount you have to enable float64"
    if wattrs is None: wattrs = WeightAttrs()
    particles, mattrs, kwargs = numpy._prepare_countn(particles, n, battrs, ells, los, gap, wattrs, sattrs, veto, mattrs, _resolve_backend(backend))
    count = partial(_dispatch, backend, 'countn', (*mattrs, battrs), kwargs, tuning)
    if not sharding_mesh.axis_names:
        return count(*particles)
    in_specs = (P(sharding_mesh.axis_names),) + (P(None),) * (len(particles) - 1)
    return shard_map(lambda *particles: jax.lax.psum(count(*particles), sharding_mesh.axis_names), mesh=sharding_mesh,
                     in_specs=in_specs, out_specs=P(None))(*particles)
