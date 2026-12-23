
from collections.abc import Callable
import functools
from functools import partial

import numpy as np
import jax
from jax import numpy as jnp
from jax import tree_util
from jax.experimental.shard_map import shard_map
from jax import sharding
from jax.experimental import mesh_utils
from jax.sharding import PartitionSpec as P

import os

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
from cucount.numpy import BinAttrs, SelectionAttrs, SplitAttrs, _make_list_weights, _format_positions, _format_values, _stack_values, count2_analytic, setup_logging, _setup_cucount_logging
from cucount import numpy


MAX_NBLOCKS = 256
MAX_NTHREADS_PER_BLOCK = 512


BACKENDS = ('cuda', 'cpu')
"""Backend selection, via a backend= keyword or the CUCOUNT_BACKEND variable.

The numpy frontend also accepts 'compare'; here there is nothing to compare
against inside a traced computation, so a run picks one backend and stays on
it. With neither given, see _resolve_backend().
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


# One FFI target per (entry point, backend), named alike: count2_cuda and
# count2_cpu, never a bare count2. A computation lowered before this carried
# the unqualified CUDA name and will not resolve against this build; jax lowers
# per process, so that only reaches an ahead-of-time export.
#
# The suffix, the module and the XLA platform name for each backend, in one
# place: the registration below and _resolve_ffi_backend both read it, so a
# target cannot be registered under one name and called under another.
_FFI_SUFFIX = {'cuda': '_cuda', 'cpu': '_cpu'}
_FFI_BACKENDS = {'cuda': (ffi_cudalib, 'CUDA'), 'cpu': (ffi_cpulib, 'cpu')}

for _name in ('count2', 'count3', 'count3close'):
    for _mode, (_module, _platform) in _FFI_BACKENDS.items():
        if _module is None:
            continue
        jax.ffi.register_ffi_target(_name + _FFI_SUFFIX[_mode],
                                    getattr(_module, _name)(), platform=_platform)
del _name, _mode, _module, _platform


def _resolve_ffi_backend(backend=None):
    """Return (mode, ffi module, target-name suffix) for the selected backend."""
    mode = _resolve_backend(backend)
    if mode == 'compare':
        raise ValueError("backend='compare' is a numpy-frontend mode; the jax "
                         "frontend runs one backend per computation")
    if mode not in BACKENDS:
        raise ValueError(f'backend must be one of {BACKENDS}, got {mode!r}')
    module = _FFI_BACKENDS[mode][0]
    if module is None:
        raise NotImplementedError(
            f'the {mode} JAX FFI module is not built; it needs the matching backend '
            f'(-DCUCOUNT_BUILD_{mode.upper()}=ON) and jax\'s FFI headers at build time')
    return mode, module, _FFI_SUFFIX[mode]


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
    """CPU threads each FFI call will use: the value set by :func:`set_cpu_nthreads`, else the default."""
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

    pass
    #_np = jnp  # cannot set, else got "ValueError: array is not writeable"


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

    _np = jnp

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

    @default_sharding_mesh
    def __init__(self, positions, weights=None, spin_values=None, splits=None, positions_type='pos', index_value=None, exchange=False, sharding_mesh=None):
        self.positions = _format_positions(positions, positions_type=positions_type, np=jnp)
        with_sharding = bool(sharding_mesh.axis_names)
        self.values, index_value = _format_values(weights=weights, spin_values=spin_values, splits=splits, index_value=index_value, np=jnp)
        self.index_value = IndexValue(**index_value)
        if not self.index_value('individual_weight'):
            # Let's add weights in any case (required arguments to count2)
            self.values = [jnp.ones_like(self.positions, shape=self.positions.shape[0])] + self.values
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


symmetrize_poles = partial(numpy.symmetrize_poles, np=jnp)




def _count2_no_shard(*particles: Particles, mattrs: MeshAttrs, battrs: BinAttrs, wattrs: WeightAttrs = None,
                     sattrs: SelectionAttrs = None, spattrs: SplitAttrs = None, symmetric=False, backend=None):
    mode, ffi_module, suffix = _resolve_ffi_backend(backend)
    if mode == 'cpu':
        ffi_module.set_nthreads(get_cpu_nthreads())
    mattrs._to_c()
    ffi_module.set_count2_attrs(
        mattrs._to_c(), battrs, wattrs=wattrs._to_c(), sattrs=sattrs, spattrs=spattrs
    )
    for i, p in enumerate(particles):
        ffi_module.set_index_value(i, **p.index_value._to_c())

    dtype = jnp.float64
    names, shape = ffi_module.get_count2_layout()
    shape = tuple(shape)
    size = int(np.prod(shape, dtype=int))

    res_type = jax.ShapeDtypeStruct((len(names) * size,), dtype)

    if mode == 'cpu':
        # The scratch buffer is device memory the CUDA handler carves its
        # allocations out of; the CPU handler allocates its own and ignores it.
        buffer_type = jax.ShapeDtypeStruct((1,), dtype)
        call = jax.ffi.ffi_call('count2' + suffix, (res_type, buffer_type))
        args = sum(([p.positions, _stack_values(p.values, np=jnp)] for p in particles),
                   start=[])
        counts = call(*args, symmetric=symmetric)[0]
        return {name: counts[iweight * size:(iweight + 1) * size].reshape(shape)
                for iweight, name in enumerate(names)}

    # Max values
    nblocks = MAX_NBLOCKS

    # Two meshes
    meshsize = mattrs.meshsize.prod()
    meshsize2 = 2 * meshsize

    # Estimate buffer size
    bufsize = 0

    # Buffer for mesh
    # nparticles, cumnparticles
    bufsize += 2 * meshsize2

    # index, positions, spositions, values
    bufsize += sum(particle.positions.shape[0] for particle in particles)
    bufsize += 2 * sum(particle.positions.size for particle in particles)
    bufsize += sum(particle.index_value.size * particle.positions.shape[0] for particle in particles)

    # Buffer for recursive scan
    bufsize += 2 * 2 * (meshsize + 1024 - 1) // 1024

    # Buffer for angular upweights
    if wattrs.angular is not None:
        bufsize += 2 * wattrs.angular.weight.size + 1

    # Buffer for bitwise correction
    if wattrs.bitwise is not None and wattrs.bitwise.p_correction_nbits is not None:
        bufsize += wattrs.bitwise.p_correction_nbits.size

    # Buffer for count2: edges
    bufsize += sum(s + 1 for s in shape[-battrs.ndim:])

    # Buffer for count2: nblocks * counts
    bufsize += nblocks * len(names) * size

    buffer_type = jax.ShapeDtypeStruct((bufsize,), dtype)
    call = jax.ffi.ffi_call("count2" + suffix, (res_type, buffer_type))

    args = sum(
        ([particle.positions, _stack_values(particle.values, np=jnp)] for particle in particles),
        start=[],
    )
    counts = call(*args)[0]

    return {
        name: counts[iweight * size:(iweight + 1) * size].reshape(shape)
        for iweight, name in enumerate(names)
    }


@default_sharding_mesh
def count2(*particles: Particles, battrs: BinAttrs, wattrs: WeightAttrs = None, sattrs: SelectionAttrs = None,
           spattrs: SplitAttrs = None, mattrs: MeshAttrs = None, backend=None, sharding_mesh=None):
    """
    Perform two-point pair counts using the native cucount library.

    This is a thin frontend that prepares Python-side Particles and Weight/Selection
    attributes and calls the underlying cucountlib.cuda.count2 implementation
    (GPU-accelerated C/C++/CUDA).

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
    mattrs : MeshAttrs, optional
        Mesh attributes (periodic, cellsize). If None, defaults to MeshAttrs().

    Returns
    -------
    result : dict
        Output of the native count2 call. A dict of named arrays (e.g. weight, weight_plus, weight_cross, etc.).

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
    _setup_cucount_logging()
    if wattrs is None:
        wattrs = WeightAttrs()
    if sattrs is None:
        sattrs = SelectionAttrs()
    if spattrs is None:
        spattrs = SplitAttrs()
    if mattrs is None:
        mattrs = MeshAttrs(*particles, sattrs=sattrs, battrs=battrs, backend=backend)
    wattrs.check(*particles)
    spattrs.check(*particles)
    count2 = _count2 = partial(
        _count2_no_shard, mattrs=mattrs, battrs=battrs, wattrs=wattrs, sattrs=sattrs,
        spattrs=spattrs, symmetric=particles[0] is particles[1], backend=backend
    )
    if sharding_mesh.axis_names:
        count2 = shard_map(
            lambda *particles: jax.lax.psum(_count2(*particles), sharding_mesh.axis_names),
            mesh=sharding_mesh,
            in_specs=(P(sharding_mesh.axis_names), P(None)),
            out_specs=P(None),
        )
    return count2(*particles)




def _count3close_no_shard(
    *particles: Particles,
    mattrs1: MeshAttrs,
    mattrs2: MeshAttrs,
    mattrs3: MeshAttrs,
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
    backend=None,
):
    assert len(particles) == 3
    mode, ffi_module, suffix = _resolve_ffi_backend(backend)
    if mode == 'cpu':
        ffi_module.set_nthreads(get_cpu_nthreads())

    ffi_module.set_count3close_attrs(
        mattrs1._to_c(),
        mattrs2._to_c(),
        mattrs3._to_c(),
        battrs12,
        battrs13,
        battrs23,
        wattrs=wattrs._to_c(),
        sattrs12=sattrs12,
        sattrs13=sattrs13,
        sattrs23=sattrs23,
        veto12=veto12,
        veto13=veto13,
        veto23=veto23,
        close_pair=close_pair,
        # nearer and ells are passed only when set, so that a build without them still runs the rest
        **({'nearer': True} if nearer else {}),
        **({'ells': ells} if ells is not None else {}),
    )

    for i, p in enumerate(particles):
        ffi_module.set_count3close_index_value(i, **p.index_value._to_c())

    dtype = jnp.float64

    names, shape = ffi_module.get_count3close_layout()
    shape = tuple(shape)
    size = int(np.prod(shape, dtype=int))

    res_type = jax.ShapeDtypeStruct((len(names) * size,), dtype)

    nblocks = MAX_NBLOCKS

    meshsize1 = int(np.prod(mattrs1.meshsize))
    meshsize2 = int(np.prod(mattrs2.meshsize))
    meshsize3 = int(np.prod(mattrs3.meshsize))

    bufsize = 0
    bufsize += 2 * (meshsize1 + meshsize2 + meshsize3)

    bufsize += sum(particle.positions.shape[0] for particle in particles)
    bufsize += 2 * sum(particle.positions.size for particle in particles)
    bufsize += sum(particle.index_value.size * particle.positions.shape[0] for particle in particles)

    bufsize += 2 * ((meshsize1 + 1024 - 1) // 1024)
    bufsize += 2 * ((meshsize2 + 1024 - 1) // 1024)
    bufsize += 2 * ((meshsize3 + 1024 - 1) // 1024)

    if wattrs.angular is not None:
        bufsize += 2 * wattrs.angular.weight.size + 1

    if wattrs.bitwise is not None and wattrs.bitwise.p_correction_nbits is not None:
        bufsize += wattrs.bitwise.p_correction_nbits.size

    for battrs in [battrs12, battrs13, battrs23]:
        if battrs is None: continue
        # The edges are copied to the device, and for a theta leg their cosines too
        bufsize += (1 + ('theta' in battrs.varnames)) * sum(s + 1 for s in battrs.shape)

    bufsize += nblocks * len(names) * size

    # The scratch buffer is device memory the CUDA handler carves its
    # allocations out of; the CPU handler allocates its own and ignores it.
    buffer_type = jax.ShapeDtypeStruct((1 if mode == "cpu" else bufsize,), dtype)
    call = jax.ffi.ffi_call("count3close" + suffix, (res_type, buffer_type))

    args = sum(
        ([particle.positions, _stack_values(particle.values, np=jnp)] for particle in particles),
        start=[],
    )
    counts = call(*args)[0]

    return {
        name: counts[iweight * size:(iweight + 1) * size].reshape(shape)
        for iweight, name in enumerate(names)
    }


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
    sharding_mesh=None,
    shard_particle: int = 1,
):
    assert jax.config.read("jax_enable_x64"), "for cucount you have to enable float64"
    assert len(particles) == 3
    assert shard_particle in (1, 2, 3)
    # the kernel clamps ell silently past ELLMAX -- fail loudly instead
    numpy.check_kernel_ells(battrs12, battrs13, battrs23)

    _setup_cucount_logging()

    if wattrs is None:
        wattrs = WeightAttrs()

    if sattrs12 is None:
        sattrs12 = SelectionAttrs()
    if sattrs13 is None:
        sattrs13 = SelectionAttrs()
    if sattrs23 is None:
        sattrs23 = SelectionAttrs()

    if veto12 is None:
        veto12 = SelectionAttrs()
    if veto13 is None:
        veto13 = SelectionAttrs()
    if veto23 is None:
        veto23 = SelectionAttrs()

    assert close_pair in [(1, 2), (1, 3), (2, 3)]

    # Which pair the default meshes are sized for, as cucount.numpy.count3close:
    # an older CPU module walks every close pair from particle 1, and needs the
    # (1, 2) sizing whatever close_pair says (see numpy._close_mesh_pair).
    mode, ffi_module, _ = _resolve_ffi_backend(backend)
    cpu_module = ffi_module if mode == 'cpu' else None
    mesh_pair = numpy._close_mesh_pair(close_pair, cpu_module)

    if mattrs1 is None:
        mattrs1 = MeshAttrs(
            particles[0],
            sattrs=sattrs13 if mesh_pair == (1, 3) else sattrs12,
            battrs=battrs13 if mesh_pair == (1, 3) else battrs12,
            backend=backend,
        )

    if mattrs2 is None:
        mattrs2 = MeshAttrs(
            particles[1],
            sattrs=sattrs23 if mesh_pair == (2, 3) else sattrs12,
            battrs=battrs23 if mesh_pair == (2, 3) else battrs12,
            backend=backend,
        )

    if mattrs3 is None:
        mattrs3 = MeshAttrs(
            particles[2],
            sattrs=sattrs23 if mesh_pair == (2, 3) else sattrs13,
            battrs=battrs23 if mesh_pair == (2, 3) else battrs13,
            backend=backend,
        )

    # The defaults above are already wide enough; this catches a mesh passed
    # in by hand, which the CPU traversal would otherwise walk too narrowly.
    if mode == 'cpu':
        numpy._check_close_meshes(close_pair, mattrs1, mattrs2, mattrs3, sattrs12, sattrs13, sattrs23,
                                  battrs12, battrs13, battrs23, cpu_module=cpu_module)

    wattrs.check(*particles)

    _count3close = partial(
        _count3close_no_shard,
        mattrs1=mattrs1,
        mattrs2=mattrs2,
        mattrs3=mattrs3,
        battrs12=battrs12,
        battrs23=battrs23,
        battrs13=battrs13,
        wattrs=wattrs,
        sattrs12=sattrs12,
        sattrs13=sattrs13,
        sattrs23=sattrs23,
        veto12=veto12,
        veto13=veto13,
        veto23=veto23,
        close_pair=close_pair,
        nearer=nearer,
        ells=ells,
        backend=backend,
    )

    count3close_fn = _count3close

    if sharding_mesh.axis_names:
        in_specs = [P(None), P(None), P(None)]
        in_specs[shard_particle - 1] = P(sharding_mesh.axis_names)

        count3close_fn = shard_map(
            lambda *particles: jax.lax.psum(
                _count3close(*particles),
                sharding_mesh.axis_names,
            ),
            mesh=sharding_mesh,
            in_specs=tuple(in_specs),
            out_specs=P(None),
        )

    return count3close_fn(*particles)




def _count3_no_shard(
    *particles: Particles,
    mattrs1: MeshAttrs,
    mattrs2: MeshAttrs,
    mattrs3: MeshAttrs,
    battrs12: BinAttrs,
    battrs13: BinAttrs,
    wattrs: WeightAttrs = None,
    sattrs12: SelectionAttrs = None,
    sattrs13: SelectionAttrs = None,
    veto12: SelectionAttrs = None,
    veto13: SelectionAttrs = None,
    ells: list = None,
    symmetric: bool = False,
    backend=None,
):
    assert len(particles) == 3
    mode, ffi_module, suffix = _resolve_ffi_backend(backend)
    if mode == 'cpu':
        ffi_module.set_nthreads(get_cpu_nthreads())

    ffi_module.set_count3_attrs(
        mattrs1._to_c(),
        mattrs2._to_c(),
        mattrs3._to_c(),
        battrs12,
        battrs13,
        wattrs=wattrs._to_c(),
        sattrs12=sattrs12,
        sattrs13=sattrs13,
        veto12=veto12,
        veto13=veto13,
        # ells and symmetric are passed only when set, so that a build without them still runs the rest
        **({'ells': ells} if ells is not None else {}),
        **({'symmetric': True} if symmetric else {}),
    )

    for i, p in enumerate(particles):
        ffi_module.set_count3_index_value(i, **p.index_value._to_c())

    dtype = jnp.float64

    names, shape = ffi_module.get_count3_layout()
    shape = tuple(shape)
    size = int(np.prod(shape, dtype=int))

    res_type = jax.ShapeDtypeStruct((len(names) * size,), dtype)

    meshsize1 = int(np.prod(mattrs1.meshsize))
    meshsize2 = int(np.prod(mattrs2.meshsize))
    meshsize3 = int(np.prod(mattrs3.meshsize))

    bufsize = 0
    bufsize += 2 * (meshsize1 + meshsize2 + meshsize3)

    bufsize += sum(particle.positions.shape[0] for particle in particles)
    bufsize += 2 * sum(particle.positions.size for particle in particles)
    bufsize += sum(
        particle.index_value.size * particle.positions.shape[0]
        for particle in particles
    )

    bufsize += 2 * ((meshsize1 + 1024 - 1) // 1024)
    bufsize += 2 * ((meshsize2 + 1024 - 1) // 1024)
    bufsize += 2 * ((meshsize3 + 1024 - 1) // 1024)

    if wattrs.angular is not None:
        bufsize += 2 * wattrs.angular.weight.size + 1

    if wattrs.bitwise is not None and wattrs.bitwise.p_correction_nbits is not None:
        bufsize += wattrs.bitwise.p_correction_nbits.size

    bufsize += sum(s + 1 for s in battrs12.shape)
    bufsize += sum(s + 1 for s in battrs13.shape)

    # The CUDA count3 takes the list of primaries, the histograms of a batch of them and their products from the buffer
    if mode != "cpu":
        bufsize += ffi_module.get_count3_scratch_size(particles[0].positions.shape[0])

    # The scratch buffer is device memory the CUDA handler carves its
    # allocations out of; the CPU handler allocates its own and ignores it.
    buffer_type = jax.ShapeDtypeStruct((1 if mode == "cpu" else bufsize,), dtype)
    call = jax.ffi.ffi_call("count3" + suffix, (res_type, buffer_type))

    args = sum(
        ([particle.positions, _stack_values(particle.values, np=jnp)] for particle in particles),
        start=[],
    )
    counts = call(*args)[0]

    return {
        name: counts[iweight * size:(iweight + 1) * size].reshape(shape)
        for iweight, name in enumerate(names)
    }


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
    sharding_mesh : optional
        JAX sharding mesh used for distributed execution.
    shard_particle : int, default=1
        Which particle catalog to shard across devices (1, 2, or 3).

    Returns
    -------
    dict
        Output of the native ``count3`` call, typically ``{"weight": array}``.
    """
    # the kernel clamps ell silently past ELLMAX -- fail loudly instead
    numpy.check_kernel_ells(battrs12, battrs13)

    assert jax.config.read("jax_enable_x64"), "for cucount you have to enable float64"
    assert len(particles) == 3
    assert shard_particle in (1, 2, 3)

    _setup_cucount_logging()

    if wattrs is None:
        wattrs = WeightAttrs()

    if sattrs12 is None:
        sattrs12 = SelectionAttrs()
    if sattrs13 is None:
        sattrs13 = SelectionAttrs()

    if veto12 is None:
        veto12 = SelectionAttrs()
    if veto13 is None:
        veto13 = SelectionAttrs()

    if mattrs1 is None:
        mattrs1 = MeshAttrs(particles[0], sattrs=sattrs12, battrs=battrs12, backend=backend)
    if mattrs2 is None:
        mattrs2 = MeshAttrs(particles[1], sattrs=sattrs12, battrs=battrs12, backend=backend)
    if mattrs3 is None:
        mattrs3 = MeshAttrs(particles[2], sattrs=sattrs13, battrs=battrs13, backend=backend)

    wattrs.check(*particles)

    _count3 = partial(
        _count3_no_shard,
        mattrs1=mattrs1,
        mattrs2=mattrs2,
        mattrs3=mattrs3,
        battrs12=battrs12,
        battrs13=battrs13,
        wattrs=wattrs,
        sattrs12=sattrs12,
        sattrs13=sattrs13,
        veto12=veto12,
        veto13=veto13,
        ells=ells,
        # A shard of D2 or D3 is no longer the other catalog.
        symmetric=particles[1] is particles[2] and (not sharding_mesh.axis_names or shard_particle == 1),
        backend=backend,
    )

    count3_fn = _count3

    if sharding_mesh.axis_names:
        in_specs = [P(None), P(None), P(None)]
        in_specs[shard_particle - 1] = P(sharding_mesh.axis_names)

        count3_fn = shard_map(
            lambda *particles: jax.lax.psum(
                _count3(*particles),
                sharding_mesh.axis_names,
            ),
            mesh=sharding_mesh,
            in_specs=tuple(in_specs),
            out_specs=P(None),
        )

    return count3_fn(*particles)