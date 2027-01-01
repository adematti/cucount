import sys
import time
import logging
import functools
import itertools
import math
import operator
import os
import warnings
from dataclasses import dataclass, asdict

import numpy as np

from cucountlib import attrs as cucount_attrs

logger = logging.getLogger('cucount')


BACKENDS = ('cuda', 'cpu')
"""Backends selected with the backend= keyword or the CUCOUNT_BACKEND variable.

With neither given, the backend is 'cuda' when this build has it and the process sees a GPU, else 'cpu'.
"""

# Either extension may be absent, and this module serves whichever is there:
# a -DCUCOUNT_BUILD_CUDA=OFF build still serves backend='cpu'.
try:
    from cucountlib import cuda as cudalib
except ImportError:  # -DCUCOUNT_BUILD_CUDA=OFF, or the CUDA libraries are missing
    cudalib = None

try:
    from cucountlib import cpu as cpulib
except ImportError:  # -DCUCOUNT_BUILD_CPU=OFF
    cpulib = None


def cuda_available():
    """Return whether this build has the CUDA backend."""
    return cudalib is not None


def cpu_available():
    """Return whether this build has the CPU backend."""
    return cpulib is not None


def cpu_nthreads():
    """Return the number of CPU threads the CPU backend uses by default: CUCOUNT_CPU_NTHREADS, else the affinity mask."""
    nthreads = os.environ.get('CUCOUNT_CPU_NTHREADS')
    return int(nthreads) if nthreads else len(os.sched_getaffinity(0))


CUDA_TUNING_KEYS = ('nthreads',)
"""Tuning keys the CUDA backend accepts through the tuning= keyword: ``nthreads``, the number of GPUs of the node to run on.

A JAX FFI call runs on one GPU, so :mod:`cucount.jax` takes ``nthreads`` 1 only: there, several GPUs are reached by
sharding.
"""

CPU_TUNING_KEYS = ('nthreads', 'isa', 'scatter', 'float32')
"""Tuning keys the CPU backend accepts through the tuning= keyword, of :mod:`cucount.numpy` and :mod:`cucount.jax` alike.

``nthreads`` sets the number of CPU threads (default: CUCOUNT_CPU_NTHREADS, else the affinity mask; in
:mod:`cucount.jax`, :func:`cucount.jax.get_cpu_nthreads`).
``isa`` pins a Highway target for the call, e.g. 'AVX2' (default: automatic). The target is process-wide, so a pinned
count waits for the counts in flight and holds back the next ones until it ends.
``scatter`` picks the accumulation strategy of count2, 'scalar' (default) or 'binmajor'.
``float32`` runs the count2 geometry in single precision (default: False), for twice the lanes per vector, while the
accumulators stay double. Pairs near a bin edge can then land in the neighbouring bin, so results differ at roughly
the per-cent level.
"""

_TUNING_KEYS = {'cuda': CUDA_TUNING_KEYS, 'cpu': CPU_TUNING_KEYS}

KERNEL_ELLMAX = 7
"""Mirrors ELLMAX in include/common.h, the largest multipole of the triplet counts."""


COUNTN_ORDERS = (3, 4, 5, 6)
"""Numbers of points of the N-point counts."""


def check_kernel_ells(*battrs_or_ells):
    """
    Raise if any requested multipole exceeds what the triplet counts compute.

    Parameters
    ----------
    battrs_or_ells : BinAttrs, list, None
        Binnings with a pole axis, or lists of multipoles; None entries are skipped.
    """
    ells = [ell for battrs in battrs_or_ells if battrs is not None for ell in _get_ells(battrs)]
    if ells and max(ells) > KERNEL_ELLMAX:
        raise ValueError(
            f'requested multipoles up to ell = {max(ells)}, but the count3/count3close kernels support only '
            f'ell <= {KERNEL_ELLMAX} (ELLMAX in include/common.h). Lower the requested multipoles, or rebuild cucount '
            f'with a larger ELLMAX.')


def _resolve_backend(backend=None):
    """Return the backend to run: the argument, else $CUCOUNT_BACKEND, else 'cuda' when this
    build has the CUDA backend and the process sees a GPU, else 'cpu'.

    Naming a backend does not require it to be built: MeshAttrs resolves a name only to pick its cell size, and a mesh
    outlives the choice of kernel.
    """
    mode = backend or os.environ.get('CUCOUNT_BACKEND')
    if not mode:
        mode = 'cuda' if cudalib is not None and (cpulib is None or cudalib.device_count()) else 'cpu'
    mode = mode.lower()
    if mode not in BACKENDS:
        raise ValueError(f'backend must be one of {BACKENDS}, got {mode!r}')
    return mode


def _resolve_tuning(mode, tuning, nthreads=1, count2=True):
    """Return (cuda_tuning, cpu_tuning) for the resolved backend mode.

    ``tuning`` is a flat dict addressed to the selected backend. Each backend rejects the keys it does not know by
    name, and the CPU one an ISA it cannot run, before any kernel runs; ``scatter`` and ``float32`` are count2 keys
    only. A key set to None takes its default.
    """
    tuning = dict(tuning or {})
    if mode == 'cuda':
        cuda, cpu = tuning, {}
    else:
        cuda, cpu = {}, tuning
    if nthreads != 1:
        warnings.warn("nthreads= is deprecated: pass tuning={'nthreads': ...} instead "
                      "(addressed to the selected backend, so it no longer only means GPUs)",
                      DeprecationWarning, stacklevel=3)
        cuda.setdefault('nthreads', nthreads)
    for backend, backend_tuning in [('cuda', cuda), ('cpu', cpu)]:
        accepted = [key for key in _TUNING_KEYS[backend] if count2 or key not in ('scatter', 'float32')]
        unknown = set(backend_tuning) - set(accepted)
        if unknown:
            raise ValueError(f'{backend.upper()} backend tuning: unknown keys {sorted(unknown)}; accepted: {accepted}')
    isa = cpu.get('isa')
    if isa is not None and cpulib is not None and isa not in cpulib.available_targets():
        raise ValueError(f'CPU backend tuning: ISA {isa!r} unknown or unavailable; available: {cpulib.available_targets()}')
    return tuple({key: value for key, value in backend_tuning.items() if value is not None} for backend_tuning in (cuda, cpu))


MAX_POLE = 8
"""Mirrors MAX_POLE in include/common.h, the size of the count2 Legendre cache."""


def _check_count2(particles, battrs, wattrs, spattrs):
    """Raise for a count2 request neither kernel can serve, by name and before a backend is chosen."""
    for name, los in zip(battrs.varnames, battrs.losnames):
        if name in ['mu', 'rp', 'pi', 'pole'] and not los:
            raise ValueError(f'the {name} axis needs a line of sight (midpoint, firstpoint, endpoint, x, y or z)')
    # Both count2 kernels hold the ell list in a buffer of MAX_POLE + 2, and index a Legendre cache of MAX_POLE + 1 by ell
    ells = _get_ells(battrs)
    if len(ells) > MAX_POLE + 2:
        raise ValueError(
            f'{len(ells)} multipoles requested, but both count2 kernels hold the ell list '
            f'in a buffer of {MAX_POLE + 2} (MAX_POLE + 2 in include/common.h)')
    if ells and max(ells) > MAX_POLE:
        raise ValueError(
            f'multipoles up to ell = {max(ells)} requested, but both count2 kernels '
            f'index a Legendre cache of {MAX_POLE + 1} entries by ell, so ell <= {MAX_POLE} '
            f'(MAX_POLE in include/common.h). Raise MAX_POLE and rebuild to go higher.')

    for particle in particles:
        sizes = dict(particle.index_value._sizes)
        if sizes.get('spin') and sizes['spin'] != 2:
            raise ValueError(
                f'spin with {sizes["spin"]} components, but the projection both kernels share '
                'takes exactly 2')
    nbitwise = [dict(particle.index_value._sizes).get('bitwise_weight', 0) for particle in particles]
    if len(set(nbitwise)) > 1:
        raise ValueError(
            f'catalogues carry {nbitwise} bitwise weights; both kernels pair them column by '
            'column, so the counts must match')

    angular = getattr(wattrs, 'angular', None)
    ndim = 0 if angular is None or angular.weight is None else angular.weight.ndim
    if ndim and ndim != 1:
        raise ValueError(
            f'{ndim}-dimensional angular weights, but count2 has one angle per pair and both '
            'kernels look the upweight up against a single cos(theta)')

    if getattr(spattrs, 'size', 0) > 1 and not all(
            dict(particle.index_value._sizes).get('split') for particle in particles):
        raise ValueError('jackknife splits need a split label on both catalogues')


def _check_count3(particles, battrs12, battrs13, battrs23, wattrs, close, spattrs=None):
    """Raise for a count3 / count3close request neither kernel can serve, by name and before a backend is chosen."""
    poles = []
    for name, battrs in [('battrs12', battrs12), ('battrs13', battrs13)]:
        names = list(battrs.varnames)
        if names[:1] not in (['s'], ['theta']):
            raise ValueError(
                f'{name} bins in {names}, but both triplet kernels bin a leg in s or theta')
        if len(names) > 2 or (len(names) == 2 and names[1] != 'pole'):
            raise ValueError(
                f'{name} bins in {names}, but a triplet leg takes one separation axis and an '
                'optional multipole axis')
        poles.append(len(names) == 2)
    if poles[0] != poles[1]:
        raise ValueError(
            'a multipole axis on one triplet leg only: both legs carry one, or neither')
    if poles[0]:
        check_kernel_ells(battrs12, battrs13)

    if battrs23 is not None and list(battrs23.varnames) not in (['s'], ['theta']):
        raise ValueError(
            f'battrs23 bins in {list(battrs23.varnames)}, but the (2, 3) axis bins in s or theta')

    angular = getattr(wattrs, 'angular', None)
    ndim = 0 if angular is None or angular.weight is None else angular.weight.ndim
    if ndim and not close:
        raise ValueError('neither count3 kernel applies angular weights; they belong to count3close')
    if ndim and ndim != 3:
        raise ValueError(
            f'{ndim}-dimensional angular weights, but count3close indexes the table by the '
            "triangle's three cos(theta)")

    bitwise = getattr(wattrs, 'bitwise', None)
    if bitwise is not None and getattr(bitwise, 'weights', None):
        raise ValueError('neither triplet kernel applies bitwise weights')
    nsplits = getattr(spattrs, 'nsplits', 0)
    for particle in particles:
        if bool(dict(particle.index_value._sizes).get('split')) != bool(nsplits):
            raise ValueError('split labels and SplitAttrs go together, on the three catalogues; count3close has no splits')
        if nsplits:
            labels = particle.get('split')[0]
            if labels.size and not (0 <= labels.min() and labels.max() < nsplits):
                raise ValueError(f'split labels must be in [0, {nsplits})')


def _get_lib(mode, lib):
    """Return the extension ``lib`` of the backend ``mode``, with the log level of the cucount logger."""
    # A backend that is not built is refused rather than replaced by the other one
    if lib is None:
        raise NotImplementedError(f'{mode.upper()} backend: not built (-DCUCOUNT_BUILD_{mode.upper()}=ON)')
    # Each extension keeps its own copy of the log level, so the one that runs takes that of the cucount logger
    lib.setup_logging(logging.getLevelName(logger.getEffectiveLevel()).lower())
    return lib


def _dispatch(mode, name, args, kwargs, cuda_tuning, cpu_tuning, cpu_kwargs=None):
    """Run the count ``name`` of the extension of the backend ``mode``, and return its named counts.

    ``args`` and ``kwargs`` go to the call on either backend, ``cpu_kwargs`` to the CPU one only.
    """
    lib = _get_lib(mode, {'cuda': cudalib, 'cpu': cpulib}[mode])
    if mode == 'cuda':
        # nthreads counts GPUs on the CUDA backend
        backend_kwargs = dict(nthreads=cuda_tuning.get('nthreads', 1))
    else:
        # The extension takes every tuning key, and pins the Highway target for the count itself
        backend_kwargs = {**(cpu_kwargs or {}), **cpu_tuning, 'nthreads': cpu_tuning.get('nthreads') or cpu_nthreads()}
    result, timings = getattr(lib, name)(*args, **kwargs, **backend_kwargs, return_timings=True)
    # On CUDA the devices run concurrently, so the timings are those of the slowest
    logger.debug(f'{mode} backend: mesh {timings[0] * 1e3:.1f} ms, count {timings[1] * 1e3:.1f} ms')
    return result


def setup_logging(level=logging.INFO, stream=sys.stdout, **kwargs):
    """
    Set up logging.

    Parameters
    ----------
    level : str, int, default=logging.INFO
        Logging level.
    stream : _io.TextIOWrapper, default=sys.stdout
        Where to stream.
    kwargs : dict
        Other arguments for :func:`logging.basicConfig`.
    """
    if isinstance(level, str): level = level.upper()
    start_time = time.time()

    class MyFormatter(logging.Formatter):

        def format(self, record):
            # Each record carries the time since logging was set up
            self._style._fmt = f'[{time.time() - start_time:09.2f}]  %(asctime)s %(name)-28s %(levelname)-8s %(message)s'
            return super().format(record)

    handler = logging.StreamHandler(stream=stream)
    handler.setFormatter(MyFormatter(datefmt='%m-%d %H:%M '))
    # force=True removes and closes the existing root handlers
    logging.basicConfig(level=level, handlers=[handler], force=True, **kwargs)


@dataclass
class AngularWeight:
    sep: list | None = None
    edges: list | None = None
    weight: np.ndarray | None = None
    _np = np

    def __init__(self, weight=None, **kwargs):
        self.weight = self._np.asarray(weight, dtype=self._np.float64)
        self.sep = None
        self.edges = None

        sep = kwargs.get("sep", None)
        edges = kwargs.get("edges", None)

        msg = "provide exactly one of sep or edges"
        assert (sep is None) != (edges is None), msg

        if sep is not None:
            sep = _make_list_weights(sep)
            self.sep = [self._np.asarray(arr, dtype=self._np.float64) for arr in sep]
            assert len(self.sep) == self.weight.ndim, (
                "provide a list of sep arrays, one for each dimension of weight"
            )
            for idim, arr in enumerate(self.sep):
                assert arr.ndim == 1, f"sep[{idim}] must be 1D"
                assert arr.shape[0] == self.weight.shape[idim], (
                    f"sep[{idim}] must have length weight.shape[{idim}]"
                )

        else:
            edges = _make_list_weights(edges)
            self.edges = [self._np.asarray(arr, dtype=self._np.float64) for arr in edges]
            assert len(self.edges) == self.weight.ndim, (
                "provide a list of edges arrays, one for each dimension of weight"
            )
            for idim, arr in enumerate(self.edges):
                assert arr.ndim == 1, f"edges[{idim}] must be 1D"
                assert arr.shape[0] == self.weight.shape[idim] + 1, (
                    f"edges[{idim}] must have length weight.shape[{idim}] + 1"
                )

    @property
    def tabulation(self):
        return "edges" if self.edges is not None else "sep"

    def tree_flatten(self):
        children = (getattr(self, self.tabulation), self.weight)
        aux_data = dict(tabulation=self.tabulation)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        tabulation, weight = children
        return cls(weight=weight, **{aux_data["tabulation"]: tabulation})

    def _to_c(self):
        """
        Return a C-friendly representation:
        - convert angular coordinates from degrees to cos(theta)
        - sort each axis independently
        - permute the weight array consistently across all dimensions
        """
        state = {"weight": np.array(self.weight, dtype=np.float64, copy=True)}

        axes = getattr(self, self.tabulation)
        converted = [np.cos(np.radians(axis)) for axis in axes]
        argsorts = [np.argsort(axis) for axis in converted]
        sorted_axes = [axis[idx] for axis, idx in zip(converted, argsorts)]

        weight = state["weight"]
        for idim in range(weight.ndim):
            idx = np.argsort(converted[idim] if self.tabulation == 'sep' else converted[idim][:-1])
            weight = np.take(weight, idx, axis=idim)

        state[self.tabulation] = [np.array(axis, dtype=np.float64) for axis in sorted_axes]
        state["weight"] = np.array(weight, dtype=np.float64)
        return state

    @property
    def ndim(self):
        return self.weight.ndim

    def __call__(self, sep):
        """
        Return angular weight for given separation(s) in degrees.

        Parameters
        ----------
        sep : scalar or sequence
            - If weight is 1D, sep may be a scalar or array.
            - If weight is ND, sep must provide one coordinate per dimension:
              e.g. (sep0, sep1, ..., sepN-1), where each entry may be scalar
              or broadcastable array.

        Returns
        -------
        weight : scalar or ndarray
        """
        state = self._to_c()
        weight = state["weight"]

        # Normalize input into one entry per angular dimension
        if self.weight.ndim == 1:
            if not isinstance(sep, (tuple, list)):
                sep = [sep]
        else:
            assert isinstance(sep, (tuple, list)), (f"for {self.weight.ndim}D angular weights, sep must be a tuple/list "
                f"with one entry per dimension")
            assert len(sep) == self.weight.ndim, (
                f"expected {self.weight.ndim} separation arrays, got {len(sep)}"
            )
        coords_in = list(sep)

        coords = [self._np.cos(self._np.radians(self._np.asarray(coord))) for coord in coords_in]
        coords = self._np.broadcast_arrays(*coords)

        if self.tabulation == "edges":
            edges = state["edges"]

            idxs = []
            mask = self._np.ones(coords[0].shape, dtype=bool)
            for coord, edge in zip(coords, edges):
                idx = self._np.digitize(coord, edge, right=False) - 1
                valid = (idx >= 0) & (idx < len(edge) - 1)
                idxs.append(self._np.where(valid, idx, 0))
                mask &= valid

            values = weight[tuple(idxs)]
            return self._np.where(mask, values, 1.0)

        else:
            seps = state["sep"]

            if self.weight.ndim == 1:
                return self._np.interp(coords[0], seps[0], weight, left=1.0, right=1.0)

            # Multilinear interpolation on a rectilinear grid
            idx0 = []
            frac = []
            mask = self._np.ones(coords[0].shape, dtype=bool)

            for coord, grid in zip(coords, seps):
                i0 = self._np.searchsorted(grid, coord, side="right") - 1
                valid = (i0 >= 0) & (i0 < len(grid) - 1)
                i0_safe = self._np.clip(i0, 0, len(grid) - 2)

                g0 = grid[i0_safe]
                g1 = grid[i0_safe + 1]
                t = (coord - g0) / (g1 - g0)

                idx0.append(i0_safe)
                frac.append(t)
                mask &= valid

            out = self._np.zeros(coords[0].shape, dtype=weight.dtype)

            # Sum over 2**ndim cell corners
            for corner in range(1 << self.weight.ndim):
                indices = []
                coeff = 1.0
                for idim in range(self.weight.ndim):
                    upper = (corner >> idim) & 1
                    indices.append(idx0[idim] + upper)
                    coeff = coeff * (frac[idim] if upper else (1.0 - frac[idim]))
                out = out + coeff * weight[tuple(indices)]

            return self._np.where(mask, out, 1.0)


@dataclass(init=False)
class BitwiseWeight(object):

    default_value: float = 0.
    nrealizations: float = 0.
    noffset: int = 0
    nalways: int = 0
    p_correction_nbits: np.ndarray = None
    _np = np

    def __init__(self, weights=None, nrealizations=None, default_value=0., noffset=None, nalways=0, p_correction_nbits=True):
        if weights is not None:
            assert all(np.issubdtype(weight.dtype, np.integer) for weight in weights)
            max_bits = sum(weight.dtype.itemsize for weight in weights) * 8
            if nrealizations is None: nrealizations = 1 + max_bits
        else:
            assert nrealizations is not None
            max_bits = nrealizations
        self.default_value = default_value
        self.nrealizations = nrealizations
        self.noffset = 1 if noffset is None else noffset
        self.nalways = nalways
        if isinstance(p_correction_nbits, bool):
            if p_correction_nbits:
                joint = joint_occurences(self.nrealizations, noffset=self.noffset + self.nalways, default_value=self.default_value)
                p_correction_nbits = np.ones((1 + max_bits,) * 2, dtype=np.float64)
                cmin, cmax = self.nalways, min(self.nrealizations - self.noffset, max_bits)
                for c1 in range(cmin, 1 + cmax):
                    for c2 in range(cmin, 1 + cmax):
                        p_correction_nbits[c1, c2] = joint[c1 - self.nalways][c2 - self.nalways] if c2 <= c1 else joint[c2 - self.nalways][c1 - self.nalways]
                        p_correction_nbits[c1, c2] /= (self.nrealizations / (self.noffset + c1) * self.nrealizations / (self.noffset + c2))
            else:
                p_correction_nbits = None
        self.p_correction_nbits = p_correction_nbits

    def tree_flatten(self):
        """
        JAX pytree flatten: put array-like child(ren) in `children` and scalars in `aux_data`.
        If p_correction_nbits is not None it must be returned as a child, otherwise children is empty.
        """
        # children must be array-like objects that JAX can handle
        children = (self.p_correction_nbits,)
        # aux_data must be a pure-Python (picklable) structure with the remaining fields
        aux_data = {name: getattr(self, name) for name in ['nrealizations', 'default_value', 'noffset', 'nalways']}
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """
        Reconstruct BitwiseWeight from aux_data and children produced by tree_flatten.
        """
        p_correction_nbits = children[0]
        return cls(**aux_data, p_correction_nbits=p_correction_nbits)

    def __call__(self, *bitwise_weights):
        """Return value of weights."""
        bitwise_weights = [reformat_bitarrays(*weights, dtype=np.uint64, copy=True, np=self._np) for weights in bitwise_weights]
        denom = self.noffset + sum(popcount(functools.reduce(operator.and_, weights), np=self._np) for weights in zip(*bitwise_weights))
        mask = denom == 0
        toret = self.nrealizations / self._np.where(mask, 1., denom)
        if len(bitwise_weights) > 1 and self.p_correction_nbits is not None:
            c = tuple(sum(popcount(weight, np=self._np) for weight in weights) for weights in bitwise_weights)
            toret = toret / self._np.asarray(self.p_correction_nbits)[c]
        toret = self._np.where(mask, self.default_value, toret)
        return toret

    def _to_c(self):
        state = asdict(self)
        state.pop('nalways')
        for name in ['p_correction_nbits']:
            if state[name] is None: state.pop(name)
            else: state[name] = np.array(state[name], dtype=np.float64)
        return state


@dataclass(init=False)
class WeightAttrs(object):

    spin: tuple = None
    angular: AngularWeight = None
    bitwise: BitwiseWeight = None

    def __init__(self, spin=None, angular=None, bitwise=None):
        self.spin = spin
        self.angular = AngularWeight(**angular) if isinstance(angular, dict) else angular
        self.bitwise = BitwiseWeight(**bitwise) if isinstance(bitwise, dict) else bitwise

    def tree_flatten(self):
        children = (self.angular, self.bitwise)
        aux_data = dict(spin=self.spin)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        angular, bitwise = children
        return cls(**aux_data, angular=angular, bitwise=bitwise)

    def _to_c(self):
        state = {}
        for name in ['angular', 'bitwise']:
            value = getattr(self, name)
            if value is not None:
                state[name] = value._to_c()
        for name in ['spin']:
            value = getattr(self, name)
            if value is not None:
                state[name] = value
        # A backend-neutral instance: the CUDA extensions load it through
        # pybind's foreign module_local casting.
        return cucount_attrs.WeightAttrs(**state)

    def check(self, *particles):
        if not particles:
            return
        for particle in particles:
            assert all(value.shape[0] == particle.size for value in particle.values), "All input value arrays should be of same length as positions"
            assert len(particle.index_value('individual_weight', return_type=list)) <= 1, "Only one individual weight is supported"
            assert len(particle.index_value('negative_weight', return_type=list)) <= 1, "Only one negative weight is supported"
        if self.spin is not None:
            assert len(self.spin) == len(particles), "Provide as many WeightAttrs.spin as Particles catalogs"
            assert all(bool(particle.get('spin')) == bool(spin) for spin, particle in zip(self.spin, particles)), "Provide spin_values whenever WeightAttrs.spin != 0"
        nbitwises = [len(particle.get('bitwise_weight')) for particle in particles]
        if any(nbitwises):
            assert self.bitwise is not None, 'Particles have bitwise weights, so provide bitwise to WeightAttrs'
        if self.bitwise is not None:
            assert all(nbitwise == nbitwises[0] for nbitwise in nbitwises), 'WeightAttrs.bitwise is not None, so Particles must have same bitwise weights'

    def __call__(self, *particles):
        """Return value of all weights."""
        weight = 1.
        for particle in particles:
            for value in particle.get('individual_weight'): weight *= value
        if self.bitwise:
            weight *= self.bitwise(*[particle.get('bitwise_weight') for particle in particles])
        if self.angular:
            angular = self.angular((0.,) * self.angular.ndim)
            weight *= angular
        negatives = [particle.get('negative_weight') for particle in particles]
        if all(negatives):
            negative = 1.
            for values in negatives:
                for value in values: negative *= value
            weight -= negative
        # Particles without weights weigh 1 each, as an array of their size
        if np.ndim(weight) == 0:
            weight = np.full(particles[0].size, weight)
        return weight


class SelectionAttrs(cucount_attrs.SelectionAttrs):
    """
    Provide selection:
    - theta = (min, max)  # in degrees
    """


class SplitAttrs(cucount_attrs.SplitAttrs):
    """
    Provide split attributes:
    - mode = 'jackknife', or 'matrix' for one histogram per ordered pair (:func:`count2`) or triplet (:func:`count3`) of labels,
      of shape (nsplits, nsplits, ...) or (nsplits, nsplits, nsplits, ...)
    - nsplits = total number of splits
    """
    def check(self, *particles):
        for particle in particles:
            if self.nsplits:
                assert len(particle.index_value('split', return_type=list)) == 1, 'splits must be provided when SplitAttrs is set'
            else:
                assert len(particle.index_value('split', return_type=list)) == 0, 'splits provided but SplitAttrs is not set'


class BinAttrs(cucount_attrs.BinAttrs):
    """
    Provide binning:
    - s = edge array or (min, max, step)
    - mu = (edge array or (min, max, step), line-of-sight (midpoint, firstpoint, endpoint, x, y, z))
    - rp = (edge array or (min, max, step), line-of-sight (midpoint, firstpoint, endpoint, x, y, z))
    - pi = (edge array or (min, max, step), line-of-sight (midpoint, firstpoint, endpoint, x, y, z))
    - theta = edge array or (min, max, step)  # in degrees
    Each bin is [lo, hi), except the last mu bin, which includes its upper edge: a pair along the line
    of sight (mu = 1 from one end, -1 from the other) is counted from both ends.
    """
    def edges(self, name=None):
        def edge(array, name):
            if name in ['pole', 'k']:
                return array
            return np.column_stack([array[:-1], array[1:]])
        if name is None:
            return {coord: edge(self.array[icoord], coord) for icoord, coord in enumerate(self.varnames)}
        if isinstance(name, list):
            return [self.edges(name) for name in name]
        index = self.varnames.index(name)
        return edge(self.array[index], name)

    def coords(self, name=None):
        def mid(array, name):
            if name in ['pole', 'k']:
                return array
            return (array[:-1] + array[1:]) / 2.
        if name is None:
            return {coord: mid(self.array[icoord], coord) for icoord, coord in enumerate(self.varnames)}
        if isinstance(name, list):
            return [self.coords(name) for name in name]
        index = self.varnames.index(name)
        return mid(self.array[index], name)

    @property
    def shape(self):
        return tuple(super().shape)


@dataclass(frozen=True)
class GroupAttrs(object):
    """
    Provide group attributes, to count groups of particles (:meth:`Particles.group`) rather than the particles, in a fraction of the time.

    Each separation bin (theta, s or rp) is counted with the largest cells that ``fraction`` and ``min_size`` allow, or with the particles themselves
    in the first bins and wherever the cells do not hold enough of them. The counts are those of the particles in expectation, whatever the bins,
    selections, weights and split labels, which the particles of a group share: the error is a noise, that decreases with ``fraction``, and is
    larger in bins narrower than the cells. For spin values, the signal is also averaged over the cells.
    This suits window functions, the pairs of randoms or angular upweights at large separations, and shear, whose noise is larger. It does not suit
    the clustering of data: a correlation function is a small difference of counts, and the noise can exceed its jackknife errors, and inflate them.
    Not for negative weights after bitwise weights, nor for bins in k.

    - fraction = largest side of the cells relative to the separation, i.e. to the lower edge of each separation bin and to the upper limits
      of the selections, in (0, 0.5]. For example, 0.2 for randoms in linear bins, 0.05 for shear in 20 logarithmic bins from 0.5 to 80 arcmin
    - min_size = smallest number of groups of a catalog: the cells stop growing with the separation before there are fewer groups, which would be too few
      for the noise at large separations, and a catalog of less than twice this size is not grouped
    - seed = seed of the draws of the positions of the groups; the scatter of the counts between seeds is the noise of the grouping
    - backend = 'cuda' or 'cpu', the backend that groups the particles, with the same groups; default: that of the counts. The CPU one can group
      catalogs that the memory of a GPU cannot hold
    - nthreads = number of threads of the CPU backend; default: :func:`cpu_nthreads`
    """
    fraction: float
    min_size: int = 10000
    seed: int = 0
    backend: str = None
    nthreads: int = None

    def __post_init__(self):
        # Beyond 1 / sqrt(3), the two particles of a pair could be in the same cell
        if not 0. < self.fraction <= 0.5:
            raise ValueError(f'fraction must be in (0, 0.5], got {self.fraction}')


def _mesh_reach(sattrs=None, battrs=None):
    """Return the (mesh type, smax) a leg bounded by these attrs needs.

    The rule MeshAttrs sizes itself by, lifted out so a caller can ask what a
    leg requires without building a mesh for it. The binning and the selection
    each bound the leg, so on any variable they share the tighter wins. smax
    is a distance for a cartesian mesh and cos(theta_max) for an angular one,
    matching what MeshAttrs.smax carries; it is None when nothing here bounds
    the leg, and the mesh then has to reach across the whole box.

    An angle that may reach 180 degrees, such as that of a theta-cut
    (theta_min, 180.), does not bound the leg. If the separation does, the mesh is
    cartesian: an angular one would have every pair of the sky examined.
    """
    limits = {}
    for attrs in [sattrs, battrs]:
        if attrs is None: continue
        for name, lim in zip(attrs.varnames, attrs.max):
            if name in limits: limits[name] = min(limits[name], lim)
            else: limits[name] = lim
    if limits.get('theta', 0.) >= 180. and ('s' in limits or ('rp' in limits and 'pi' in limits)):
        limits.pop('theta')

    mesh_type, mesh_smax = None, None
    for name, lim in limits.items():
        if name == 'theta':
            mesh_type = 'angular'
            mesh_smax = np.cos(np.radians(lim))
            break
        elif name == 's':
            mesh_type = 'cartesian'
            mesh_smax = lim
            break
        elif name in ['rp', 'pi', 'k']:
            mesh_type = 'cartesian'

    if mesh_smax is None and all(name in limits for name in ['rp', 'pi']):
        mesh_smax = (limits['rp']**2 + limits['pi']**2)**0.5
    return mesh_type, mesh_smax


def _close_meshes(particles, mattrs, sattrs, battrs, close_pair, backend=None):
    """
    Return the meshes of the three catalogues of a close-triplet count, building those not given.

    Each leg is bounded by its own binning and selection, and also by the other two legs together: angles on the
    sphere and separations, periodic ones included, are distances, so no side of a triangle is longer than the other
    two. A mesh is built for the leg the ``close_pair`` search walks it over: catalogue 1 for (1, 3) when close_pair
    is (1, 3), else (1, 2); catalogue 2 for (2, 3) when close_pair is (2, 3), else (1, 2); catalogue 3 for (2, 3) when
    close_pair is (2, 3), else (1, 3).

    Parameters
    ----------
    particles : list of 3 Particles
        The three catalogues.
    mattrs : list of 3 MeshAttrs
        Meshes given by the caller, None for those to build.
    sattrs : list of 3 SelectionAttrs
        Selections of the legs (1, 2), (1, 3) and (2, 3).
    battrs : list of 3 BinAttrs
        Binnings of the legs (1, 2), (1, 3) and (2, 3); the last may be None.
    close_pair : tuple
        Close pair of the search, (1, 2), (1, 3) or (2, 3).
    backend : str, optional
        Backend the built meshes are sized for, 'cuda' or 'cpu'.
    """
    legs = [(1, 2), (1, 3), (2, 3)]
    own = {}
    for leg, leg_sattrs, leg_battrs in zip(legs, sattrs, battrs):
        # On any variable the binning and the selection share, the tighter wins
        limits = {}
        for attrs in [leg_sattrs, leg_battrs]:
            if attrs is None: continue
            for name, limit in zip(attrs.varnames, attrs.max):
                limits[name] = min(limits.get(name, limit), limit)
        # rp and pi together bound the separation
        separation = limits.get('s', None)
        if 'rp' in limits and 'pi' in limits:
            separation_rppi = (limits['rp']**2 + limits['pi']**2)**0.5
            separation = separation_rppi if separation is None else min(separation, separation_rppi)
        # An angle that may reach 180 degrees bounds nothing
        theta = limits.get('theta', None)
        own[leg] = {'s': separation, 'theta': theta if theta is not None and theta < 180. else None}
    reaches = {}
    for leg in legs:
        reaches[leg] = {}
        for name in ['s', 'theta']:
            others = [own[other][name] for other in legs if other != leg]
            bounds = [own[leg][name]]
            if all(other is not None for other in others): bounds.append(sum(others))
            bounds = [bound for bound in bounds if bound is not None and (name == 's' or bound < 180.)]
            reaches[leg][name] = min(bounds) if bounds else None

    attrs = dict(zip(legs, zip(sattrs, battrs)))
    walked = [(1, 3) if close_pair == (1, 3) else (1, 2),
              (2, 3) if close_pair == (2, 3) else (1, 2),
              (2, 3) if close_pair == (2, 3) else (1, 3)]
    meshes = list(mattrs)
    for icatalogue, leg in enumerate(walked):
        if meshes[icatalogue] is not None: continue
        leg_sattrs, leg_battrs = attrs[leg]
        reach = reaches[leg]
        # A leg its own binning and selection leave unbounded is sized for the reach the other two legs give it,
        # its separation if known, else its angle
        if _mesh_reach(leg_sattrs, leg_battrs)[1] is None and (reach['s'] is not None or reach['theta'] is not None):
            name = 's' if reach['s'] is not None else 'theta'
            leg_sattrs, leg_battrs = SelectionAttrs(**{name: (0., reach[name])}), None
        meshes[icatalogue] = MeshAttrs(particles[icatalogue], sattrs=leg_sattrs, battrs=leg_battrs, backend=backend)

    # A mesh narrower than the leg it is walked over drops pairs rather than rejecting them, so the count would come
    # back quietly low. This catches a mesh given by hand, as the ones built above are wide enough.
    for icatalogue, leg in ([(2, (2, 3)), (0, (1, 2))] if close_pair == (2, 3) else [(1, (1, 2)), (2, (1, 3))]):
        mesh, reach = meshes[icatalogue], reaches[leg]
        if mesh.type == 'angular':
            # An angular mesh carries cos(theta_max), so there wider means smaller. The slack is additive on that
            # side, as a cosine is bounded and scaling it would tighten the southern half of the range.
            unit = 'cos(theta)'
            want_smax = np.cos(np.radians(180. if reach['theta'] is None else reach['theta']))
            wide_enough = mesh.smax <= want_smax + 1e-9
        else:
            # With nothing bounding the separation, the mesh has to reach across its whole box
            unit = 'separation'
            want_smax = sum(size**2 for size in mesh.boxsize)**0.5 if reach['s'] is None else reach['s']
            wide_enough = mesh.smax >= want_smax * (1. - 1e-9)
        if not wide_enough:
            raise ValueError(
                f'mattrs{icatalogue + 1} sweeps to {unit} {mesh.smax!r}, too narrow for the {leg} leg it is walked '
                f'over, which reaches {want_smax!r}; pairs would be dropped rather than rejected. Pass a mesh that '
                f'reaches as far, or let mattrs{icatalogue + 1}=None build one.')
    return meshes


@dataclass(init=False)
class MeshAttrs(object):

    boxsize: np.ndarray
    boxcenter: np.ndarray
    meshsize: np.ndarray
    type: str
    periodic: bool
    smax: float

    def __init__(self, *positions, boxsize=None, boxcenter=None, meshsize=None, refine=1., backend=None, battrs=None, sattrs=None, periodic=False):
        """
        Determine mesh attributes from input positions and other attributes.

        Parameters
        ----------
        *positions : array-like or Particles
            List of positions arrays.
        boxsize : array-like of 3 floats, optional
            Box size along each axis. If None, determined from positions.
        meshsize : array-like of 3 floats, optional
            Size of the mesh along each axis. If None, determined from battrs or sattrs, and capped by the
            number of particles when positions are given (pass them: without, the mesh is not capped, which
            can make it needlessly fine for a sparse catalog).
        refine : float, default=1.
            Refine mesh by this factor; > 1 to increase the resolution of the mesh used to speed-up pair counting;
            < 1 to decrease the resolution (only impact running time).
        backend : str, optional
            Backend the mesh is built for, 'cuda' or 'cpu' (default: the CUCOUNT_BACKEND
            variable, else 'cuda' if a GPU is visible, else 'cpu'). This sets the default resolution only, which ``refine``
            then scales and an explicit ``meshsize`` overrides; it is not stored on the
            instance. A mesh built for one backend stays correct on the other, only slower.
        battrs : BinAttrs, optional
            Binning attributes. Used to determine cellsize if cellsize is None.
        sattrs : SelectionAttrs, optional
            Selection attributes. Used to determine boxsize if boxsize is None.
        periodic : bool, default=False
            Whether to use periodic boundary conditions.
        """
        positions = [p.positions if isinstance(p, Particles) else p for p in positions]
        # unknown without positions: then no O(nparticles) cap. Defaulting to 1 particle capped every
        # such mesh (e.g. a periodic box given its boxsize only) to a single cell, which the CPU kernel
        # walks on one thread -- correct counts, ~nthreads x (cells) slower: 37 h instead of seconds at 4e6.
        nparticles = sum(p.shape[0] for p in positions) // len(positions) if len(positions) else None

        mesh_type, mesh_smax = _mesh_reach(sattrs, battrs)
        assert mesh_type is not None, 'cannot determine mesh type from sattrs or battrs; provide at least one'
        ndim = {'angular': 2, 'cartesian': 3}[mesh_type]

        if periodic:
            assert mesh_type == 'cartesian'
            assert boxsize is not None, 'if periodic=True, boxsize must be provided'
            boxcenter = 0.

        elif boxsize is None or boxcenter is None:
            # The extent of the positions, in (cos(theta), phi) for an angular mesh
            if not positions:
                raise ValueError('positions must be provided if boxsize and boxcenter are not specified')
            nonempty_positions = [pos for pos in positions if pos.size]
            if not nonempty_positions:
                raise ValueError('<= 1 particles found; cannot infer boxsize')
            axis = tuple(range(len(nonempty_positions[0].shape[:-1])))
            # The positions are reduced with their own array module, jax.numpy for jax arrays, so that device arrays,
            # sharded ones included, are reduced where they are; arrays of numpy < 2 have no __array_namespace__
            xp = getattr(nonempty_positions[0], '__array_namespace__', lambda: np)()
            if mesh_type == 'angular':
                nonempty_positions = [pos / xp.sqrt((pos**2).sum(axis=-1, keepdims=True)) for pos in nonempty_positions]
                nonempty_positions = [xp.column_stack((xp.clip(pos[..., 2], -1., 1.), xp.arctan2(pos[..., 1], pos[..., 0]) % (2. * np.pi)))
                                      for pos in nonempty_positions]
            extent_min = np.array([xp.min(pos, axis=axis) for pos in nonempty_positions]).min(axis=0)
            extent_max = np.array([xp.max(pos, axis=axis) for pos in nonempty_positions]).max(axis=0)
            if boxsize is None:
                boxsize = 1.00001 * (extent_max - extent_min)
            if boxcenter is None:
                boxcenter = 0.5 * (extent_max + extent_min)

        boxsize = np.asarray(boxsize, dtype=np.float64) * np.ones(ndim, dtype=np.float64)
        boxcenter = np.asarray(boxcenter, dtype=np.float64) * np.ones(ndim, dtype=np.float64)
        if mesh_smax is None:
            mesh_smax = sum(bb**2 for bb in boxsize)**0.5

        # Target number of cells per maximum separation, smax / cellsize, before the
        # O(nparticles) cap and refine are applied. Only running time depends on it: the
        # candidate window widens as the cells shrink, so every value gives the same counts.
        # The trade-off is wasted distance evaluations against per-cell overhead. Finer
        # cells fit the swept volume to the sphere of radius smax more tightly -- at 6
        # cells per smax, 41% of the candidates examined lie within smax, against 15% at
        # 1 -- but there are more cells to walk and fewer particles in each. The CUDA
        # kernel wants the tighter fit, since each candidate costs a load and the per-cell
        # bookkeeping is amortised across a warp; the CPU kernel wants the opposite, its
        # inner loop being fast only while it can load full SIMD vectors.
        # The cartesian CPU values are measured (cpu/bench_mesh.py, and the DR3 LRG
        # catalogs at 0.4 < z < 0.6, 2e6 random points): 4 is best as long as a cell holds
        # about 5 particles, averaged over the box, below which coarser cells win. It is kept
        # an integer, as the window is a whole number of cells. The angular CPU value is
        # untested and keeps the CUDA one.
        mesh_backend = _resolve_backend(backend)
        # Without positions the particles per cell are unknown, hence the coarser CPU mesh
        cells_per_smax = {'cartesian': {'cuda': 6., 'cpu': 4. if nparticles is not None else 2.},
                          'angular': {'cuda': 5., 'cpu': 5.}}[mesh_type][mesh_backend]

        # The default meshsize, from the cells per smax, capped by the number of particles
        if meshsize is None:
            if mesh_type == 'angular':
                theta_max = np.arccos(mesh_smax)
                nside1 = cells_per_smax * (np.pi / theta_max)
                fsky = boxsize.prod() / (4 * np.pi)
                nside2 = np.minimum(np.sqrt(0.25 * nparticles / fsky), 2048) if nparticles is not None else 2048
                meshsize = np.maximum(np.minimum(nside1, nside2) * refine, 1).astype(int)
                meshsize = [meshsize, 2 * meshsize]
            else:
                if nparticles is not None and mesh_backend == 'cpu':
                    # About 5 particles per cell on average, or more
                    max_cells_per_smax = (0.2 * nparticles / np.maximum(boxsize / mesh_smax, 1. / cells_per_smax).prod())**(1. / 3.)
                    if max_cells_per_smax >= 0.5: max_cells_per_smax = np.round(max_cells_per_smax)
                    cells_per_smax = min(cells_per_smax, max_cells_per_smax)
                nside = cells_per_smax * boxsize / mesh_smax
                if nparticles is not None and mesh_backend == 'cuda':
                    nside = np.minimum(nside, (0.5 * nparticles)**(1. / 3.))
                meshsize = np.maximum(nside * refine, 1).astype(int)
        meshsize = np.array(meshsize, dtype=np.int64) * np.ones(ndim, dtype=np.int64)
        # Only a meshsize given by the caller can have an axis without cells, as the default is at least 1 on each.
        # It is refused rather than repaired, so that both backends meet it the same way, and before the cell size divides by it.
        if np.any(meshsize < 1):
            raise ValueError(f'meshsize must be at least 1 on every axis, got {meshsize.tolist()}')
        if mesh_type == 'angular':
            pixel_resolution = np.degrees(np.sqrt(4 * np.pi / meshsize.prod()))
            logger.debug("Mesh size is %d = %d x %d.", meshsize.prod(), meshsize[0], meshsize[1])
            logger.debug("Pixel resolution is %.4lf deg.", pixel_resolution)
        else:
            cellsize = boxsize / meshsize
            logger.debug("Mesh size is %d = %d x %d x %d.", meshsize.prod(), meshsize[0], meshsize[1], meshsize[2])
            logger.debug("Cell size is (%.4lf, %.4lf, %.4lf).", cellsize[0], cellsize[1], cellsize[2])
        self.meshsize = meshsize
        self.boxsize = boxsize
        self.boxcenter = boxcenter
        self.smax = mesh_smax
        self.type = mesh_type
        self.periodic = bool(periodic)

    def tree_flatten(self):
        children = (self.meshsize, self.boxsize, self.boxcenter, self.smax)
        aux_data = dict(type=self.type, periodic=self.periodic)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        new = cls.__new__(cls)
        new.meshsize, new.boxsize, new.boxcenter, new.smax = children
        new.__dict__.update(aux_data)
        return new

    def _to_c(self):
        state = asdict(self)
        return cucount_attrs.MeshAttrs(**state)


@dataclass(init=False)
class IndexValue(object):
    # To check/modify when adding new weighting scheme
    _fields = ['split', 'spin', 'individual_weight', 'bitwise_weight', 'negative_weight']

    def __init__(self, **kwargs):
        sizes = {name: 0 for name in self._fields}
        for name, size in kwargs.items():
            if name not in sizes:
                raise ValueError(f'{name} is not supported; options are {list(sizes)}')
            sizes[name] = size
        self._sizes = sizes

    def copy(self):
        new = self.__class__.__new__(self.__class__)
        new._sizes = dict(self._sizes)
        return new

    def clone(self, **kwargs):
        """Copy and update."""
        return self.__class__(**(self._sizes | kwargs))

    def tree_flatten(self):
        # Only used by JAX; kept here for API consistency
        # Return flattenable children and auxiliary data (non-flattenable)
        children = tuple()
        aux_data = self._sizes
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(**aux_data)

    def _to_c(self):
        return {f'size_{name}': value for name, value in self._sizes.items()}

    @property
    def size(self):
        return sum(self._sizes.values())

    def __call__(self, name=None, return_type=list):
        sizes = [self._sizes[name] for name in self._fields]
        cumsum = np.insert(np.cumsum(sizes, axis=0), 0, 0)
        sls = {name: slice(cumsum[i], cumsum[i + 1], 1) for i, name in enumerate(self._fields)}
        if return_type is list:
            sls = {name: list(range(sl.start, sl.stop)) for name, sl in sls.items()}
        if name is None:
            return sls
        return sls[name]

    def __repr__(self):
        s = ', '.join(f'{k}={v}' for k, v in self._sizes.items())
        return f'{self.__class__.__name__}({s})'


def _make_list_weights(weights):
    if weights is None:
        return []
    if not isinstance(weights, (tuple, list)): # individual weights, bitwise weights
        weights = [weights]
    return list(weights)


def _format_values(weights=None, spin_values=None, splits=None, index_value=None, np=np):
    values, kwargs = [], {}
    if splits is not None:
        # The kernels read the labels as 64-bit integers
        values += [np.asarray(splits).astype(np.int64)]
        kwargs.update(split=1)
    if spin_values is not None:
        spin_values = _make_list_weights(spin_values)
        spin_columns = []
        for value in spin_values:
            value = np.asarray(value).astype(np.float64)
            if value.ndim == 2:
                spin_columns += list(value.T)
            else:
                assert value.ndim == 1, 'Only 1D or 2D arrays are supported for spin values'
                spin_columns.append(value)
        values += spin_columns
        kwargs.update(spin=len(spin_columns))
    if weights is not None:
        weights = _make_list_weights(weights)
        individual_weights, bitwise_weights, negative_weights = [], [], []
        for weight in weights:
            weight = np.asarray(weight)
            if np.issubdtype(weight.dtype, np.integer):
                bitwise_weights += reformat_bitarrays(weight, dtype=np.uint64, copy=True, np=np)
            else:
                weight = weight.astype(np.float64)
                assert weight.ndim == 1, 'Only 1D arrays are supported for weights'
                if bitwise_weights:
                    negative_weights.append(weight)  # if coming afer bitwise weight, assumed to be negative weight
                else:
                    individual_weights.append(weight)  # else, positive weight
        values += individual_weights
        values += bitwise_weights
        values += negative_weights
        kwargs.update(individual_weight=len(individual_weights),
                      bitwise_weight=len(bitwise_weights),
                      negative_weight=len(negative_weights))
    if index_value is not None:
        kwargs.update(**(index_value if isinstance(index_value, dict) else index_value._sizes))
    return values, kwargs


def _stack_values(values, np=np):
    if len(values) == 0:
        return None
    cvalues = []
    for value in values:
        if value.ndim == 1: value = value[:, np.newaxis]
        if np.issubdtype(value.dtype, np.integer):
            value = value.view(np.float64)
        cvalues.append(value)
    return np.concatenate(cvalues, axis=1)


def sky_to_cartesian(rdd, degree=True, dtype=np.float64, np=np):
    """
    Transform RA, Dec, distance into Cartesian coordinates.

    Parameters
    ----------
    rdd : array of shape (3, N), list of 3 arrays
        Right ascension, declination and distance.

    degree : default=True
        Whether RA, Dec are in degrees (``True``) or radians (``False``).

    Returns
    -------
    positions : list of 3 arrays
        Positions x, y, z in cartesian coordinates.
    """
    conversion = 1.
    if degree: conversion = np.pi / 180.
    ra, dec, dist = rdd
    cos_dec = np.cos(dec * conversion)
    x = dist * cos_dec * np.cos(ra * conversion)
    y = dist * cos_dec * np.sin(ra * conversion)
    z = dist * np.sin(dec * conversion)
    return [np.asarray(xx, dtype=dtype) for xx in [x, y, z]]


def _format_positions(positions, positions_type='pos', np=np):
    if positions_type == 'pos':
        positions = positions.astype(np.float64)
    elif positions_type == 'rdd':  # RA, Dec, distance
        positions = np.column_stack(sky_to_cartesian(positions, np=np))
    elif positions_type == 'rd':
        positions = np.column_stack(sky_to_cartesian(list(positions) + [np.ones_like(positions[0])], np=np))
    elif positions_type == 'xyz':
        positions = np.column_stack(positions)
    else:
        raise ValueError(f"positions_type must be one of 'pos', 'rdd', 'rd' or 'xyz', got {positions_type!r}")
    return positions


@dataclass(init=False)
class Particles(object):

    positions: np.ndarray
    values: np.ndarray
    index_value: IndexValue
    _np = np

    def __init__(self, positions, weights=None, spin_values=None, splits=None, positions_type='pos', index_value=None):
        # To check/modify when adding new weighting scheme
        self.values, index_value = _format_values(weights=weights, spin_values=spin_values, splits=splits, index_value=index_value, np=np)
        self.index_value = IndexValue(**index_value)
        self.positions = _format_positions(positions, positions_type=positions_type, np=np)

    @property
    def size(self):
        return self.positions.shape[0]

    def copy(self):
        new = self.__class__.__new__(self.__class__)
        new.index_value = self.index_value.copy()
        new.values = list(self.values)
        new.positions = self.positions
        return new

    @classmethod
    def concatenate(cls, others):
        """Concatenate particles."""
        others = list(others)
        new = others[0].copy()
        new.values = [np.concatenate(values, axis=0) for values in zip(*[other.values for other in others])]
        new.positions = np.concatenate([other.positions for other in others], axis=0)
        return new

    def clone(self, **kwargs):
        """Copy and replace positions, weights, spin_values, etc."""
        kwargs.setdefault('positions', self.positions)
        if not any(name in kwargs for name in ['weights', 'spin_values', 'splits']):
            kwargs.setdefault('index_value', self.index_value)  # preserve index_value
        kwargs.setdefault('weights', self.get('weights'))
        kwargs.setdefault('spin_values', self.get('spin') or None)
        kwargs.setdefault('splits', (self.get('split') or [None])[0])
        return self.__class__(**kwargs)

    def get(self, name):
        """Get positions, weights, etc."""
        if name == 'positions':
            return self.positions
        if name == 'weights':
            weights = []
            for name, sl in self.index_value(return_type=slice).items():
                if name not in ['split', 'spin']: weights += self.values[sl]
            return weights
        return self.values[self.index_value(name, return_type=slice)]

    def group(self, s=None, theta=None, boxsize=None, spin=2, seed=0, backend=None, nthreads=None):
        """
        Return the particles grouped in cells, with one particle per cell, of the total weight.

        A group is at the position of one of its particles, drawn in proportion to its weight. The counts of groups are then those of
        the particles in expectation, in any bin and with any selection and pair weight, as long as the two particles of a pair are never in
        the same cell, i.e. for separations beyond sqrt(3) times the side of the cells.
        Particles of different split labels, or of positive and negative weights, are kept in different groups; those of zero weight are
        dropped. The spin values of a group are the weighted mean of those of its particles, carried along great circles to its position.
        The other values (bitwise weights) are those of the drawn particle.

        The number of groups depends on the positions: this cannot be called in a jitted function.

        Parameters
        ----------
        s : float, optional
            Side of cubic cells, in the unit of the positions. Provide either ``s`` or ``theta``.
        theta : float, optional
            Largest side of cells on the sky, in degrees, reduced to 90 degrees divided by a power of 2.
        boxsize : float, array, optional
            Size of the periodic box, for ``s``: the side of the cells is reduced to the size of the box divided by a power of 2, along each axis.
        spin : int, default=2
            Spin of the spin values, if any.
        seed : int, default=0
            Seed of the draws.
        backend : str, optional
            'cuda' or 'cpu', with the same result; default: that of the counts, see :func:`count2`.
        nthreads : int, optional
            Number of threads of the CPU backend; default: :func:`cpu_nthreads`.

        Returns
        -------
        particles : Particles
        """
        if (s is None) == (theta is None):
            raise ValueError('provide either s or theta')
        if self.get('negative_weight'):
            raise ValueError('particles with negative weights (after bitwise weights) cannot be grouped')
        particles = self if self.get('individual_weight') else self.clone(weights=[self._np.ones(self.size)] + self.get('weights'))
        new = particles.copy()
        new.positions, new.values = particles._group(backend, nthreads, cellsize=s if theta is None else theta, angular=theta is not None,
                                                     boxsize=np.broadcast_to(0. if boxsize is None else np.asarray(boxsize), 3), spin=spin, seed=seed)
        return new

    def _group(self, backend, nthreads, **kwargs):
        """Return the positions and the list of values of the groups, with ``kwargs`` for the group function of the extensions."""
        mode = _resolve_backend(backend)
        # The CPU grouping is in the extension of the attrs, which is always built
        lib = _get_lib(mode, {'cuda': cudalib, 'cpu': cucount_attrs}[mode])
        positions, values = lib.group(_to_c_particles(self), nthreads=nthreads or cpu_nthreads(), **kwargs)
        # The labels and bitwise weights are integers, stored bit for bit
        return positions, [values[:, icolumn].copy().view(value.dtype) for icolumn, value in enumerate(self.values)]

    def __getitem__(self, name):
        if isinstance(name, str):
            return self.get(name)
        mask = name
        new = self.copy()
        new.values = [value[mask] for value in self.values]
        new.positions = self.positions[mask]
        return new

    def tree_flatten(self):
        # Only used by JAX; kept here for API consistency
        # Return flattenable children and auxiliary data (non-flattenable)
        children = (self.positions, self.values, self.index_value)
        aux_data = None  # no auxiliary data
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        new = cls.__new__(cls)
        new.positions, new.values, new.index_value = children
        return new


def _to_c_particles(particle):
    """Return the native Particles, which the CUDA and CPU extensions both read."""
    return cucount_attrs.Particles(particle.positions, values=_stack_values(particle.values, np=np), **particle.index_value._to_c())


def _count_grouped(count, *particles, gattrs, **kwargs):
    """
    Return the counts of ``count``, one of the counts of :mod:`cucount.numpy` or :mod:`cucount.jax`, with the particles grouped in cells.

    The separation bins are counted by ranges, each with the largest cells they allow, of sides that differ by powers of 2, or with
    the particles themselves where the cells do not hold enough of them.
    """
    close_pair = kwargs.get('close_pair', None)
    # For each leg whose separation bins set the size of the cells, the particles to group
    if len(particles) == 2: legs = {'': (0, 1)}
    elif close_pair is None: legs = {'12': (0, 1), '13': (0, 2)}
    else:
        # The particle outside of the close pair, by the bins of its first leg
        ithird, = {0, 1, 2} - {iparticle - 1 for iparticle in close_pair}
        legs = {'13' if ithird == 2 else '12': (ithird,)}

    names, separations = {}, {}
    for leg in legs:
        edges = kwargs[f'battrs{leg}'].edges()
        names[leg] = name = next((name for name in ['theta', 's', 'rp'] if name in edges), None)
        if name is None or 'k' in edges:
            raise ValueError(f'the particles can only be grouped for counts in bins of theta, s or rp, without k, got {list(edges)}')
        # The smallest separations of each bin, and the largest that the selections of the particles to group leave
        separations[leg] = {name: edges[name][:, 0]}
        # With a close pair, the two other legs bound the particle outside of it
        other_legs = [leg] if close_pair is None else [other_leg for other_leg in ['12', '13', '23'] if other_leg != ''.join(map(str, close_pair))]
        for other_leg in other_legs:
            sattrs = kwargs.get(f'sattrs{other_leg}', None)
            if sattrs is None: continue
            for name, limit in zip(sattrs.varnames, sattrs.max):
                if name in ['theta', 's', 'rp', 'pi'] and limit < (180. if name == 'theta' else np.inf):
                    separations[leg][name] = np.minimum(separations[leg].get(name, np.inf), limit)

    # Cells on the sky if only angles are at play, else in space, where the angles are distances at the closest particle
    group_name = 'theta' if all(set(separation) == {'theta'} for separation in separations.values()) else 's'
    if group_name == 's' and any('theta' in separation for separation in separations.values()):
        distance = min(float(particle._np.min(particle._np.sum(particle.positions**2, axis=-1))) for particle in particles)**0.5
        for separation in separations.values():
            if 'theta' in separation: separation['theta'] = 2. * np.sin(np.radians(separation['theta']) / 2.) * distance
    cellsizes = {leg: gattrs.fraction * functools.reduce(np.minimum, separation.values()) for leg, separation in separations.items()}

    # Sides that differ by powers of 2, so that the groups of a side are made of whole groups of the smaller ones
    mattrs = [kwargs[name] for name in ['mattrs', 'mattrs1', 'mattrs2', 'mattrs3'] if kwargs.get(name, None) is not None]
    boxsize = next((np.asarray(mesh.boxsize) for mesh in mattrs if mesh.periodic), None)
    if group_name == 's':
        extent = boxsize if boxsize is not None else functools.reduce(np.maximum, [np.asarray(particle._np.ptp(particle.positions, axis=0)) for particle in particles])
    if group_name == 'theta': largest = 90.
    elif boxsize is not None: largest = boxsize.max()
    else:
        # The largest cells are those of the first bin within a factor 2 of the last one, rather than of the last one only
        largest = np.concatenate(list(cellsizes.values()))
        largest = largest[largest >= largest.max() / 2.].min()
    for leg, cellsize in cellsizes.items():
        mask = cellsize > 0.
        cellsize[mask] = largest / 2.**np.maximum(np.ceil(np.log2(largest / cellsize[mask])), 0.)
        # The particles themselves rather than cells too small to be numbered along with the split labels
        if group_name == 'theta': ncells = 6. * (90. / cellsize[mask])**2
        else: ncells = np.prod(extent / cellsize[mask][:, None] + 1., axis=-1)
        cellsize[mask] = np.where(ncells < 2.**48, cellsize[mask], 0.)

    # For each catalog and side, the groups and their side, if they halve the number of particles and are at least min_size, else those of the smaller side
    groups, cache = {}, {}
    for iparticle in sorted(set(sum(legs.values(), start=()))):
        spins = getattr(kwargs['wattrs'], 'spin', None)
        # The third particle has its own draws, for those of two particles in the same cell to be independent
        kw_group = dict(boxsize=boxsize if group_name == 's' else None, spin=0 if spins is None else spins[iparticle],
                        seed=2 * gattrs.seed + int(iparticle == 2), backend=gattrs.backend or kwargs['backend'], nthreads=gattrs.nthreads)
        key = (id(particles[iparticle]), kw_group['spin'], kw_group['seed'])
        # Catalogs that are the same object remain so, for the counts to know that they are
        if key not in cache:
            current = (0., particles[iparticle])
            cache[key] = {0.: current}
            for cellsize in np.unique(np.concatenate(list(cellsizes.values()))):
                if cellsize == 0.: continue
                grouped = current[1].group(**{group_name: float(cellsize)}, **kw_group)
                if gattrs.min_size <= grouped.size <= current[1].size / 2: current = (cellsize, grouped)
                cache[key][float(cellsize)] = current
        groups[iparticle] = cache[key]

    # For each leg, the ranges of bins (start, stop, cell size) with the same groups
    ranges = {}
    for leg, iparticles in legs.items():
        ranges[leg] = []
        for _, ibins in itertools.groupby(range(len(cellsizes[leg])), key=lambda ibin: [groups[iparticle][cellsizes[leg][ibin]][0] for iparticle in iparticles]):
            ibins = list(ibins)
            ranges[leg].append((ibins[0], ibins[-1] + 1, cellsizes[leg][ibins].min()))

    def count_ranges(chosen):
        """Return the counts for the ranges of bins ``chosen``, a dictionary, of the first legs, and for all the bins of the others."""
        leg = next((leg for leg in legs if leg not in chosen), None)
        if leg is not None:
            counts = [count_ranges({**chosen, leg: bins}) for bins in ranges[leg]]
            if len(counts) == 1: return counts[0]
            if len(particles) == 2:
                axis = list(kwargs['battrs'].varnames).index(names[leg]) - len(kwargs['battrs'].varnames)
            else:
                # The split labels of the 3 particles, if any, then the separation bins of the legs
                axis = 3 * bool(getattr(kwargs.get('spattrs', None), 'nsplits', 0)) + ['12', '13'].index(leg)
            return {name: particles[0]._np.concatenate([count[name] for count in counts], axis=axis) for name in counts[0]}

        count_kwargs, count_particles, sides = dict(kwargs), list(particles), [0.] * len(particles)
        for leg, (start, stop, cellsize) in chosen.items():
            battrs = {}
            for name, array, los in zip(*[getattr(kwargs[f'battrs{leg}'], attr) for attr in ['varnames', 'array', 'losnames']]):
                if name == names[leg]: array = array[start:stop + 1]
                battrs[name] = (array, los) if los else array
            count_kwargs[f'battrs{leg}'] = BinAttrs(**battrs)
        for iparticle in groups:
            sides[iparticle], count_particles[iparticle] = groups[iparticle][min(chosen[leg][2] for leg in legs if iparticle in legs[leg])]
        # The meshes given keep their box, with cells for these particles and bins
        for name, leg, iparticles in [('mattrs', '', (0, 1)), ('mattrs1', '12', (0,)), ('mattrs2', '12', (1,)), ('mattrs3', '13', (2,))]:
            mesh = kwargs.get(name, None)
            if mesh is None or not set(iparticles) & set(groups): continue
            count_kwargs[name] = type(mesh)(*[count_particles[iparticle] for iparticle in iparticles], battrs=count_kwargs[f'battrs{leg}'], sattrs=kwargs[f'sattrs{leg}'],
                                            backend=kwargs['backend'], boxsize=mesh.boxsize, boxcenter=mesh.boxcenter, periodic=mesh.periodic)
        bins = [(leg, *kwargs[f'battrs{leg}'].edges(names[leg])[[start, stop - 1], [0, 1]]) for leg, (start, stop, _) in chosen.items()]
        logger.info('Grouping: ' + ', '.join(f'{names[leg]}{leg} in [{low:.4g}, {high:.4g})' for leg, low, high in bins) + ': '
                    + ', '.join(f'{particle.size} ' + (f'groups in cells of {side:.3g}' if side else 'particles') for side, particle in zip(sides, count_particles)))
        return count(*count_particles, **count_kwargs)

    return count_ranges({})


def count2(*particles: Particles, battrs: BinAttrs, wattrs: WeightAttrs=None, sattrs: SelectionAttrs=None,
           spattrs: SplitAttrs=None, mattrs: MeshAttrs=None, nthreads: int=1, backend: str=None,
           tuning: dict=None, gattrs: GroupAttrs=None):
    """
    Perform two-point pair counts with the CUDA or CPU backend.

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
    nthreads : int, optional
        Deprecated: number of GPUs (within the same node) to run in parallel on.
        Use ``tuning={'nthreads': ...}`` instead.
    backend : str, optional
        Override the CUCOUNT_BACKEND environment variable for this call:
        'cuda' or 'cpu' (default: 'cuda' if a GPU is visible, else 'cpu'). See BACKENDS.
    tuning : dict, optional
        Tuning options for the selected backend; unknown keys are rejected by
        name. CUDA accepts ``nthreads`` (number of GPUs); the CPU backend accepts
        ``nthreads`` (CPU threads), ``isa`` (e.g. 'AVX2', pinning Highway for this
        call), ``scatter`` ('scalar' or 'binmajor') and ``float32`` (see
        CPU_TUNING_KEYS). None of them but ``float32`` changes the result.

        On ``scatter``: SIMD can compute a vector of bin indices but cannot
        scatter-accumulate into a histogram, since two lanes may fall in the
        same bin. 'scalar' (the default) spills the vector to a buffer and adds
        the lanes one at a time, costing O(lanes) per vector whatever the bin
        count. 'binmajor' instead keeps a per-lane replica of the whole
        histogram and sweeps it with masked vector adds, costing O(nbins) per
        vector and never leaving SIMD. So 'binmajor' pays only when there are
        fewer bins than lanes -- a handful of ``s`` bins and nothing else --
        and loses on anything wider, which is why it is not the default. It
        also applies to the plain ``w1 * w2`` path only: spin, PIP, negative or
        angular weights, a selection and multipoles all give a pair its own
        weight, which one number per (bin, lane) cannot hold, so those go to
        'scalar' regardless of what is asked for.
    gattrs : GroupAttrs, optional
        Group attributes, to count groups of particles rather than the particles, in a fraction of the time and with some noise.
        By default, no grouping: the counts are exact.

    Returns
    -------
    result : dict
        Output of the native count2 call. A dict of named arrays: weight, preceded for particles with spin by
        weight_plus, weight_cross (one spinning catalogue) or weight_plus_plus, weight_plus_cross, weight_cross_cross (two).
    """
    assert len(particles) == 2
    if wattrs is None: wattrs = WeightAttrs()
    if sattrs is None: sattrs = SelectionAttrs()
    if spattrs is None: spattrs = SplitAttrs()
    wattrs.check(*particles)
    spattrs.check(*particles)

    _check_count2(particles, battrs, wattrs, spattrs)
    if gattrs is not None:
        return _count_grouped(count2, *particles, gattrs=gattrs, battrs=battrs, wattrs=wattrs, sattrs=sattrs, spattrs=spattrs, mattrs=mattrs,
                              nthreads=nthreads, backend=backend, tuning=tuning)

    mode = _resolve_backend(backend)
    cuda_tuning, cpu_tuning = _resolve_tuning(mode, tuning, nthreads=nthreads)

    # A default mesh picks its resolution for the backend that will run
    if mattrs is None: mattrs = MeshAttrs(*particles, sattrs=sattrs, battrs=battrs, backend=mode)

    cparticles = [_to_c_particles(particle) for particle in particles]
    # Only the CPU kernel visits each pair of an auto-correlation once
    return _dispatch(mode, 'count2', (*cparticles, mattrs._to_c(), battrs),
                     dict(wattrs=wattrs._to_c(), sattrs=sattrs, spattrs=spattrs), cuda_tuning, cpu_tuning,
                     cpu_kwargs=dict(symmetric=particles[0] is particles[1]))


def _get_ells(battrs):
    if isinstance(battrs, BinAttrs):
        try:
            ells = battrs.coords('pole')
        except (ValueError, IndexError):
            ells = []
    else:
        ells = battrs
    return [int(ell) for ell in ells]


def poles_to_ells(ells1, ells2, with_prefactor: bool=True, ells=None):
    """Return (factor, ell1, ell2, m) for the stored pole axis, that of the projections ``ells`` (ell1, ell2, m) of :func:`count3close` if given."""
    if ells is not None:
        ells = [(1 if m >= 0 else 1j, ell1, ell2, abs(m)) for ell1, ell2, m in ells]
        return ells if with_prefactor else [ell[1:] for ell in ells]
    ells1, ells2 = _get_ells(ells1), _get_ells(ells2)
    ells = []
    for ell1 in ells1:
        for ell2 in ells2:
            mmax = min(ell1, ell2)
            for m in range(mmax + 1):
                ells.append((1, ell1, ell2, m))   # Re
            for m in range(1, mmax + 1):
                ells.append((1j, ell1, ell2, m))  # Im
    if not with_prefactor:
        ells = [ell[1:] for ell in ells]
    return ells


def symmetrize_poles(poles, ells1, ells2, axis=-1, np=np, ells=None):
    """
    Symmetrize pole coefficients following Eq. 9 of https://arxiv.org/pdf/1709.10150
    retaining only real-valued positive-m coefficients. The pole axis is that of the projections ``ells`` (ell1, ell2, m) of :func:`count3close`, if given.

    Returns
    -------
    sym : array
        Array with the pole axis replaced by the real-only symmetrized
        coefficients.
    ells : list
        Output labels ``(ell1, ell2, m)``.
    """
    labels = poles_to_ells(ells1, ells2, ells=ells)

    keep = []
    factors = []
    out_labels = []

    for ipole, (part, ell1, ell2, m) in enumerate(labels):
        if part == 1:
            keep.append(ipole)
            factors.append(1 if m == 0 else 2)
            out_labels.append((ell1, ell2, m))

    keep = np.asarray(keep)
    factors = np.asarray(factors, dtype=poles.dtype)

    # The jax path binds np=jnp, and jnp.take CLIPS out-of-range indices instead of raising
    npoles = poles.shape[axis]
    if keep.size and int(keep.max()) >= npoles:
        raise ValueError(f'pole axis has {npoles} entries but poles_to_ells(ells1, ells2) describes '
                         f'{len(labels)} (needing index {int(keep.max())}); ells1 = {list(ells1)}, '
                         f'ells2 = {list(ells2)} do not match the counts that were computed')

    sym = np.take(poles, keep, axis=axis)

    shape = [1] * sym.ndim
    shape[axis % sym.ndim] = factors.size
    sym = sym * factors.reshape(shape)

    return sym, out_labels


def count3close(*particles: Particles,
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
                mattrs1: MeshAttrs = None,
                mattrs2: MeshAttrs = None,
                mattrs3: MeshAttrs = None,
                close_pair: tuple = (1, 2),
                nearer: bool = False,
                ells: list = None,
                nthreads: int = 1,
                backend: str = None,
                tuning: dict = None,
                gattrs: GroupAttrs = None):
    """
    Perform close-triplet counts with the CUDA or CPU backend.

    Parameters
    ----------
    *particles : Particles
        Exactly three ``Particles`` instances corresponding to catalogs
        1, 2, and 3.
    battrs12 : BinAttrs
        Binning specification for pair (1, 2).
    battrs13 : BinAttrs
        Binning specification for pair (1, 3).
    battrs23 : BinAttrs, optional
        Binning specification for pair (2, 3).
    wattrs : WeightAttrs, optional
        Weight attributes. If ``None``, defaults to ``WeightAttrs()``.
    sattrs12 : SelectionAttrs, optional
        Selection attributes for pair (1, 2).
        If ``None``, defaults to ``SelectionAttrs()``.
    sattrs13 : SelectionAttrs, optional
        Selection attributes for pair (1, 3).
        If ``None``, defaults to ``SelectionAttrs()``.
    sattrs23 : SelectionAttrs, optional
        Selection attributes for pair (2, 3).
        If ``None``, defaults to ``SelectionAttrs()``.
    veto12 : SelectionAttrs, optional
        Veto selection for pair (1, 2).
        If this selection is satisfied, the pair (1, 2) is ignored.
    veto13 : SelectionAttrs, optional
        Veto selection for pair (1, 3).
        If this selection is satisfied, the pair (1, 3) is ignored.
    veto23 : SelectionAttrs, optional
        Veto selection for pair (2, 3).
        If this selection is satisfied, the pair (2, 3) is ignored.
    mattrs1 : MeshAttrs, optional
        Mesh attributes used for catalog 1.
        If ``None``, defaults to a mesh built from the selection and
        binning associated with the relevant close-pair search.
    mattrs2 : MeshAttrs, optional
        Mesh attributes used for catalog 2.
        If ``None``, defaults to a mesh built from the selection and
        binning associated with the relevant close-pair search.
    mattrs3 : MeshAttrs, optional
        Mesh attributes used for catalog 3.
        If ``None``, defaults to a mesh built from the selection and
        binning associated with the relevant close-pair search.
    close_pair : tuple, optional
        Close pair specification: ``(1, 2)``, ``(1, 3)``, or ``(2, 3)``.
        This only affects performance, not the final result.
        It is generally best to choose the pair with the tightest
        angular selection.
    nearer : bool, optional
        If ``True``, keep only the triplets whose particle outside ``close_pair`` is at least as near the first particle of
        ``close_pair`` as the second (e.g. :math:`s_{13} \\leq s_{23}` for ``close_pair=(1, 2)``): each unordered triplet is then
        counted once, from the nearer member of its close pair, which the close-pair search visits in both orders.
        The result then depends on ``close_pair``.
    ells : list of tuples, optional
        Projections :math:`(\\ell_1, \\ell_2, m)` to compute, with :math:`\\ell_1` among the multipoles of ``battrs12``, :math:`\\ell_2` among those
        of ``battrs13`` and :math:`|m| \\leq \\min(\\ell_1, \\ell_2)`: :math:`m \\geq 0` for the real part, :math:`m < 0` for the imaginary part of :math:`|m|`.
        The projection axis of the output is then these, in this order. If ``None``, all the projections, the real parts then the imaginary parts
        of each :math:`(\\ell_1, \\ell_2)` (:func:`poles_to_ells`).
    nthreads : int, optional
        Deprecated: number of GPUs (within the same node) to run in parallel on.
        Use ``tuning={'nthreads': ...}`` instead.
    backend : str, optional
        'cuda' or 'cpu', as for :func:`count2`.
    tuning : dict, optional
        Tuning options for the selected backend, as for :func:`count2` but
        without ``scatter`` and ``float32``.
    gattrs : GroupAttrs, optional
        Group attributes, to count groups of particles, as in :func:`count2`: for the particle outside of ``close_pair`` only, in cells
        set by the bins of its first leg, (1, 3) or (1, 2), and by the upper limits of the selections of its two legs.
        By default, no grouping: the counts are exact.

    Returns
    -------
    dict
        Output of the native ``count3close`` call.
        Typically a dictionary such as::

            {"weight": array}
    """
    _check_count3(particles, battrs12, battrs13, battrs23, wattrs, close=True)
    assert len(particles) == 3
    assert close_pair in [(1, 2), (1, 3), (2, 3)]
    if gattrs is not None:
        return _count_grouped(count3close, *particles, gattrs=gattrs, battrs12=battrs12, battrs13=battrs13, battrs23=battrs23,
                              wattrs=WeightAttrs() if wattrs is None else wattrs, sattrs12=sattrs12, sattrs13=sattrs13, sattrs23=sattrs23,
                              veto12=veto12, veto13=veto13, veto23=veto23, mattrs1=mattrs1, mattrs2=mattrs2, mattrs3=mattrs3,
                              close_pair=close_pair, nearer=nearer, ells=ells, nthreads=nthreads, backend=backend, tuning=tuning)
    mode = _resolve_backend(backend)
    cuda_tuning, cpu_tuning = _resolve_tuning(mode, tuning, nthreads=nthreads, count2=False)

    if wattrs is None: wattrs = WeightAttrs()
    wattrs.check(*particles)
    # An unset selection keeps every pair, an unset veto drops none
    sattrs = [SelectionAttrs() if attrs is None else attrs for attrs in (sattrs12, sattrs13, sattrs23)]
    vetos = [SelectionAttrs() if attrs is None else attrs for attrs in (veto12, veto13, veto23)]
    battrs = (battrs12, battrs13, battrs23)
    mattrs = _close_meshes(particles, (mattrs1, mattrs2, mattrs3), sattrs, battrs, close_pair, backend=mode)

    cparticles = [_to_c_particles(particle) for particle in particles]
    return _dispatch(mode, 'count3close', (*cparticles, *[mesh._to_c() for mesh in mattrs], *battrs),
                     dict(wattrs=wattrs._to_c(), sattrs12=sattrs[0], sattrs13=sattrs[1], sattrs23=sattrs[2],
                          veto12=vetos[0], veto13=vetos[1], veto23=vetos[2], close_pair=close_pair, nearer=nearer,
                          ells=[] if ells is None else ells),
                     cuda_tuning, cpu_tuning)


def count3(*particles: Particles,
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
           spattrs: SplitAttrs = None,
           nthreads: int = 1,
           backend: str = None,
           tuning: dict = None,
           gattrs: GroupAttrs = None):
    """
    Perform factorized triplet counts with the CUDA or CPU backend.

    For each primary particle in catalog 1, catalog 2 is binned as a
    function of the (1, 2) separation and catalog 3 is binned as a function
    of the (1, 3) separation. The accumulated contribution is

    .. math::

        w_1 \\, w_2(r_{12}) \\, w_3(r_{13})

    There is no binning or selection in terms of the (2, 3) separation.
    When catalogs 2 and 3 are the same ``Particles`` object, with the same
    binning, selection, veto and mesh on both legs, catalog 2 is binned once
    and serves both legs.

    Parameters
    ----------
    *particles : Particles
        Exactly three ``Particles`` instances corresponding to catalogs
        1, 2, and 3.
    battrs12 : BinAttrs
        Binning specification for pair (1, 2).
    battrs13 : BinAttrs
        Binning specification for pair (1, 3).
    wattrs : WeightAttrs, optional
        Weight attributes. If ``None``, defaults to ``WeightAttrs()``.
    sattrs12 : SelectionAttrs, optional
        Selection attributes for pair (1, 2).
    sattrs13 : SelectionAttrs, optional
        Selection attributes for pair (1, 3).
    veto12 : SelectionAttrs, optional
        Veto selection for pair (1, 2).
    veto13 : SelectionAttrs, optional
        Veto selection for pair (1, 3).
    mattrs1, mattrs2, mattrs3 : MeshAttrs, optional
        Mesh attributes used for catalogs 1, 2, and 3.
    ells : list of tuples, optional
        Projections :math:`(\\ell_1, \\ell_2, m)` to compute, with :math:`\\ell_1` among the multipoles of ``battrs12``, :math:`\\ell_2` among those
        of ``battrs13`` and :math:`|m| \\leq \\min(\\ell_1, \\ell_2)`: :math:`m \\geq 0` for the real part, :math:`m < 0` for the imaginary part of :math:`|m|`.
        The projection axis of the output is then these, in this order. If ``None``, all the projections, the real parts then the imaginary parts
        of each :math:`(\\ell_1, \\ell_2)` (:func:`poles_to_ells`).
    spattrs : SplitAttrs, optional
        With mode 'matrix', one histogram per triplet of split labels: the counts have three leading axes of size ``nsplits``,
        for the labels of the particles of catalogs 1, 2 and 3.
    nthreads : int, optional
        Deprecated: number of GPUs within the same node to run in parallel on.
        Use ``tuning={'nthreads': ...}`` instead.
    backend : str, optional
        'cuda' or 'cpu', as for :func:`count2`.
    tuning : dict, optional
        Tuning options for the selected backend, as for :func:`count2` but
        without ``scatter`` and ``float32``.
    gattrs : GroupAttrs, optional
        Group attributes, to count groups of particles, as in :func:`count2`: particles 2 and 3 in cells set by the bins of
        their legs, and particle 1 in the smallest of the two.
        By default, no grouping: the counts are exact.

    Returns
    -------
    dict
        Output of the native ``count3`` call, typically ``{"weight": array}``.
    """
    if spattrs is None: spattrs = SplitAttrs()
    _check_count3(particles, battrs12, battrs13, None, wattrs, close=False, spattrs=spattrs)
    assert len(particles) == 3
    if gattrs is not None:
        return _count_grouped(count3, *particles, gattrs=gattrs, battrs12=battrs12, battrs13=battrs13, wattrs=WeightAttrs() if wattrs is None else wattrs,
                              sattrs12=sattrs12, sattrs13=sattrs13, veto12=veto12, veto13=veto13, mattrs1=mattrs1, mattrs2=mattrs2, mattrs3=mattrs3,
                              ells=ells, spattrs=spattrs, nthreads=nthreads, backend=backend, tuning=tuning)
    mode = _resolve_backend(backend)
    cuda_tuning, cpu_tuning = _resolve_tuning(mode, tuning, nthreads=nthreads, count2=False)

    if wattrs is None: wattrs = WeightAttrs()
    wattrs.check(*particles)
    # An unset selection keeps every pair, an unset veto drops none
    sattrs12, sattrs13, veto12, veto13 = [SelectionAttrs() if attrs is None else attrs for attrs in (sattrs12, sattrs13, veto12, veto13)]
    if mattrs1 is None: mattrs1 = MeshAttrs(particles[0], sattrs=sattrs12, battrs=battrs12, backend=mode)
    if mattrs2 is None: mattrs2 = MeshAttrs(particles[1], sattrs=sattrs12, battrs=battrs12, backend=mode)
    if mattrs3 is None: mattrs3 = MeshAttrs(particles[2], sattrs=sattrs13, battrs=battrs13, backend=mode)

    cparticles = [_to_c_particles(particle) for particle in particles]
    # An extension compiled before the splits of count3 still serves the counts without them
    split_kwargs = {'spattrs': spattrs} if spattrs.nsplits else {}
    return _dispatch(mode, 'count3', (*cparticles, mattrs1._to_c(), mattrs2._to_c(), mattrs3._to_c(), battrs12, battrs13),
                     dict(wattrs=wattrs._to_c(), sattrs12=sattrs12, sattrs13=sattrs13, veto12=veto12, veto13=veto13,
                          ells=[] if ells is None else ells, symmetric=particles[1] is particles[2], **split_kwargs),
                     cuda_tuning, cpu_tuning)


def countn_ells(n: int, ellmax: int, parity: str = 'even', poles: list = None):
    """
    Return the functions of n - 1 directions with multipoles up to ``ellmax``, as :func:`countn` takes them.

    Parameters
    ----------
    n : int
        Number of points, from 3 to 6.
    ellmax : int
        Largest multipole of each leg. The intermediate multipoles go up to their sum.
    parity : str, default='even'
        'even' for the functions with an even sum of the multipoles of the legs and of the line of sight, 'odd' for the others,
        which change sign in a mirror, and 'all' for both.
    poles : list, default=None
        Multipoles of the line of sight. If ``None``, the functions do not depend on it.

    Returns
    -------
    ells : list of tuples
        Without line of sight, :math:`(\\ell, \\ell)` for ``n = 3``, :math:`(\\ell_1, \\ell_2, \\ell_3)` for ``n = 4``,
        :math:`(\\ell_1, \\ell_2, \\ell_{12}, \\ell_3, \\ell_4)` for ``n = 5`` and
        :math:`(\\ell_1, \\ell_2, \\ell_{12}, \\ell_3, \\ell_{123}, \\ell_4, \\ell_5)` for ``n = 6``.
        With the multipole :math:`\\ell` of the line of sight, :math:`(\\ell_1, \\ell_2, \\ell)` for ``n = 3``,
        :math:`(\\ell_1, \\ell_2, \\ell_{12}, \\ell_3, \\ell)` for ``n = 4``,
        :math:`(\\ell_1, \\ell_2, \\ell_{12}, \\ell_3, \\ell_4, \\ell_{34}, \\ell)` for ``n = 5`` and
        :math:`(\\ell_1, \\ell_2, \\ell_{12}, \\ell_3, \\ell_{123}, \\ell_4, \\ell_5, \\ell_{45}, \\ell)` for ``n = 6``.
    """
    if n not in COUNTN_ORDERS:
        raise ValueError(f'n must be one of {COUNTN_ORDERS}, got {n}')
    if parity not in ['even', 'odd', 'all']:
        raise ValueError(f"parity must be 'even', 'odd' or 'all', got {parity!r}")

    # The multipoles of the legs of each half, coupled one after the other
    halves = []
    for nlegs in [n // 2, n - 1 - n // 2]:
        chains = [(ell,) for ell in range(ellmax + 1)]
        for _ in range(nlegs - 1):
            chains = [(*chain, ell, total) for chain in chains for ell in range(ellmax + 1) for total in range(abs(chain[-1] - ell), chain[-1] + ell + 1)]
        halves.append(chains)
    ells = []
    for first in halves[0]:
        for second in halves[1]:
            for pole in [0] if poles is None else poles:
                if not abs(first[-1] - second[-1]) <= pole <= first[-1] + second[-1]: continue
                total = first[0] + sum(first[1::2]) + second[0] + sum(second[1::2]) + pole
                if parity != 'all' and total % 2 != ['even', 'odd'].index(parity): continue
                if poles is not None: ells.append((*first, *second, pole))
                # Without line of sight, the last multipole of the second half is that of the first one
                elif n == 3: ells.append((*first, *second))
                else: ells.append((*first, *second[:-1]))
    return ells


def countn_bins(battrs: BinAttrs, n: int, gap: float = 0., catalogs: tuple = None):
    """
    Return the sets of n - 1 separation bins that :func:`countn` counts.

    The bins increase among the legs of a same catalog, as these are interchangeable, and as a particle would be counted twice in a
    same n-tuplet if two of them had the same bin. The legs of different catalogs take all bins, the same one included.

    Parameters
    ----------
    battrs : BinAttrs
        Binning in ``s``.
    n : int
        Number of points.
    gap : float, default=0.
        Smallest separation between two bins of a set, from the upper edge of one to the lower edge of the other.
    catalogs : tuple, default=None
        Catalog of each of the n - 1 legs. If ``None``, they all have the same.

    Returns
    -------
    bins : array
        Indices of the bins, of shape (number of sets, n - 1).
    """
    edges = battrs.edges('s')
    if catalogs is None: catalogs = (0,) * (n - 1)
    # Whether a bin (second axis) can follow another one (first axis). Rounding must not reject bins that are exactly the gap apart
    increasing = edges[:, 0] - edges[:, 1:] >= gap - 1e-9 * edges[-1, 1]
    increasing &= np.arange(len(edges)) > np.arange(len(edges))[:, None]
    different = increasing | increasing.T
    if gap <= 0.: different[...] = True
    bins = np.arange(len(edges))[:, None]
    for ileg in range(1, n - 1):
        allowed = np.ones((len(bins), len(edges)), dtype=bool)
        for jleg in range(ileg): allowed &= (increasing if catalogs[jleg] == catalogs[ileg] else different)[bins[:, jleg]]
        iset, ibin = np.nonzero(allowed)
        bins = np.column_stack([bins[iset], ibin])
    return bins


def _prepare_countn(particles, n, battrs, ells, los, gap, wattrs, sattrs, veto, mattrs, backend):
    """Check a request of N-point counts, and return the particles 1 and the different catalogs of the legs, their meshes, and the other
    arguments of the extensions of the two backends."""
    if n not in COUNTN_ORDERS:
        raise ValueError(f'n must be one of {COUNTN_ORDERS}, got {n}')
    if len(particles) not in [2, n]:
        raise ValueError(f'countn takes 2 or n = {n} particles, got {len(particles)}')
    if list(battrs.varnames) != ['s']:
        raise ValueError(f'battrs bins in {list(battrs.varnames)}, but the N-point counts bin in s only')
    if getattr(wattrs.angular, 'weight', None) is not None or getattr(wattrs.bitwise, 'weights', None):
        raise ValueError('the N-point counts apply neither angular nor bitwise weights')
    if any(particle.index_value('split') for particle in particles):
        raise ValueError('the N-point counts take no split labels')
    wattrs.check(*particles)
    if isinstance(ells, dict): ells = countn_ells(n, **ells)
    nells = max(2 * n - 5, 2) if los is None else 2 * n - 3
    for ell in ells:
        if len(ell) != nells: raise ValueError(f'with los = {los}, the functions of n = {n} have {nells} multipoles, got {tuple(ell)}')
    if los is None:
        # The kernels take the multipole of the second half, that of the first one, and a zero multipole of the line of sight
        ells = [(*ell, 0) if n == 3 else (*ell, ell[2 * (n // 2) - 2], 0) for ell in ells]

    # An unset selection keeps every pair, an unset veto drops none
    sattrs, veto = [SelectionAttrs() if attrs is None else attrs for attrs in (sattrs, veto)]
    if mattrs is None: mattrs = [MeshAttrs(particle, sattrs=sattrs, battrs=battrs, backend=backend) for particle in particles]
    # Each different catalog of the legs, given once
    legs = particles[1:] if len(particles) == n else particles[1:] * (n - 1)
    secondaries, mattrs2 = [], []
    for particle, mattr in zip(particles[1:], mattrs[1:]):
        if any(particle is other for other in secondaries): continue
        secondaries.append(particle)
        mattrs2.append(mattr)
    catalogs = [next(index for index, other in enumerate(secondaries) if particle is other) for particle in legs]
    bins = countn_bins(battrs, n, gap=gap, catalogs=catalogs)
    kwargs = dict(n=n, ells=[list(ell) for ell in ells], bins=bins.tolist(), catalogs=catalogs, los=los or '', wattrs=wattrs._to_c(), sattrs=sattrs, veto=veto)
    return [particles[0], *secondaries], (mattrs[0]._to_c(), [mattr._to_c() for mattr in mattrs2]), kwargs


def countn(*particles: Particles,
           n: int,
           battrs: BinAttrs,
           ells: list | dict,
           los: str = None,
           gap: float = 0.,
           wattrs: WeightAttrs = None,
           sattrs: SelectionAttrs = None,
           veto: SelectionAttrs = None,
           mattrs: list = None,
           backend: str = None,
           tuning: dict = None):
    """
    Perform N-point counts on multipoles, for n = 3 to 6, with the CUDA or CPU backend.

    Around each particle of catalog 1, one particle is taken for each of the n - 1 legs, in a separation bin, and the
    product of the weights is accumulated on functions of the n - 1 directions that do not change when they are all rotated
    (`Cahn & Slepian 2020 <https://arxiv.org/abs/2010.14418>`_), as `encore <https://arxiv.org/abs/2105.08722>`_ does. For
    example, for ``n = 4``:

    .. math::

        (4 \\pi)^{3 / 2} \\sum_{m_1 m_2 m_3} \\begin{pmatrix} \\ell_1 & \\ell_2 & \\ell_3 \\\\ m_1 & m_2 & m_3 \\end{pmatrix}
        w_1 \\, w_2 Y_{\\ell_1 m_1}(\\hat{r}_{12}) \\, w_3 Y_{\\ell_2 m_2}(\\hat{r}_{13}) \\, w_4 Y_{\\ell_3 m_3}(\\hat{r}_{14})

    With a line of sight :math:`\\hat{\\eta}`, the functions are those of n directions, the last one being
    :math:`\\hat{\\eta}`, of multipole :math:`\\ell`. For example, for ``n = 3``:

    .. math::

        (4 \\pi)^{3 / 2} \\sum_{m_1 m_2 m} \\begin{pmatrix} \\ell_1 & \\ell_2 & \\ell \\\\ m_1 & m_2 & m \\end{pmatrix}
        w_1 \\, w_2 Y_{\\ell_1 m_1}(\\hat{r}_{12}) \\, w_3 Y_{\\ell_2 m_2}(\\hat{r}_{13}) \\, Y_{\\ell m}(\\hat{\\eta})

    For more legs, the first two are coupled into :math:`\\ell_{12}`, then the next one, and for ``n = 5`` and ``n = 6`` the last two
    into :math:`\\ell_{34}` and :math:`\\ell_{45}`, which are coupled with the multipole of the others into that of the line of sight.
    The functions of zero multipole of the line of sight are those without line of sight.

    The function of zero multipoles is 1, so that its counts are those of the n-tuplets. The functions with an odd sum of the
    multipoles of the legs and of the line of sight are imaginary: the counts are then their imaginary part.
    There is no binning or selection of the separations between the particles of the legs, but ``gap`` bounds them from below.

    The correlation function of a survey is obtained from the counts of a single field, the data with the randoms at
    negative weights, given for all the catalogs, and the counts of the randoms: see :func:`cucount.types.countn`
    and :class:`lsstypes.CountNCorrelation`, which corrects for the shape of the survey.

    Parameters
    ----------
    *particles : Particles
        Either two ``Particles`` instances, the second one for all the legs, or ``n`` of them, the first one then one for each leg.
        The legs given the same instance are interchangeable, see :func:`countn_bins`.
        Pairs at zero separation, such as a particle with itself, are left out.
    n : int
        Number of points, from 3 to 6.
    battrs : BinAttrs
        Binning in ``s`` of the separations to particle 1.
    ells : list of tuples, dict
        Functions, as returned by :func:`countn_ells`, or a dictionary of its arguments ``ellmax``, ``parity`` and ``poles``.
    los : str, default=None
        Line of sight: 'firstpoint' for the direction of particle 1, 'x', 'y' or 'z'. If ``None``, the functions do not depend on it.
        The functions have a multipole of the line of sight if and only if there is one.
    gap : float, default=0.
        Smallest separation between the bins of a set, see :func:`countn_bins`. The particles of the legs are then at least this
        far from each other.
    wattrs : WeightAttrs, optional
        Weight attributes. If ``None``, defaults to ``WeightAttrs()``. Angular and bitwise weights are not supported.
    sattrs : SelectionAttrs, optional
        Selection attributes for the pairs of a particle 1 and a particle of a leg.
    veto : SelectionAttrs, optional
        Veto selection for the same pairs.
    mattrs : list of MeshAttrs, optional
        Mesh attributes used for each of ``particles``.
    backend : str, optional
        As for :func:`count2`.
    tuning : dict, optional
        Tuning options for the selected backend, as for :func:`count2` but
        without ``scatter`` and ``float32``.

    Returns
    -------
    dict
        ``{"weight": array}``, of shape (sets of bins of :func:`countn_bins`, functions).
    """
    mode = _resolve_backend(backend)
    cuda_tuning, cpu_tuning = _resolve_tuning(mode, tuning, count2=False)
    if wattrs is None: wattrs = WeightAttrs()
    particles, mattrs, kwargs = _prepare_countn(particles, n, battrs, ells, los, gap, wattrs, sattrs, veto, mattrs, mode)
    particles = [_to_c_particles(particle) for particle in particles]
    return _dispatch(mode, 'countn', (particles[0], particles[1:], *mattrs, battrs), kwargs, cuda_tuning, cpu_tuning)


# Create a lookup table for set bits per byte
_popcount_lookuptable = np.array([bin(i).count('1') for i in range(256)], dtype=np.int32)


def popcount(*arrays, np=np):
    """
    Return number of 1 bits in each value of input array.
    Inspired from https://github.com/numpy/numpy/issues/16325.
    """
    try:
        _popcount = np.bitwise_count
    except AttributeError:
        def _popcount(array):
            return _popcount_lookuptable[array.view((np.uint8, (array.dtype.itemsize,)))].sum(axis=-1)
    return sum(_popcount(array) for array in arrays)


def reformat_bitarrays(*arrays, dtype=np.uint64, copy=True, np=np):
    """
    Reformat input integer arrays into list of arrays of type ``dtype``.
    If, e.g. 6 arrays of type ``np.uint8`` are input, and ``dtype`` is ``np.uint32``,
    a list of 2 arrays is returned.

    Parameters
    ----------
    arrays : integer arrays
        Arrays of integers to reformat.

    dtype : string, dtype
        Type of output integer arrays.

    copy : bool, default=True
        If ``False``, avoids copy of input arrays if ``dtype`` is uint8.

    Returns
    -------
    arrays : list
        List of integer arrays of type ``dtype``, representing input integer arrays.
    """
    dtype = np.dtype(dtype)
    toret = []
    nremainingbytes = 0
    for array in arrays:
        # first bits are in the first byte array
        if np.__name__.startswith('jax'):
            import jax
            arrayofbytes = jax.lax.bitcast_convert_type(array, np.uint8)
        else:
            arrayofbytes = array.view((np.uint8, (array.dtype.itemsize,)))
        arrayofbytes = np.moveaxis(arrayofbytes, -1, 0)
        for ibyte in range(arrayofbytes.shape[0]):  # for JAX-sharding-friendliness
            arrayofbyte = arrayofbytes[ibyte]
            if nremainingbytes == 0:
                toret.append([])
                nremainingbytes = dtype.itemsize
            newarray = toret[-1]
            nremainingbytes -= 1
            newarray.append(arrayofbyte[..., None])
    for iarray, array in enumerate(toret):
        npad = dtype.itemsize - len(array)
        if npad: array += [np.zeros_like(array[0])] * npad
        if len(array) > 1 or copy:
            toret[iarray] = np.squeeze(np.concatenate(array, axis=-1).view(dtype), axis=-1)
        else:
            toret[iarray] = array[0][..., 0]
    return toret


@functools.lru_cache(maxsize=10, typed=False)
def joint_occurences(nrealizations=128, max_occurences=None, noffset=1, default_value=0):
    """
    Return expected value of inverse counts, i.e. eq. 21 of arXiv:1912.08803.

    Parameters
    ----------
    nrealizations : int
        Number of realizations (including current realization).
    max_occurences : int, default=None
        Maximum number of occurences (including ``noffset``).
        If ``None``, defaults to ``nrealizations``.
    noffset : int, default=1
        The offset added to the bitwise count, typically 0 or 1.
        See "zero truncated estimator" and "efficient estimator" of arXiv:1912.08803.
    default_value : float, default=0.
        The default value of pairwise weights if the denominator is zero (defaulting to 0).

    Returns
    -------
    occurences : list
        Expected value of inverse counts.
    """
    # gk(c1, c2)
    if max_occurences is None: max_occurences = nrealizations

    def prob(c12, c1, c2):
        return math.comb(c1 - noffset, c12 - noffset) * math.comb(nrealizations - c1, c2 - c12) / math.comb(nrealizations - noffset, c2 - noffset)

    def fk(c12):
        if c12 == 0:
            return default_value
        return nrealizations / c12

    toret = []
    for c1 in range(noffset, max_occurences + 1):
        row = []
        for c2 in range(noffset, c1 + 1):
            # we have c12 <= c1, c2 and nrealizations >= c1 + c2 + c12
            row.append(sum(fk(c12) * prob(c12, c1, c2) for c12 in range(max(noffset, c1 + c2 - nrealizations), min(c1, c2) + 1)))
        toret.append(row)

    return toret


def count2_analytic(battrs: BinAttrs, mattrs: MeshAttrs=None):
    """
    Perform pair counts analytically for periodic boxes.

    Parameters
    ----------
    battrs : BinAttrs
        Binning specification (edges/shape) for the pair counts.
    mattrs : MeshAttrs or array, optional
        Mesh attributes (boxsize).

    Returns
    -------
    counts : array
        Normalized analytical pair counts in each bin.
    """
    boxsize = getattr(mattrs, 'boxsize', mattrs) * np.ones(3, dtype=np.float64)
    edges = battrs.edges()
    mode = tuple(edges)
    shape = battrs.shape
    if mode == ('s',):
        v = 4. / 3. * np.pi * edges['s']**3
        dv = np.diff(v, axis=-1)
    elif mode == ('s', 'mu'):
        # we bin in mu
        v = 2. / 3. * np.pi * edges['s'][..., None, None]**3 * edges['mu']
        dv = np.diff(np.diff(v, axis=1), axis=-1)
    elif mode == ('s', 'pole'):
        v = 4. / 3. * np.pi * edges['s']**3
        dv = np.diff(v, axis=-1)
        dv = np.concatenate([(ell == 0) * dv[..., None] for ell in battrs.coords('pole')], axis=-1)
    elif mode == ('rp', 'pi'):
        v = np.pi * edges['rp'][..., None, None]**2 * edges['pi']
        dv = np.diff(np.diff(v, axis=1), axis=-1)
    elif mode == ('rp',):
        los = battrs.losnames[0]
        v = np.pi * edges['rp']**2 * boxsize['xyz'.index(los)]
        dv = np.diff(v, axis=-1)
    else:
        raise NotImplementedError(f'No analytic pair counter provided for binning {mode}')
    return np.squeeze(dv).reshape(shape) / boxsize.prod()


def count3_analytic(battrs12: BinAttrs, battrs13: BinAttrs, mattrs: MeshAttrs=None):
    """
    Perform triplet counts analytically for periodic boxes.

    Parameters
    ----------
    battrs12, battrs13 : BinAttrs
        Binning specification (edges/shape) for the pair counts.
    mattrs : MeshAttrs or array, optional
        Mesh attributes (boxsize).

    Returns
    -------
    counts : array
        Normalized analytical triplet counts in each bin.
    """
    boxsize = getattr(mattrs, 'boxsize', mattrs) * np.ones(3, dtype=np.float64)
    dvs = []
    for battrs in [battrs12, battrs13]:
        edges = battrs.edges()
        mode = tuple(edges)
        if mode == ('s',) or mode == ('s', 'pole'):
            v = 4. / 3. * np.pi * edges['s']**3
            dv = np.diff(v, axis=-1)
        else:
            raise NotImplementedError(f'No analytic pair counter provided for binning {mode}')
        dv /= boxsize.prod()
        dvs.append(dv)
    dv = math.prod(np.meshgrid(*dvs, indexing='ij', sparse=True))
    ells = poles_to_ells(battrs12, battrs13, with_prefactor=False)
    if ells:
        factor = np.zeros(len(ells))
        ell0 = (0, 0, 0)
        if ell0 in ells:
            factor[ells.index(ell0)] = 1.
        dv = dv[..., None] * factor
    return dv


def countn_analytic(battrs: BinAttrs, n: int, ells: list | dict, gap: float = 0., mattrs: MeshAttrs = None, catalogs: tuple = None):
    """
    Perform N-point counts analytically for periodic boxes.

    Parameters
    ----------
    battrs, n, ells, gap :
        As for :func:`countn`.
    mattrs : MeshAttrs or array, optional
        Mesh attributes (boxsize).
    catalogs : tuple, default=None
        Catalog of each of the n - 1 legs, see :func:`countn_bins`.

    Returns
    -------
    counts : array
        Normalized analytical counts, of shape (sets of bins of :func:`countn_bins`, functions).
    """
    boxsize = getattr(mattrs, 'boxsize', mattrs) * np.ones(3, dtype=np.float64)
    if isinstance(ells, dict): ells = countn_ells(n, **ells)
    volumes = 4. / 3. * np.pi * np.diff(battrs.edges('s')**3, axis=-1)[..., 0] / boxsize.prod()
    counts = volumes[countn_bins(battrs, n, gap=gap, catalogs=catalogs)].prod(axis=-1)
    # Uniform particles have no preferred direction
    return counts[:, None] * np.array([not any(ell) for ell in ells], dtype=np.float64)
