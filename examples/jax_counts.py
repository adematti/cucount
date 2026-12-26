"""
Pair counts with the JAX API, on one device and sharded over several.

:mod:`cucount.jax` has the same classes and functions as :mod:`cucount.numpy`, but takes jax
arrays and calls the kernels through the JAX FFI: the counts can then be part of a jitted
function, on the devices jax runs on, without copies to and from the host. Under a sharding
mesh, catalogue 1 is split across the devices, catalogue 2 is replicated, and the counts are
summed over the devices.

jax must run in double precision, ``jax.config.update('jax_enable_x64', True)``. The kernels
are those of jax's platform: CUDA on GPUs, the CPU backend on CPUs. Several CPU devices need
XLA_FLAGS before jax starts, as in the first command below; on a GPU node, the devices are the
visible GPUs. With N CPU devices, each FFI call uses 1 / N of the CPUs
(see :func:`cucount.jax.set_cpu_nthreads`).

Run it with::

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 python examples/jax_counts.py
    python examples/jax_counts.py  # on a GPU node
"""
import time

import numpy as np
import jax
from jax import numpy as jnp

jax.config.update('jax_enable_x64', True)

from cucount import jax as cucount_jax
from cucount import numpy as cucount_numpy

from mocks import thomas_process


devices = jax.devices()
print(f'{len(devices):d} jax device(s): {devices}')

boxsize = 500.
positions = thomas_process(boxsize=boxsize)
weights = np.random.default_rng(42).uniform(0.5, 1.5, len(positions))
battrs = cucount_numpy.BinAttrs(s=np.linspace(0., 60., 31), mu=(np.linspace(-1., 1., 101), 'z'))

# The reference: the numpy API, with the same instance twice for the auto-correlation
particles = cucount_numpy.Particles(positions, weights)
mattrs = cucount_numpy.MeshAttrs(particles, boxsize=boxsize, boxcenter=0., battrs=battrs, periodic=True)
t0 = time.time()
reference = cucount_numpy.count2(particles, particles, battrs=battrs, mattrs=mattrs)['weight']
print(f'numpy API: {time.time() - t0:.2f} s')


def count(particles):
    # mattrs and battrs are fixed when the function is traced, the particles are its argument
    return cucount_jax.count2(particles, particles, battrs=battrs, mattrs=mattrs)['weight']


def run(particles, label):
    # A new jitted function for each setting, since the sharding mesh is read when tracing
    jitted = jax.jit(count)
    for call in ['first call, with compilation', 'second call']:
        t0 = time.time()
        counts = jitted(particles).block_until_ready()
        print(f'JAX API, {label}, {call}: {time.time() - t0:.2f} s')
    print(f'max relative difference with the numpy API: {np.max(np.abs(counts / reference - 1.)):.2e}')


# One device: the arrays live on it, and the count is jitted like any jax function
run(cucount_jax.Particles(jnp.asarray(positions), jnp.asarray(weights)), 'one device')

# All devices: within a sharding mesh, exchange=True spreads the particles over the devices,
# padding them with zero weights to a multiple of the device count
if len(devices) > 1:
    with cucount_jax.create_sharding_mesh() as sharding_mesh:
        particles = cucount_jax.Particles(positions, weights, exchange=True)
        print(f'catalogue sharded as {particles.positions.sharding.spec} over {sharding_mesh.devices.size:d} devices, '
              f'with {particles.size - len(positions):d} padding particles')
        run(particles, f'{len(devices):d} devices')
