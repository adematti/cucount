"""The CUDA backend as an oracle for the CPU one.

The tests that need it skip themselves on a build without the CUDA extension (-DCUCOUNT_BUILD_CUDA=OFF) or on a node
without a GPU, so that the suite still checks the CPU backend against the numpy brute force there.
"""
import numpy as np
import pytest

import cucount.numpy


def cuda_available():
    """Return whether the CUDA extension is built."""
    try:
        import cucountlib.cuda  # noqa: F401
        return True
    except ImportError:
        return False


# Built is not enough: on a node without a GPU the CUDA kernels exit the process.
CUDA = cuda_available() and cucount.numpy.cudalib.device_count() > 0
needs_cuda = pytest.mark.skipif(not CUDA, reason='CUDA extension not built, or no GPU visible')

# The two backends accumulate in different orders (per-thread histograms on the GPU, SIMD lanes and threads on the CPU),
# so their counts agree to this relative tolerance rather than exactly.
RTOL = 1e-9


def compare_backends(count, *particles, **kwargs):
    """Run ``count`` (count2, count3 or count3close of :mod:`cucount.numpy`) on the CPU and CUDA backends with the same
    arguments, and assert that every count agrees to RTOL."""
    cpu = count(*particles, backend='cpu', **kwargs)
    cuda = count(*particles, backend='cuda', **kwargs)
    for name, value in cuda.items():
        np.testing.assert_allclose(cpu[name], value, rtol=RTOL, atol=0, err_msg=f'CPU and CUDA backends disagree on {name!r}')
