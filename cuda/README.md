# CUDA backend

The default backend: the `cucountlib.cuda` extension (count2, count3,
count3close on the GPU) and, when `jax.ffi` headers are found at build time,
the `cucountlib.ffi_cuda` module behind the JAX API. See the
[top-level README](../README.md) for usage; this directory only holds the
CUDA sources, mirroring [cpu/](../cpu/).

Backend-neutral code lives at the repository root and is compiled into these
modules too: the headers of `include/` (the attribute classes in `attrs.h`,
the request bundles in `args.h` and their checks in `validate.h`, the per-pair
math in `cmath.h` and `weight2.h`, the cells and windows in `mesh_math.h`, the
output layouts in `layout.h`, the count3 product plan in `count3_batch.h`, the
shared bindings in `bind.h`, `ffi_request.h` and `ffi_handler.h`, and the
types in `common.h`) and `src/logger.cpp`.

## Build

Built by the root project by default:

```bash
cmake -S .. -B build            # or: pip install .
```

`-DCMAKE_CUDA_ARCHITECTURES=...` overrides the default, `70 75 80`, or `75 80`
with CUDA >= 13, which dropped `compute_70` (`80` alone suits an A100).
`-DCUCOUNT_BUILD_CUDA=OFF` skips this directory entirely; `cucount.numpy`
then still imports and serves `backend='cpu'`.

## Kernel limits

`ELLMAX` in `include/common.h` caps the multipoles of the triplet counts, and
`MMAX_SIZE` follows it. The extensions refuse a request above it
(`validate_count3` in `include/validate.h`), and the Python frontend mirrors it
as `KERNEL_ELLMAX` to refuse it first, by name.
