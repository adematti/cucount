# Examples

The notebooks of [nb/](../nb/) explain most of these measurements step by step. Each script here runs on its own, on toy catalogues it generates (`mocks.py`), and compares what
cucount measures with the analytic value where there is one. They run on the CUDA backend if a
GPU is visible, else on the CPU backend; `--backend cpu` or `--backend cuda` picks one, and
`--plot <file>` saves a figure. Run them from the repository root or from this directory:

```bash
python examples/box_correlation.py --plot box_correlation.png
```

| Script | Shows |
|---|---|
| [box_correlation.py](box_correlation.py) | 2PCF of a periodic box: (s, mu), (s, pole) and (rp, pi) binnings, analytic random counts, multipoles and w_p, against the analytic value |
| [survey_correlation.py](survey_correlation.py) | 2PCF of a survey with randoms: Landy-Szalay multipoles with the midpoint line of sight, and jackknife errors from `splits` and `SplitAttrs` |
| [angular_shear.py](angular_shear.py) | Angular clustering w(theta), galaxy-shear (spin 0 x 2) and shear-shear (spin 2 x 2) correlations, with the sign convention of the ellipticities, and an optional comparison with TreeCorr |
| [pip_weights.py](pip_weights.py) | Bitwise (PIP) weights and angular upweights correcting a toy fibre assignment |
| [three_point.py](three_point.py) | 3PCF multipoles of a periodic box with `count3`, Landy-Szalay with randoms, against the analytic value; `count3close` binning the third side |
| [n_point.py](n_point.py) | 4-, 5- or 6-point correlation function of a survey with `countn`: correction for the shape of the survey, and connected part, against the analytic value |
| [grouping.py](grouping.py) | Pair and triplet counts of the randoms of a survey with groups of particles (`GroupAttrs`): time and error against the exact counts |
| [jax_counts.py](jax_counts.py) | The JAX API: jitted counts on one device, and sharded over several |

All but `jax_counts.py` use [lsstypes](https://github.com/adematti/lsstypes) to form the
estimators, through `cucount.types`; `--plot` needs matplotlib, `angular_shear.py --treecorr`
needs TreeCorr.

The toy catalogues, in `mocks.py`, are Thomas processes: parents uniform in a box, each with a Poisson number of
children offset by a Gaussian; only the children are kept. Their two-, three- and four-point correlation
functions are analytic.
