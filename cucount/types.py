import math
import sys

import numpy as np

from cucount.numpy import Particles, BinAttrs, WeightAttrs, MeshAttrs, countn_bins, countn_ells, symmetrize_poles, _get_ells


def _use_jax(particles):
    """Return whether ``particles`` come from :mod:`cucount.jax`, which is then already imported."""
    return 'cucount.jax' in sys.modules and isinstance(particles, sys.modules['cucount.jax'].Particles)


def _get_coords_edges(battrs, suffix=''):
    coord_names = list(battrs.coords())
    coord_names = [name for name in coord_names if name != 'pole']
    coords, edges = battrs.coords(coord_names), battrs.edges(coord_names)
    coords = {f'{name}{suffix}': coord for name, coord in zip(coord_names, coords)}
    edges = {f'{name}{suffix}_edges': edge for name, edge in zip(coord_names, edges)}
    ells = _get_ells(battrs)
    return coords, edges, ells


def _count2_to_lsstypes(counts: np.ndarray, norm: np.ndarray, battrs=None, attrs: dict=None):
    import lsstypes as types
    coords, edges, ells = _get_coords_edges(battrs)
    norm = norm * np.ones_like(counts)
    kw = dict(**coords, **edges, coords=list(coords), attrs=attrs or {})
    if ells:
        poles = [types.Count2Pole(counts=counts[..., ill], norm=norm[..., ill], **kw, ell=ell) for ill, ell in enumerate(ells)]
        return types.Count2Poles(poles)
    return types.Count2(counts=counts, norm=norm, **kw)


def compute_norm2(*particles: Particles, wattrs: WeightAttrs=None, masks=None, return_sum_weights=False):
    """Compute the 2-point normalization, including autocorr self-pair removal."""
    if wattrs is None: wattrs = WeightAttrs()

    autocorr = len(particles) == 1

    weights1 = [wattrs(particle) for particle in particles]
    weights1 += [weights1[-1]] * (2 - len(weights1))

    if masks is not None:
        masks = list(masks)
        masks += [masks[-1]] * (2 - len(masks))
        weights1 = [w * m for w, m in zip(weights1, masks)]

    sum_weights1 = [w.sum() for w in weights1]
    norm = math.prod(sum_weights1)

    if autocorr:
        weights2 = wattrs(*(particles[:1] * 2))
        if masks is not None:
            weights2 = weights2 * masks[0] * masks[1]
        norm = norm - weights2.sum()

    if return_sum_weights:
        return norm, sum_weights1
    return norm


def count2(*particles: Particles, battrs: BinAttrs=None, wattrs: WeightAttrs=None, norm=None, **kwargs):
    """
    Perform pair counts using the native cucount library, exporting to :mod:`lsstypes` format.

    Parameters
    ----------
    *particles : Particles
        Exactly two Particles instances to correlate (positions, optional weights/spin/bitwise).
        If from :mod:`cucount.jax`, use corresponding :func:`cucount.jax.count2`.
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
    gattrs : GroupAttrs, optional
        Group attributes, to count groups of particles. By default, no grouping: the counts are exact.
    **kwargs : int, optional
        Optional arguments for count2.

    Returns
    -------
    result : dict of Count2 or Count2Jackknife
        Pair counts in :mod:`lsstypes` format.
    """
    import lsstypes as types
    if wattrs is None: wattrs = WeightAttrs()
    autocorr = len(particles) == 1
    use_jax = _use_jax(particles[0])
    if use_jax:
        import jax
        from cucount.jax import count2
    else:
        from cucount.numpy import count2
    if 'k' in battrs.varnames: raise NotImplementedError('k not supported')
    raw_counts = count2(*(particles * 2 if autocorr else particles), battrs=battrs, wattrs=wattrs, **kwargs)
    # input_norm, just in case norm happens to be 0
    input_norm = norm

    if autocorr:
        # Weights of the self pairs, which an auto-correlation removes
        weights2 = wattrs(*(particles[:1] * 2))
        # Their bins: those of a particle of weight 1 counted with itself. 0 can be the edge of a bin, e.g. in mu, and the kernels
        # then choose the bin by rounding; the selection can also exclude these pairs.
        single_kwargs = {name: kwargs[name] for name in ['sattrs', 'mattrs', 'backend', 'tuning'] if name in kwargs}
        # The second particle, of weight 0, gives an extent to the default mesh
        positions = np.array([[1., 0., 0.], [0., 1., 1.]])
        mattrs = kwargs.get('mattrs', None)
        # In the box, and away from its center, which can be the origin, without direction
        if mattrs is not None and mattrs.type == 'cartesian': positions = mattrs.boxcenter + mattrs.boxsize * positions / 4.
        # On this process only
        if use_jax: single_kwargs['sharding_mesh'] = jax.sharding.Mesh(np.empty((), dtype=object), ())
        single = type(particles[0])(positions, np.array([1., 0.]))
        zero = np.asarray(count2(single, single, battrs=battrs, **single_kwargs)['weight'])

    with_jackknife = bool(particles[0].index_value('split'))

    def sum_per_split(weights, split, nsplits):
        # Sum of the weights in each split, as a numpy array when the values are known (not traced)
        if not use_jax:
            return np.bincount(split, weights=weights, minlength=nsplits)
        sums = jax.numpy.bincount(split, weights=weights, length=nsplits)
        return sums if isinstance(sums, jax.core.Tracer) else np.asarray(sums)


    def _to_lsstypes(counts, norm, attrs=None):
        if input_norm is not None:
            norm = input_norm
        return _count2_to_lsstypes(counts=counts, norm=norm, battrs=battrs, attrs=attrs)

    result = {}
    for key, counts in raw_counts.items():
        if autocorr:
            # The position angle of a self pair is 0: the plus and cross components of its spins are the opposite of the input ones
            spins = [-particles[0].get('spin')[['plus', 'cross'].index(component)] for component in key.split('_')[1:]]
            self_weights = math.prod(spins, start=weights2)
        if with_jackknife:
            nsplits = kwargs['spattrs'].nsplits
            if use_jax and not isinstance(counts, jax.core.Tracer):
                # One numpy array rather than hundreds of small operations on devices
                counts = np.asarray(counts)
            # Sums of weights in each split, of shape (nsplits,)
            splits = [particle.get('split')[0] for particle in particles]
            sum_weights1 = [sum_per_split(wattrs(particle), split, nsplits) for particle, split in zip(particles, splits)]
            sum_weights1 += [sum_weights1[-1]] * (2 - len(sum_weights1))
            if autocorr:
                # Correct auto-pairs, which share their split
                sum_weights2 = sum_per_split(weights2, splits[0], nsplits)
                counts = counts - np.concatenate([sum_per_split(self_weights, splits[0], nsplits), np.zeros(2 * nsplits)])[(Ellipsis,) + (None,) * zero.ndim] * zero
            else:
                sum_weights2 = 0.
            # First particle in the split and second one in the others, then the reverse
            sum_others1 = [sum_weights.sum() - sum_weights for sum_weights in sum_weights1]
            sums = [(sum_weights1[0], sum_weights1[1]), (sum_weights1[0], sum_others1[1]), (sum_others1[0], sum_weights1[1])]
            norms = [sums[0][0] * sums[0][1] - sum_weights2, sums[1][0] * sums[1][1], sums[2][0] * sums[2][1]]
            jackknife_type = types.Count2PolesJackknife if 'pole' in battrs.varnames else types.Count2Jackknife
            result[key] = jackknife_type(*[{isplit: _to_lsstypes(counts=counts[icross * nsplits + isplit], norm=norms[icross][isplit],
                                                                 attrs=dict(wsum=[sum_weights[isplit] for sum_weights in sums[icross]]))
                                            for isplit in range(nsplits)} for icross in range(3)])

        else:
            norm, sum_weights1 = compute_norm2(*particles, wattrs=wattrs, return_sum_weights=True)
            if autocorr:
                # Correct auto-pairs
                counts = counts - self_weights.sum() * zero

            result[key] = _to_lsstypes(counts=counts, norm=norm, attrs=dict(wsum=sum_weights1))

    return result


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
    counts : Count2
        Pair counts in :mod:`lsstypes` format.
    """
    from cucount.numpy import count2_analytic

    return _count2_to_lsstypes(count2_analytic(battrs=battrs, mattrs=mattrs), norm=1., battrs=battrs, attrs={})



def _count3_to_lsstypes(counts: np.ndarray, norm: np.ndarray, battrs12=None, battrs13=None, battrs23=None, attrs: dict=None, symmetrize_poles=symmetrize_poles, ells=None):
    import lsstypes as types
    coords12, edges12, ells12 = _get_coords_edges(battrs12, suffix='1')
    coords13, edges13, ells13 = _get_coords_edges(battrs13, suffix='2')
    coords = coords12 | coords13
    edges = edges12 | edges13
    if battrs23 is not None:
        coords23, edges23, _ = _get_coords_edges(battrs23, suffix='3')
        coords = coords | coords23
        edges = edges | edges23
    names = list(coords)
    kw = dict(**coords, **edges, coords=names, attrs=attrs)
    if ells12 and ells13:
        counts, ells = symmetrize_poles(counts, ells12, ells13, ells=ells)
        # broadcast the (scalar) norm only AFTER symmetrisation: symmetrize_poles replaces the pole axis
        norm = norm * np.ones_like(counts)
        poles = [types.Count3Pole(counts=counts[..., ill], norm=norm[..., ill], **kw, ell=ell) for ill, ell in enumerate(ells)]
        return types.Count3Poles(poles)
    norm = norm * np.ones_like(counts)
    return types.Count3(counts=counts, norm=norm, **kw)


def compute_norm3(*particles: Particles, wattrs: WeightAttrs=None, return_sum_weights=False):
    """Compute the 3-point normalization."""
    if wattrs is None: wattrs = WeightAttrs()

    weights1 = [wattrs(particle) for particle in particles]
    weights1 += [weights1[-1]] * (3 - len(weights1))
    sum_weights1 = [w.sum() for w in weights1]

    weights2 = [wattrs(particle, particle) for particle in particles]
    sum_weights2 = [w.sum() for w in weights2]

    if len(particles) == 1:
        weights3 = wattrs(*(particles[:1] * 3))
        sum_weights3 = weights3.sum()
        norm = sum_weights1[0]**3 - 3 * sum_weights1[0] * sum_weights2[0] + 2 * sum_weights3
    elif len(particles) == 2:
        # because padding gives (0, 1, 1)
        norm = sum_weights1[0] * (sum_weights1[1]**2 - sum_weights2[1])
    else:
        norm = math.prod(sum_weights1)

    if return_sum_weights:
        return norm, sum_weights1
    return norm


def count3close(*particles: Particles,
                battrs12: BinAttrs,
                battrs13: BinAttrs,
                battrs23: BinAttrs=None,
                wattrs: WeightAttrs=None,
                norm=None,
                ells=None,
                **kwargs):
    """
    Perform close-triplet counts using the native cucount library, exporting to :mod:`lsstypes` format.

    Parameters
    ----------
    *particles : Particles
        Exactly three Particles instances to correlate.
        If from :mod:`cucount.jax`, use corresponding :func:`cucount.jax.count3close`.
    battrs12 : BinAttrs
        Binning specification for pair (1, 2).
    battrs13 : BinAttrs
        Binning specification for pair (1, 3).
    battrs23 : BinAttrs, optional
        Binning specification for pair (2, 3).
    wattrs : WeightAttrs, optional
        Weight attributes. If ``None``, a default :class:`WeightAttrs` is used.
    ells : list of tuples, optional
        Multipoles :math:`(\\ell_1, \\ell_2, m)`, :math:`m \\geq 0`, of the Slepian basis to compute, among the products of the multipoles of
        ``battrs12`` and ``battrs13``. If ``None``, all of them.
    **kwargs
        Optional arguments forwarded to :func:`cucount.numpy.count3close` or :func:`cucount.jax.count3close`.

    Returns
    -------
    result : dict of Count3
        Three-point counts in :mod:`lsstypes` format.
    """
    input_norm = norm
    if ells is not None and any(m < 0 for ell1, ell2, m in ells):
        raise ValueError('the lsstypes counts keep the real parts only: ells must have m >= 0')

    if wattrs is None:
        wattrs = WeightAttrs()

    use_jax = _use_jax(particles[0])
    if use_jax:
        from cucount.jax import count3close, symmetrize_poles
    else:
        from cucount.numpy import count3close, symmetrize_poles

    raw_counts = count3close(*(particles + (particles[-1],) * (3 - len(particles))),
                            battrs12=battrs12, battrs23=battrs23, battrs13=battrs13,
                            wattrs=wattrs, ells=ells, **kwargs)

    norm, sum_weights1 = compute_norm3(*particles, wattrs=wattrs, return_sum_weights=True)
    if input_norm is not None:
        norm = input_norm

    result = {}
    for key, counts in raw_counts.items():
        result[key] = _count3_to_lsstypes(counts=counts, norm=norm, battrs12=battrs12, battrs13=battrs13, battrs23=battrs23, attrs=dict(wsum=sum_weights1), symmetrize_poles=symmetrize_poles, ells=ells)

    return result


def count3(*particles: Particles,
           battrs12: BinAttrs,
           battrs13: BinAttrs,
           wattrs: WeightAttrs=None,
           norm=None,
           ells=None,
           **kwargs):
    """
    Perform factorized triplet counts using the native cucount library,
    exporting to :mod:`lsstypes` format.

    For each primary particle in catalog 1, particles in catalog 2 are
    binned as a function of the (1, 2) separation and particles in catalog 3
    are binned as a function of the (1, 3) separation. The accumulated
    contribution is

    .. math::

        w_1 \\, w_2(r_{12}) \\, w_3(r_{13})

    There is no binning or selection involving the (2, 3) separation.

    Parameters
    ----------
    *particles : Particles
        Exactly three ``Particles`` instances to correlate.
        If from :mod:`cucount.jax`, use corresponding
        :func:`cucount.jax.count3`.
    battrs12 : BinAttrs
        Binning specification for pair (1, 2).
    battrs13 : BinAttrs
        Binning specification for pair (1, 3).
    wattrs : WeightAttrs, optional
        Weight attributes. If ``None``, a default :class:`WeightAttrs`
        is used.
    ells : list of tuples, optional
        Multipoles :math:`(\\ell_1, \\ell_2, m)`, :math:`m \\geq 0`, of the Slepian basis to compute, among the products of the multipoles of
        ``battrs12`` and ``battrs13``. If ``None``, all of them.
    **kwargs
        Optional arguments forwarded to :func:`cucount.numpy.count3`
        or :func:`cucount.jax.count3`.

    Returns
    -------
    result : dict of Count3
        Three-point counts in :mod:`lsstypes` format.
    """
    input_norm = norm
    if ells is not None and any(m < 0 for ell1, ell2, m in ells):
        raise ValueError('the lsstypes counts keep the real parts only: ells must have m >= 0')

    if wattrs is None:
        wattrs = WeightAttrs()

    use_jax = _use_jax(particles[0])
    if use_jax:
        from cucount.jax import count3, symmetrize_poles
    else:
        from cucount.numpy import count3, symmetrize_poles

    raw_counts = count3(
        *(particles + (particles[-1],) * (3 - len(particles))),
        battrs12=battrs12, battrs13=battrs13, wattrs=wattrs, ells=ells, **kwargs)

    norm, sum_weights1 = compute_norm3(*particles, wattrs=wattrs, return_sum_weights=True)
    if input_norm is not None:
        norm = input_norm

    result = {}
    for key, counts in raw_counts.items():
        result[key] = _count3_to_lsstypes(counts=counts, norm=norm, battrs12=battrs12, battrs13=battrs13, attrs=dict(wsum=sum_weights1), symmetrize_poles=symmetrize_poles, ells=ells)

    return result


def count3_analytic(battrs12: BinAttrs, battrs13: BinAttrs, mattrs: MeshAttrs=None):
    """
    Perform triplet counts analytically for periodic boxes.

    Parameters
    ----------
    battrs12 : BinAttrs
        Binning specification for pair (1, 2).
    battrs13 : BinAttrs
        Binning specification for pair (1, 3).
    mattrs : MeshAttrs or array, optional
        Mesh attributes (boxsize).

    Returns
    -------
    counts : Count3
        Three-point counts in :mod:`lsstypes` format.
    """
    from cucount.numpy import count3_analytic

    return _count3_to_lsstypes(count3_analytic(battrs12=battrs12, battrs13=battrs13, mattrs=mattrs), norm=1., battrs12=battrs12, battrs13=battrs13, attrs={})


def _countn_to_lsstypes(counts: np.ndarray, norm: np.ndarray, bins: np.ndarray, battrs: BinAttrs, ells: list, attrs: dict=None):
    import lsstypes as types
    kw = dict(s=battrs.coords('s')[bins], s_edges=battrs.edges('s')[bins], coords=['s'], attrs=attrs)
    norm = norm * np.ones(counts.shape[0])
    return types.CountNPoles([types.CountNPole(counts=counts[..., ill], norm=norm, **kw, ell=ell) for ill, ell in enumerate(ells)], ells=[tuple(ell) for ell in ells])


def compute_normn(*particles: Particles, n: int, wattrs: WeightAttrs=None, return_sum_weights=False):
    """
    Compute the N-point normalization: the sum over the n-tuplets of distinct particles of the product of their weights.

    Parameters
    ----------
    *particles : Particles
        One instance for an auto-correlation, two with the second one for all the legs, or ``n``.
        The same instance given several times is a same catalog.
    n : int
        Number of points.
    wattrs : WeightAttrs, optional
        Weight attributes. If ``None``, a default :class:`WeightAttrs` is used.
    return_sum_weights : bool, default=False
        If ``True``, also return the sum of the weights of each of ``particles``.

    Returns
    -------
    norm : float
    """
    if wattrs is None: wattrs = WeightAttrs()
    if len(particles) not in [1, 2, n]:
        raise ValueError(f'provide 1, 2 or n = {n} particles, got {len(particles)}')
    points = {1: particles * n, 2: particles[:1] + particles[1:] * (n - 1)}.get(len(particles), particles)
    norm = 1.
    for index in {id(particle): index for index, particle in enumerate(points)}.values():
        npoints = sum(particle is points[index] for particle in points)
        weights = wattrs(points[index])
        # Sums over 1, 2, ... distinct particles, with the identities of Newton
        sums = [1.]
        for size in range(1, npoints + 1):
            sums.append(sum((-1)**(power - 1) * math.perm(size - 1, power - 1) * sums[size - power] * (weights**power).sum() for power in range(1, size + 1)))
        norm = norm * sums[-1]
    if return_sum_weights:
        return norm, [wattrs(particle).sum() for particle in particles]
    return norm


def countn(*particles: Particles,
           n: int,
           battrs: BinAttrs,
           ells: list | dict,
           los: str=None,
           gap: float=0.,
           wattrs: WeightAttrs=None,
           norm=None,
           **kwargs):
    """
    Perform N-point counts on multipoles using the native cucount library, exporting to :mod:`lsstypes` format.

    Parameters
    ----------
    *particles : Particles
        One instance for an auto-correlation, two with the second one for all the legs, or ``n`` of them, the first one then one for each leg.
        If from :mod:`cucount.jax`, use corresponding :func:`cucount.jax.countn`.
    n : int
        Number of points, from 3 to 6.
    battrs : BinAttrs
        Binning in ``s`` of the separations to particle 1.
    ells : list of tuples, dict
        Functions, as returned by :func:`cucount.numpy.countn_ells`, or a dictionary of its arguments.
    los : str, default=None
        Line of sight, see :func:`cucount.numpy.countn`.
    gap : float, default=0.
        Smallest separation between the bins of a set, see :func:`cucount.numpy.countn_bins`.
    wattrs : WeightAttrs, optional
        Weight attributes. If ``None``, a default :class:`WeightAttrs` is used.
    norm : float, optional
        Normalization. By default, that of the n-tuplets of distinct particles, see :func:`compute_normn`.
        It must be given for data minus randoms, of zero total weight: ``compute_normn(data, n=n)``.
    **kwargs
        Optional arguments forwarded to :func:`cucount.numpy.countn` or :func:`cucount.jax.countn`.

    Returns
    -------
    result : dict of CountNPoles
        N-point counts in :mod:`lsstypes` format.
    """
    if wattrs is None: wattrs = WeightAttrs()
    use_jax = _use_jax(particles[0])
    if use_jax:
        import jax
        from cucount.jax import countn
    else:
        from cucount.numpy import countn
    if isinstance(ells, dict): ells = countn_ells(n, **ells)

    input_norm = norm
    norm, sum_weights1 = compute_normn(*particles, n=n, wattrs=wattrs, return_sum_weights=True)
    if input_norm is not None:
        norm = input_norm
    elif not any(use_jax and isinstance(sum_weights, jax.core.Tracer) for sum_weights in sum_weights1):
        for particle, sum_weights in zip(particles, sum_weights1):
            if abs(sum_weights) < 1e-3 * abs(wattrs(particle)).sum():
                raise ValueError('the weights sum to about zero: provide norm, e.g. compute_normn(data, n=n) for data minus randoms')

    if len(particles) == 1: particles = particles * 2
    raw_counts = countn(*particles, n=n, battrs=battrs, ells=ells, los=los, gap=gap, wattrs=wattrs, **kwargs)
    legs = particles[1:] if len(particles) == n else particles[1:] * (n - 1)
    bins = countn_bins(battrs, n, gap=gap, catalogs=[id(leg) for leg in legs])
    attrs = dict(wsum=sum_weights1)
    if los is not None: attrs['los'] = los
    return {key: _countn_to_lsstypes(counts=counts, norm=norm, bins=bins, battrs=battrs, ells=ells, attrs=attrs) for key, counts in raw_counts.items()}


def countn_analytic(battrs: BinAttrs, n: int, ells: list | dict, gap: float=0., mattrs: MeshAttrs=None, catalogs: tuple=None):
    """
    Perform N-point counts analytically for periodic boxes.

    Parameters
    ----------
    battrs, n, ells, gap :
        As for :func:`countn`.
    mattrs : MeshAttrs or array, optional
        Mesh attributes (boxsize).
    catalogs : tuple, default=None
        Catalog of each of the n - 1 legs, see :func:`cucount.numpy.countn_bins`.

    Returns
    -------
    counts : CountNPoles
        N-point counts in :mod:`lsstypes` format.
    """
    from cucount.numpy import countn_analytic
    if isinstance(ells, dict): ells = countn_ells(n, **ells)
    counts = countn_analytic(battrs, n, ells, gap=gap, mattrs=mattrs, catalogs=catalogs)
    return _countn_to_lsstypes(counts, norm=1., bins=countn_bins(battrs, n, gap=gap, catalogs=catalogs), battrs=battrs, ells=ells, attrs={})
