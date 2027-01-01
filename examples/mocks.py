"""
Toy catalogues shared by the examples, with their analytic correlation functions.

The clustered catalogues are Thomas processes: parent points uniform in a periodic box,
each with a Poisson number of children displaced from it by an isotropic Gaussian, of
dispersion ``sigma`` along each axis; only the children are kept. With ``density_parents``
the number density of the parents, the two-, three- and (connected) n-point correlation functions are

.. math::

    \\xi(r) = \\frac{e^{-r^2 / (4 \\sigma^2)}}{\\bar{n}_p (4 \\pi \\sigma^2)^{3/2}}, \\qquad
    \\zeta(r_{12}, r_{13}, r_{23}) = \\frac{e^{-(r_{12}^2 + r_{13}^2 + r_{23}^2) / (6 \\sigma^2)}}{\\bar{n}_p^2 (2 \\pi \\sigma^2)^3 \\, 3^{3/2}},

    \\zeta_c(\\mathbf{r}_1, \\ldots, \\mathbf{r}_n) = \\frac{e^{-\\sum_{i < j} r_{ij}^2 / (2 n \\sigma^2)}}{\\bar{n}_p^{n - 1} (2 \\pi \\sigma^2)^{3 (n - 1) / 2} \\, n^{3/2}},

so that the examples can compare what cucount measures with what it should measure.
"""
import numpy as np
from scipy import special


def thomas_process(boxsize=500., density_parents=4e-5, nchildren=8., sigma=8., boxcenter=0., seed=42):
    """Positions, of shape (N, 3), of a Thomas process in the periodic cube of side ``boxsize`` centred on ``boxcenter``."""
    rng = np.random.default_rng(seed)
    parents = rng.uniform(0., boxsize, (rng.poisson(density_parents * boxsize**3), 3))
    counts = rng.poisson(nchildren, len(parents))
    positions = np.repeat(parents, counts, axis=0) + rng.normal(0., sigma, (counts.sum(), 3))
    return positions % boxsize + (np.asarray(boxcenter) - boxsize / 2.)


def uniform_box(size, boxsize=500., boxcenter=0., seed=84):
    """Positions, of shape (size, 3), uniform in the cube of side ``boxsize`` centred on ``boxcenter``."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0., boxsize, (size, 3)) + (np.asarray(boxcenter) - boxsize / 2.)


def bin_average(function, *list_edges, power=2, npoints=32):
    """
    Average of ``function`` of the separations over the bins of ``list_edges``, one edge array per separation,
    each separation weighted by its power ``power``, as the pairs of a uniform catalogue are: 2 in 3D, 1 for
    separations transverse to the line of sight. The output has one axis per separation.
    """
    nodes, weights = np.polynomial.legendre.leggauss(npoints)
    separations, separation_weights = [], []
    for idim, edges in enumerate(list_edges):
        low, high = edges[:-1, None], edges[1:, None]
        separation = (high - low) / 2. * nodes + (high + low) / 2.
        # Separation axis idim, quadrature axis ndim + idim: the separations broadcast against each other
        shape = [1] * (2 * len(list_edges))
        shape[idim], shape[len(list_edges) + idim] = separation.shape
        separations.append(separation.reshape(shape))
        separation_weights.append((weights * separation**power).reshape(shape))
    total_weight = np.prod(np.broadcast_arrays(*separation_weights), axis=0)
    axis = tuple(range(len(list_edges), 2 * len(list_edges)))
    return np.sum(total_weight * function(*separations), axis=axis) / np.sum(total_weight, axis=axis)


def thomas_xi(s_edges, density_parents=4e-5, sigma=8.):
    """Two-point correlation function of :func:`thomas_process`, averaged over the separation bins ``s_edges``."""
    def xi(s):
        return np.exp(-s**2 / (4. * sigma**2)) / (density_parents * (4. * np.pi * sigma**2)**1.5)
    return bin_average(xi, s_edges)


def thomas_zeta_poles(ells, s_edges, density_parents=4e-5, sigma=8.):
    """
    Legendre multipoles :math:`\\zeta_\\ell(s_1, s_2)` of the three-point correlation function of :func:`thomas_process`,
    such that :math:`\\zeta = \\sum_\\ell \\zeta_\\ell(s_1, s_2) \\mathcal{L}_\\ell(\\hat{s}_1 \\cdot \\hat{s}_2)`,
    averaged over the separation bins ``s_edges`` on both legs; of shape (len(ells), nbins, nbins).
    """
    amplitude = 1. / (density_parents**2 * (2. * np.pi * sigma**2)**3 * 3.**1.5)

    def zeta_ell(ell):
        # r23^2 = s1^2 + s2^2 - 2 s1 s2 mu, and exp(x mu) = sum_ell (2 ell + 1) i_ell(x) L_ell(mu)
        def function(s1, s2):
            return amplitude * np.exp(-(s1**2 + s2**2) / (3. * sigma**2)) * (2 * ell + 1) * special.spherical_in(ell, s1 * s2 / (3. * sigma**2))
        return function

    return np.array([bin_average(zeta_ell(ell), s_edges, s_edges) for ell in ells])


def thomas_zetan_poles(n, ells, s_edges, bins, density_parents=4e-5, sigma=8.):
    """
    Coefficients of the connected ``n``-point correlation function of :func:`thomas_process` on the isotropic functions ``ells``
    of the n - 1 directions, as :func:`cucount.numpy.countn` defines them, averaged over the sets ``bins`` of the separation bins ``s_edges``
    that :func:`cucount.numpy.countn_bins` returns; of shape (len(ells), len(bins)).
    """
    from lsstypes.types import wigner_3j

    # The n points are children of a parent at distance c from the first one. Each of the others brings a Gaussian of s - c, which depends
    # on its direction through exp(x mu) = sum_ell (2 ell + 1) i_ell(x) L_ell(mu), mu being the cosine of its angle with c. Averaged over the
    # directions of c, the product of the L_ell is the sum of the isotropic functions, times their values for n - 1 directions along c
    nodes, weights = np.polynomial.legendre.leggauss(64)
    distances, weights = 4. * sigma * (1. + nodes), 4. * sigma * weights

    def gaussian(distance2):
        return np.exp(-distance2 / (2. * sigma**2)) / (2. * np.pi * sigma**2)**1.5

    nfirst = 2 * (n // 2) - 1
    # Averages over the separation bins, of shape (number of bins, number of distances)
    averages = [np.array([bin_average(lambda s: gaussian(s**2 + distance**2) * special.spherical_in(ell, s * distance / sigma**2), s_edges) for distance in distances]).T
                for ell in range(max(max(ell) for ell in ells) + 1)]
    toret = []
    for ell in ells:
        # The two halves of the directions, which have the same total multipole
        chains = [ell[:nfirst], ell[nfirst:] if n == 3 else (*ell[nfirst:], ell[nfirst - 1])]
        ells_legs = [leg for chain in chains for leg in (chain[0], *chain[1:-1:2])]
        aligned = (-1)**chains[0][-1] / np.sqrt(2 * chains[0][-1] + 1) * np.prod([np.sqrt(2 * leg + 1) for leg in ells_legs])
        for chain in chains:
            for first, second, total in zip(chain[0:-1:2], chain[1::2], chain[2::2]):
                aligned = aligned * (-1)**total * np.sqrt(2 * total + 1) * wigner_3j(first, second, total, 0, 0, 0)
        value = 4. * np.pi * weights * distances**2 * gaussian(distances**2)
        for leg, ell_leg in enumerate(ells_legs): value = value * averages[ell_leg][bins[:, leg]]
        toret.append(aligned * value.sum(axis=-1) / density_parents**(n - 1))
    return np.array(toret)


def cartesian_to_sky(positions):
    """Right ascension and declination (degrees) and distance of cartesian positions, of shape (N, 3)."""
    distance = np.linalg.norm(positions, axis=-1)
    ra = np.degrees(np.arctan2(positions[:, 1], positions[:, 0])) % 360.
    dec = np.degrees(np.arcsin(positions[:, 2] / distance))
    return ra, dec, distance


def survey_catalogs(radius=10., distance_range=(1200., 1800.), randoms_factor=4, seed=42, **kwargs):
    """
    Data and randoms, positions of shape (N, 3), of a toy survey: the cap of angular radius ``radius`` (degrees)
    around the x axis, between the comoving distances ``distance_range``, cut out of :func:`thomas_process`
    (``kwargs``, which must leave a box large enough to hold the cap) and of a uniform catalogue ``randoms_factor`` times denser.
    """
    center = np.mean(distance_range)
    boxcenter = [center, 0., 0.]
    # Half the extent of the cap along each axis, measured from the box center, with a margin
    boxsize = 2.1 * max(center - distance_range[0] * np.cos(np.radians(radius)), distance_range[1] - center,
                        distance_range[1] * np.sin(np.radians(radius)))
    data = thomas_process(boxsize=boxsize, boxcenter=boxcenter, seed=seed, **kwargs)
    randoms = uniform_box(randoms_factor * len(data), boxsize=boxsize, boxcenter=boxcenter, seed=seed + 1)

    def in_survey(positions):
        distance = np.linalg.norm(positions, axis=-1)
        angle = np.degrees(np.arccos(positions[:, 0] / distance))
        return (angle < radius) & (distance >= distance_range[0]) & (distance < distance_range[1])

    return data[in_survey(data)], randoms[in_survey(randoms)]


def sky_patches(ra, dec, randoms_ra, randoms_dec, nra=4, ndec=4):
    """
    Label, in [0, nra * ndec), of the sky patch of each (ra, dec): ``nra`` slices in right ascension, each cut into
    ``ndec`` in declination, holding about as many randoms each. Right ascensions are taken in [-180, 180).
    """
    def centred(ra):
        return (ra + 180.) % 360. - 180.

    ra, randoms_ra = centred(ra), centred(randoms_ra)
    ra_edges = np.quantile(randoms_ra, np.linspace(0., 1., nra + 1))
    ra_index = np.clip(np.searchsorted(ra_edges, ra, side='right') - 1, 0, nra - 1)
    randoms_ra_index = np.clip(np.searchsorted(ra_edges, randoms_ra, side='right') - 1, 0, nra - 1)
    labels = np.empty(len(ra), dtype='i4')
    for ira in range(nra):
        dec_edges = np.quantile(randoms_dec[randoms_ra_index == ira], np.linspace(0., 1., ndec + 1))
        mask = ra_index == ira
        dec_index = np.clip(np.searchsorted(dec_edges, dec[mask], side='right') - 1, 0, ndec - 1)
        labels[mask] = ira * ndec + dec_index
    return labels
