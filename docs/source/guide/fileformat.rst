The relation file format
========================

A relation is stored as a single multi-extension FITS file. The file contains everything a
prediction needs and everything needed to see how the relation was made: the numerical relation
maps, the model parameter posterior samples the maps were averaged over, the planet sample, and
the samples that represented the measurement uncertainties in the estimation.

The files are written by :meth:`RMEstimator.save <spright.RMEstimator.save>` and read by
:class:`~spright.RMRelation`. FITS is the standard data format in astronomy, so a relation can
also be opened with any FITS reader and used without Spright.

Contents
--------

A relation file has 13 header-data units (HDUs), always in the same order.

.. list-table::
    :header-rows: 1
    :widths: 8 18 14 60

    * - Index
      - Name
      - Type
      - Contents
    * - 0
      - ``PRIMARY``
      - Image
      - Radius-density probability map.
    * - 1
      - ``RD_CDF``
      - Image
      - Cumulative distribution of the density for each radius.
    * - 2
      - ``RD_ICDF``
      - Image
      - Inverse cumulative distribution of the density for each radius.
    * - 3
      - ``DR_CDF``
      - Image
      - Cumulative distribution of the radius for each density.
    * - 4
      - ``DR_ICDF``
      - Image
      - Inverse cumulative distribution of the radius for each density.
    * - 5
      - ``RMR``
      - Image
      - Radius-mass probability map.
    * - 6
      - ``RM_CDF``
      - Image
      - Cumulative distribution of the mass for each radius.
    * - 7
      - ``RM_ICDF``
      - Image
      - Inverse cumulative distribution of the mass for each radius.
    * - 8
      - ``MR_CDF``
      - Image
      - Cumulative distribution of the radius for each mass.
    * - 9
      - ``MR_ICDF``
      - Image
      - Inverse cumulative distribution of the radius for each mass.
    * - 10
      - ``SAMPLES``
      - Table
      - Model parameter posterior samples the maps were averaged over, one column per
        parameter.
    * - 11
      - ``CATALOG``
      - Table
      - Planet sample: ``name``, ``radius``, ``radius_e``, ``mass``, ``mass_e``, ``density``,
        and ``density_e``, one row per measurement. The masses are NaN if the relation was
        estimated from densities.
    * - 12
      - ``RMSAMPLES``
      - Table
      - The ``radius``, ``mass``, and ``density`` samples used in the estimation.

The header of the primary HDU also tells which version of Spright wrote the file (``CREATOR``)
and when (``CREATED``).

The inverse cumulative distributions are what the predictions are drawn from: the density
prediction uses ``RD_ICDF``, the mass and RV semi-amplitude predictions use it together with
the volume of the planet, and the radius prediction uses ``MR_ICDF``. See :doc:`../theory` for
how the maps are calculated and sampled.

.. warning::

    The order of the HDUs is a part of the format. :class:`~spright.RMRelation` reads the three
    tables by their index, not by their name, so a file with the HDUs in a different order
    cannot be read.

Map axes
--------

The axes of each map are described with FITS WCS keywords in the header of its HDU. Both axes
are linear.

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Keyword
      - Meaning
    * - ``CTYPEn``
      - Quantity along the axis: ``radius``, ``density``, ``mass``, or ``icdf`` for the
        probability axis of an inverse cumulative distribution.
    * - ``CRVALn``
      - Value at the first grid point.
    * - ``CDELTn``
      - Grid step.
    * - ``NAXISn``
      - Number of grid points.

The grid of an axis is therefore ``CRVALn + CDELTn * arange(NAXISn)``. Note that the FITS axis 1
is the *last* axis of the array read into NumPy. The radius-density maps are stored with the
radius along the first array axis and the density along the second.

The shipped relations have 400 grid points in the radius from 0.5 to 6 R\ :sub:`⊕`, 200 in the
density from 0 to 12 g cm\ :sup:`-3`, 200 in the mass from 0 to 25 M\ :sub:`⊕`, and 200 in the
probability from 0 to 1.

The two probability maps (``PRIMARY`` and ``RMR``) are stored separately for the three planet
populations, as an array with a shape ``(3, n_radius, n_density)`` in the order rocky planets,
water worlds, sub-Neptunes. Their sum over the first axis is the full probability map. The
default ``stpm.fits`` is an exception. It was written by an earlier version of Spright and
stores the summed map as a two-dimensional array.

Reading a relation without Spright
----------------------------------

The following reads the inverse cumulative distribution of the density and uses it to draw
density samples for a planet with a radius of 1.8 ± 0.1 R\ :sub:`⊕`, which is what
:meth:`~spright.RMRelation.predict_density` does.

.. code-block:: python

    import astropy.io.fits as pf
    from numpy import arange, isfinite
    from numpy.random import normal, uniform
    from scipy.interpolate import RegularGridInterpolator

    with pf.open('my_relation.fits') as f:
        icdf = f['RD_ICDF'].data
        h = f['RD_ICDF'].header

    probability = h['CRVAL1'] + h['CDELT1'] * arange(h['NAXIS1'])
    radius = h['CRVAL2'] + h['CDELT2'] * arange(h['NAXIS2'])

    interpolator = RegularGridInterpolator((radius, probability), icdf, bounds_error=False)

    r = normal(1.8, 0.1, size=5000)
    density = interpolator((r, uniform(size=r.size)))
    density = density[isfinite(density)]

The tables are read most easily with Astropy:

.. code-block:: python

    from astropy.table import Table

    posterior = Table.read('my_relation.fits', 'SAMPLES').to_pandas()
    catalogue = Table.read('my_relation.fits', 'CATALOG').to_pandas()

The relations shipped with Spright are in the ``data`` directory of the installed package:

.. code-block:: python

    from spright.core import root

    sorted(p.name for p in (root / 'data').glob('*.fits'))

The directory also contains the tabulated theoretical radius-density models
(``rocky_zeng19.fits``, ``water_zeng19.fits``, and ``water_aguichine21.fits``), which are not
relations.
