Planet catalogues
=================

A relation is estimated from a list of planets with measured radii and masses. This page
describes the catalogues that come with Spright, the functions that read them, and how several
catalogues are combined into one sample.

Shipped catalogues
------------------

Three catalogues are included in the package as CSV files, in the ``data`` directory of the
installed package.

.. list-table::
    :header-rows: 1
    :widths: 18 24 28 30

    * - Catalogue
      - File
      - Reader
      - Host stars
    * - STPM
      - ``stpm_230202.csv``
      - :func:`~spright.io.read_stpm`
      - M dwarfs
    * - TEPCat
      - ``TEPCat.csv``
      - :func:`~spright.io.read_tepcat`
      - All spectral types
    * - Exoplanet.eu
      - ``exoplanet_eu.csv``
      - :func:`~spright.io.read_exoplanet_eu`
      - All spectral types

.. code-block:: python

    from spright.core import root

    stpm_file = root / 'data' / 'stpm_230202.csv'

The readers also read newer versions of the catalogues downloaded from their home pages, as
long as the file has the same columns as the shipped one.

Reading a catalogue
-------------------

The three readers do not return the same thing. :func:`~spright.io.read_stpm` returns the three
arrays :class:`~spright.RMEstimator` takes:

.. code-block:: python

    from spright import RMEstimator
    from spright.io import read_stpm

    names, radii, masses = read_stpm(root / 'data' / 'stpm_230202.csv')
    rme = RMEstimator(names=names, radii=radii, masses=masses)

Here ``radii`` and ``masses`` are both pairs of arrays, the values and their uncertainties.

:func:`~spright.io.read_tepcat` and :func:`~spright.io.read_exoplanet_eu` return a pandas
``DataFrame`` with one row per planet, with the radii and masses converted from Jupiter to
Earth units:

.. code-block:: python

    from spright.io import read_tepcat

    df = read_tepcat(root / 'data' / 'TEPCat.csv', max_teff=4000)
    rme = RMEstimator(names=df.name.values,
                      radii=(df.r.values, df.rerr.values),
                      masses=(df.m.values, df.merr.values))

.. list-table::
    :header-rows: 1
    :widths: 22 78

    * - Column
      - Contents
    * - ``name``
      - Planet name as written in the catalogue.
    * - ``r``, ``rerr``
      - Planet radius and its uncertainty [R\ :sub:`⊕`].
    * - ``m``, ``merr``
      - Planet mass and its uncertainty [M\ :sub:`⊕`].
    * - ``period``
      - Orbital period [d].
    * - ``mstar``
      - Host star mass [M\ :sub:`☉`].
    * - ``teff``
      - Host star effective temperature [K].
    * - ``teq``
      - Planet equilibrium temperature [K].
    * - ``ra``, ``dec``
      - Host star coordinates [deg].

The table makes it easy to select a sample by any of its columns before giving it to the
estimator.

Selecting the planets
---------------------

All the readers apply two kinds of cuts.

**Measurement quality.** By default a planet is included only if its mass is known to better
than 25% and its radius to better than 8%. The limits are set with ``max_rel_m_err`` and
``max_rel_r_err`` in the TEPCat and Exoplanet.eu readers, and switched off with
``mask_bad=False`` in the STPM reader. The catalogues give separate lower and upper
uncertainties, and the readers use their mean.

**Host star temperature.** ``min_teff`` and ``max_teff`` limit the effective temperature of the
host star, both limits being inclusive. A planet whose host star has no temperature estimate is
removed if either limit is given. Exoplanet.eu does not give a temperature for all its host
stars.

.. code-block:: python

    m_dwarfs = read_tepcat(root / 'data' / 'TEPCat.csv', max_teff=4000)
    fgk_stars = read_tepcat(root / 'data' / 'TEPCat.csv', min_teff=4000, max_teff=7200)

The TEPCat reader additionally removes the brown dwarfs, and the Exoplanet.eu reader the
planets that are not marked as confirmed. Neither limits the planet radius. The model is meant
for small planets, so remove the large ones yourself, for example with ``df[df.r < 6]``, the
upper radius limit of the default relation maps.

Using your own catalogue
------------------------

The estimator does not depend on the readers. Any set of planets can be used as long as you
have their names, radii, and masses with uncertainties in Earth units:

.. code-block:: python

    import pandas as pd

    df = pd.read_csv('my_planets.csv')
    rme = RMEstimator(names=df['name'].values,
                      radii=(df['radius'].values, df['radius_err'].values),
                      masses=(df['mass'].values, df['mass_err'].values))

Combining catalogues
--------------------

The catalogues do not agree on every planet. They adopt the masses and radii from different
publications, and none of them is complete. Choosing one catalogue is therefore a choice that
affects the relation.

Spright can use several catalogues at once. The estimator treats the rows that share a planet
name as alternative measurements of the same planet, and divides the samples of the planet
evenly between them. The likelihood of the planet is then the average over its measurements,
which marginalises over the choice of the catalogue planet by planet. No planet is counted
twice, however many catalogues it is found in.

:func:`~spright.io.read_combined` builds such a sample. It reads the chosen catalogues, works
out which rows refer to the same planet, gives them the same name, and returns everything as a
single table.

.. code-block:: python

    from spright import RMEstimator
    from spright.io import read_combined

    df = read_combined(['stpm', 'tepcat', 'exoplanet_eu'], max_teff=4000)
    rme = RMEstimator(nsamples=100, names=df.name.values,
                      radii=(df.r.values, df.rerr.values),
                      masses=(df.m.values, df.merr.values))

The table has the columns listed above (without ``teq``) and two more: ``catalog`` tells which
catalogue a row comes from, and ``catalog_name`` the name of the planet in that catalogue.

.. code-block:: python

    >>> df[df.name == 'G 9-40 b'][['name', 'catalog', 'r', 'rerr', 'm', 'merr']]
             name       catalog      r      rerr         m      merr
    0    G 9-40 b          stpm  1.900  0.065000  4.000000  0.630000
    55   G 9-40 b        tepcat  1.900  0.065012  4.004638  0.635657
    140  G 9-40 b  exoplanet_eu  1.900  0.065012  4.131769  0.629300

With the shipped catalogues and the limits of the example, the combined table has 222 rows
for 108 planets. The estimator reports the two numbers as ``nmeasurements`` and ``nplanets``.

.. note::

    The number of samples per planet, ``nsamples``, has to be at least as large as the largest
    number of measurements a single planet has. The estimator raises a ``ValueError``
    otherwise.

How the planets are matched
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The catalogues write the same planet in different ways, such as ``K2-018b``, ``K2-18 b``, and
``KELT-3 Ab``, and sometimes list its host star under a different designation altogether. Two
rows from different catalogues are taken to be the same planet if either of two conditions
holds.

1. **Their host stars are close in the sky and their orbital periods agree.** The defaults are a
   separation of at most 60 arcseconds (``max_separation``) and a relative period difference of
   at most 1% (``max_rel_period_diff``). The separation limit is loose on purpose: the
   coordinates in the catalogues can differ by tens of arcseconds for a star with a high proper
   motion, and it is the agreement of the periods that makes the match reliable.
2. **Their normalised names match**, ignoring the letter case, spaces, and hyphens.
   :func:`~spright.io.normalize_planet_name` brings the names to a common form,
   ``<host> <planet letter>``.

A match by position and period takes precedence over a match by name, because the catalogues do
not always give the planets of a system the same letters. Two rows from the same catalogue are
never matched. A planet gets the name it has in the first catalogue it is found in, the
catalogues being searched in the order they are given.

Give ``max_separation=None`` to match the planets using only their names.

.. tip::

    Check the matching when you combine catalogues for the first time. Counting the rows per
    planet shows at once if something has been matched that should not have been:

    .. code-block:: python

        df.groupby('name').catalog.count().value_counts()

    The ``catalog_name`` column tells what each matched row was called in its own catalogue.

Combining your own catalogue with the others
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~spright.io.read_combined` reads only the three supported catalogue formats, but it can
be pointed to newer versions of them with the ``files`` argument:

.. code-block:: python

    df = read_combined(['stpm', 'tepcat'], files={'tepcat': 'TEPCat_2026.csv'})

To add measurements of your own, concatenate them to the table. The only thing the estimator
needs is that the rows of one planet share a name, so write the names as they appear in the
``name`` column of the combined table, or normalise both with
:func:`~spright.io.normalize_planet_name`.
