The shipped relations
=====================

A relation describes the planet sample it was estimated from. Spright ships with relations
estimated from three planet catalogues, separately for M dwarf and FGK star hosts, and with two
theoretical models for the water-rich planets.

Available relations
-------------------

.. list-table::
    :header-rows: 1
    :widths: 22 30 16 14 18

    * - Name
      - Planet catalogue
      - Host stars
      - Planets
      - Water-world model
    * - ``stpm`` (default)
      - STPM, 2023-02-02
      - M dwarfs
      - 56
      - Z19
    * - ``tepcat_m_z19``
      - TEPCat, 2024-08-30
      - M dwarfs
      - 64
      - Z19
    * - ``tepcat_m_a21``
      - TEPCat, 2024-08-30
      - M dwarfs
      - 64
      - A21
    * - ``tepcat_fgk_z19``
      - TEPCat, 2024-08-30
      - FGK stars
      - 221
      - Z19
    * - ``tepcat_fgk_a21``
      - TEPCat, 2024-08-30
      - FGK stars
      - 221
      - A21
    * - ``exoeu_m_z19``
      - Exoplanet.eu, 2024-01-09
      - M dwarfs
      - 60
      - Z19
    * - ``exoeu_m_a21``
      - Exoplanet.eu, 2024-01-09
      - M dwarfs
      - 60
      - A21
    * - ``exoeu_fgk_z19``
      - Exoplanet.eu, 2024-01-09
      - FGK stars
      - 206
      - Z19
    * - ``exoeu_fgk_a21``
      - Exoplanet.eu, 2024-01-09
      - FGK stars
      - 206
      - A21

``tepcat_m`` and ``tepcat_fgk`` are accepted as short names for ``tepcat_m_z19`` and
``tepcat_fgk_z19``. The names are the keys of the ``RMRelation.models`` dictionary.

.. code-block:: python

    from spright import RMRelation

    rmr = RMRelation('tepcat_fgk_z19')

The catalogues are

- **STPM**, the catalogue of small transiting planets around M dwarfs by
  `Luque & Pallé (2022) <https://doi.org/10.1126/science.abl7164>`_, in a version updated by
  R. Luque,
- **TEPCat**, the `Transiting Extrasolar Planet Catalogue <https://www.astro.keele.ac.uk/jkt/tepcat/>`_
  by Southworth (2011), and
- **Exoplanet.eu**, the `Extrasolar Planets Encyclopaedia <https://exoplanet.eu>`_.

All the samples contain only the planets with a relative mass uncertainty below 25% and a
relative radius uncertainty below 8%.

The suffix of a name tells the theoretical radius-density model used for the water worlds:
``z19`` stands for `Zeng et al. (2019) <https://doi.org/10.1073/pnas.1812905116>`_ and ``a21``
for `Aguichine et al. (2021) <https://doi.org/10.3847/1538-4357/abfa99>`_. The rocky planets
follow the Zeng et al. (2019) models in all the relations.

How much does the relation matter?
----------------------------------

The relations agree best on the small rocky planets. They differ most where the planet
populations mix, because the mixture there is decided by a small number of planets, and
between the M dwarf and the FGK star hosts.

.. plot::
    :include-source:

    from matplotlib.pyplot import subplots
    from spright import RMRelation

    relations = 'stpm', 'tepcat_m_z19', 'tepcat_fgk_z19'

    fig, axs = subplots(3, 3, figsize=(10, 6), sharex='col')
    for row, name in zip(axs, relations):
        rmr = RMRelation(name)
        for ax, radius in zip(row, (1.2, 1.8, 2.6)):
            rmr.predict_mass(radius=(radius, 0.05)).plot(ax=ax, plot_model=False)
            ax.set_title(f"'{name}', r = {radius}", fontsize=9)

.. Which relation to recommend to a user is a scientific judgement call rather than something
   that follows from the code, so the advice below is deliberately limited to what the samples
   themselves imply. Extend it with a recommendation if you have one (for instance for K dwarfs
   close to the M dwarf limit, or for when to prefer the A21 water-world model).

Choosing a relation
-------------------

- **Match the host star.** Use an M dwarf relation for a planet orbiting an M dwarf and an FGK
  relation for a planet orbiting an FGK star. The planet populations of the two differ, and so
  do the relations.
- **Compare the catalogues.** The three catalogues are compiled independently, with different
  criteria for which mass and radius measurements to adopt. If a prediction changes noticeably
  from one catalogue to another, the difference is a part of the uncertainty of the prediction.
- **Compare the water-world models.** The same holds for the ``z19`` and ``a21`` relations of a
  catalogue. The two differ only in the theoretical model for the water-rich planets, and a
  prediction that depends on the choice is sensitive to an assumption the data do not settle.
- **Check that your planet is like the sample.** The planets behind the relations are
  transiting, mostly on short-period orbits, and have precisely measured masses. The largest
  planets in the samples are between 5 and 6 R\ :sub:`⊕`, and the smallest between 0.6 and
  1.1 R\ :sub:`⊕` depending on the relation.

What a relation contains
------------------------

A relation carries the data it was estimated from, so you can always check what a prediction is
based on.

.. list-table::
    :header-rows: 1
    :widths: 28 72

    * - Attribute
      - Contents
    * - ``catalog``
      - The planet sample: names, radii, masses, and densities with their uncertainties.
    * - ``posterior_samples``
      - The model parameter posterior samples the relation maps were averaged over.
    * - ``rdsamples``
      - The radius, mass, and density samples used to represent the measurement uncertainties
        in the estimation.
    * - ``rdmap``, ``rmmap``
      - The numerical radius-density and radius-mass relation maps.

.. code-block:: python

    >>> rmr = RMRelation()
    >>> rmr.catalog.head(3)
               name  radius  radius_e  mass  mass_e   density  density_e
    0   b'G 9-40 b'   1.900    0.0650  4.00    0.63  3.309146   0.590406
    1  b'GJ 1132 b'   1.100    0.0600  1.74    0.25  7.254254   1.556083
    2  b'GJ 1214 b'   2.742    0.0515  8.17    0.43  2.198482   0.174994

The planet names are read from the relation file as byte strings. Decode them with
``rmr.catalog.name.str.decode('utf-8')`` if you need to search the table by name.

The posterior samples are a table with one column per model parameter (see :doc:`../theory`
for their meaning), which makes it straightforward to look at what a relation says about the
planet populations:

.. plot::
    :include-source:

    from matplotlib.pyplot import subplots
    from spright import RMRelation

    fig, axs = subplots(1, 2, figsize=(8, 2.8), sharey='all')
    for name in 'stpm', 'tepcat_fgk_z19':
        ps = RMRelation(name).posterior_samples
        axs[0].hist(ps.r1, bins=50, range=(0.5, 2.5), density=True, alpha=0.5, label=name)
        axs[1].hist(ps.r4, bins=50, range=(1.0, 4.0), density=True, alpha=0.5)
    axs[0].set_xlabel('Start of the rocky-to-water transition [R$_\\oplus$]')
    axs[1].set_xlabel('End of the water-to-sub-Neptune transition [R$_\\oplus$]')
    axs[0].set_yticks([])
    axs[0].legend(frameon=False)

Your own relation
-----------------

If none of the shipped relations describes the planets you are interested in, you can estimate
a relation of your own. See :doc:`estimation`.
