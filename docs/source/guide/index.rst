User guide
==========

This guide describes how Spright is used: how a prediction is made and what it returns, which
relations come with the package, how the command line script works, and how a new relation is
estimated from a planet sample. The model behind all this is explained in :doc:`../theory`.

Two halves
----------

Spright has two parts that meet only through a relation file.

.. code-block:: text

    planet catalogue ──> RMEstimator ──> relation file (FITS) ──> RMRelation ──> Distribution
                         estimation                               prediction

**Prediction.** :class:`~spright.RMRelation` reads a relation file and draws samples of the
predicted quantity from the numerical probability maps stored in it. No model is evaluated at
this stage, so a prediction takes a fraction of a second. This is the part most users need, and
the relations shipped with the package cover it without any estimation.

**Estimation.** :class:`~spright.RMEstimator` infers a relation from a catalogue of planets with
measured radii and masses, and saves it as a relation file. This takes minutes and is needed only
when the shipped relations do not describe the planets you are interested in.

.. code-block:: python

    from spright import RMRelation, RMEstimator

Conventions
-----------

Spright uses the same units everywhere.

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Quantity
      - Unit
    * - Planet radius
      - Earth radii, R\ :sub:`⊕`
    * - Planet mass
      - Earth masses, M\ :sub:`⊕`
    * - Bulk density
      - g cm\ :sup:`-3`
    * - RV semi-amplitude
      - m s\ :sup:`-1`
    * - Orbital period
      - Days
    * - Stellar mass
      - Solar masses, M\ :sub:`☉`
    * - Stellar effective temperature
      - Kelvin

The three planet populations of the model are always given in the same order: **rocky planets**,
**water worlds**, and **sub-Neptunes**. The code calls the last ones ``puffy``, and the three
appear as ``rocky``, ``water``, and ``puffy`` in the table columns.

.. _flexible-inputs:

Giving a quantity with an uncertainty
-------------------------------------

Every quantity given to a prediction method (radius, mass, orbital period, stellar mass,
eccentricity) can be given in four ways.

.. list-table::
    :header-rows: 1
    :widths: 36 64

    * - Input
      - Meaning
    * - ``1.8``
      - An exactly known value.
    * - ``(1.8, 0.1)``
      - A measurement with a normally distributed uncertainty.
    * - ``ufloat(1.8, 0.1)``
      - The same, as an ``uncertainties.ufloat``.
    * - ``scipy.stats.uniform(1.6, 0.4)``
      - Any frozen ``scipy.stats`` distribution, or any object with an ``rvs(size=...)`` method.

.. code-block:: python

    from scipy.stats import truncnorm
    from uncertainties import ufloat
    from spright import RMRelation

    rmr = RMRelation()
    rmr.predict_mass(1.8)
    rmr.predict_mass((1.8, 0.1))
    rmr.predict_mass(ufloat(1.8, 0.1))
    rmr.predict_mass(truncnorm(-1.0, 3.0, loc=1.8, scale=0.1))    # an asymmetric uncertainty

The last form is the one to use when the uncertainty is not symmetric, or when you already have
posterior samples and a distribution fitted to them.

.. toctree::
    :maxdepth: 2

    prediction
    distributions
    relations
    cli
    estimation
    catalogues
    fileformat
