Quickstart
==========

The radius-density-mass relations calculated by Spright can be accessed either with the Python
classes provided by the package or with a command line script. This page goes through both.
Every figure below is drawn by the code shown above it.

Spright predicts four quantities:

- **mass** [M\ :sub:`⊕`] given the radius of the planet,
- **bulk density** [g cm\ :sup:`-3`] given the radius of the planet,
- **radius** [R\ :sub:`⊕`] given the mass of the planet, and
- **RV semi-amplitude** [m s\ :sup:`-1`] given the radius of the planet, its orbital period and
  eccentricity, and the mass of its host star.

All the input quantities can be given with or without an uncertainty.

Predicting a mass
-----------------

Create a relation, give it a radius, and plot the result. A two-element tuple stands for a
measurement and its uncertainty, here 1.8 ± 0.1 R\ :sub:`⊕`.

.. plot::
    :context: reset
    :include-source:

    from spright import RMRelation

    rmr = RMRelation()
    mass = rmr.predict_mass(radius=(1.8, 0.1))
    mass.plot()

The filled curve shows the predicted mass distribution, the darker areas its central 68% and 95%
intervals, and the dashed curve a two-component Student's t-distribution fitted to it. The
distribution has two peaks because a planet of this size can be a dense rocky planet or a
lighter water-rich one, and the prediction does not pretend to know which.

``RMRelation()`` loads the default relation, which describes small planets around M dwarfs. The
other relations shipped with the package are listed on :doc:`guide/relations`.

The prediction is a distribution
--------------------------------

The prediction methods return a :class:`~spright.distribution.Distribution` object. Printing it
gives a summary:

.. code-block:: python

    >>> print(mass)
    Mass distribution
    size: 5000
    is bimodal: True

    Median: 4.36,
    68% limits: [3.  7.6],
    95% limits: [ 2.1 10.1]

    Distribution model:
      0.57 × T(m=3.59, σ=0.77, λ=7.00)
    + 0.43 × T(m=6.96, σ=1.73, λ=7.00)

The samples themselves are in ``mass.samples``, and they are what you should use in any further
calculation. A median and a standard deviation describe a bimodal distribution poorly.

.. plot::
    :context: close-figs
    :include-source:

    from matplotlib.pyplot import subplots
    from numpy import percentile

    lower, median, upper = percentile(mass.samples, [16, 50, 84])

    fig, ax = subplots(figsize=(7, 2.6))
    ax.hist(mass.samples, bins=80, range=(0, 14), color='0.75')
    ax.axvline(median, c='k')
    ax.axvspan(lower, upper, fc='k', alpha=0.1)
    ax.set_xlabel('Mass [M$_\\oplus$]')
    ax.set_yticks([])

See :doc:`guide/distributions` for everything a distribution can do.

Other quantities
----------------

The bulk density, the radius, and the RV semi-amplitude are predicted in the same way.

.. plot::
    :context: close-figs
    :include-source:

    density = rmr.predict_density(radius=(1.8, 0.1))
    radius = rmr.predict_radius(mass=(5.0, 0.5))
    k = rmr.predict_rv_semi_amplitude(radius=(1.8, 0.1), period=2.2,
                                      mstar=(0.5, 0.05), eccentricity=0.01)

    fig, axs = subplots(1, 3, figsize=(10, 3))
    density.plot(ax=axs[0])
    radius.plot(ax=axs[1])
    k.plot(ax=axs[2])

The radius, mass, orbital period, stellar mass, and eccentricity can each be a float, a
``(mean, sigma)`` tuple, an ``uncertainties.ufloat``, or a frozen ``scipy.stats`` distribution.
:doc:`guide/prediction` describes the predictions in detail.

What kind of a planet is it?
----------------------------

A relation can also tell how probable it is that a planet of a given radius is a rocky planet, a
water world, or a sub-Neptune.

.. code-block:: python

    >>> rmr.predict_class(radius=(1.8, 0.1)).mean().round(2)
    rocky    0.37
    water    0.43
    puffy    0.20

The probabilities are those of the three populations of the model behind the relation. They
depend on the planet sample and the priors the relation was estimated with.

From the command line
---------------------

The ``spright`` script gives the same predictions without writing code, and can create
publication-quality plots directly:

.. code-block:: console

    $ spright --predict mass --radius 1.8 0.1 --plot-distribution

The predicted quantity is chosen with the ``--predict`` argument, and can be one of ``mass``,
``radius``, ``density``, or ``rv``. The script prints the same summary as above and draws the
distribution in the terminal. See :doc:`guide/cli` for all the options.

Estimating a new relation
-------------------------

A new relation is estimated from a set of planets with measured radii and masses using
:class:`~spright.RMEstimator`:

.. code-block:: python

    from spright import RMEstimator

    rme = RMEstimator(names=names, radii=radii, masses=masses)
    rme.optimize()
    rme.sample()
    rme.compute_maps()
    rme.save('my_relation.fits')

    rmr = RMRelation('my_relation.fits')

:doc:`guide/estimation` goes through the steps.

Where to go next
----------------

- :doc:`guide/index` covers the predictions, the distributions, the shipped relations, the
  command line script, and the estimation of new relations.
- :doc:`theory` explains the model and why the predictions look the way they do.
- :doc:`api/index` documents the classes and functions.
