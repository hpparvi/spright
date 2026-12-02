Making predictions
==================

All the predictions are made with :class:`~spright.RMRelation`. The class reads a relation, and
each of its ``predict_*`` methods returns a :class:`~spright.distribution.Distribution` holding
samples of the predicted quantity.

.. plot::
    :context: reset
    :nofigs:

    from matplotlib.pyplot import subplots
    from spright import RMRelation

Loading a relation
------------------

.. code-block:: python

    from spright import RMRelation

    rmr = RMRelation()                      # the default relation, 'stpm'
    rmr = RMRelation('tepcat_fgk_z19')      # a shipped relation by its name
    rmr = RMRelation('my_relation.fits')    # a relation saved with RMEstimator

The argument is first tried as a path to a file, and then as the name of a shipped relation. A
name that is neither raises a ``KeyError``. Loading a relation takes some tens of milliseconds,
so there is no need to keep one around between unrelated calculations, but you should create it
once rather than inside a loop.

A relation describes the planet sample it was estimated from. :doc:`relations` lists the shipped
ones and what they are based on.

Mass
----

:meth:`~spright.RMRelation.predict_mass` predicts the mass of a planet from its radius.

.. plot::
    :context: close-figs
    :include-source:

    rmr = RMRelation()

    fig, axs = subplots(1, 3, figsize=(10, 3))
    for ax, radius in zip(axs, (1.2, 1.8, 2.6)):
        mass = rmr.predict_mass(radius=(radius, 0.05))
        mass.plot(ax=ax)
        ax.set_title(f'r = {radius} ± 0.05')

A 1.2 R\ :sub:`⊕` planet is almost certainly rocky and its mass is predicted well. At
1.8 R\ :sub:`⊕` the planet can belong to any of the three populations and the predicted mass
distribution is bimodal, and at 2.6 R\ :sub:`⊕` the planet is a sub-Neptune.

The radius can be given in any of the forms described in :ref:`flexible-inputs`. The uncertainty
in the radius is a part of the prediction: each sample of the mass is drawn for its own sample
of the radius, so a more uncertain radius gives a wider mass distribution.

.. plot::
    :context: close-figs
    :include-source:

    fig, axs = subplots(1, 3, figsize=(10, 3), sharex='all')
    for ax, sigma in zip(axs, (0.02, 0.1, 0.3)):
        rmr.predict_mass(radius=(1.8, sigma)).plot(ax=ax, plot_model=False, lims=(0, 16))
        ax.set_title(f'r = 1.8 ± {sigma}')

Bulk density
------------

:meth:`~spright.RMRelation.predict_density` predicts the bulk density from the radius. The
relation is modelled in the radius-density space, so this is the most direct of the predictions,
and the mass prediction is this one multiplied by the volume of the planet sample by sample.

.. code-block:: python

    density = rmr.predict_density(radius=(1.8, 0.1))

Radius
------

:meth:`~spright.RMRelation.predict_radius` goes the other way and predicts the radius from the
mass. This is the prediction to use for a planet found by radial velocities when you want to
know how deep its transits would be.

.. plot::
    :context: close-figs
    :include-source:

    fig, axs = subplots(1, 3, figsize=(10, 3))
    for ax, mass in zip(axs, (2.0, 5.0, 10.0)):
        rmr.predict_radius(mass=(mass, 0.1 * mass)).plot(ax=ax)
        ax.set_title(f'm = {mass} ± {0.1 * mass:.1f}')

The radius distribution is obtained by inverting the radius-mass map: it is the probability of
the mass given the radius, normalised along the radius for the given mass. This amounts to a
uniform prior on the radius over the range of the map, from 0.5 to 6 R\ :sub:`⊕`. The relation
does not know how common planets of different sizes are, so the prediction does not include the
fact that small planets outnumber the large ones.

RV semi-amplitude
-----------------

:meth:`~spright.RMRelation.predict_rv_semi_amplitude` predicts the radial velocity
semi-amplitude a transiting planet would cause. It needs the radius of the planet, its orbital
period, and the mass of its host star, and takes the orbital eccentricity if it is known.

.. plot::
    :context: close-figs
    :include-source:

    k = rmr.predict_rv_semi_amplitude(radius=(1.8, 0.1), period=2.2,
                                      mstar=(0.5, 0.05), eccentricity=0.01)
    k.plot()

The semi-amplitude is calculated from the predicted mass samples :math:`m` as

.. math::

    K = \left( \frac{2 \pi G}{P} \right)^{1/3} \frac{m}{M_\star^{2/3}} \frac{1}{\sqrt{1 - e^2}},

where :math:`P` is the orbital period, :math:`M_\star` the stellar mass, and :math:`e` the
eccentricity. Each of these is sampled from the distribution it was given as, so their
uncertainties are included in the result. The equation assumes an edge-on orbit and a planet
much lighter than its star, both of which are good approximations for a small transiting planet.

This is the quantity to look at when planning radial velocity follow-up observations. The
samples give directly the probability that the signal is larger than what an instrument can
detect:

.. code-block:: python

    >>> (k.samples > 2.5).mean()      # probability for K > 2.5 m/s
    0.80

Planet class
------------

The model behind a relation describes the planets as a mixture of rocky planets, water worlds,
and sub-Neptunes, and the mixture weights at a given radius are the probabilities of a planet of
that radius belonging to each population. :meth:`~spright.RMRelation.predict_class` evaluates
the weights for the model parameter posterior samples stored in the relation and returns them as
a table with one row per posterior sample.

.. code-block:: python

    >>> weights = rmr.predict_class(radius=(1.8, 0.1))
    >>> weights.mean().round(2)
    rocky    0.37
    water    0.43
    puffy    0.20

The column means are the class probabilities, and the spread of the rows tells how well the
relation constrains them. :meth:`~spright.RMRelation.plot_class` shows the rows in a ternary
diagram, where each corner stands for one population.

.. plot::
    :context: close-figs
    :include-source:

    rmr.plot_class(radius=(1.8, 0.1), figsize=(5, 4.2))

.. note::

    The class probabilities are those of the model populations, and they depend on the priors
    the relation was estimated with. The data constrain the width of the water-world population
    weakly, so the water-world probability in particular should not be read as a measurement.
    See :doc:`../theory`.

Choosing the quantity at run time
---------------------------------

:meth:`~spright.RMRelation.sample` calls the right prediction method for a quantity given as a
string, which is useful when the quantity is chosen by the user of your code. The quantity is
one of ``'mass'``, ``'density'``, ``'radius'``, and ``'k'`` or ``'rv'`` for the RV
semi-amplitude.

.. code-block:: python

    mass = rmr.sample('mass', radius=(1.8, 0.1))
    radius = rmr.sample('radius', mass=(5.0, 0.5))
    k = rmr.sample('k', radius=(1.8, 0.1), period=2.2, mstar=0.5)

The eccentricity is taken to be zero if it is not given.

Number of samples
-----------------

All the prediction methods take the number of samples as ``nsamples``, 5000 by default. The
default is enough for a summary and a plot. Use more when you are interested in the tails of the
distribution.

.. code-block:: python

    mass = rmr.predict_mass(radius=(1.8, 0.1), nsamples=50_000)

The relation maps cover the radii from 0.5 to 6 R\ :sub:`⊕`, the densities from 0 to
12 g cm\ :sup:`-3`, and the masses from 0 to 25 M\ :sub:`⊕`. An input sample that falls outside
the map is dropped, so a prediction close to the edges returns fewer samples than requested, and
a prediction outside the map returns none:

.. code-block:: python

    >>> rmr.predict_mass(radius=(0.55, 0.1)).size
    3439

Check ``Distribution.size`` when predicting for a very small or a large planet, and keep in mind
that the dropped samples are not a random subset. Here they are the ones with the smallest radii.

Reproducibility
---------------

The samples are drawn with the global NumPy random number generator. Seed it to make a
prediction repeatable:

.. code-block:: python

    from numpy.random import seed

    seed(0)
    mass = rmr.predict_mass(radius=(1.8, 0.05))
