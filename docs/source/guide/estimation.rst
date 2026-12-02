Estimating a new relation
=========================

The relations shipped with Spright describe the small transiting planets found in three
catalogues. If you need a relation for a different planet sample, such as an updated catalogue,
a narrower range of host stars, or planets selected by their irradiation, you can estimate one
with :class:`~spright.RMEstimator`. The estimation takes minutes on a desktop computer.

This page goes through the workflow. What happens inside each step is explained in
:doc:`../theory`.

The workflow in short
---------------------

.. code-block:: python

    from spright import RMEstimator, RMRelation
    from spright.core import root
    from spright.io import read_stpm

    names, radii, masses = read_stpm(root / 'data' / 'stpm_230202.csv')

    rme = RMEstimator(nsamples=100, names=names, radii=radii, masses=masses, seed=0)
    rme.optimize(niter=500)                                        # 1. global optimisation
    rme.sample(10000, thin=50, repeats=6)                          # 2. MCMC sampling
    rme.compute_maps(nsamples=5000, rres=400, dres=200, pres=200)  # 3. relation maps
    rme.save('my_relation.fits')                                   # 4. save

    rmr = RMRelation('my_relation.fits')                           # ready to use

This is how the default ``'stpm'`` relation was made. The four steps are always the same, and
each of them is described below.

The planet sample
-----------------

The estimator needs the names, radii, and masses of the planets.

.. code-block:: python

    rme = RMEstimator(nsamples=100, names=names, radii=radii, masses=masses, seed=0)

.. list-table::
    :header-rows: 1
    :widths: 20 80

    * - Argument
      - Meaning
    * - ``names``
      - Planet names as an array. Rows that share a name are taken to be alternative
        measurements of one planet, see :doc:`catalogues`.
    * - ``radii``
      - Planet radii [R\ :sub:`⊕`] as a pair of arrays, ``(means, uncertainties)``.
    * - ``masses``
      - Planet masses [M\ :sub:`⊕`] as a pair of arrays, ``(means, uncertainties)``.
    * - ``densities``
      - Planet bulk densities [g cm\ :sup:`-3`] as a pair of arrays. An alternative to the
        masses, see below.
    * - ``nsamples``
      - Number of samples drawn for each planet to represent its measurement uncertainties,
        50 by default.
    * - ``rock``, ``water``
      - Theoretical radius-density models for the rocky planets (``'z19'``) and the water
        worlds (``'z19'`` or ``'a21'``).
    * - ``seed``
      - Seed for the random number generator used to draw the samples.

The arrays can come from anywhere. Spright has readers for the STPM, TEPCat, and Exoplanet.eu
catalogues, and a function that combines them, all described in :doc:`catalogues`.

The uncertainties are taken to be normally distributed, and the estimator represents each
measurement with ``nsamples`` random samples. A larger number gives a more accurate likelihood
and a slower estimation, the cost growing linearly. The shipped relations were estimated with
100 samples per planet. Give a ``seed`` to make the estimation start from the same samples
every time.

.. tip::

    The quality of the sample matters more than its size. A planet with a poorly known mass
    covers a large part of the density range of the model and tells little about the relation.
    The shipped relations include only the planets with a mass known to better than 25% and a
    radius known to better than 8%, and the catalogue readers apply these limits by default.

Bulk densities can be given in place of the masses. The density of a planet is then sampled
directly rather than calculated from its radius and mass samples, which loses the correlation
between the radius and the density uncertainties. Prefer the masses when you have them. The
planet sample stored in the relation file has no masses in this case.

Step 1: Global optimisation
---------------------------

.. code-block:: python

    rme.optimize(niter=500, npop=150)

The posterior of the model is multimodal and has sharp edges, so the estimation begins with a
global optimisation using Differential Evolution. The optimiser moves a population of ``npop``
parameter vectors towards the posterior maximum over ``niter`` iterations. The method can be
called again to continue the optimisation.

:meth:`~spright.RMEstimator.plot_radius_density` shows the model together with the planets, and
is the quickest way to see whether the optimisation has found a sensible solution.

.. code-block:: python

    rme.plot_radius_density()

The method plots the model for the best-fitting parameter vector after the optimisation, and
the model averaged over the posterior samples once the sampling has been done. It returns the
Matplotlib axes.

Step 2: MCMC sampling
---------------------

.. code-block:: python

    rme.sample(niter=10000, thin=50, repeats=6)

The parameter posterior is sampled with the ``emcee`` ensemble sampler. The sampler starts from
the parameter vector population of the optimiser, so the number of chains equals ``npop``. Each
of the ``repeats`` runs ``niter`` iterations and keeps every ``thin``:th of them, and starts
from where the previous one ended. Calling the method again continues the sampling in the same
way.

The samples are returned by :meth:`~spright.RMEstimator.posterior_samples` as a table with one
column per model parameter:

.. code-block:: python

    df = rme.posterior_samples()
    df.describe()

Before going further, check that the sampling has converged.

- Plot the model with :meth:`~spright.RMEstimator.plot_radius_density` and see that it follows
  the planets.
- Plot the marginal posteriors, for example with ``corner.corner(df.values, labels=df.columns)``.
  The parameters of the transition radii and of the water-world population are often far from
  normally distributed, and this is expected.
- Look at the chains in ``rme.lpf.sampler.chain``, an array with a shape
  ``(npop, n_steps, 11)``. The chains should not drift. If they do, sample more.

The eleven parameters and their priors are listed in :doc:`../theory`.

Step 3: Relation maps
---------------------

.. code-block:: python

    rme.compute_maps(nsamples=5000, rres=400, dres=200, pres=200)

The relation maps are the model averaged over the posterior samples and evaluated on a grid.
They are what the predictions are drawn from.

.. list-table::
    :header-rows: 1
    :widths: 16 16 68

    * - Argument
      - Default
      - Meaning
    * - ``nsamples``
      - 1500
      - Number of posterior samples to average the model over. These are chosen randomly from
        the samples, and are the ones stored in the relation file.
    * - ``rres``
      - 200
      - Number of grid points in the radius.
    * - ``dres``
      - 100
      - Number of grid points in the density and in the mass.
    * - ``pres``
      - 100
      - Number of grid points in the probability axis of the inverse cumulative distributions.
    * - ``rlims``
      - (0.5, 6.0)
      - Radius limits [R\ :sub:`⊕`].
    * - ``dlims``
      - (0, 12)
      - Density limits [g cm\ :sup:`-3`].
    * - ``mlims``
      - (0, 25)
      - Mass limits [M\ :sub:`⊕`].
    * - ``rseed``
      - 0
      - Seed for the choice of the posterior samples.

The shipped relations were computed with the values of the example above, which are twice the
default resolutions. The limits decide the range over which the relation can make predictions,
so widen them if your sample contains larger or heavier planets than the defaults allow for.

The maps can be inspected before saving them. The estimator stores them as
:class:`~spright.relationmap.RDRelationMap` and :class:`~spright.relationmap.RMRelationMap`
objects in ``rme.rdmap`` and ``rme.rmmap``.

.. code-block:: python

    from matplotlib.pyplot import subplots

    fig, axs = subplots(1, 2, figsize=(13, 4), sharex='all')
    rme.rdmap.plot_map(ax=axs[0])
    rme.rdmap.plot_icdf(ax=axs[1])

.. plot::

    from matplotlib.pyplot import subplots
    from spright import RMRelation

    rmr = RMRelation('tepcat_m_z19')
    fig, axs = subplots(1, 2, figsize=(10, 3.2), sharex='all')
    rmr.rdmap.plot_map(ax=axs[0])
    rmr.rdmap.plot_icdf(ax=axs[1])

The radius-density probability map (left) and its inverse cumulative distribution (right), here
for the shipped ``'tepcat_m_z19'`` relation.

Step 4: Saving and using the relation
-------------------------------------

.. code-block:: python

    rme.save('my_relation.fits')

The relation is saved as a FITS file that contains the maps, the posterior samples they were
averaged over, the planet sample, and the radius, mass, and density samples used in the
estimation. A saved relation so documents how it was made. The contents of the file are
described in :doc:`fileformat`.

The method raises a ``ValueError`` if the posterior has not been sampled or the maps have not
been computed, and overwrites an existing file without asking.

The file is used like any shipped relation, from Python or from the command line:

.. code-block:: python

    rmr = RMRelation('my_relation.fits')
    mass = rmr.predict_mass(radius=(1.8, 0.1))

.. code-block:: console

    $ spright --predict mass --radius 1.8 0.1 --model my_relation.fits

Changing the priors
-------------------

The priors of the model parameters are listed in :doc:`../theory`. They can be changed before
the optimisation in two ways.

The prior of a single parameter is replaced with ``set_prior`` of the log posterior function of
the estimator. The method takes the name of the parameter, the type of the prior (``'NP'`` for
a normal and ``'UP'`` for a uniform prior), and the two parameters of the prior:

.. code-block:: python

    rme.lpf.set_prior('cw', 'NP', 0.4, 0.1)     # water mass fraction ~ N(0.4, 0.1)
    rme.lpf.set_prior('r1', 'UP', 1.0, 2.0)     # start of the first transition ~ U(1, 2)

Anything more involved is added as an additional log prior with
:meth:`~spright.RMEstimator.add_lnprior`. The function is given an array of parameter vectors
with a shape ``(n_vectors, 11)``, and returns the log prior probability for each of them.

.. code-block:: python

    from numpy import atleast_2d, inf, where

    def no_water_worlds(pvp):
        pvp = atleast_2d(pvp)
        return where(pvp[:, 2] > 0.05, -inf, 0.0)    # ww is the third parameter

    rme.add_lnprior(no_water_worlds)

This example forces the relative width of the water-world population close to zero, which gives
a relation where the rocky planets change directly into sub-Neptunes. The columns of the
parameter vector are in the order of the parameter table in :doc:`../theory`.

Choosing the water-world model
------------------------------

The mean density of the water worlds follows a theoretical radius-density model, and Spright
ships with two: Zeng et al. (2019), chosen with ``water='z19'``, and Aguichine et al. (2021),
chosen with ``water='a21'``.

.. code-block:: python

    rme = RMEstimator(nsamples=100, names=names, radii=radii, masses=masses, water='a21')

The choice affects where the model places the water-world population and so the predictions in
the radius range where the populations mix. Estimating the relation with both models and
comparing the predictions is a good way to find out how much a result depends on it, and it is
the reason the shipped relations come in pairs.

How long does it take?
----------------------

The likelihood is compiled with ``numba`` when it is first called, which takes some seconds,
and is evaluated in parallel over the parameter vector population. The estimation of a relation
from about 60 planets with the settings of the example at the top of this page takes from a few
minutes to some tens of minutes depending on the computer. The time grows linearly with the
number of planets and with the number of samples per planet.

For a first look at a new sample, a much shorter run is enough:

.. code-block:: python

    rme = RMEstimator(nsamples=50, names=names, radii=radii, masses=masses)
    rme.optimize(niter=200)
    rme.sample(1000, thin=10)
    rme.plot_radius_density()
