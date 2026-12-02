The command line script
=======================

Installing Spright also installs a script called ``spright``. It makes the same predictions as
:class:`~spright.RMRelation`, prints a summary of the predicted distribution, draws the
distribution in the terminal, and can create publication-quality plots without a line of code.

.. code-block:: console

    $ spright --predict mass --radius 1.8 0.1

    Mass distribution
    size: 20000
    is bimodal: True

    Median: 4.39,
    68% limits: [3.1 7.6],
    95% limits: [ 2.1 10.1]

    Distribution model:
      0.57 × T(m=3.59, σ=0.77, λ=7.00)
    + 0.43 × T(m=6.96, σ=1.73, λ=7.00)

The summary is followed by a plot of the distribution drawn in the terminal, with vertical lines
marking the median and the limits of the central 95% interval. The summary is explained in
:doc:`distributions`.

Giving the values
-----------------

Every numerical value is given either as a single number or as two numbers, the second one being
the uncertainty:

.. code-block:: console

    $ spright --predict mass --radius 1.8           # an exactly known radius
    $ spright --predict mass --radius 1.8 0.1       # 1.8 ± 0.1

The uncertainties are taken to be normally distributed. Use the Python interface if you need
something else, see :ref:`flexible-inputs`.

Predicted quantities
--------------------

The quantity is chosen with ``--predict``, and is the mass if the argument is left out.

.. list-table::
    :header-rows: 1
    :widths: 20 30 50

    * - ``--predict``
      - Needs
      - Uses if given
    * - ``mass``
      - ``--radius``
      -
    * - ``density``
      - ``--radius``
      -
    * - ``radius``
      - ``--mass``
      -
    * - ``rv``
      - ``--radius``, ``--period``, ``--mstar``
      - ``--eccentricity``

.. code-block:: console

    $ spright --predict density --radius 1.8 0.1
    $ spright --predict radius --mass 5.0 0.5
    $ spright --predict rv --radius 1.8 0.1 --period 2.2 --mstar 0.5 0.05 --eccentricity 0.01

The script stops with an error message if a value it needs is missing. The eccentricity is
taken to be zero if it is not given.

Options
-------

.. list-table::
    :header-rows: 1
    :widths: 34 14 52

    * - Option
      - Default
      - Meaning
    * - ``--predict {radius,mass,density,rv}``
      - ``mass``
      - Quantity to predict.
    * - ``--radius``, ``-r``
      -
      - Planet radius [R\ :sub:`⊕`].
    * - ``--mass``, ``-m``
      -
      - Planet mass [M\ :sub:`⊕`].
    * - ``--mstar``, ``-s``
      -
      - Host star mass [M\ :sub:`☉`].
    * - ``--period``, ``-p``
      -
      - Orbital period [d].
    * - ``--eccentricity``, ``-e``
      - 0.0
      - Orbital eccentricity.
    * - ``--n-samples``, ``-n``
      - 20000
      - Number of samples to draw.
    * - ``--model``
      - ``stpm``
      - Relation to use: the name of a shipped relation (see :doc:`relations`) or a path to a
        relation file.
    * - ``--plot-distribution``
      -
      - Plot the predicted distribution in a Matplotlib window.
    * - ``--plot-map``
      -
      - Plot the probability map the prediction is drawn from.
    * - ``--dont-plot-terminal``
      -
      - Do not draw the distribution in the terminal.
    * - ``--help``, ``-h``
      -
      - Show the help message.

Choosing the relation
---------------------

``--model`` takes either the name of a shipped relation or the path to a relation file saved
with :class:`~spright.RMEstimator`.

.. code-block:: console

    $ spright --predict mass --radius 1.8 0.1 --model tepcat_fgk_z19
    $ spright --predict mass --radius 1.8 0.1 --model my_relation.fits

Plotting
--------

``--plot-distribution`` opens a Matplotlib window with the predicted distribution, sized for a
single journal column and labelled with the radius (or the mass, for a radius prediction) the
prediction was made for. Save the figure from the window.

.. code-block:: console

    $ spright --predict mass --radius 1.8 0.1 --plot-distribution

.. plot::

    from matplotlib.pyplot import subplots
    from numpy.random import seed
    from spright import RMRelation

    seed(0)
    fig, ax = subplots(figsize=(3.46, 2.6))
    RMRelation().predict_mass((1.8, 0.1), nsamples=20000).plot(ax=ax)
    ax.text(0.98, 0.98, r'R$_\mathrm{p}$ = 1.8 ± 0.1 R$_\oplus$', ha='right', va='top',
            transform=ax.transAxes)

Use ``--dont-plot-terminal`` when the output is redirected to a file or read by another program,
as the terminal plot is drawn with colour codes that are not meant to be stored.

.. code-block:: console

    $ spright --predict mass --radius 1.8 0.1 --dont-plot-terminal > mass.txt

``--plot-map`` opens a second window showing the probability map the prediction is drawn from,
sized for the full width of a journal page. The map is the radius-density map for the
predictions made from a radius, and the radius-mass map for a radius prediction. The lines show
the mean relations of the three planet populations, solid where a population stands alone and
dashed where it is mixed with another, and the value the prediction is made for is marked with
its uncertainty.

.. code-block:: console

    $ spright --predict mass --radius 1.8 0.1 --plot-map

.. plot::

    from matplotlib import cm
    from matplotlib.pyplot import subplots, setp
    from spright import RMRelation
    from spright.model import plot_model_means

    rmr = RMRelation()
    fig, ax = subplots(figsize=(7.09, 3.5))
    rmr.rdmap.plot_map(ax, cm=cm.Blues)
    plot_model_means(rmr.posterior_samples.values, rmr.rdm, 'density', ax=ax)
    ax.axvspan(1.7, 1.9, fill=False, lw=1, ec='k', ls='--', alpha=0.8)
    ax.axvline(1.8, c='k')
    setp(ax, xlim=(0.5, 4), ylim=(0, 10))

The two plotting options can be given together.

Using the script in a pipeline
------------------------------

The script is meant for interactive use, and its output is a human-readable summary rather than
a table. If you want to make predictions for many planets, or use the predicted samples, use
:class:`~spright.RMRelation` from Python:

.. code-block:: python

    from spright import RMRelation

    rmr = RMRelation()
    for name, radius, radius_e in planets:
        mass = rmr.predict_mass((radius, radius_e))
        ...
