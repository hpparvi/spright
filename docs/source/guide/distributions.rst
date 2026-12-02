Working with the predicted distributions
========================================

Every prediction is returned as a :class:`~spright.distribution.Distribution`. The object holds
the samples of the predicted quantity, and can summarise them, plot them, and approximate them
with an analytical model.

.. plot::
    :context: reset
    :nofigs:

    from matplotlib.pyplot import subplots
    from numpy.random import seed
    from spright import RMRelation

    seed(0)
    rmr = RMRelation()
    mass = rmr.predict_mass(radius=(1.8, 0.05))

Throughout this page ``mass`` is the predicted mass of a 1.8 ± 0.05 R\ :sub:`⊕` planet:

.. code-block:: python

    from numpy.random import seed
    from spright import RMRelation

    seed(0)
    rmr = RMRelation()
    mass = rmr.predict_mass(radius=(1.8, 0.05))

The samples
-----------

The samples are the prediction. Everything else in the object is a summary of them.

.. list-table::
    :header-rows: 1
    :widths: 25 75

    * - Attribute
      - Contents
    * - ``samples``
      - The samples as a NumPy array.
    * - ``size``
      - The number of samples. This can be smaller than the number requested, see
        :doc:`prediction`.
    * - ``quantity``
      - One of ``'mass'``, ``'density'``, ``'radius'``, and ``'k'``.
    * - ``units``
      - The units of the samples as a string.
    * - ``is_bimodal``
      - Whether the distribution is modelled as bimodal.
    * - ``model``, ``model_pars``
      - The analytical distribution model and its parameters, see below.

Use the samples directly whenever the prediction goes into a further calculation. Anything you
calculate from them sample by sample comes out as a distribution of its own, with the shape of
the prediction carried along.

.. code-block:: python

    >>> from numpy import percentile
    >>> percentile(mass.samples, [16, 50, 84]).round(2)
    array([3.07, 4.1 , 7.92])
    >>> (mass.samples > 5.0).mean().round(2)       # probability for m > 5 Earth masses
    0.39

Summary
-------

Printing a distribution gives its median and its central 68% and 95% intervals, followed by the
analytical distribution model if one has been fitted.

.. code-block:: python

    >>> mass
    Mass distribution
    size: 5000
    is bimodal: True

    Median: 4.10,
    68% limits: [3.1 7.9],
    95% limits: [2.2 9.6]

    Distribution model:
      0.62 × T(m=3.51, σ=0.62, λ=5.05)
    + 0.38 × T(m=7.73, σ=0.99, λ=5.13)

Note what the summary says here. The median, 4.1 M\ :sub:`⊕`, lies in the valley between the two
peaks at 3.5 and 7.7 M\ :sub:`⊕`, and is one of the less probable masses inside the 68% interval.
Reporting this prediction as :math:`4.1^{+3.8}_{-1.0}` would hide what the relation actually
says, which is that the planet is either light or heavy.

Plotting
--------

:meth:`~spright.distribution.Distribution.plot` draws a kernel density estimate of the samples
with the central 68% and 95% intervals shaded.

.. plot::
    :context: close-figs
    :include-source:

    mass.plot()

The dashed curve is the analytical distribution model and the vertical dashed lines mark its
modes. Both can be left out, and the method plots into an existing axes when given one, which
makes it easy to combine predictions into a figure.

.. plot::
    :context: close-figs
    :include-source:

    fig, axs = subplots(1, 3, figsize=(10, 3))
    mass.plot(ax=axs[0])
    mass.plot(ax=axs[1], plot_modes=False)
    mass.plot(ax=axs[2], plot_model=False, bw_fct=3, lims=(0, 14))

``bw_fct`` multiplies the bandwidth of the kernel density estimate, a value larger than one
giving a smoother curve, and ``lims`` limits the plotted range. The method returns the axes, so
anything else can be changed with the usual Matplotlib methods.

The analytical distribution model
---------------------------------

A set of samples is awkward to give in a table or to pass to a code that expects an analytical
prior. For the mass and density predictions Spright therefore fits the samples with a Student's
t-distribution, or a mixture of two when the distribution is expected to be bimodal:

.. math::

    p(x) = (1 - w)\ T(x;\ m_1, \sigma_1, \lambda_1) + w\ T(x;\ m_2, \sigma_2, \lambda_2),

where :math:`m` is the location, :math:`\sigma` the scale, and :math:`\lambda` the degrees of
freedom of each component, and :math:`w` is the weight of the second component. The fitted
parameters are in ``model_pars``:

.. list-table::
    :header-rows: 1
    :widths: 25 75

    * - Model
      - ``model_pars``
    * - Unimodal
      - ``[m, s, l]``
    * - Bimodal
      - ``[w, m1, s1, l1, m2, s2, l2]``, where ``w`` is the weight of the second mode and the
        first mode is the one with the smaller location.

``model`` is a function that evaluates the model for a given parameter vector:

.. plot::
    :context: close-figs
    :include-source:

    from numpy import linspace

    x = linspace(0, 14, 500)

    fig, ax = subplots(figsize=(7, 2.8))
    ax.hist(mass.samples, bins=80, range=(0, 14), density=True, color='0.8')
    ax.plot(x, mass.model(x, mass.model_pars), 'k')
    ax.set_xlabel('Mass [M$_\\oplus$]')
    ax.set_yticks([])

A few things are good to know about the model.

- **It is fitted only to the mass and density predictions.** The radius and RV semi-amplitude
  distributions have no model: ``model`` and ``model_pars`` are ``None``, and the summary ends
  with an empty "Distribution model" line.
- **The number of modes is decided by the relation, not by the samples.** The distribution is
  modelled as bimodal when the mean of the radius samples falls inside one of the two transition
  regions of the relation, where two planet populations are mixed. ``is_bimodal`` reports this
  choice. A bimodal model can so be fitted to samples that look unimodal, in which case one of
  the components gets a small weight or the two end up close to each other.
- **The degrees of freedom are limited to seven.** A fit that ends at ``λ=7.00`` has run into
  this limit and its component is close to a normal distribution.
- **It is an approximation.** The fit is a maximum likelihood one and is not guaranteed to
  describe the samples well. Plot it over the samples before using it in place of them.
