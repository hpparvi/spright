Model
=====

These modules implement the three-component mixture model behind the relations. They are used by
:class:`~spright.RMEstimator`, and are needed directly only when the model itself is of interest:
to evaluate it for a given parameter vector, to plot its components, or to build on it.

See :doc:`../theory` for the description of the model and its parameters.

Theoretical radius-density models
---------------------------------

.. autoclass:: spright.rdmodel.RadiusDensityModel
    :members:
    :special-members: __init__

Log posterior function
----------------------

`LPF` holds the model parameters with their priors and calculates the log posterior of the
model. It is created by :class:`~spright.RMEstimator` and available as its ``lpf`` attribute.
The class derives from PyTransit's ``LogPosteriorFunction``, which provides the optimisation
and sampling methods and ``set_prior``.

.. autoclass:: spright.lpf.LPF
    :members: model, lnlikelihood

Analytical model
----------------

.. currentmodule:: spright.analytical_model

The functions of the ``spright.analytical_model`` module are compiled with ``numba``. They take
the theoretical radius-density models as plain arrays and numbers rather than as a
:class:`~spright.rdmodel.RadiusDensityModel` object, which is why their argument lists are long.

.. autofunction:: map_pv

.. autofunction:: mixture_weights

.. autofunction:: map_r_to_xy

.. autofunction:: spdf

.. autofunction:: model

.. autofunction:: average_model
