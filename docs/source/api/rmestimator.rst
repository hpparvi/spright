RMEstimator
===========

.. currentmodule:: spright

`RMEstimator` estimates a new radius-density-mass relation from a sample of planets with
measured radii and masses. The methods are listed in the order they are called: the model is
first optimised, its parameter posterior is then sampled, the relation maps are computed from
the posterior samples, and the result is saved as a relation file for :class:`RMRelation`.

See :doc:`../guide/estimation` for the narrative description and :doc:`../guide/catalogues` for
the planet samples.

.. autoclass:: spright.RMEstimator
    :members:
    :special-members: __init__
