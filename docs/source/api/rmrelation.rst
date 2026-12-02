RMRelation
==========

.. currentmodule:: spright

`RMRelation` is the class used to make predictions. It reads a relation, either one shipped with
the package or one saved with :class:`RMEstimator`, and predicts the mass, bulk density, radius,
or RV semi-amplitude of a planet, or the probabilities of the planet belonging to each of the
three planet populations.

See :doc:`../guide/prediction` for the narrative description and :doc:`../guide/relations` for
the shipped relations.

.. autoclass:: spright.RMRelation
    :members:

Input sampling
--------------

All the quantities given to the prediction methods go through a single function that turns them
into samples. See :ref:`flexible-inputs`.

.. autofunction:: spright.util.sample_distribution
