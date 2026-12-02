Distribution
============

The prediction methods of :class:`~spright.RMRelation` return their results as `Distribution`
objects. A distribution holds the samples of the predicted quantity, summarises them when
printed, plots them, and for the mass and density predictions approximates them with a uni- or
bimodal Student's t-distribution model.

See :doc:`../guide/distributions` for the narrative description.

.. autoclass:: spright.distribution.Distribution
    :members:
