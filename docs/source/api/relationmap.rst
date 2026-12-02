Relation maps
=============

.. currentmodule:: spright.relationmap

A relation map is a numerical probability distribution of one planet property given another,
stored on a regular grid together with its cumulative distribution (CDF) and inverse cumulative
distribution (ICDF) in both directions. A relation has two of them: the radius-density map
`RDRelationMap` and the radius-mass map `RMRelationMap`. They are available as the ``rdmap`` and
``rmmap`` attributes of both :class:`~spright.RMRelation` and :class:`~spright.RMEstimator`.

The maps are sampled and plotted with the methods of their base class, `RelationMap`. The
relation is chosen with a two-letter string made of the initials of the two quantities: ``'rd'``
stands for the density given the radius and ``'dr'`` for the radius given the density, and
``'rm'`` and ``'mr'`` correspondingly for the radius-mass map. The generic names ``'xy'`` and
``'yx'`` work for both maps.

.. code-block:: python

    from spright import RMRelation

    rmr = RMRelation()
    radii, densities = rmr.rdmap.sample((1.8, 0.1), 'rd', nsamples=5000)
    masses, radii = rmr.rmmap.sample((5.0, 0.5), 'mr', nsamples=5000)

    rmr.rmmap.plot_icdf('mr')

See :doc:`../theory` for how the maps are calculated and :doc:`../guide/fileformat` for how they
are stored.

RelationMap
-----------

.. autoclass:: RelationMap
    :members: sample, plot_map, plot_cdf, plot_icdf, init_data

RDRelationMap
-------------

.. autoclass:: RDRelationMap
    :members: load
    :show-inheritance:

RMRelationMap
-------------

.. autoclass:: RMRelationMap
    :members: load
    :show-inheritance:
