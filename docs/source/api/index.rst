API reference
=============

Spright has a small public interface. Two classes are imported from the top level of the package,
one for using a relation and one for estimating it, and the predictions are returned as objects
of a third. The rest of the modules support these three.

.. toctree::
    :maxdepth: 1

    rmrelation
    distribution
    rmestimator
    relationmap
    io
    model

Quick index
-----------

Classes
*******

.. list-table::
    :header-rows: 1
    :widths: 26 44 30

    * - Class
      - Import
      - Purpose
    * - :class:`~spright.RMRelation`
      - ``from spright import RMRelation``
      - Predicts with a relation.
    * - :class:`~spright.distribution.Distribution`
      - Returned by the ``predict_*`` methods
      - Holds a predicted distribution.
    * - :class:`~spright.RMEstimator`
      - ``from spright import RMEstimator``
      - Estimates a new relation.
    * - :class:`~spright.relationmap.RDRelationMap`
      - ``RMRelation.rdmap``
      - Radius-density relation map.
    * - :class:`~spright.relationmap.RMRelationMap`
      - ``RMRelation.rmmap``
      - Radius-mass relation map.
    * - :class:`~spright.rdmodel.RadiusDensityModel`
      - ``from spright.rdmodel import RadiusDensityModel``
      - Theoretical radius-density models.
    * - :class:`~spright.lpf.LPF`
      - ``RMEstimator.lpf``
      - Log posterior function of the model.

Modules
*******

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Module
      - Contents
    * - :doc:`spright.io <io>`
      - Readers for the STPM, TEPCat, and Exoplanet.eu catalogues, and the function that
        combines them.
    * - :doc:`spright.analytical_model <model>`
      - The three-component mixture model.
    * - :doc:`spright.util <rmrelation>`
      - Sampling of a quantity given as a float, a tuple, a ufloat, or a distribution.
