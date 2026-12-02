Catalogue readers
=================

.. currentmodule:: spright.io

The ``spright.io`` module reads the planet catalogues a relation is estimated from. There is one
reader for each supported catalogue format, and a function that reads and combines any of them
into a single sample.

See :doc:`../guide/catalogues` for the narrative description.

Single catalogues
-----------------

.. autofunction:: read_stpm

.. autofunction:: read_tepcat

.. autofunction:: read_exoplanet_eu

Combined catalogues
-------------------

.. autofunction:: read_combined

.. autofunction:: normalize_planet_name
