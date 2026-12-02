.. title:: Spright docs

Spright
=======

Spright (/spraɪt/) is a fast Bayesian radius-density-mass relation for small planets. It predicts
the mass, bulk density, or radial velocity semi-amplitude of a planet from its radius, or the
radius from its mass, and returns the prediction as a full probability distribution rather than
as a point estimate with an error bar. The package offers an easy-to-use command line script for
a quick prediction, and a set of Python classes that can be incorporated into your own study.

Small planets do not follow a single mass-radius curve: between roughly 1.5 and 2.5 Earth radii a
planet can be rocky, water-rich, or have a puffy hydrogen-helium envelope. Spright describes them
as a mixture of these three populations, infers the mixture from a catalogue of planets with
measured radii and masses, and stores the result as numerical probability maps. A prediction
takes a fraction of a second, includes the uncertainty of the measurement it starts from, and is
bimodal where the planets are.

Documentation
-------------

.. grid:: 2
    :gutter: 3

    .. grid-item-card:: Getting started
        :link: installation
        :link-type: doc

        Install Spright and predict your first planet mass.

    .. grid-item-card:: User guide
        :link: guide/index
        :link-type: doc

        Predictions, the predicted distributions, the shipped relations, and the command line
        script.

    .. grid-item-card:: Estimating a new relation
        :link: guide/estimation
        :link-type: doc

        Infer a relation from your own planet sample, or from a combination of catalogues.

    .. grid-item-card:: How Spright works
        :link: theory
        :link-type: doc

        The mixture model, its estimation, and the way a prediction is drawn from the relation
        maps.

    .. grid-item-card:: Relation file format
        :link: guide/fileformat
        :link-type: doc

        What a relation file contains, and how to read it without Spright.

    .. grid-item-card:: API reference
        :link: api/index
        :link-type: doc

        The relation, estimator, and distribution classes, the relation maps, and the
        catalogue readers.

.. toctree::
    :maxdepth: 2
    :hidden:
    :caption: Getting started

    installation
    quickstart

.. toctree::
    :maxdepth: 2
    :hidden:
    :caption: User guide

    guide/index

.. toctree::
    :maxdepth: 2
    :hidden:
    :caption: Background

    theory

.. toctree::
    :maxdepth: 2
    :hidden:
    :caption: Reference

    api/index

Citing Spright
--------------

If Spright contributes to a publication, please cite
`Parviainen, Luque & Pallé (MNRAS 527, 5693, 2024) <https://doi.org/10.1093/mnras/stad3504>`_.

.. code-block:: bibtex

    @article{Parviainen2024,
        author  = {Parviainen, Hannu and Luque, Rafael and Pall{\'e}, Enric},
        title   = {{SPRIGHT}: a probabilistic mass-density-radius relation for small planets},
        journal = {MNRAS},
        year    = {2024},
        month   = jan,
        volume  = {527},
        number  = {3},
        pages   = {5693--5716},
        doi     = {10.1093/mnras/stad3504},
        eprint  = {2311.07255},
        archivePrefix = {arXiv}
    }

The relations are estimated from the planet catalogues and theoretical composition models listed
on :doc:`guide/relations`. Please cite the ones behind the relation you use.

Support
-------

If you run into difficulties with Spright, please open an issue on the
`GitHub repository <https://github.com/hpparvi/spright/issues>`_. Suggestions and feature
requests are welcome through the same route.

License
-------

Spright is licensed under the `GPLv3 <https://www.gnu.org/licenses/gpl-3.0.en.html>`_ license.

Indices and tables
==================

* :ref:`genindex`
* :ref:`search`
