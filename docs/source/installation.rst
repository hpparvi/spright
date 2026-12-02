.. _installation:

Installation
============

Spright can be installed from PyPI

.. code-block:: console

    $ pip install spright

or from source

.. code-block:: console

    $ git clone https://github.com/hpparvi/spright.git
    $ cd spright
    $ pip install .

Add ``-e`` to the last command for an editable install if you intend to modify the code.

Requirements
------------

Spright is tested with Python 3.10--3.13, and needs NumPy, SciPy, pandas, Numba, Astropy, Matplotlib, and a
set of smaller packages: ``uncertainties``, ``arviz``, ``emcee``, ``corner``, ``mpltern``,
``plotext``, ``tqdm``, and `PyTransit <https://github.com/hpparvi/PyTransit>`_. These are all
installed automatically.

Building the documentation
--------------------------

The documentation dependencies are installed with the ``docs`` extra, after which the HTML pages
are built with Sphinx:

.. code-block:: console

    $ pip install -e ".[docs]"
    $ cd docs
    $ make html

The figures are not stored in the repository. They are created when the documentation is built
from the relations shipped with the package, so the build imports and runs Spright.

Verifying the installation
--------------------------

From the command line:

.. code-block:: console

    $ spright --predict mass --radius 1.8 0.1

or from Python:

.. code-block:: python

    from spright import RMRelation

    rmr = RMRelation()
    mass = rmr.predict_mass(radius=(1.8, 0.1))
    print(mass)

Both print a summary of the predicted mass distribution, with a median close to 4.4 Earth
masses. The numbers change slightly from one run to another, because the prediction is a set of
random samples.
