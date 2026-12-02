# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
from datetime import date
from importlib import metadata

# Document the source tree this file belongs to rather than whichever Spright release happens
# to be installed. The package still has to be installed, because the version number is read
# from the package metadata.
sys.path.insert(0, os.path.abspath('../..'))

# -- Project information -----------------------------------------------------

project = 'Spright'
copyright = f'2022-{date.today().year}, Hannu Parviainen'
author = 'Hannu Parviainen'
release = metadata.version('spright')
version = '.'.join(release.split('.')[:3])

# -- General configuration ---------------------------------------------------

extensions = ['sphinx.ext.autodoc',
              'sphinx.ext.intersphinx',
              'sphinx.ext.mathjax',
              'sphinx.ext.viewcode',
              'sphinx.ext.napoleon',
              'sphinx_copybutton',
              'sphinx_design',
              'matplotlib.sphinxext.plot_directive']

templates_path = ['_templates']
exclude_patterns = ['**.ipynb_checkpoints', 'notebooks', 'Thumbs.db', '.DS_Store']

# Sort the autodoc members in the order they appear in the source rather than alphabetically:
# the classes are written so that the methods follow the order in which they are called.
autodoc_member_order = 'bysource'

# The docstrings describe the accepted types, and the flexible-input type hints make the
# rendered signatures hard to read.
autodoc_typehints = 'none'

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_use_ivar = True

# Strip the prompts from the copied console and Python examples.
copybutton_prompt_text = r'>>> |\.\.\. |\$ '
copybutton_prompt_is_regexp = True

# -- Options for the matplotlib plot directive -------------------------------
# The figures in the documentation are created at build time from the scripts
# in the 'figures' directory and from the code examples in the text.

plot_include_source = False
plot_html_show_source_link = False
plot_html_show_formats = False
plot_formats = [('png', 150)]
plot_rcparams = {'font.size': 9,
                 'axes.spines.top': False,
                 'axes.spines.right': False,
                 'figure.facecolor': 'white',
                 'figure.figsize': (7, 3.4),
                 'figure.constrained_layout.use': True}
plot_apply_rcparams = True

# -- intersphinx -------------------------------------------------------------

intersphinx_mapping = {'python': ('https://docs.python.org/3', None),
                       'numpy': ('https://numpy.org/doc/stable', None),
                       'scipy': ('https://docs.scipy.org/doc/scipy', None),
                       'pandas': ('https://pandas.pydata.org/docs', None),
                       'matplotlib': ('https://matplotlib.org/stable', None),
                       'astropy': ('https://docs.astropy.org/en/stable', None)}

# -- Options for HTML output -------------------------------------------------

html_theme = 'sphinx_book_theme'
html_static_path = ['_static']
html_title = f'Spright {version}'

html_theme_options = {'repository_url': 'https://github.com/hpparvi/spright',
                      'use_repository_button': True,
                      'use_issues_button': True,
                      'use_download_button': False,
                      'path_to_docs': 'docs/source',
                      'home_page_in_toc': True}
