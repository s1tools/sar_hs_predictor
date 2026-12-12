"""Sphinx configuration of the sar_hs_predictor documentation."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join("..", "src")))

project = "sar_hs_predictor"
author = "Ifremer LOPS, CLS"
copyright = "2024-2026, Ifremer LOPS / CLS"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
]
napoleon_google_docstring = True
napoleon_numpy_docstring = False
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# heavy or optional dependencies are not needed to build the documentation
autodoc_mock_imports = ["tensorflow", "cwaves", "netCDF4"]
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
}
exclude_patterns = ["_build"]
html_theme = "sphinx_rtd_theme"
