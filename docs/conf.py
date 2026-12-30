"""Configuration file for the Sphinx documentation builder."""  # noqa: INP001

import os
import sys

from sphinx.ext.intersphinx import missing_reference

sys.path.insert(0, os.path.abspath(".."))  # noqa: PTH100

# -- Project information

project = "pycoare"
author = "Andrew Scherer"

release = "1"
version = "0.6.0"

# -- General configuration

extensions = [
    "sphinx.ext.duration",
    "sphinx.ext.doctest",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx_search.extension",
    "sphinxcontrib.bibtex",
]

bibtex_bibfiles = ["references.bib"]

autodoc_typehints = "none"

autodoc_type_aliases = {
    "NumericArray": "pycoare.util.NumericArray",
    "NumericArrayLike": "pycoare.util.NumericArrayLike",
    "NDArray": "numpy.typing.NDArray",
    "DataArray": "xarray.DataArray",
}
python_use_unqualified_type_names = True

autodoc_member_order = "alphabetical"
toc_object_entries_show_parents = "hide"

source_suffix = {".rst": "restructuredtext"}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "sphinx": ("https://www.sphinx-doc.org/en/master/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
}

intersphinx_disabled_domains = ["std"]

templates_path = ["_templates"]

# -- Options for HTML output ----------------------------------------------
# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = "sphinx_book_theme"
html_title = "pycoare"

html_context = {
    "github_user": "pycoare",
    "github_repo": "coare",
    "github_version": "main",
    "doc_path": "docs",
}

# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.
html_theme_options = {
    "repository_url": "https://github.com/pyCOARE/coare",
    "repository_branch": "main",
    "html_title": "pycoare",
    "navigation_with_keys": False,
    "path_to_docs": "doc",
    "use_edit_page_button": True,
    "use_repository_button": True,
    "use_issues_button": True,
    "icon_links": [],
    "show_toc_level": 3,
    "max_navbar_depth": 5,
    "home_page_in_toc": False,
}


def resolve_import_aliases(app, env, node, contnode):
    target = node.get("reftarget", "")
    if target.startswith("xr."):
        node["reftarget"] = "xarray." + target.removeprefix("xr.")
        return missing_reference(app, env, node, contnode)
    if target.startswith("np."):
        node["reftarget"] = "numpy." + target.removeprefix("np.")
        return missing_reference(app, env, node, contnode)
    return None


def setup(app):
    app.connect("missing-reference", resolve_import_aliases)
