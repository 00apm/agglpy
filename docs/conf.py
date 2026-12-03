"""Sphinx configuration of the agglpy docs.

Build (needs ``pip install -e ".[docs]"``)::

    python -m sphinx -W --keep-going -b html docs docs/_build/html
"""

import filecmp
import os
import shutil
import tempfile
from importlib.metadata import version as _version
from pathlib import Path

project = "agglpy"
author = "Artur Marchewicz"
copyright = "2026, Artur Marchewicz"
release = _version("agglpy")
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_nb",  # Markdown pages; runs the code on the pages
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "numpydoc",
    "sphinx.ext.intersphinx",
    "sphinx_design",  # cards and grids
    "sphinx_copybutton",
]

# Every build runs the code of every page: the pages store no output, so
# what they show always comes from the installed agglpy.
nb_execution_mode = "auto"
nb_execution_timeout = 300
nb_execution_raise_on_error = True
nb_merge_streams = True
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
# The recipes in examples/ are percent-format scripts (# %% cells).
nb_custom_formats = {".py": ["jupytext.reads", {"fmt": "py:percent"}]}

# API reference: _templates/autosummary/ makes one page per module and
# per public name, read from each module's __all__.
templates_path = ["_templates"]
autosummary_generate = True
autosummary_ignore_module_all = False
# `name` in a docstring links to the object when Sphinx finds it in the
# current module or class; otherwise it shows as code.
default_role = "py:obj"
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False
autodoc_typehints = "none"  # numpydoc writes the types from the docstring

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# Helper scripts in docs/ are named make_*.py: they never become pages.
exclude_patterns = [
    "_build",
    "**/__pycache__",
    "conf.py",
    "**/make_*.py",
]

html_theme = "pydata_sphinx_theme"
html_title = "agglpy"
html_favicon = "logo/agglpy-mark-light.svg"
html_theme_options = {
    "logo": {
        "image_light": "logo/agglpy-logo-light.svg",
        "image_dark": "logo/agglpy-logo-dark.svg",
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/00apm/agglpy",
            "icon": "fa-brands fa-github",
        },
    ],
    "navbar_align": "left",
    "show_toc_level": 2,
}


def _copy_recipes(examples: Path, target: Path) -> None:
    """Copy the recipes from examples/ next to their docs page.

    examples/ stays the one source: the tests import the recipes from
    there; the copies are git-ignored. A copy is written only when its
    recipe changed: sphinx-autobuild rebuilds on every file written
    under docs/.
    """
    for script in sorted(examples.glob("*.py")):
        copy = target / script.name
        if not copy.is_file() or not filecmp.cmp(script, copy, shallow=False):
            shutil.copyfile(script, copy)


def _inline_figures() -> None:
    """Start the page kernels with matplotlib's inline figures on.

    A figure made without pyplot (``Figure()``) shows as a picture only
    after ``%matplotlib inline``, as in a Jupyter session; the kernels
    read this setting from their IPython folder. No tight bounding box:
    an agglpy figure keeps its size in px, as in a notebook.
    """
    ipython_dir = Path(tempfile.gettempdir()) / "agglpy-docs-ipython"
    config = ipython_dir / "profile_default" / "ipython_kernel_config.py"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        'c.InteractiveShellApp.matplotlib = "inline"\n'
        'c.InlineBackend.print_figure_kwargs = {"bbox_inches": None}\n'
    )
    os.environ["IPYTHONDIR"] = str(ipython_dir)


_DOCS = Path(__file__).parent
_copy_recipes(_DOCS.parent / "examples", _DOCS / "user-guide/how-to/recipes")
_inline_figures()
