"""Sphinx configuration of the agglpy docs.

Build (needs ``pip install -e ".[docs]"``)::

    python -m sphinx -W --keep-going -b html docs docs/_build/html
"""

import io
import os
import re
import shutil
import sys
import tempfile
import zipfile
from importlib.metadata import version as _version
from pathlib import Path
from typing import Any

project = "agglpy"
author = "Artur Marchewicz"
copyright = "2026, Artur Marchewicz"
release = _version("agglpy")
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_nb",  # Markdown pages; runs the code on the pages
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.extlinks",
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
# Signatures longer than this show one parameter per line.
python_maximum_signature_line_length = 60

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# {repo}`examples/ <examples>` links a folder of the repository as of the
# version being built: Read the Docs names the branch or tag (stable = the
# release tag); pull request and local builds link develop.
_ref = (
    os.environ.get("READTHEDOCS_GIT_IDENTIFIER", "develop")
    if os.environ.get("READTHEDOCS_VERSION_TYPE") in ("branch", "tag")
    else "develop"
)
extlinks = {
    "repo": (f"https://github.com/00apm/agglpy/tree/{_ref}/%s", "%s")
}

# Helper scripts in docs/ are named make_*.py: they never become pages.
exclude_patterns = [
    "_build",
    "**/__pycache__",
    "conf.py",
    "**/make_*.py",
    # Rules for contributors' docstrings and docs pages; they return with
    # the full contributor's guide.
    "dev/docstrings.md",
    "dev/writing-docs.md",
]

html_theme = "pydata_sphinx_theme"
html_title = "agglpy"
html_favicon = "logo/agglpy-mark-light.svg"
# The site's look: colours, fonts and components over the theme
html_static_path = ["_static"]
html_css_files = ["css/agglpy.css"]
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
    # left: copyright, the Acknowledgements link; right: Sphinx and the
    # theme in one line (templates in _templates/)
    "footer_start": ["copyright", "acknowledgements"],
    "footer_end": ["built-with"],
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
        if not copy.is_file() or copy.read_bytes() != script.read_bytes():
            shutil.copyfile(script, copy)


# {doc}`Title </path>`, {term}`word` and the like in a Markdown cell
_ROLE = re.compile(r"\{([\w:]+)\}`([^`<]*?)\s*(?:<([^>]*)>)?`")


def _page_title(path: str) -> str:
    """Return the title of the page at `path` in docs/, else `path`."""
    page = _DOCS / f"{path.lstrip('/')}.md"
    if page.is_file():
        for line in page.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    return path


def _plain_markdown(source: str, site: str | None) -> str:
    """Write a page's Markdown as Jupyter shows it.

    A {doc} link points at the page on `site` (when known); any other
    role becomes its text. A paragraph offering a {download} goes: the
    notebook is the download.
    """

    def role(match: re.Match[str]) -> str:
        name, text, target = match.groups()
        if name == "doc" and not target:
            # {doc}`/path`: the page's own title, as Sphinx shows it
            target, text = text, _page_title(text)
        if name == "doc" and site and target:
            return f"[{text}]({site}{target.lstrip('/')}.html)"
        return text or target or ""

    paragraphs = source.split("\n\n")
    kept = [p for p in paragraphs if "{download}" not in p]
    return _ROLE.sub(role, _quoted_callouts("\n\n".join(kept))).strip()


def _quoted_callouts(source: str) -> str:
    """Write each :::{name} block (a note, a dropdown) as a quote.

    Its title, or else its name, goes first in bold; option lines
    (``:open:``) go.
    """
    lines, inside = [], False
    for line in source.splitlines():
        start = re.fullmatch(r":::\{([\w-]+)\}\s*(.*)", line)
        if start:
            name, title = start.groups()
            title = title or name.replace("seealso", "see also").capitalize()
            lines.append(f"> **{title}**")
            inside = True
        elif inside and line == ":::":
            inside = False
        elif inside and not re.fullmatch(r":[\w-]+:.*", line):
            lines.append(f"> {line}".rstrip())
        elif not inside:
            lines.append(line)
    return "\n".join(lines)


def _quickstart_zip(
    page: Path, data: Path, target: Path, site: str | None = None
) -> None:
    """Pack the Quickstart page as a notebook with its data files.

    The page stays the one source: the notebook is made from it at each
    build, without the cells the page hides.
    """
    import jupytext
    import nbformat

    notebook = jupytext.read(page, fmt="md:myst")
    cells = []
    for cell in notebook.cells:
        if "remove-cell" in cell.metadata.get("tags", []):
            continue
        if cell.cell_type == "markdown":
            cell.source = _plain_markdown(cell.source, site)
            if not cell.source:
                continue
        cell.id = f"cell-{len(cells)}"  # not random: same page, same bytes
        cells.append(cell)
    notebook.cells = cells
    notebook.metadata.pop("jupytext", None)
    notebook.metadata.pop("file_format", None)
    files = {"quickstart.ipynb": nbformat.writes(notebook).encode()}
    files |= {p.name: p.read_bytes() for p in sorted(data.iterdir())}
    _write_zip(files, target)


def _fiji_zip(macros: Path, target: Path) -> None:
    """Pack the Fiji macros in a folder ``agglpy/`` (for plugins/)."""
    files = {
        f"agglpy/{p.name}": p.read_bytes()
        for p in sorted(macros.glob("*.ijm"))
    }
    _write_zip(files, target)


def _write_zip(files: dict[str, bytes], target: Path) -> None:
    """Write `files` as a zip, only when its content changed.

    sphinx-autobuild rebuilds on every file written under docs/.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            # a fixed date: the same files give the same bytes
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    if not target.is_file() or target.read_bytes() != buffer.getvalue():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(buffer.getvalue())


# Run first in every page kernel: progress bars stay off, so a page
# shows what the code gives, not a bar (a widget where ipywidgets is
# installed, stderr text elsewhere); readers running it still see them.
_QUIET_BARS = """\
import tqdm.auto, tqdm.std
class _QuietBar(tqdm.std.tqdm):
    def __init__(self, *args, **kwargs):
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)
tqdm.auto.tqdm = _QuietBar
"""


def _page_kernels() -> None:
    """Set up the page kernels: inline figures, no progress bars.

    A figure made without pyplot (``Figure()``) shows as a picture only
    after ``%matplotlib inline``, as in a Jupyter session; the kernels
    read this setting from their IPython folder. No tight bounding box:
    an agglpy figure keeps its size in px, as in a notebook.

    The pages work in temporary folders (``tempfile.mkdtemp()``); the
    kernels make them in one folder, emptied at every build.
    """
    temp = Path(tempfile.gettempdir())
    pages = temp / "agglpy-docs-pages"
    shutil.rmtree(pages, ignore_errors=True)
    pages.mkdir()
    # tempfile reads TMPDIR first on every OS; the kernels inherit it
    os.environ["TMPDIR"] = str(pages)
    ipython_dir = temp / "agglpy-docs-ipython"
    config = ipython_dir / "profile_default" / "ipython_kernel_config.py"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        'c.InteractiveShellApp.matplotlib = "inline"\n'
        'c.InlineBackend.print_figure_kwargs = {"bbox_inches": None}\n'
        f"c.InteractiveShellApp.exec_lines = [{_QUIET_BARS!r}]\n"
    )
    os.environ["IPYTHONDIR"] = str(ipython_dir)


_DOCS = Path(__file__).parent
_copy_recipes(_DOCS.parent / "examples", _DOCS / "user-guide/how-to/recipes")
_page_kernels()


def _skip_matplotlib(
    app: object, what: str, name: str, obj: object, skip: bool, options: object
) -> bool | None:
    """Leave out the ``set`` method matplotlib makes on a Figure subclass.

    matplotlib gives every Artist subclass its own ``set`` method;
    `Gallery` is a Figure, and that docstring uses matplotlib's own
    Sphinx roles.
    """
    module = getattr(obj, "__module__", None) or ""
    made = name == "set" and module.startswith("matplotlib")
    return True if made else None


# The code colours per mode: keywords copper; strings, numbers and
# built-ins in Okabe-Ito green, blue and purple; comments muted; names
# in the ink.
_CODE_COLOURS = {
    "light": {
        "keyword": "#894903",
        "string": "#0A6C4E",
        "number": "#06639A",
        "builtin": "#914470",
        "comment": "#6D6A64",
        "name": "#36342E",
        "text": "#282520",
        "panel": "#F3F0EC",
    },
    "dark": {
        "keyword": "#FEA45B",
        "string": "#52CEA0",
        "number": "#70C0FF",
        "builtin": "#F59ECD",
        "comment": "#93908A",
        "name": "#F3F0EC",
        "text": "#E6E2DB",
        "panel": "#282520",
    },
}


def _code_style(mode: str) -> type:
    """Return the Pygments style of the code blocks in `mode`."""
    # imported here: Sphinx brings Pygments, the tests' lowest
    # versions (pytest 8.3) do not, and the other helpers need none
    from pygments.style import Style
    from pygments.token import (
        Comment,
        Keyword,
        Name,
        Number,
        Operator,
        String,
        Token,
    )

    c = _CODE_COLOURS[mode]
    styles = {
        Token: c["text"],
        Keyword: c["keyword"],
        Keyword.Namespace: c["keyword"],
        Keyword.Constant: c["builtin"],
        Operator.Word: c["keyword"],
        Name.Decorator: c["keyword"],
        Name.Builtin: c["builtin"],
        Name.Builtin.Pseudo: c["builtin"],
        Name.Function: f"bold {c['name']}",
        Name.Class: f"bold {c['name']}",
        String: c["string"],
        String.Doc: f"italic {c['comment']}",
        Number: c["number"],
        Comment: f"italic {c['comment']}",
    }
    attributes = {"styles": styles, "background_color": c["panel"]}
    return type(f"Agglpy{mode.title()}", (Style,), attributes)


def _write_code_colours(app: Any, exception: Exception | None) -> None:
    """Write the code colours over the theme's ``pygments.css``.

    The theme writes that file for both modes at the end of the build,
    but takes only styles Pygments knows by name; this runs after it.
    """
    if exception is not None:
        return
    from pygments.formatters import HtmlFormatter

    css = [
        HtmlFormatter(style=_code_style(mode)).get_style_defs(
            f'html[data-theme="{mode}"] .highlight'
        )
        for mode in _CODE_COLOURS
    ]
    target = Path(app.outdir) / "_static" / "pygments.css"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(css) + "\n", encoding="utf-8")


def setup(app: Any) -> None:
    """Make the downloads before Sphinx reads the pages."""
    app.connect("autodoc-skip-member", _skip_matplotlib)
    # after the theme's own pygments.css (priority 500)
    app.connect("build-finished", _write_code_colours, priority=900)
    _quickstart_zip(
        _DOCS / "getting-started/quickstart.md",
        _DOCS / "_data/quickstart",
        _DOCS / "_generated/agglpy-quickstart.zip",
        # Read the Docs: this version's address, so the notebook's
        # links open the pages of the docs it came from
        os.environ.get("READTHEDOCS_CANONICAL_URL"),
    )
    _fiji_zip(
        _DOCS.parent / "fiji", _DOCS / "_generated/agglpy-fiji-macros.zip"
    )
    # The example images of the how-to pages, made from the test images
    sys.path.insert(0, str(_DOCS / "_data"))
    import make_landing
    import make_my_analysis

    make_my_analysis.write()
    # the landing page's pictures, from the downloads just written
    make_landing.write()
