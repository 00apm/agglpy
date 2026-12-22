"""The helpers in docs/conf.py and the site's stylesheet."""

import json
import os
import re
import runpy
import tempfile
import types
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import tqdm.auto

from support.paths import DOCS_DIR


@pytest.fixture
def conf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    # conf.py sets IPYTHONDIR and TMPDIR: monkeypatch puts the old
    # values back, and the folders conf.py makes go to tmp_path
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path / "ipython"))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return runpy.run_path(str(DOCS_DIR / "conf.py"))


def test_recipe_copy_rewritten_only_when_changed(
    conf: dict, tmp_path: Path
) -> None:
    examples, target = tmp_path / "examples", tmp_path / "recipes"
    examples.mkdir()
    target.mkdir()
    recipe = examples / "a.py"
    recipe.write_text("# %%\nx = 1\n")
    conf["_copy_recipes"](examples, target)
    copy = target / "a.py"
    # sphinx-autobuild rebuilds when a file under docs/ changes, so an
    # unchanged recipe must not be written again
    os.utime(copy, (1, 1))
    os.utime(recipe, (2, 2))
    conf["_copy_recipes"](examples, target)
    assert copy.stat().st_mtime == 1
    # an edit of the same size within one tick of the file clock is
    # still a change
    recipe.write_text("# %%\nx = 2\n")
    os.utime(recipe, (2, 2))
    conf["_copy_recipes"](examples, target)
    assert copy.read_text() == "# %%\nx = 2\n"


def test_notebook_markdown_has_no_myst_markup(conf: dict) -> None:
    source = (
        "Intro, {term}`agglomerate`.\n"
        "\n"
        "To run it,\n{download}`get it <a.zip>`, unzip it.\n"
        "\n"
        "See {doc}`Detecting </how-to/detecting>`.\n"
        "\n"
        "Or {doc}`/user-guide/how-to/correcting`."
    )
    site = "https://agglpy.readthedocs.io/en/latest/"
    assert conf["_plain_markdown"](source, site) == (
        "Intro, agglomerate.\n"
        "\n"
        "See [Detecting](https://agglpy.readthedocs.io/en/latest/"
        "how-to/detecting.html).\n"
        "\n"
        # a link without a title: the page's own title, as in the HTML
        "Or [Correcting the particles](https://agglpy.readthedocs.io/en/"
        "latest/user-guide/how-to/correcting.html)."
    )
    # no address known (a local build): the link's text
    assert conf["_plain_markdown"](source, None).endswith(
        "See Detecting.\n\nOr Correcting the particles."
    )
    # Jupyter shows a callout's ::: fence as text: it becomes a quote
    callouts = (
        ":::{dropdown} Why\n:open:\nBecause.\n\nAlso.\n:::\n"
        "\n"
        ":::{seealso}\nThe glossary.\n:::"
    )
    assert conf["_plain_markdown"](callouts, None) == (
        "> **Why**\n> Because.\n>\n> Also.\n\n> **See also**\n> The glossary."
    )


PAGE = """\
---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Page

{download}`get it <a.zip>`

```{code-cell} python
:tags: [remove-cell]

hidden = 1
```

```{code-cell} python
shown = 2
```
"""


def test_quickstart_zip_holds_the_page_as_notebook_and_data(
    conf: dict, tmp_path: Path
) -> None:
    pytest.importorskip("jupytext")
    page, data = tmp_path / "page.md", tmp_path / "data"
    page.write_text(PAGE)
    data.mkdir()
    (data / "image.tif").write_bytes(b"tif")
    target = tmp_path / "out" / "page.zip"
    conf["_quickstart_zip"](page, data, target)
    with zipfile.ZipFile(target) as archive:
        assert archive.namelist() == ["quickstart.ipynb", "image.tif"]
        notebook = json.loads(archive.read("quickstart.ipynb"))
    sources = ["".join(c["source"]) for c in notebook["cells"]]
    # the hidden cell and the download paragraph are page-only
    assert sources == ["# Page", "shown = 2"]
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    assert "jupytext" not in notebook["metadata"]
    # same content, same bytes: sphinx-autobuild sees no change
    os.utime(target, (1, 1))
    conf["_quickstart_zip"](page, data, target)
    assert target.stat().st_mtime == 1


class _KernelConfig:
    """Stands in for IPython's ``c``: ``c.Section.option = value``."""

    def __getattr__(self, name: str) -> types.SimpleNamespace:
        section = types.SimpleNamespace()
        setattr(self, name, section)
        return section


def test_page_kernels_show_figures_at_their_size_and_no_bars(
    conf: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    ipython_dir = Path(os.environ["IPYTHONDIR"])
    config = ipython_dir / "profile_default" / "ipython_kernel_config.py"
    c = _KernelConfig()
    exec(config.read_text(), {"c": c})
    assert c.InteractiveShellApp.matplotlib == "inline"
    # the inline printer's default tight box would crop or pad an agglpy
    # figure, so a page would not show it at its size in px
    assert c.InlineBackend.print_figure_kwargs == {"bbox_inches": None}
    # agglpy asks for a bar (disable=False); a page shows none
    monkeypatch.setattr(tqdm.auto, "tqdm", tqdm.auto.tqdm)  # put back after
    (startup,) = c.InteractiveShellApp.exec_lines
    exec(startup, {})
    assert tqdm.auto.tqdm(total=1, disable=False).disable


def test_page_kernels_work_in_one_emptied_folder(
    conf: dict, tmp_path: Path
) -> None:
    # the fixture ran conf.py once; a second build empties the folder
    pages = Path(os.environ["TMPDIR"])
    assert pages == tmp_path / "agglpy-docs-pages"
    (pages / "tmp_left_by_a_page").mkdir()
    runpy.run_path(str(DOCS_DIR / "conf.py"))
    assert list(pages.iterdir()) == []


STYLESHEET = DOCS_DIR / "_static/css/agglpy.css"


def test_stylesheet_urls_point_at_files() -> None:
    # a wrong path falls back to a system font without any error
    urls = re.findall(
        r"url\(['\"]?([^'\")]+)", STYLESHEET.read_text(encoding="utf-8")
    )
    assert len(urls) >= 6
    for url in urls:
        assert (STYLESHEET.parent / url).resolve().is_file(), url


def test_fonts_ship_with_their_licence() -> None:
    licence = DOCS_DIR / "_static/fonts/OFL.txt"
    text = licence.read_text(encoding="utf-8").upper()
    assert "SIL OPEN FONT LICENSE" in text


def test_stylesheet_sets_the_same_variables_in_both_modes() -> None:
    # set in one mode only, a variable leaves the theme's in the other
    css = STYLESHEET.read_text(encoding="utf-8")
    names = {}
    for mode in ("light", "dark"):
        block = re.search(
            rf'html\[data-theme="{mode}"\] \{{(.*?)\}}', css, re.S
        )
        assert block, mode
        names[mode] = set(re.findall(r"(--[\w-]+)\s*:", block.group(1)))
    assert names["light"] == names["dark"]
    assert {"--pst-color-link", "--pst-color-accent"} <= names["light"]


def test_code_colours_replace_the_theme_stylesheet(
    conf: dict, tmp_path: Path
) -> None:
    # Sphinx brings Pygments; the lowest versions' job has no Sphinx
    pytest.importorskip("pygments")
    app = types.SimpleNamespace(outdir=str(tmp_path))
    conf["_write_code_colours"](app, None)
    css = (tmp_path / "_static/pygments.css").read_text(encoding="utf-8")
    css = css.lower()
    light = 'html[data-theme="light"] .highlight'
    dark = 'html[data-theme="dark"] .highlight'
    assert f"{light} .k {{ color: #894903" in css
    assert f"{dark} .k {{ color: #fea45b" in css
    # comments in the muted colour, italic
    assert f"{light} .c {{ color: #6d6a64; font-style: italic" in css
    assert f"{dark} .c {{ color: #93908a; font-style: italic" in css


def test_code_colours_not_written_after_a_failed_build(
    conf: dict, tmp_path: Path
) -> None:
    app = types.SimpleNamespace(outdir=str(tmp_path))
    conf["_write_code_colours"](app, RuntimeError())
    assert not (tmp_path / "_static").exists()


@pytest.fixture(scope="module")
def landing(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    # make_landing reads the collection download that the docs build
    # makes; here make_my_analysis writes it into a temporary folder
    generated = tmp_path_factory.mktemp("generated")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(DOCS_DIR / "_data"))
        import make_landing
        import make_my_analysis

        for name in ("IMAGES", "ZIP", "COLLECTION_ZIP", "CORRECTION"):
            path = getattr(make_my_analysis, name)
            patch.setattr(make_my_analysis, name, generated / path.name)
        make_my_analysis.write()
        yield make_landing


def test_landing_pictures_written_only_when_changed(
    landing: Any, tmp_path: Path
) -> None:
    landing.write(tmp_path)
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["distribution.png", "drawing.png", "gallery.png"]
    # sphinx-autobuild rebuilds when a file under docs/ changes
    stamps = {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    landing.write(tmp_path)
    assert {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == stamps


def test_landing_gallery_takes_the_chosen_agglomerates(
    landing: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    res = landing.corrected_results()
    rows = landing.gallery_rows(res)
    pairs = list(zip(rows["image"], rows["agglomerate_id"], strict=True))
    assert pairs == landing.GALLERY
    assert not rows["touches_edge"].any()


def test_structure_pictures_use_the_library_segment_colours() -> None:
    # the page's pictures and res.draw(color_by="segment_type") agree
    from agglpy.draw import _SEGMENT_COLORS

    script = (
        DOCS_DIR
        / "user-guide/explanation/agglomerate-structure/make_pictures.py"
    )
    assert runpy.run_path(str(script))["COLORS"] == _SEGMENT_COLORS
