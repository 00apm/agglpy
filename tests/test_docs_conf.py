"""The helpers in docs/conf.py."""

import os
import runpy
import types
from pathlib import Path

import pytest

from support.paths import DOCS_DIR


@pytest.fixture
def conf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    # conf.py sets IPYTHONDIR; monkeypatch puts the old value back
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path / "ipython"))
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


class _KernelConfig:
    """Stands in for IPython's ``c``: ``c.Section.option = value``."""

    def __getattr__(self, name: str) -> types.SimpleNamespace:
        section = types.SimpleNamespace()
        setattr(self, name, section)
        return section


def test_page_kernels_show_figures_at_their_size(conf: dict) -> None:
    ipython_dir = Path(os.environ["IPYTHONDIR"])
    config = ipython_dir / "profile_default" / "ipython_kernel_config.py"
    c = _KernelConfig()
    exec(config.read_text(), {"c": c})
    assert c.InteractiveShellApp.matplotlib == "inline"
    # the inline printer's default tight box would crop or pad an agglpy
    # figure, so a page would not show it at its size in px
    assert c.InlineBackend.print_figure_kwargs == {"bbox_inches": None}
