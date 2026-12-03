"""The helpers in docs/conf.py."""

import os
import runpy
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
    (examples / "a.py").write_text("# %%\nx = 1\n")
    conf["_copy_recipes"](examples, target)
    copy = target / "a.py"
    # sphinx-autobuild rebuilds when a file under docs/ changes, so an
    # unchanged recipe must not be written again
    os.utime(copy, (1, 1))
    conf["_copy_recipes"](examples, target)
    assert copy.stat().st_mtime == 1
    (examples / "a.py").write_text("# %%\nx = 2\n")
    conf["_copy_recipes"](examples, target)
    assert copy.read_text() == "# %%\nx = 2\n"
