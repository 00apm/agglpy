"""The Acknowledgements page lists every package agglpy installs."""

import re
import tomllib

from support.paths import DOCS_DIR, TESTS_DIR

# the package name at the start of a requirement: "numpy >= 1.24.4, < 3"
NAME = re.compile(r"[A-Za-z0-9._-]+")


def test_page_lists_every_installed_package() -> None:
    pyproject = tomllib.loads(
        (TESTS_DIR.parent / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]
    requirements = [
        *pyproject["dependencies"],
        *pyproject["optional-dependencies"]["notebook"],
    ]
    page = (DOCS_DIR / "dev" / "acknowledgements.md").read_text(
        encoding="utf-8"
    )
    names = [NAME.match(r)[0] for r in requirements]
    assert [n for n in names if n.lower() not in page.lower()] == []
