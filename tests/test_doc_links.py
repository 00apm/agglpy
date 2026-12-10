"""Docstrings point at docs pages that exist."""

import re
from pathlib import Path

from support.paths import DOCS_DIR, SRC_DIR

# a docs file named by its path, the form used before the docs site
OLD_PAGE = re.compile(r"docs/[\w/.-]+\.md")
# a link to a docs page: :doc:`/user-guide/how-to/results/index`
DOC_LINK = re.compile(r":doc:`(/[^`<>]+)`")


def _sources() -> list[Path]:
    return sorted(SRC_DIR.rglob("*.py"))


def test_source_names_no_docs_file() -> None:
    # the docstring standard too: its examples are copied into
    # docstrings
    standard = DOCS_DIR / "dev" / "docstrings.md"
    hits = [
        f"{path.name}:{number}"
        for path in [*_sources(), standard]
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1
        )
        if OLD_PAGE.search(line)
    ]
    assert hits == []


def test_every_doc_link_has_a_page() -> None:
    targets = {
        target
        for path in _sources()
        for target in DOC_LINK.findall(path.read_text(encoding="utf-8"))
    }
    missing = sorted(
        t for t in targets if not (DOCS_DIR / f"{t[1:]}.md").is_file()
    )
    assert missing == []
