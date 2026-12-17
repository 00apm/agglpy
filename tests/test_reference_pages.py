"""Reference pages list what the code has."""

import dataclasses
import re
import typing
from pathlib import Path

from agglpy import Collection, Results, _yaml, metric_names
from agglpy.app._config import merge, template, to_params
from agglpy.app._results import _IMAGES_UNITS
from agglpy.app._status import (
    STATUS_COLUMNS,
    CorrectionBase,
    CorrectionState,
    DetectionState,
    ImageFileState,
    ParticleSet,
)
from agglpy.core import SEGMENT_TYPES
from agglpy.core._properties import _GEOMETRY, DIMENSIONS
from agglpy.params import (
    ClaheParams,
    HCTRange,
    PreprocessParams,
    RegionParams,
    RollingBallParams,
)

from support.collection import DISCS, HCT, write_disc_image
from support.paths import DOCS_DIR

AGGLPY_YML = DOCS_DIR / "reference" / "agglpy-yml.md"
COLLECTION_STATUS = DOCS_DIR / "reference" / "collection-status.md"
RESULT_TABLES = DOCS_DIR / "reference" / "result-tables.md"
SUMMARY_STATISTICS = DOCS_DIR / "reference" / "summary-statistics.md"
# a key in the first column of a table: | `d_min` |
TABLE_KEY = re.compile(r"^\| `(\w+)` \|", re.MULTILINE)
# a label with spaces in the first column: | `params not set` |
STATUS_LABEL = re.compile(r"^\| `([\w ]+)` \|", re.MULTILINE)
# a column and its unit: | `D` | m |
COLUMN_UNIT = re.compile(r"^\| `(\w+)` \| ([^|]+?) \|", re.MULTILINE)
# a family heading: ## `counts`
FAMILY_HEADING = re.compile(r"^## `(\w+)`$", re.MULTILINE)
YAML_BLOCK = re.compile(r"```yaml\n(.*?)```", re.DOTALL)


def test_agglpy_yml_lists_every_setting() -> None:
    text = AGGLPY_YML.read_text(encoding="utf-8")
    classes = [
        RegionParams,
        PreprocessParams,
        RollingBallParams,
        ClaheParams,
        HCTRange,
    ]
    fields = sorted(f.name for c in classes for f in dataclasses.fields(c))
    # from "## region" on: the layers table before it repeats some keys
    settings = text.split("\n## region\n")[1]
    assert sorted(TABLE_KEY.findall(settings)) == fields


def test_agglpy_yml_new_file_is_the_template() -> None:
    new_file, _, _ = YAML_BLOCK.findall(AGGLPY_YML.read_text(encoding="utf-8"))
    assert new_file == template()


def test_agglpy_yml_example_reads() -> None:
    _, block, _ = YAML_BLOCK.findall(AGGLPY_YML.read_text(encoding="utf-8"))
    data = _yaml.loads(block, "agglpy-yml.md", comments=False)
    for name, entry in data["images"].items():
        assert isinstance(name, str)
        params, problems = to_params(merge(data["defaults"], entry))
        assert problems == []
        assert params is not None


def test_agglpy_yml_image_range_takes_agglpy_defaults() -> None:
    # the values the page's layers table gives for sample-B_01
    *_, block = YAML_BLOCK.findall(AGGLPY_YML.read_text(encoding="utf-8"))
    data = _yaml.loads(block, "agglpy-yml.md", comments=False)
    entry = data["images"]["sample-B_01"]
    params, _ = to_params(merge(data["defaults"], entry))
    assert params is not None
    assert params.hct is not None
    assert params.hct.ranges == (
        HCTRange(
            d_min=3,
            d_max=60,
            min_dist_ratio=0.4,
            canny_threshold=200,
            accumulator_threshold=15,
        ),
    )


def test_collection_status_lists_every_label() -> None:
    text = COLLECTION_STATUS.read_text(encoding="utf-8")
    columns = {
        "image_file_state": set(typing.get_args(ImageFileState)),
        # pixel_size_source: the sheet's file name, "image file", "none"
        "particle_set": {*typing.get_args(ParticleSet), "none"},
        "detection_state": set(typing.get_args(DetectionState)),
        "correction_state": set(typing.get_args(CorrectionState)),
        "correction_base": set(typing.get_args(CorrectionBase)),
    }
    for column, labels in columns.items():
        # the column's section: from its heading to the next one
        section = text.split(f"## `{column}`\n")[1].split("\n## ")[0]
        rows = set(STATUS_LABEL.findall(section))
        # the empty label is written "(empty)"
        rows |= {""} if "| (empty) |" in section else set()
        assert rows == labels, column


def test_collection_status_lists_every_column() -> None:
    text = COLLECTION_STATUS.read_text(encoding="utf-8")
    table = text.split("## The columns\n")[1].split("\n## ")[0]
    assert tuple(TABLE_KEY.findall(table)) == STATUS_COLUMNS


def _results(folder: Path) -> Results:
    """The results of one image with two discs, made by analyze()."""
    write_disc_image(folder / "images" / "disc.tif", DISCS["D7-017"])
    col = Collection.create(folder / "col", images=folder / "images")
    col.set_params(hct=HCT)
    sheet = col.read_sheet()
    sheet["pixel_size_nm"] = [2.5]
    col.write_sheet(sheet)
    col.detect(progress=False)
    return col.analyze(progress=False)


def _section(text: str, heading: str) -> str:
    """The text from a heading to the next heading of the same level."""
    level = heading.split(" ")[0]
    return text.split(f"\n{heading}\n")[1].split(f"\n{level} ")[0]


def test_result_tables_lists_every_column(tmp_path: Path) -> None:
    text = RESULT_TABLES.read_text(encoding="utf-8")
    res = _results(tmp_path)
    structure = _section(text, "## Added by `with_structure()`")
    with_structure = res.with_structure()
    for name in ("images", "particles", "agglomerates", "contacts"):
        # the collection has no columns of its own in images.xlsx
        columns = list(getattr(res, name).columns)
        section = _section(text, f"## `{name}`")
        assert TABLE_KEY.findall(section) == columns
    for name in ("particles", "agglomerates"):
        before = getattr(res, name).columns
        added = getattr(with_structure, name).columns.difference(
            before, sort=False
        )
        section = _section(structure, f"### `{name}`")
        # the labels of segment_type follow the particle columns
        columns_part = section.split("(segment-type-labels)=")[0]
        assert TABLE_KEY.findall(columns_part) == list(added)


def test_result_tables_lists_every_segment_type() -> None:
    text = RESULT_TABLES.read_text(encoding="utf-8")
    labels = text.split("(segment-type-labels)=")[1].split("\n### ")[0]
    assert tuple(STATUS_LABEL.findall(labels)) == SEGMENT_TYPES


def test_result_tables_units_follow_the_dimensions() -> None:
    text = RESULT_TABLES.read_text(encoding="utf-8")
    units = {0: "—", 1: "m", 2: "m²", 3: "m³"}
    rows = COLUMN_UNIT.findall(text)
    powers = {**_GEOMETRY, **DIMENSIONS}
    checked = [(c, u) for c, u in rows if c in powers]
    assert checked
    for column, unit in checked:
        assert unit == units[powers[column]], column
    for column, unit in _IMAGES_UNITS.items():
        assert (column, unit) in rows, column


def test_summary_statistics_lists_every_statistic() -> None:
    text = SUMMARY_STATISTICS.read_text(encoding="utf-8")
    names = metric_names()
    families = list(names["family"].unique())
    assert FAMILY_HEADING.findall(text) == families
    for family in families:
        rows = names[names["family"] == family]
        expected = [(n, u or "—") for n, u in zip(rows["name"], rows["unit"])]
        section = _section(text, f"## `{family}`")
        assert COLUMN_UNIT.findall(section) == expected, family
