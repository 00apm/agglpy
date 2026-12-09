"""Reference pages list what the code has."""

import dataclasses
import re
import typing

from agglpy import _yaml
from agglpy.app._config import merge, template, to_params
from agglpy.app._status import (
    STATUS_COLUMNS,
    CorrectionBase,
    CorrectionState,
    DetectionState,
    ImageFileState,
    ParticleSet,
)
from agglpy.params import (
    ClaheParams,
    HCTRange,
    PreprocessParams,
    RegionParams,
    RollingBallParams,
)

from support.paths import DOCS_DIR

AGGLPY_YML = DOCS_DIR / "reference" / "agglpy-yml.md"
COLLECTION_STATUS = DOCS_DIR / "reference" / "collection-status.md"
# a key in the first column of a table: | `d_min` |
TABLE_KEY = re.compile(r"^\| `(\w+)` \|", re.MULTILINE)
# a label with spaces in the first column: | `params not set` |
STATUS_LABEL = re.compile(r"^\| `([\w ]+)` \|", re.MULTILINE)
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
