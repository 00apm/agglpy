"""Collection: create, open, add images, params, the sheet."""

import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import openpyxl
import pytest

import agglpy
import agglpy.app
import agglpy.core
from agglpy.app import Collection
from agglpy.app import _collection as collection_module
from agglpy.app._config import NEUTRAL, template
from agglpy.app._sources import find_images, resolve_stored
from agglpy.errors import (
    OutputExistsError,
    OutputLockedError,
    ParamsError,
    SheetError,
    TableError,
)
from agglpy.params import PreprocessParams

from support.sheets import write_xlsx

H = ["image", "file", "include", "pixel_size_nm", "note"]


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    (raw / "sub").mkdir(parents=True)
    for name in ("D7-017.tif", "D7-019.TIF", "D7-021.png", "notes.txt"):
        (raw / name).write_bytes(name.encode())
    (raw / "sub" / "D7-017_HCT.jpg").touch()
    return raw


@pytest.fixture
def col(tmp_path: Path, raw: Path) -> Collection:
    return Collection.create(tmp_path / "col", images=raw)


def yml(col: Collection) -> Path:
    return col.folder / "agglpy.yml"


def test_create_writes_sheet_yml_and_work_folder(
    tmp_path: Path, col: Collection
) -> None:
    folder = tmp_path / "col"
    assert sorted(p.name for p in folder.iterdir()) == [
        "agglpy",
        "agglpy.yml",
        "images.xlsx",
    ]
    assert list((folder / "agglpy").iterdir()) == []
    t = col.read_sheet()
    assert list(t.columns) == H
    assert t["image"].tolist() == ["D7-017", "D7-019", "D7-021"]
    assert t["file"].tolist()[0] == "../raw/D7-017.tif"
    assert t["include"].tolist() == [True, True, True]
    assert t["pixel_size_nm"].isna().all()
    assert yml(col).read_text(encoding="utf-8") == template()


def test_create_then_open_gives_neutral_params(col: Collection) -> None:
    opened = Collection.open(col.folder)
    assert opened.params() == NEUTRAL
    assert opened.params("D7-019") == NEUTRAL


def test_create_csv(tmp_path: Path, raw: Path) -> None:
    col = Collection.create(tmp_path / "col", images=raw, sheet_format="csv")
    assert (col.folder / "images.csv").exists()
    assert not (col.folder / "images.xlsx").exists()
    assert col.sheet_path.name == "images.csv"
    t = col.read_sheet()
    assert t["image"].tolist() == ["D7-017", "D7-019", "D7-021"]
    assert t["include"].tolist() == ["true", "true", "true"]


def test_create_bad_sheet_format(tmp_path: Path, raw: Path) -> None:
    with pytest.raises(ParamsError, match="sheet_format"):
        Collection.create(tmp_path / "col", images=raw, sheet_format="ods")  # type: ignore[arg-type]
    assert not (tmp_path / "col").exists()


@pytest.mark.parametrize("name", ["images.xlsx", "images.csv", "agglpy.yml"])
def test_create_refuses_existing_files(
    tmp_path: Path, raw: Path, name: str
) -> None:
    folder = tmp_path / "col"
    folder.mkdir()
    (folder / name).write_text("x", encoding="utf-8")
    with pytest.raises(OutputExistsError, match=name):
        Collection.create(folder, images=raw)
    assert [p.name for p in folder.iterdir()] == [name]
    assert (folder / name).read_text(encoding="utf-8") == "x"


def test_create_empty_collection(tmp_path: Path) -> None:
    col = Collection.create(tmp_path / "a" / "col", images=[])
    assert list(col.read_sheet().columns) == H
    assert len(col.read_sheet()) == 0
    assert Collection.open(tmp_path / "a" / "col").params() == NEUTRAL


def test_create_and_add_images_list_the_folder_by_default(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "analysis"
    (folder / "S2").mkdir(parents=True)
    for name in ("S1_01.tif", "S1_02.png", "S2/S2_01.tif"):
        (folder / name).touch()
    col = Collection.create(folder)
    t = col.read_sheet()
    assert t["image"].tolist() == ["S1_01", "S1_02"]
    assert t["file"].tolist() == ["S1_01.tif", "S1_02.png"]
    (folder / "S1_03.tif").touch()
    assert col.add_images() == ["S1_03"]
    assert col.add_images(
        pattern="**/*.tif", columns_from_path=r"(?P<series>S\d)"
    ) == ["S2_01"]
    assert col.read_sheet()["series"].tolist() == [None, None, None, "S2"]


def test_create_without_images_needs_the_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"images=\[\]"):
        Collection.create(tmp_path / "missing")
    assert not (tmp_path / "missing").exists()


def test_create_with_rule(tmp_path: Path, raw: Path) -> None:
    col = Collection.create(
        tmp_path / "col", images=raw, columns_from_path=r"(?P<series>D\d+)-\d+"
    )
    t = col.read_sheet()
    assert list(t.columns) == [*H, "series"]
    assert t["series"].tolist() == ["D7", "D7", "D7"]


def test_rule_numeric_values_are_numbers_in_xlsx(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("D7-17.tif", "D7-19.tif"):
        (raw / name).touch()
    col = Collection.create(
        tmp_path / "col", images=raw, columns_from_path=r"D\d+-(?P<n>\d+)"
    )
    assert col.read_sheet()["n"].tolist() == [17, 19]
    (raw / "D7-017.tif").touch()
    col.add_images(raw / "D7-017.tif")
    assert col.read_sheet()["n"].tolist() == [17, 19, None]
    col.add_images(raw / "D7-017.tif", columns_from_path=r"D\d+-(?P<m>\d+)")
    other = Collection.create(
        tmp_path / "col2",
        images=raw / "D7-017.tif",
        columns_from_path=r"D\d+-(?P<n>\d+)",
    )
    assert other.read_sheet()["n"].tolist() == ["017"]


def test_rule_values_are_text_in_csv(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "D7-17.tif").touch()
    col = Collection.create(
        tmp_path / "col",
        images=raw,
        columns_from_path=r"D\d+-(?P<n>\d+)",
        sheet_format="csv",
    )
    assert col.read_sheet()["n"].tolist() == ["17"]


def test_create_name_clash_writes_nothing(tmp_path: Path, raw: Path) -> None:
    raw2 = tmp_path / "raw2"
    raw2.mkdir()
    (raw2 / "d7-017.png").touch()
    with pytest.raises(
        SheetError, match="both give the image name 'D7-017'"
    ) as e:
        Collection.create(tmp_path / "col", images=[raw, raw2])
    message = str(e.value)
    assert "../raw/D7-017.tif and ../raw2/d7-017.png" in message
    assert "'D7-017'" in message
    assert "(?P<image>" in message and "pattern=" in message
    assert not (tmp_path / "col" / "images.xlsx").exists()
    assert not (tmp_path / "col" / "agglpy.yml").exists()


def test_create_bad_name_writes_nothing(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "CON.tif").touch()
    with pytest.raises(SheetError, match="device name"):
        Collection.create(tmp_path / "col", images=raw)
    assert not (tmp_path / "col" / "images.xlsx").exists()


def _fail(path: Path, write: object) -> None:
    raise OSError("disk full")


def test_create_rolls_back_when_yml_write_fails(
    tmp_path: Path, raw: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # replace_file in _collection writes only agglpy.yml; the sheet is
    # written before it
    monkeypatch.setattr(collection_module, "replace_file", _fail)
    with pytest.raises(OSError, match="disk full"):
        Collection.create(tmp_path / "col", images=raw)
    assert not (tmp_path / "col").exists()
    monkeypatch.undo()
    Collection.create(tmp_path / "col", images=raw)


def test_create_rollback_keeps_what_was_there(
    tmp_path: Path, raw: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "col"
    folder.mkdir()
    (folder / "notes.txt").write_text("mine")
    monkeypatch.setattr(collection_module, "replace_file", _fail)
    with pytest.raises(OSError, match="disk full"):
        Collection.create(folder, images=raw)
    assert sorted(p.name for p in folder.iterdir()) == ["notes.txt"]


def test_create_rolls_back_when_work_folder_fails(
    tmp_path: Path, raw: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = collection_module.new_sheet

    # a file named agglpy makes the later mkdir of agglpy/ fail
    def new_sheet(path: Path, *args: object) -> None:
        real(path, *args)
        (path.parent / "agglpy").write_text("in the way")

    monkeypatch.setattr(collection_module, "new_sheet", new_sheet)
    with pytest.raises(FileExistsError, match=r"col[\\/]+agglpy"):
        Collection.create(tmp_path / "col", images=raw)
    assert sorted(p.name for p in (tmp_path / "col").iterdir()) == ["agglpy"]


def test_source_images_untouched(tmp_path: Path, raw: Path) -> None:
    def state() -> dict[str, tuple[bytes, int]]:
        return {
            str(p): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(raw.rglob("*"))
            if p.is_file()
        }

    before = state()
    col = Collection.create(tmp_path / "col", images=raw)
    col.add_images(raw, pattern="**/*")
    col.set_params(image="D7-019", preprocess={"median_blur": 3})
    assert state() == before


def test_add_images_skips_known_and_appends(
    tmp_path: Path, raw: Path, col: Collection
) -> None:
    new = tmp_path / "new"
    new.mkdir()
    (new / "D7-030.tif").touch()
    assert col.add_images([raw, new]) == ["D7-030"]
    t = col.read_sheet()
    assert t["image"].tolist() == ["D7-017", "D7-019", "D7-021", "D7-030"]
    assert t["file"].tolist()[3] == "../new/D7-030.tif"
    assert t["include"].tolist()[3] is True
    assert col.add_images(raw) == []


def test_add_images_keeps_typed_values(
    tmp_path: Path, raw: Path, col: Collection
) -> None:
    t = col.read_sheet()
    t.loc[1, "note"] = "blurry"
    t.loc[2, "include"] = False
    col.write_sheet(t)
    (raw / "D7-022.tif").touch()
    assert col.add_images(raw) == ["D7-022"]
    t = col.read_sheet()
    assert t.loc[1, "note"] == "blurry"
    assert t.loc[2, "include"] is False


def test_add_images_new_rule_column(raw: Path, col: Collection) -> None:
    (raw / "E1-001.tif").touch()
    assert col.add_images(raw, columns_from_path=r"(?P<series>[A-Z]\d+)-") == [
        "E1-001"
    ]
    t = col.read_sheet()
    assert list(t.columns) == [*H, "series"]
    assert t["series"].tolist() == [None, None, None, "E1"]


def test_add_images_clash_with_sheet(tmp_path: Path, col: Collection) -> None:
    new = tmp_path / "new"
    new.mkdir()
    (new / "d7-017.png").touch()
    before = col.sheet_path.read_bytes()
    with pytest.raises(
        SheetError, match=r"\.\./raw/D7-017\.tif and \.\./new/d7-017\.png"
    ):
        col.add_images(new)
    assert col.sheet_path.read_bytes() == before


def test_open_reports_yml_entry_for_unknown_image(col: Collection) -> None:
    yml(col).write_text(
        template().replace("images: {}", "images:\n  D7-099: {}"),
        encoding="utf-8",
    )
    with pytest.raises(ParamsError, match="D7-099"):
        Collection.open(col.folder)


def test_open_missing_files(tmp_path: Path, col: Collection) -> None:
    with pytest.raises(FileNotFoundError, match=r"Collection\.create"):
        Collection.open(tmp_path / "nothing")
    yml(col).unlink()
    with pytest.raises(FileNotFoundError, match=r"agglpy\.yml"):
        Collection.open(col.folder)


def test_every_call_rereads_files(col: Collection) -> None:
    col.set_params(image="D7-019", preprocess={"median_blur": 3})
    assert col.params("D7-019").preprocess.median_blur == 3
    text = yml(col).read_text(encoding="utf-8")
    assert "median_blur: 3" in text
    yml(col).write_text(
        text.replace("median_blur: 3", "median_blur: 5"), encoding="utf-8"
    )
    assert col.params("D7-019").preprocess.median_blur == 5
    assert col.params("D7-017").preprocess.median_blur is None


def test_set_params_checks_before_writing(col: Collection) -> None:
    before = yml(col).read_bytes()
    with pytest.raises(ParamsError, match="D7-019"):
        col.set_params(
            image="D7-019", hct={"ranges": [{"d_min": 40, "d_max": 30}]}
        )
    assert yml(col).read_bytes() == before


def test_set_params_defaults_and_objects(col: Collection) -> None:
    col.set_params(preprocess=PreprocessParams(median_blur=3))
    assert col.params("D7-017").preprocess.median_blur == 3


def test_set_params_unknown_image(col: Collection) -> None:
    unknown = r"no image 'D7-099' in images\.xlsx"
    with pytest.raises(ParamsError, match=unknown):
        col.set_params(image="D7-099", region={"bottom_fraction": 0.1})
    with pytest.raises(ParamsError, match=unknown):
        col.params("D7-099")


def test_reset_params(col: Collection) -> None:
    col.set_params(image="D7-019", preprocess={"median_blur": 3})
    assert yml(col).read_text(encoding="utf-8") != template()
    col.reset_params("D7-019", "preprocess.median_blur")
    assert yml(col).read_text(encoding="utf-8") == template()
    col.set_params(image="D7-019", preprocess={"median_blur": 3})
    col.reset_params("D7-019")
    assert yml(col).read_text(encoding="utf-8") == template()


def test_reset_params_removes_orphan_entry(col: Collection) -> None:
    yml(col).write_text(
        template().replace("images: {}", "images:\n  D7-099: {}"),
        encoding="utf-8",
    )
    col.reset_params("D7-099")
    assert yml(col).read_text(encoding="utf-8") == template()
    with pytest.raises(ParamsError, match="no image 'D7-098'"):
        col.reset_params("D7-098")


def test_write_sheet_round_trip(col: Collection) -> None:
    t = col.read_sheet()
    t.loc[1, "note"] = "blurry"
    col.write_sheet(t)
    assert col.read_sheet().loc[1, "note"] == "blurry"


def test_write_sheet_invalid_writes_nothing(col: Collection) -> None:
    before = col.sheet_path.read_bytes()
    t = col.read_sheet()
    t.loc[0, "include"] = "maybe"
    with pytest.raises(SheetError, match="row 2, include"):
        col.write_sheet(t)
    assert col.sheet_path.read_bytes() == before


def test_write_sheet_dropping_image_with_params(col: Collection) -> None:
    col.set_params(image="D7-019", preprocess={"median_blur": 3})
    before = col.sheet_path.read_bytes()
    t = col.read_sheet()
    with pytest.raises(ParamsError, match=r"reset_params\('D7-019'\)"):
        col.write_sheet(t.drop(index=1))
    assert col.sheet_path.read_bytes() == before
    col.reset_params("D7-019")
    col.write_sheet(t.drop(index=1))
    assert col.read_sheet()["image"].tolist() == ["D7-017", "D7-021"]


def test_exclude_and_include(col: Collection) -> None:
    col.exclude(["D7-017", "D7-021"], note="blurry")
    t = col.read_sheet().set_index("image")
    assert t["include"].tolist() == [False, True, False]
    assert t["note"].tolist() == ["blurry", None, "blurry"]
    col.include("D7-021")
    t = col.read_sheet().set_index("image")
    assert t.at["D7-021", "include"] is True
    assert t.at["D7-021", "note"] == "blurry"
    col.exclude("D7-017")
    assert col.read_sheet().at[0, "note"] == "blurry"


def test_exclude_keeps_one_zero_cells(col: Collection) -> None:
    t = col.read_sheet()
    t["include"] = [1, 1, 0]
    col.write_sheet(t)
    col.exclude("D7-017")
    col.include("D7-021")
    assert col.read_sheet()["include"].tolist() == [0, 1, 1]


def test_exclude_keeps_one_zero_cells_csv(tmp_path: Path, raw: Path) -> None:
    col = Collection.create(tmp_path / "c", images=raw, sheet_format="csv")
    t = col.read_sheet()
    t["include"] = ["1", "1", "0"]
    col.write_sheet(t)
    col.exclude("D7-017")
    col.include("D7-021")
    assert col.read_sheet()["include"].tolist() == ["0", "1", "1"]


def test_exclude_number_name(col: Collection) -> None:
    t = col.read_sheet()
    t.at[0, "image"] = 17
    col.write_sheet(t)
    col.exclude("17", note="blurry")
    t = col.read_sheet().set_index("image")
    assert t.at[17, "include"] is False
    assert t.at[17, "note"] == "blurry"


def test_exclude_unknown_name_writes_nothing(col: Collection) -> None:
    before = col.sheet_path.read_bytes()
    with pytest.raises(ParamsError, match="no image 'D7-099', 'x' in"):
        col.exclude(["D7-017", "D7-099", "x"])
    assert col.sheet_path.read_bytes() == before


def test_exclude_by_status_mask(analysis_col: Collection) -> None:
    col = analysis_col
    st = col.status()
    col.exclude(st.particle_set == "hct", note="no correction")
    t = col.read_sheet()
    assert t["include"].tolist() == [False, True, False, False]
    assert t["note"].tolist() == [
        "no correction",
        None,
        "no correction",
        "out of focus",
    ]


def test_masks_of_status_and_read_sheet_combine(
    analysis_col: Collection,
) -> None:
    st, sh = analysis_col.status(), analysis_col.read_sheet()
    analysis_col.exclude((st.particle_set == "hct") & (sh.series == "a"))
    assert analysis_col.read_sheet()["include"].tolist() == [
        False,
        True,
        True,
        False,
    ]


def test_include_by_mask(analysis_col: Collection) -> None:
    analysis_col.include(analysis_col.read_sheet().image == "D7-020")
    assert analysis_col.read_sheet()["include"].tolist() == [True] * 4


def test_series_of_names_still_works(analysis_col: Collection) -> None:
    st = analysis_col.status()
    analysis_col.exclude(st.loc[st.particle_set == "hct", "image"])
    assert analysis_col.read_sheet()["include"].tolist() == [
        False,
        True,
        False,
        False,
    ]


@pytest.mark.parametrize("cut", ["shorter", "filtered", "na", "numbers"])
def test_mask_with_other_index_writes_nothing(
    col: Collection, cut: str
) -> None:
    mask = col.read_sheet().image == "D7-017"
    bad = {
        "shorter": mask.iloc[:-1],
        "filtered": mask[mask],
        "na": mask.astype("boolean").where(mask.index > 0),
        "numbers": mask.astype(int),
    }[cut]
    before = col.sheet_path.read_bytes()
    with pytest.raises(TableError, match=r"status\(\) or read_sheet\(\)"):
        col.exclude(bad)
    assert col.sheet_path.read_bytes() == before


def test_empty_mask_writes_nothing(col: Collection) -> None:
    before = col.sheet_path.stat().st_mtime_ns
    col.exclude(col.read_sheet().image == "none of them")
    assert col.sheet_path.stat().st_mtime_ns == before


def test_formula_sheet_fails_open(col: Collection) -> None:
    book = openpyxl.load_workbook(col.sheet_path)
    book.worksheets[0]["F1"] = "group"
    book.worksheets[0]["F2"] = "=1+1"
    book.save(col.sheet_path)
    with pytest.raises(SheetError, match="formula"):
        Collection.open(col.folder)


def test_repr(col: Collection) -> None:
    assert repr(col) == f"Collection('{col.folder.as_posix()}', 3 images)"


def test_top_level_names() -> None:
    # a notebook needs one import
    assert agglpy.Collection is Collection
    for name in ("Drawings", "Gallery", "Image", "Preview", "Results"):
        assert getattr(agglpy, name) is getattr(agglpy.app, name)
    assert agglpy.size_classes is agglpy.core.size_classes
    assert agglpy.metric_names is agglpy.app.metric_names
    assert agglpy.__all__ == sorted(agglpy.__all__)


# Review focus


def test_add_images_on_locked_sheet(
    tmp_path: Path, col: Collection, monkeypatch: pytest.MonkeyPatch
) -> None:
    new = tmp_path / "new"
    new.mkdir()
    (new / "D7-030.tif").touch()
    before = col.sheet_path.read_bytes()

    def locked(src: object, dst: object) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(OutputLockedError, match=r"images\.xlsx"):
        col.add_images(new)
    monkeypatch.undo()
    assert col.sheet_path.read_bytes() == before
    assert sorted(p.name for p in col.folder.iterdir()) == [
        "agglpy",
        "agglpy.yml",
        "images.xlsx",
    ]


def test_non_ascii_and_space_paths_round_trip(tmp_path: Path) -> None:
    raw = tmp_path / "próbki 2026"
    raw.mkdir()
    (raw / "D7-019 ł.tif").touch()
    col = Collection.create(tmp_path / "kolekcja ż", images=raw)
    col = Collection.open(tmp_path / "kolekcja ż")
    t = col.read_sheet()
    assert t["image"].tolist() == ["D7-019 ł"]
    assert t["file"].tolist() == ["../próbki 2026/D7-019 ł.tif"]
    assert resolve_stored(t["file"][0], col.folder).exists()


def test_moved_tree_keeps_relative_paths(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    (tree / "raw").mkdir(parents=True)
    (tree / "raw" / "D7-017.tif").touch()
    Collection.create(tree / "col", images=tree / "raw")
    moved = tmp_path / "moved"
    shutil.copytree(tree, moved)
    shutil.rmtree(tree)
    col = Collection.open(moved / "col")
    for text in col.read_sheet()["file"]:
        path = resolve_stored(text, col.folder)
        assert path.exists()
        assert path.is_relative_to(moved.resolve())


# Final review


COMMENTED = (
    "defaults: {}\nimages:\n  # tuned by hand\n  D7-019:\n    preprocess:\n"
    "      median_blur: 3\n"
)


@pytest.mark.parametrize("how", ["reset", "prune"])
def test_removing_the_only_entry_keeps_yml_readable(
    col: Collection, how: str
) -> None:
    yml(col).write_text(COMMENTED, encoding="utf-8")
    if how == "reset":
        col.reset_params("D7-019")
    else:
        col.set_params(image="D7-019", preprocess={"median_blur": None})
    text = yml(col).read_text(encoding="utf-8")
    assert "# tuned by hand" in text
    assert Collection.open(col.folder).params("D7-019") == NEUTRAL


def test_add_images_names_with_image_not_first_column(
    raw: Path, col: Collection
) -> None:
    col.sheet_path.unlink()
    write_xlsx(
        col.folder / "images.xlsx",
        [["note", "image", "file"], [None, "D7-017", "../raw/D7-017.tif"]],
    )
    assert col.add_images(raw) == ["D7-019", "D7-021"]


def test_add_images_skips_work_and_exports(particles_col: Collection) -> None:
    folder = particles_col.folder
    tuning = folder / "exports" / "tuning"
    tuning.mkdir(parents=True)
    exported = tuning / "D7-017 circles 1.png"
    assert cv2.imwrite(str(exported), np.zeros((8, 8), np.uint8))
    stray = folder / "agglpy" / "D7-017" / "copy.tif"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(particles_col["D7-017"]._path().read_bytes())
    tifs = ["**/*.png", "**/*.tif"]
    # searching the collection or a folder holding it skips both
    assert particles_col.add_images(folder, pattern=tifs) == []
    assert particles_col.add_images(folder.parent, pattern=tifs) == []
    # searching inside them, or naming a file, takes what is there
    found = find_images(
        folder / "exports",
        pattern="**/*",
        skip=(folder / "agglpy", folder / "exports"),
    )
    assert [f.path for f in found] == [exported.resolve()]
    assert particles_col.add_images(exported) == ["D7-017 circles 1"]
