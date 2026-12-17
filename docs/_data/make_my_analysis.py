"""The example images of the how-to pages and the collection they build.

Four real SEM images from ``tests/data/images`` under reader-world
names. The docs never say what they are: each copy gets a made-up info
bar (same place and size, made-up values) and keeps only its pixel size,
as an ImageJ calibration; one is a PNG without calibration. The docs
build writes the copies, a zip of them, the hand correction of
``sample-B_01`` and a zip of the collection after that correction
(``write``). The pages' hidden cells build the collection
``my-analysis`` from them (``start``, ``after_creating``,
``after_detecting``) or unpack the collection zip (``open_download``),
so every page uses the same images.
"""

import hashlib
import io
import os
import shutil
import tempfile
import zipfile
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

import agglpy
from agglpy import Collection
from agglpy.io import read_image, read_image_metadata, read_particles

_REPO = Path(__file__).resolve().parents[2]
SOURCE = _REPO / "tests/data/images"
IMAGES = _REPO / "docs/_generated/example-images"
ZIP = _REPO / "docs/_generated/agglpy-example-images.zip"
# the download of "Analysing results": the collection after "Correcting"
COLLECTION_ZIP = _REPO / "docs/_generated/agglpy-my-analysis.zip"

# file name: source image, made-up info bar (WD, photo number, date)
_FILES = {
    "sample-A_01.tif": ("D5-015", "8.5 mm", "1204", "14 Oct 2025"),
    "sample-A_02.tif": ("D6-027", "8.4 mm", "1207", "14 Oct 2025"),
    "sample-B_01.png": ("D7-017", "9.0 mm", "1311", "21 Oct 2025"),
    "sample-B_02.tif": ("D7-019", "9.0 mm", "1314", "21 Oct 2025"),
}
# circles corrected by hand, for the pages' hidden checks
_CORRECTED = {
    "sample-B_01": "D7-017_fitting.csv",
    "sample-B_02": "D7-019_fitting.csv",
}
# the download of "Correcting the particles"
CORRECTION = _REPO / "docs/_generated/sample-B_01_correction.csv"
# the HCT ranges of "Detecting particles": every image, sample B's own
RANGES = {
    "A": [
        dict(d_min=3, d_max=40, canny_threshold=220, accumulator_threshold=13),
        dict(
            d_min=40, d_max=340, canny_threshold=250, accumulator_threshold=24
        ),
    ],
    "B": [
        dict(d_min=3, d_max=60, canny_threshold=220, accumulator_threshold=13),
        dict(
            d_min=60, d_max=250, canny_threshold=250, accumulator_threshold=24
        ),
    ],
}
# the files of "Creating a collection" before images are added later
FIRST = ["sample-A_01.tif", "sample-A_02.tif", "sample-B_01.png"]
LATER = ["sample-B_02.tif"]


def write() -> None:
    """Write the example files and zips, each only if changed.

    The example images and their zip, the correction of sample-B_01 and
    the zip of the collection ``my-analysis`` after the correction (a
    full detection, so it is made only when an input changed).

    sphinx-autobuild rebuilds on every file written under docs/, so an
    unchanged file is left alone.
    """
    files = {name: _example(name, *bar) for name, bar in _FILES.items()}
    for name, content in files.items():
        _write_if_changed(IMAGES / name, content)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            # a fixed date: the same files give the same bytes
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    _write_if_changed(ZIP, buffer.getvalue())
    _write_if_changed(CORRECTION, _correction_csv("sample-B_01"))
    _write_collection_zip()


def start(folder: str = "my-analysis") -> None:
    """Copy the first three example images into `folder`."""
    Path(folder).mkdir()
    for name in FIRST:
        shutil.copy(IMAGES / name, Path(folder) / name)


def add_later(folder: str = "my-analysis") -> None:
    """Copy the image "Creating a collection" adds in its last step."""
    for name in LATER:
        shutil.copy(IMAGES / name, Path(folder) / name)


def after_creating(folder: str = "my-analysis") -> Collection:
    """Build the collection as "Creating a collection" leaves it.

    The same calls as that page; its hidden check compares the two.
    """
    start(folder)
    col = Collection.create(folder)
    sheet = col.read_sheet()
    sheet["sample"] = ["sample-A", "sample-A", "sample-B"]
    sheet["temperature_C"] = [800, 800, 900]
    col.write_sheet(sheet)
    sheet = col.read_sheet()
    sheet.loc[sheet["image"] == "sample-B_01", "pixel_size_nm"] = 39.06
    col.write_sheet(sheet)
    col.exclude("sample-A_02", note="poor quality")
    add_later(folder)
    col.add_images(columns_from_path=r"(?P<sample>sample-\w)_")
    sheet = col.read_sheet()
    sheet.loc[sheet["image"] == "sample-B_02", "temperature_C"] = 900
    col.write_sheet(sheet)
    return col


def after_detecting(folder: str = "my-analysis") -> Collection:
    """Build the collection as "Detecting particles" leaves it.

    The same calls as that page; its hidden check compares the two.
    """
    col = after_creating(folder)
    col.set_params(
        region={"bottom_fraction": 0.1}, hct={"ranges": RANGES["A"]}
    )
    for name in ["sample-B_01", "sample-B_02"]:
        col.set_params(image=name, hct={"ranges": RANGES["B"]})
    col.detect()
    return col


def after_correcting(folder: str = "my-analysis") -> Collection:
    """Build the collection as "Correcting the particles" leaves it.

    The first import of that page: the correction of ``sample-B_01``,
    saved in ``corrections/``.
    """
    col = after_detecting(folder)
    corrections = Path(folder) / "corrections"
    corrections.mkdir()
    shutil.copy(CORRECTION, corrections)
    col.import_particles("sample-B_01", corrections / CORRECTION.name)
    return col


def open_download(folder: str = "my-analysis") -> None:
    """Unpack the collection download into the current folder."""
    with zipfile.ZipFile(COLLECTION_ZIP) as archive:
        archive.extractall()
    assert Path(folder).is_dir()


def _write_collection_zip() -> None:
    """Zip ``my-analysis`` as "Correcting the particles" leaves it.

    Its records hold times, so the same inputs give other bytes: the
    zip is made again only when an input changed (a key over the
    images, the correction, this script and agglpy's version and
    source, kept as the zip's comment).
    """
    key = hashlib.sha256(version("agglpy").encode())
    for path in [*sorted(IMAGES.iterdir()), CORRECTION, Path(__file__)]:
        key.update(path.read_bytes())
    # The version stays the same between releases: hash the code too.
    package = Path(agglpy.__file__).resolve().parent
    for path in sorted(package.rglob("*.py")):
        key.update(path.relative_to(package).as_posix().encode())
        key.update(path.read_bytes())
    comment = key.hexdigest().encode()
    if COLLECTION_ZIP.is_file():
        with zipfile.ZipFile(COLLECTION_ZIP) as archive:
            if archive.comment == comment:
                return
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as temp:
        os.chdir(temp)
        try:
            after_correcting()
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.comment = comment
                for path in sorted(Path("my-analysis").rglob("*")):
                    if path.is_file():
                        info = zipfile.ZipInfo(
                            path.as_posix(), (1980, 1, 1, 0, 0, 0)
                        )
                        info.compress_type = zipfile.ZIP_DEFLATED
                        archive.writestr(info, path.read_bytes())
        finally:
            os.chdir(cwd)
    _write_if_changed(COLLECTION_ZIP, buffer.getvalue())


def corrected(image: str) -> pd.DataFrame:
    """Return the circles of `image` corrected by hand (px)."""
    return read_particles(_REPO / "tests/data/particles" / _CORRECTED[image])


def _correction_csv(image: str) -> bytes:
    """Write the hand correction of `image` like Fiji's save circles."""
    table = pd.read_csv(_REPO / "tests/data/particles" / _CORRECTED[image])
    lines = ["Index,Type,X,Y,Width,Height"]
    for i, row in enumerate(table.itertuples()):
        bounds = ",".join(
            f"{v:.4f}" for v in (row.X, row.Y, row.Width, row.Height)
        )
        lines.append(f"{i},{row.Type},{bounds}")
    return ("\n".join(lines) + "\n").encode()


def _example(name: str, source: str, wd: str, photo: str, date: str) -> bytes:
    path = SOURCE / f"{source}.tif"
    pixel_size = read_image_metadata(path).pixel_size
    array = _made_up_bar(read_image(path), pixel_size, wd, photo, date)
    if name.endswith(".png"):
        return cv2.imencode(".png", array)[1].tobytes()
    buffer = io.BytesIO()
    tifffile.imwrite(
        buffer,
        array,
        imagej=True,
        resolution=(1e-6 / pixel_size, 1e-6 / pixel_size),
        metadata={"unit": "micron"},
    )
    return buffer.getvalue()


def _made_up_bar(
    array: np.ndarray, pixel_size: float, wd: str, photo: str, date: str
) -> np.ndarray:
    """Replace the info bar's contents with made-up values.

    The bar is the white box at the bottom; the 10 µm scale bar keeps
    its true length.
    """
    rows = np.flatnonzero((array > 240).mean(axis=1) > 0.5)
    top, bottom = rows.min(), rows.max()
    cols = np.flatnonzero((array[top:bottom] > 240).mean(axis=0) > 0.5)
    left, right = cols.min(), cols.max()
    array = array.copy()
    array[top : bottom + 1, left : right + 1] = 255
    height, width = bottom - top, right - left
    image = Image.fromarray(array)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(
        font_manager.findfont("DejaVu Sans"), round(height * 0.2)
    )
    line_1, line_2 = top + height * 0.17, top + height * 0.55
    texts = [
        (0.015, line_1, "10 µm"),
        (0.19, line_1, "EHT = 15.00 kV"),
        (0.19, line_2, f"WD = {wd}"),
        (0.41, line_1, "Signal A = SE2"),
        (0.41, line_2, f"Photo No. = {photo}"),
        (0.64, line_1, f"Date :{date}"),
        (0.64, line_2, "Mag =   2.50 K X"),
    ]
    for x, y, text in texts:
        draw.text((left + width * x, y), text, fill=0, font=font)
    x_0 = round(left + width * 0.015)
    x_1 = x_0 + round(10e-6 / pixel_size)
    y, tick = round(top + height * 0.72), round(height * 0.1)
    line = max(2, round(height * 0.015))
    draw.line([(x_0, y), (x_1, y)], fill=128, width=line)
    for x in (x_0, x_1):
        draw.line([(x, y - tick), (x, y + tick)], fill=128, width=line)
    return np.asarray(image)


def _write_if_changed(path: Path, content: bytes) -> None:
    if not path.is_file() or path.read_bytes() != content:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
