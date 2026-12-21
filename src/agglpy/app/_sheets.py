"""One area of one image, drawn on one axes.

Shared by `Results.draw` (one figure per image) and `Results.gallery`
(one tile per agglomerate): the rows in px copied from the results, the
image file's pixels of the area, and the drawing on the axes.
"""

import math
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.image import AxesImage
from numpy.typing import NDArray

from agglpy import draw as _draw
from agglpy.core._properties import DIMENSIONS
from agglpy.core._region import Bounds, inside_region, region_bounds
from agglpy.errors import ImageError
from agglpy.io import read_image
from agglpy.params import RegionParams

if TYPE_CHECKING:
    from agglpy.app._results import Results

# The colour column of the tables a sheet holds: under its own name, so
# color_by="r" does not replace r in px.
VALUES = "agglpy color_by"

# SI unit of the results' columns by their length power; "-" for a
# plain number
_UNITS = {0: "-", 1: "m", 2: "m²", 3: "m³"}
_POWERS = {"x": 1, "y": 1, "r": 1, **DIMENSIONS}


def unit_of(column: Hashable) -> str | None:
    """Return the SI unit of an agglpy column, None for any other."""
    power = _POWERS.get(column) if isinstance(column, str) else None
    return None if power is None else _UNITS[power]


@dataclass(frozen=True)
class Sheet:
    """One area of one image: its rows in px and its file.

    ``area`` is the rectangle the axes show, ``shown`` the part the
    image's pixels fill; both in px of the image.
    """

    particles: pd.DataFrame
    agglomerates: pd.DataFrame | None
    contacts: pd.DataFrame | None
    select: pd.Series
    width: int
    height: int
    path: Path
    area: Bounds
    shown: Bounds
    pixel_size: float


@dataclass(frozen=True)
class ImageRows:
    """One image's rows of the results, back in px, and its file.

    The tables keep the index of the results' tables, so colour values
    and selections on that index are picked by label.
    """

    particles: pd.DataFrame
    agglomerates: pd.DataFrame
    contacts: pd.DataFrame
    width: int
    height: int
    path: Path
    pixel_size: float
    region: Bounds


def image_rows(res: "Results", names: Iterable[str]) -> dict[str, ImageRows]:
    """Split the rows of the images `names` out of `res`, once.

    One pass over each table, however many areas of an image are drawn
    from them later.
    """
    images = res.images.set_index("image")
    at = {
        name: table.groupby("image", sort=False).indices
        for name, table in (
            ("particles", res.particles),
            ("agglomerates", res.agglomerates),
            ("contacts", res.contacts),
        )
    }
    none = np.array([], dtype=np.intp)
    out = {}
    for name in dict.fromkeys(names):
        width = int(images["width"].loc[name])
        height = int(images["height"].loc[name])
        size = float(images["pixel_size"].loc[name])
        mine = res.particles.iloc[at["particles"].get(name, none)]
        particles = mine[["x", "y", "r"]] / size
        particles["id"] = mine.id
        particles["agglomerate_id"] = mine.agglomerate_id
        agglomerates = res.agglomerates.iloc[
            at["agglomerates"].get(name, none)
        ][["agglomerate_id"]]
        contacts = res.contacts.iloc[at["contacts"].get(name, none)].drop(
            columns="image"
        )
        region = res._origin.images[name]["region"]
        assert isinstance(region, Mapping)
        out[name] = ImageRows(
            particles,
            agglomerates,
            contacts,
            width,
            height,
            res._origin.files[name],
            size,
            region_bounds(RegionParams(**region), width, height),
        )
    return out


def sheet(
    rows: ImageRows,
    what: str,
    values: pd.Series,
    chosen: pd.Series,
    area: Bounds,
    *,
    region_only: bool = False,
) -> Sheet:
    """Copy what drawing `area` of one image needs, in px.

    `values` and `chosen` are on the index of ``res.<what>`` (or of
    this image's part of it). Only the agglomerates reaching into the
    area, whole: their outlines need every member and contact. With
    `region_only` the image fills the area only inside the analysed
    region.
    """
    particles = rows.particles.copy()
    agglomerates = contacts = None
    if what == "particles":
        particles[VALUES] = values.loc[particles.index]
        select = chosen.loc[particles.index]
    else:
        agglomerates = rows.agglomerates.copy()
        agglomerates[VALUES] = values.loc[agglomerates.index]
        select = chosen.loc[agglomerates.index]
        contacts = rows.contacts
    reach = inside_region(particles, area, touches_edge=True)
    drawn = particles.agglomerate_id[reach].unique()
    kept = particles.agglomerate_id.isin(drawn)
    particles = particles[kept]
    if agglomerates is None or contacts is None:
        select = select[kept]
    else:
        in_area = agglomerates.agglomerate_id.isin(drawn)
        agglomerates, select = agglomerates[in_area], select[in_area]
        contacts = contacts[contacts.agglomerate_id.isin(drawn)]
    shown = area
    if region_only:
        region = rows.region
        shown = Bounds(
            max(area.x_min, region.x_min),
            max(area.y_min, region.y_min),
            min(area.x_max, region.x_max),
            min(area.y_max, region.y_max),
        )
    return Sheet(
        particles,
        agglomerates,
        contacts,
        select.copy(),
        rows.width,
        rows.height,
        rows.path,
        area,
        shown,
        rows.pixel_size,
    )


def cut(
    image: NDArray[np.uint8], shown: Bounds
) -> tuple[NDArray[np.uint8], tuple[int, int]] | None:
    """Return the pixels overlapping `shown` and their top-left pixel.

    None when no pixel of the image overlaps it.
    """
    height, width = image.shape[:2]
    # pixel i covers i - 0.5 ... i + 0.5
    x0 = max(math.floor(shown.x_min + 0.5), 0)
    y0 = max(math.floor(shown.y_min + 0.5), 0)
    x1 = min(math.ceil(shown.x_max - 0.5), width - 1)
    y1 = min(math.ceil(shown.y_max - 0.5), height - 1)
    if x1 < x0 or y1 < y0:
        return None
    return image[y0 : y1 + 1, x0 : x1 + 1], (x0, y0)


def draw_sheet(
    ax: Axes,
    sheet: Sheet,
    picture: NDArray[np.uint8] | None,
    options: Mapping[str, Any],
    *,
    scale_bar: bool,
    fontsize: float | None = None,
) -> AxesImage | None:
    """Draw the image cut and the circles of `sheet` on `ax`.

    `options` are those of `agglpy.draw.particles` /
    `agglpy.draw.agglomerates`; `scale_bar` adds one (`fontsize`:
    `agglpy.draw.scale_bar`'s). Returns the drawn image, if any.
    """
    drawn = None
    if picture is not None:
        part = cut(picture, sheet.shown)
        if part is not None:
            array, origin = part
            drawn = _draw.image(
                ax, array, alpha=options["image_alpha"], origin=origin
            )
    if sheet.agglomerates is None or sheet.contacts is None:
        _draw.particles(
            ax,
            sheet.particles,
            color_by=VALUES,
            select=sheet.select,
            **options,
        )
    else:
        _draw.agglomerates(
            ax,
            sheet.particles,
            sheet.agglomerates,
            sheet.contacts,
            color_by=VALUES,
            select=sheet.select,
            **options,
        )
    if scale_bar:
        _draw.scale_bar(ax, sheet.pixel_size, fontsize=fontsize)
    return drawn


def read_checked(sheet: Sheet) -> NDArray[np.uint8]:
    """Read the image file of `sheet`; check its size."""
    check_file(sheet)
    image: NDArray[np.uint8] = read_image(sheet.path)
    height, width = image.shape[:2]
    check_size(sheet, width, height)
    return image


def check_file(sheet: Sheet) -> None:
    """Raise ``FileNotFoundError`` if the image file is gone."""
    if not sheet.path.is_file():
        raise FileNotFoundError(f"image file not found: {sheet.path}")


def check_size(sheet: Sheet, width: int, height: int) -> None:
    """Raise ``ImageError`` if the image was resized since analyze()."""
    if (width, height) != (sheet.width, sheet.height):
        raise ImageError(
            f"{sheet.path.name} is now {width} x {height} px, analysed at "
            f"{sheet.width} x {sheet.height} px: run analyze() again"
        )
