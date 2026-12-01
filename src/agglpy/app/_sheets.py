"""One area of one image, drawn on one axes.

Shared by `Results.draw` (one figure per image) and `Results.gallery`
(one tile per agglomerate): the rows in px copied from the results, the
image file's pixels of the area, and the drawing on the axes.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.image import AxesImage
from numpy.typing import NDArray

from agglpy import draw as _draw
from agglpy.core._region import Bounds, inside_region, region_bounds
from agglpy.errors import ImageError
from agglpy.io import read_image
from agglpy.params import RegionParams

if TYPE_CHECKING:
    from agglpy.app._results import Results

# The colour column of the tables a sheet holds: under its own name, so
# color_by="r" does not replace r in px.
VALUES = "agglpy color_by"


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


def region_of(res: "Results", name: str) -> Bounds:
    """Return the analysed region of image `name`, in px."""
    row = res.images[res.images.image == name].iloc[0]
    region = res._origin.images[name]["region"]
    assert isinstance(region, Mapping)
    return region_bounds(
        RegionParams(**region), int(row.width), int(row.height)
    )


def sheet(
    res: "Results",
    name: str,
    what: str,
    values: pd.Series,
    chosen: pd.Series,
    area: Bounds,
    *,
    region_only: bool = False,
) -> Sheet:
    """Copy what drawing `area` of image `name` needs, back in px.

    `values` and `chosen` are on the index of ``res.<what>``. Only the
    agglomerates reaching into the area, whole: their outlines need
    every member and contact. With `region_only` the image fills the
    area only inside the analysed region.
    """
    row = res.images[res.images.image == name].iloc[0]
    width, height = int(row.width), int(row.height)
    size = float(row.pixel_size)
    mine = res.particles.image == name
    particles = res.particles.loc[mine, ["x", "y", "r"]] / size
    particles["id"] = res.particles.id[mine]
    particles["agglomerate_id"] = res.particles.agglomerate_id[mine]
    agglomerates = contacts = None
    if what == "particles":
        particles[VALUES] = values[mine]
    else:
        mine = res.agglomerates.image == name
        agglomerates = res.agglomerates.loc[mine, ["agglomerate_id"]]
        agglomerates[VALUES] = values[mine]
        contacts = res.contacts[res.contacts.image == name].drop(
            columns="image"
        )
    select = chosen[mine]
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
        region = region_of(res, name)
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
        width,
        height,
        res._origin.files[name],
        area,
        shown,
        size,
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
