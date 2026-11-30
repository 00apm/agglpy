"""The analysed region of an image, in px.

The region is needed in two forms half a pixel apart (pixel centres at
integers, see ``agglpy.tables``): array indices to cut the image, and
pixel-centre coordinates for ``touches_edge`` and `inside_region`; its
area is the field of view. All three come from one `Bounds`, so they
can't disagree.

See *Methodology* (``docs/methodology.md``), section *1. Input image
preprocessing*.
"""

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from agglpy.errors import ParamsError, ParticleTableError
from agglpy.params import RegionParams, _integer


@dataclass(frozen=True)
class Bounds:
    """A rectangle in px: the analysed region or a window.

    Pixel-centre convention: pixel ``i`` covers ``[i - 0.5, i + 0.5)``,
    so a rectangle of whole pixels has its edges at ``k - 0.5``; the
    whole of a ``width`` x ``height`` image is ``Bounds(-0.5, -0.5,
    width - 0.5, height - 0.5)``.

    Attributes
    ----------
    x_min : float
        Left edge, px.
    y_min : float
        Top edge, px.
    x_max : float
        Right edge, px.
    y_max : float
        Bottom edge, px.
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def area(self) -> float:
        """The area in px², the field of view of the analysed region."""
        return (self.x_max - self.x_min) * (self.y_max - self.y_min)


def region_bounds(region: RegionParams, width: int, height: int) -> Bounds:
    """Turn the region params into a rectangle on an image of this size.

    The rows kept are ``(1 - bottom_fraction) * height`` rounded to the
    nearest whole row, a half up: 2304 rows and 0.1 keep 2074 (2073.6).
    Width and height are plain numbers, so the region of an image is
    known from its metadata without its pixels.

    Parameters
    ----------
    region : RegionParams
        The region params (``bottom_fraction``).
    width : int
        Image width in px.
    height : int
        Image height in px.

    Returns
    -------
    Bounds
        The analysed rectangle, e.g. ``Bounds(-0.5, -0.5, 3071.5,
        2073.5)`` for a 3072 x 2304 image and ``bottom_fraction=0.1``.

    Raises
    ------
    ParamsError
        If `width` or `height` is not an integer >= 1, or the cut
        leaves no row.
    """
    for name, value in (("width", width), ("height", height)):
        if _integer(name, value) < 1:
            raise ParamsError(f"{name} must be >= 1, got {value!r}")
    # exact decimals: in floats (1 - 0.34) * 25 is 16.499..., which
    # would round down instead of up
    kept = (1 - Fraction(str(region.bottom_fraction))) * int(height)
    rows = math.floor(kept + Fraction(1, 2))
    if rows < 1:
        raise ParamsError(
            f"bottom_fraction={region.bottom_fraction} leaves {rows} of "
            f"{height} rows"
        )
    return Bounds(-0.5, -0.5, int(width) - 0.5, rows - 0.5)


def region_slices(bounds: Bounds) -> tuple[slice, slice]:
    """Return the array slices that cut the region from the image.

    ``image[rows, cols]`` is a view, not a copy. Coordinates found on
    the cut lie in its own frame; add ``(bounds.x_min + 0.5,
    bounds.y_min + 0.5)`` to bring them back to the image, which is
    (0, 0) for a bottom cut.

    Parameters
    ----------
    bounds : Bounds
        A rectangle from `region_bounds`.

    Returns
    -------
    rows : slice
        The rows, e.g. ``slice(0, 2074)``.
    cols : slice
        The columns, e.g. ``slice(0, 3072)``.
    """
    rows = slice(round(bounds.y_min + 0.5), round(bounds.y_max + 0.5))
    cols = slice(round(bounds.x_min + 0.5), round(bounds.x_max + 0.5))
    return rows, cols


def inside_region(
    particles: pd.DataFrame, bounds: Bounds, *, touches_edge: bool = False
) -> "pd.Series[bool]":
    """Mark the circles that lie inside a rectangle.

    By default a circle is inside when it lies entirely inside, not
    reaching the edge: the opposite of the ``touches_edge`` column of
    `particle_properties` with the same `bounds`. With `touches_edge`,
    a circle reaching the edge counts too, so the mask marks every
    circle that overlaps the rectangle at all.

    Parameters
    ----------
    particles : DataFrame
        A validated particle table with ``x``, ``y``, ``r`` in px.
    bounds : Bounds
        The rectangle, e.g. the analysed region.
    touches_edge : bool, default False
        Also mark the circles that touch or cross the edge, or have
        their centre outside but reach in.

    Returns
    -------
    Series of bool
        A mask on ``particles.index``: ``particles[mask]`` keeps the
        circles inside.

    Raises
    ------
    ParticleTableError
        If ``x``, ``y`` or ``r`` is missing.
    ParamsError
        If `touches_edge` is not True / False.

    Notes
    -----
    A NaN coordinate, which validation rejects, counts as not inside.
    """
    if not isinstance(touches_edge, (bool, np.bool_)):
        raise ParamsError(
            f"touches_edge must be True or False, got {touches_edge!r}"
        )
    missing = [c for c in ("x", "y", "r") if c not in particles.columns]
    if missing:
        raise ParticleTableError(f"missing columns: {missing}")
    x, y, r = (particles[c].to_numpy(dtype=float) for c in ("x", "y", "r"))
    mask = _inside(x, y, r, bounds, touches_edge=bool(touches_edge))
    return pd.Series(mask, index=particles.index)


def _inside(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    r: NDArray[np.float64],
    bounds: Bounds,
    *,
    touches_edge: bool,
) -> NDArray[np.bool_]:
    if not touches_edge:
        # entirely inside: a circle exactly at the edge already reaches
        # it (and may be cut off)
        inside: NDArray[np.bool_] = (
            (x - r > bounds.x_min)
            & (x + r < bounds.x_max)
            & (y - r > bounds.y_min)
            & (y + r < bounds.y_max)
        )
        return inside
    # overlapping: distance from the centre to the nearest point of the
    # rectangle at most r (touching counts)
    dx = np.maximum(np.maximum(bounds.x_min - x, x - bounds.x_max), 0.0)
    dy = np.maximum(np.maximum(bounds.y_min - y, y - bounds.y_max), 0.0)
    overlap: NDArray[np.bool_] = np.hypot(dx, dy) <= r
    return overlap
