"""The area a figure shows: the region, the image, or a window."""

import numbers
from collections.abc import Sequence
from typing import Literal

import numpy as np

from agglpy.core._region import Bounds
from agglpy.errors import ParamsError

Window = Literal["region", "image"] | tuple[int, int, int, int]


def window_bounds(
    window: object, width: int, height: int, region: Bounds, name: str
) -> Bounds:
    """Turn ``window=`` into the rectangle a figure shows, in px.

    ``"region"`` is `region`, ``"image"`` the whole ``width`` x
    ``height`` image, ``(x, y, width, height)`` the pixels from the
    top-left pixel ``(x, y)`` on, which must lie inside the image
    (`name` says which).
    """
    if isinstance(window, str) and window == "region":
        return region
    if isinstance(window, str) and window == "image":
        return Bounds(-0.5, -0.5, width - 0.5, height - 0.5)
    if isinstance(window, np.ndarray) and window.ndim == 1:
        window = tuple(window)
    if (
        isinstance(window, str)
        or not isinstance(window, Sequence)
        or len(window) != 4
        or not all(_whole(v) for v in window)
    ):
        raise ParamsError(
            "window must be 'region', 'image' or (x, y, width, height) in "
            f"whole px, got {window!r}"
        )
    x, y, w, h = (int(v) for v in window)
    if w < 1 or h < 1:
        raise ParamsError(
            f"window {window!r} must be at least 1 px wide and high"
        )
    if x < 0 or y < 0 or x + w > width or y + h > height:
        raise ParamsError(
            f"window {window!r} must lie inside {name} ({width} x {height} "
            f"px: x + width <= {width}, y + height <= {height})"
        )
    return Bounds(x - 0.5, y - 0.5, x + w - 0.5, y + h - 0.5)


def window_record(window: object) -> str | list[int]:
    """Return `window` as plain YAML: a name or ``[x, y, w, h]``."""
    if isinstance(window, str):
        return window
    assert isinstance(window, Sequence | np.ndarray)
    return [int(v) for v in window]


def _whole(value: object) -> bool:
    # numpy integers count; True / False and 3.0 do not
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)
