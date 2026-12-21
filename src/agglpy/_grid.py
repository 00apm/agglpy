"""The gallery's figure (draw edge, private).

Square tiles in rows, group headings, captions under the tiles and the
colour key below. Sizes are in mm and points, so the figure prints at
its size: a 30 mm tile, texts at matplotlib's ``font.size``.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import to_rgba
from matplotlib.legend import Legend
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, ScalarFormatter
from matplotlib.typing import ColorType

from agglpy._notebook import ShownFigure
from agglpy.draw import _plain_log_ticks, _text_colour, _with_alpha

_MM = 1 / 25.4  # inches
_TILE_MM = 30.0
_GAP_MM = 1.5
# Extra space above the heading of a group after the first.
_HEADING_GAP_MM = 3.0
# On screen; print with savefig(dpi=...).
_DPI = 200
# Line height as a multiple of the font size.
_LINE = 1.25
_BAR_MM = 3.0
# The key's width, as a fraction of the grid's width.
_KEY_WIDTH = 0.6
# Room under the colorbar: tick labels and the title, in lines.
_KEY_LINES = 3.0
_OUTLINE_PT = 0.5
_OUTLINE_ALPHA = 0.3


@dataclass(frozen=True)
class Grid:
    """The gallery's figure and its axes.

    ``tiles`` are in layout order and come first in ``figure.axes``;
    ``key`` is the area under the grid for the colorbar or legend.
    """

    figure: ShownFigure
    tiles: list[Axes]
    key: Axes | None


def grid(
    groups: Sequence[tuple[str | None, int]],
    *,
    ncols: int,
    captions: Sequence[str] | None,
    key: bool,
    background: ColorType | None,
    figure_class: Callable[..., ShownFigure] = ShownFigure,
) -> Grid:
    """Lay out the tiles of `groups`, each group from a new row.

    `groups` are ``(heading or None, number of tiles)`` in order;
    `captions` one text per tile in layout order ("" for none) or None
    for no room under the tiles; `figure_class` makes the figure.
    """
    columns = min(ncols, max(count for _, count in groups))
    width = columns * _TILE_MM + (columns - 1) * _GAP_MM
    size = float(mpl.rcParams["font.size"])
    line = _LINE * size / 72 / _MM  # mm

    # Positions from the top, in mm: tiles (x, y), texts (x, y, text).
    tiles: list[tuple[float, float]] = []
    headings: list[tuple[float, str]] = []
    notes: list[tuple[float, float, str]] = []
    y = 0.0
    index = 0
    for heading, count in groups:
        if heading is not None:
            if y > 0:
                # set apart from the captions above, not one more line
                y += _HEADING_GAP_MM
            headings.append((y, heading))
            y += line + _GAP_MM / 2
        for start in range(0, count, ncols):
            row = range(index + start, index + min(start + ncols, count))
            for column, tile in enumerate(row):
                tiles.append((column * (_TILE_MM + _GAP_MM), y))
            y += _TILE_MM
            texts = [captions[i] for i in row] if captions else []
            lines = max((len(t.split("\n")) for t in texts if t), default=0)
            if lines:
                for (x, _), text in zip(
                    tiles[-len(row) :], texts, strict=True
                ):
                    notes.append((x, y + _GAP_MM / 2, text))
                y += _GAP_MM / 2 + lines * line
            y += _GAP_MM
        index += count
    y -= _GAP_MM
    key_top = y + 2 * _GAP_MM
    height = key_top + _BAR_MM + _KEY_LINES * line if key else y

    face = "none" if background is None else background
    fig = figure_class(
        figsize=(width * _MM, height * _MM), dpi=_DPI, facecolor=face
    )
    text = _text_colour(fig)

    def box(
        x: float, top: float, w: float, h: float
    ) -> tuple[float, float, float, float]:
        return (x / width, 1 - (top + h) / height, w / width, h / height)

    axes = []
    for x, top in tiles:
        ax = fig.add_axes(box(x, top, _TILE_MM, _TILE_MM))
        ax.set_facecolor(face)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(to_rgba(text, _OUTLINE_ALPHA))
            spine.set_linewidth(_OUTLINE_PT)
        axes.append(ax)
    for top, heading in headings:
        fig.text(0, 1 - top / height, heading, ha="left", va="top", color=text)
    for x, top, note in notes:
        fig.text(
            x / width,
            1 - top / height,
            note,
            ha="left",
            va="top",
            color=text,
            linespacing=_LINE,
        )
    key_axes = None
    if key:
        key_width = _KEY_WIDTH * width
        key_axes = fig.add_axes(
            box((width - key_width) / 2, key_top, key_width, _BAR_MM)
        )
    return Grid(fig, axes, key_axes)


def colorbar_below(
    grid: Grid,
    scale: ScalarMappable,
    title: str,
    unit: str | None = None,
) -> Colorbar:
    """Draw a horizontal colorbar of `scale` under the grid.

    A `unit` goes into the title in brackets, the power of ten the tick
    labels share in front of it; ``"-"`` marks a plain number.
    """
    assert grid.key is not None
    fig = grid.figure
    text = _text_colour(fig)
    bar = fig.colorbar(scale, cax=grid.key, orientation="horizontal")
    _plain_log_ticks(bar)
    power = _power_of_ten(bar)
    factor = ""
    if power:
        # matplotlib writes the factor at the bar's right end, where a
        # narrow key's title runs into it: it goes into the title
        factor = rf"$\times10^{{{power}}}$"
        bar.formatter = FuncFormatter(
            lambda value, _pos: f"{round(value / 10.0**power, 9):g}"
        )
    if unit is None:
        title = f"{title} ({factor})" if factor else title
    elif factor and unit != "-":
        title = f"{title} [{factor} {unit}]"
    else:
        title = f"{title} [{factor or unit}]"
    bar.set_label(title, color=text)
    bar.ax.tick_params(colors=text)
    bar.outline.set_edgecolor(text)
    return bar


def _power_of_ten(bar: Colorbar) -> int:
    """Return the power of ten the tick labels would show, e.g. -8."""
    formatter = bar.ax.xaxis.get_major_formatter()
    if not isinstance(formatter, ScalarFormatter):
        return 0  # a log scale's plain labels, or one set by hand
    # close values far from 0 would get an offset ("+1e5") beside the
    # bar too: the labels carry the whole value instead
    formatter.set_useOffset(False)
    ticks = bar.ax.xaxis.get_majorticklocs()
    # the locator returns ticks off the bar too: only those on it count,
    # as in matplotlib's own formatter
    low, high = sorted(bar.ax.get_xlim())
    shown = np.abs(ticks[(ticks >= low) & (ticks <= high)])
    largest = float(shown.max()) if len(shown) else 0.0
    if largest == 0:
        return 0
    power = math.floor(math.log10(largest))
    # matplotlib's own rule: a factor outside these powers of ten
    low, high = mpl.rcParams["axes.formatter.limits"]
    return power if power <= low or power >= high else 0


def legend_below(
    grid: Grid,
    colors: Mapping[Any, ColorType],
    alpha: float,
    title: str | None,
) -> Legend:
    """Draw a one-line legend of label colours under the grid."""
    assert grid.key is not None
    text = _text_colour(grid.figure)
    handles = [
        Patch(
            facecolor=_with_alpha(np.array([to_rgba(c)]), alpha)[0],
            edgecolor=c,
            label=str(label),
        )
        for label, c in colors.items()
    ]
    grid.key.set_axis_off()
    key = grid.key.legend(
        handles=handles,
        title=title,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=max(len(handles), 1),
        frameon=False,
        labelcolor=text,
    )
    key.get_title().set_color(text)
    return key
