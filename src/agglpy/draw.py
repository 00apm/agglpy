"""Drawing the detection: particles and agglomerates (the draw edge).

Static matplotlib figures in px: the particle table's ``x, y, r`` and
the image share pixel coordinates, pixel centres at integers, y down.
Figures are made without pyplot, so a loop over many images holds no
figures in memory; in Jupyter a figure from `figure` or a
`Drawing` as the last expression of a cell shows itself.
"""

import copy
import math
import numbers
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import (
    Collection,
    EllipseCollection,
    PathCollection,
)
from matplotlib.colorbar import Colorbar
from matplotlib.colors import Colormap, LogNorm, Normalize, to_rgba
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.image import AxesImage
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.offsetbox import (
    AnchoredOffsetbox,
    AuxTransformBox,
    TextArea,
    VPacker,
)
from matplotlib.patches import Patch, Rectangle
from matplotlib.path import Path
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, LogLocator
from matplotlib.typing import ColorType
from numpy.typing import NDArray

from agglpy._notebook import ShownFigure, png
from agglpy.core._agglomerates import _check_contacts, _contact_rows, _Contacts
from agglpy.core._properties import _outline_arcs
from agglpy.core._structure import SEGMENT_TYPES
from agglpy.errors import ParamsError, TableError

__all__ = [
    "Drawing",
    "ScaleBar",
    "agglomerates",
    "color_scale",
    "figure",
    "image",
    "legend",
    "particles",
    "scale_bar",
]

# File pixels per inch of the figures from ``figure``: at 72, one point
# is one pixel (linewidth=2 draws 2 px lines), and width / 72 * 72 gives
# back every width exactly (matplotlib < 3.9 cuts the size to whole px).
_DPI = 72
# Width of the legend strip, as a fraction of the image width: room
# for a legend of long labels at nearly the key text's size.
_STRIP = 0.16
# Key text height as a fraction of the strip width: 2.4 % of the image
# width.
_TEXT = 0.15
# Most decades a log colorbar shows with ticks at 1, 2, 5 per decade.
_LOG_DECADES = 3
# Most rebuilds of a legend shrinking into the strip.
_FIT_ROUNDS = 4
# Label of the strip's axes, by which the draw functions find it.
_STRIP_LABEL = "agglpy legend"
# Default colours of label columns: Okabe-Ito, safe for colour-blind
# readers; grey for its black, which vanishes on dark images.
_LABEL_COLORS = (
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
    "#999999",
)
# Colours of the segment types, the same in every drawing.
_SEGMENT_COLORS = dict(
    zip(
        SEGMENT_TYPES,
        ("#0072B2", "#56B4E9", "#D55E00", "#009E73", "#E69F00", "#999999"),
        strict=True,
    )
)

# The gid of every part of a scale bar, by which it is found.
_SCALE_BAR_GID = "agglpy scale bar"
# Units of a scale bar's label, largest first.
_SI_PREFIXES = (
    (1.0, "m"),
    (1e-3, "mm"),
    (1e-6, "µm"),
    (1e-9, "nm"),
    (1e-12, "pm"),
)

# ``others=``: a colour, None, or {"color", "alpha", "linewidth"}.
OthersStyle = ColorType | Mapping[str, Any] | None


@dataclass(frozen=True)
class Drawing:
    """The artists a draw function added, for restyling or layout.

    Attributes
    ----------
    fills : Collection or None
        The coloured shapes: the filled particle circles with their
        outlines (`particles`), or one filled shape per agglomerate
        (`agglomerates`).
    outlines : Collection or None
        The agglomerates' outer outlines; None for `particles`.
    others : Collection or None
        The circles of the particles not coloured; None when there are
        none or with ``others=None``.
    colorbar : Colorbar or None
        The colorbar of a numeric `color_by`, if drawn.
    legend : Legend or None
        The legend of a label `color_by`, if drawn.
    circles : Collection or None
        The member circles outlined with ``circles=True``
        (`agglomerates`); None otherwise.
    """

    fills: Collection | None
    outlines: Collection | None
    others: Collection | None
    colorbar: Colorbar | None
    legend: Legend | None
    circles: Collection | None = None

    def _figure(self) -> Figure | None:
        for artist in (self.fills, self.outlines, self.others, self.circles):
            if artist is not None:
                figure = artist.get_figure()
                if isinstance(figure, Figure):
                    return figure
        return None

    def _repr_png_(self) -> bytes | None:
        # pyplot figures have a manager and pyplot shows them itself;
        # showing them here too would give the image twice. A widget
        # canvas gives a figure from ``figure`` a manager too.
        figure = self._figure()
        if figure is None or (
            figure.canvas.manager is not None
            and not isinstance(figure, ShownFigure)
        ):
            return None
        return png(figure)

    def _repr_mimebundle_(self, **kwargs: Any) -> dict[str, Any] | None:
        figure = self._figure()
        if not isinstance(figure, ShownFigure):
            return None
        return figure._repr_mimebundle_(**kwargs)


@dataclass(frozen=True)
class ScaleBar:
    """The artists of a scale bar, for restyling.

    Attributes
    ----------
    bar : Rectangle
        The bar: a line as long as the length shown.
    label : Text
        The length with its unit, e.g. ``"500 nm"``.
    box : AnchoredOffsetbox
        The box holding both, in the corner of the axes; its
        ``patch`` is the background behind them.
    """

    bar: Rectangle
    label: Text
    box: AnchoredOffsetbox


def figure(
    shape: Sequence[int],
    *,
    legend: bool = True,
    background: ColorType | None = "white",
    origin: tuple[float, float] = (0, 0),
) -> tuple[Figure, Axes]:
    """Make a figure with one image pixel per file pixel.

    The axes cover exactly ``width x height`` pixels of the saved file
    (``fig.savefig``), pixel centres at integer coordinates, y down, no
    ticks or frame: with ``legend=False`` the file has the image's size
    and lies pixel for pixel over the source image.

    Parameters
    ----------
    shape : sequence of int
        The image's ``(height, width)``, e.g. ``image.shape``; a third
        entry (colour channels) is ignored.
    legend : bool, default True
        Leave a strip right of the image for the colorbar or legend of
        the draw functions.
    background : colour or None, default "white"
        Any matplotlib colour; None for a transparent figure (a PNG
        keeps the transparency). An image drawn with ``image=`` covers
        it.
    origin : tuple of float, default (0, 0)
        ``(x, y)`` in px of the area's top-left pixel centre: a figure
        of a region shows it in the coordinates of the whole image.

    Returns
    -------
    fig : Figure
        The figure, not managed by pyplot: save it with
        ``fig.savefig``; in Jupyter it shows as the last expression of
        a cell or with ``display(fig)``.
    ax : Axes
        The image axes.

    Raises
    ------
    ParamsError
        If `shape` does not start with two integers >= 1 or `origin` is
        not two finite numbers.
    """
    fig, (ax,) = _panels(shape, 1, legend, background, origin)
    return fig, ax


def figure_pair(
    shape: Sequence[int],
    *,
    legend: bool = True,
    background: ColorType | None = "white",
    origin: tuple[float, float] = (0, 0),
) -> tuple[Figure, Axes, Axes]:
    """Make a figure of two image areas side by side, zoomed together.

    Each area is laid out as the one of `figure`: ``width x height``
    file pixels, pixel centres at integer coordinates, y down. The two
    axes share x and y, so zooming or panning one moves the other.

    Parameters
    ----------
    shape : sequence of int
        As in `figure`.
    legend : bool, default True
        Leave a strip right of the second area for a legend, as wide as
        the strip of `figure` for one area.
    background : colour or None, default "white"
        As in `figure`.
    origin : tuple of float, default (0, 0)
        As in `figure`, for each area.

    Returns
    -------
    fig : Figure
        The figure, not managed by pyplot.
    left : Axes
        The left image axes.
    right : Axes
        The right image axes.

    Raises
    ------
    ParamsError
        If `shape` does not start with two integers >= 1 or `origin` is
        not two finite numbers.
    """
    fig, (left, right) = _panels(shape, 2, legend, background, origin)
    return fig, left, right


def image(
    ax: Axes,
    image: NDArray[Any],
    *,
    alpha: float = 1.0,
    origin: tuple[float, float] = (0, 0),
) -> AxesImage:
    """Draw an image array on pixel axes.

    A 2-D ``uint8`` image is grey without contrast stretch (0 black,
    255 white); other 2-D arrays are scaled from their minimum to their
    maximum; RGB or RGBA arrays are drawn as they are. The axes' limits
    are kept.

    Parameters
    ----------
    ax : Axes
        The axes, usually from `figure`.
    image : ndarray
        The image: 2-D grey, RGB or RGBA.
    alpha : float, default 1.0
        Its opacity, 0-1.
    origin : tuple of float, default (0, 0)
        ``(x, y)`` in px of its top-left pixel centre: a region cut
        from a larger image is drawn at the region's place.

    Returns
    -------
    AxesImage
        The drawn image.

    Raises
    ------
    ParamsError
        If `alpha` is not within 0-1.
    """
    if isinstance(alpha, bool) or not 0 <= alpha <= 1:
        raise ParamsError(f"alpha must be within 0-1, got {alpha!r}")
    array = np.asarray(image)
    height, width = array.shape[:2]
    x, y = origin
    options: dict[str, Any] = {}
    if array.ndim == 2 and array.dtype == np.uint8:
        # as RGB, since the gray colormap draws some values 1 too dark
        array = np.repeat(array[..., np.newaxis], 3, axis=2)
    elif array.ndim == 2:
        options["cmap"] = "gray"
    # limits set by figure stay; free axes are fitted to the image
    return ax.imshow(
        array,
        extent=(x - 0.5, x + width - 0.5, y + height - 0.5, y - 0.5),
        interpolation="nearest",
        alpha=alpha,
        **options,
    )


def particles(
    ax: Axes,
    particles: pd.DataFrame,
    *,
    color_by: Hashable,
    select: pd.Series | None = None,
    image: NDArray[Any] | None = None,
    image_alpha: float = 1.0,
    others: OthersStyle = "grey",
    cmap: str | Colormap | None = None,
    norm: str | Normalize | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colors: Mapping[Any, ColorType] | None = None,
    alpha: float = 0.5,
    linewidth: float = 1.0,
    legend: bool | str = True,
) -> Drawing:
    """Draw each particle as a circle coloured by a particle column.

    Each selected particle is a filled circle (`alpha`) with an opaque
    outline in the same colour, largest first: a small particle on a
    larger one stays visible.

    Parameters
    ----------
    ax : Axes
        The axes to draw into, e.g. from `figure`.
    particles : DataFrame
        The image's particle table with ``x, y, r`` in px.
    color_by : hashable
        The column that gives the colours: numbers through a colormap,
        labels (text, ``category``, bool) one colour each.
    select : Series of bool, optional
        The particles to colour, on the table's index; None selects
        all. Unselected particles are drawn as `others`.
    image : ndarray, optional
        The image underneath, drawn as by
        `agglpy.draw.image`: grey ``uint8``
        without contrast stretch, RGB / RGBA as they are.
    image_alpha : float, default 1.0
        Opacity of `image`, 0-1. Below 1 the figure's background shows
        through (darker on black, lighter on white), so circles stand
        out.
    others : colour, mapping or None, default "grey"
        How particles not coloured (unselected, or without a value) are
        drawn: a colour gives thin outlines (half of `linewidth`);
        ``{"color": ..., "alpha": ..., "linewidth": ...}`` fills them
        too, `alpha` and `linewidth` meaning what the options of those
        names do (left out: alpha 0, half of `linewidth`; color
        "grey"); a colour's own alpha multiplies with `alpha`. None
        hides them.
    cmap : str or Colormap, optional
        Colormap of a numeric column; matplotlib's default when None.
    norm : {"linear", "log"} or Normalize, optional
        Scaling of a numeric column: ``"log"`` for a log scale, with
        `vmin` / `vmax` > 0; values <= 0 are then drawn as `others`.
        A matplotlib ``Normalize`` is used as given (not modified),
        without `vmin` / `vmax`. A log colorbar has plain labels: 1, 2,
        5, 10, 20, ... up to 3 decades, one per decade above.
    vmin : float, optional
        Value of the colormap's lower end; None takes the smallest
        selected value.
    vmax : float, optional
        Value of the colormap's upper end; None takes the largest
        selected value.
    colors : mapping, optional
        ``{label: colour}`` for a label column, every drawn label
        included. Without it the 8 Okabe-Ito colours go to the
        categories of a ``category`` column, to False and True of a
        bool column, else to the sorted labels; the values of
        ``segment_type`` (`agglpy.core.SEGMENT_TYPES`) keep fixed
        colours.
    alpha : float, default 0.5
        Opacity of the fill, 0 (outlines only) to 1.
    linewidth : float, default 1.0
        Width of the outlines in points, others half of it; on a
        `figure` one point is one file pixel.
    legend : bool or str, default True
        Add a colorbar (numbers) or a legend (labels), in the strip of
        `figure` if there is one: True titles it with the column name,
        a string sets the title, False adds none.

    Returns
    -------
    Drawing
        The added artists.

    Raises
    ------
    TableError
        If ``x, y, r`` or the `color_by` column is missing, ``x, y, r``
        are not finite with ``r > 0``, `select` is not a boolean Series
        on the table's index, or a label has no colour (more than 8
        labels need `colors`).
    ParamsError
        If an option does not fit the column (`colors` for numbers,
        `cmap` / `norm` / `vmin` / `vmax` for labels), `norm` comes
        with `vmin` / `vmax`, `alpha` or `image_alpha` is not within
        0-1, `linewidth` is negative, `others` is not a colour or a
        mapping of its three keys, or `legend` is not True, False or
        a string.

    Notes
    -----
    Without a strip, a colorbar takes its room from the image: on
    ``figure(..., legend=False)`` pass ``legend=False`` here too.
    """
    x, y, r = _geometry(particles)
    values = _column(particles, color_by)
    chosen = _selection(particles, select)
    style = _Style(alpha, linewidth, image_alpha)
    others_style = _others_style(others, linewidth)
    _check_legend(legend)
    palette = _palette(values[chosen], cmap, norm, vmin, vmax, colors)
    # NaN has no colour: drawn as others
    colored = chosen & palette.has_colour(values)
    _draw_image(ax, image, style.image_alpha)
    others_artist = _others(ax, x, y, r, ~colored, others_style)
    # largest first: a smaller circle lands on top of a larger one
    order = np.argsort(-r[colored], kind="stable")
    rgba = palette.rgba(values[colored])[order]
    fills = None
    if colored.any():
        fills = EllipseCollection(
            2 * r[colored][order],
            2 * r[colored][order],
            np.zeros(int(colored.sum())),
            units="xy",
            offsets=np.column_stack([x[colored], y[colored]])[order],
            offset_transform=ax.transData,
            facecolors=_with_alpha(rgba, style.alpha),
            edgecolors=rgba,
            linewidths=style.linewidth,
        )
        ax.add_collection(fills, autolim=False)
    _fit(ax, x, y, r, image)
    bar, key = (
        _legend(ax, palette, color_by, legend, style)
        if colored.any()
        else (None, None)
    )
    return Drawing(fills, None, others_artist, bar, key)


def agglomerates(
    ax: Axes,
    particles: pd.DataFrame,
    agglomerates: pd.DataFrame,
    contacts: pd.DataFrame,
    *,
    color_by: Hashable,
    select: pd.Series | None = None,
    image: NDArray[Any] | None = None,
    image_alpha: float = 1.0,
    others: OthersStyle = "grey",
    cmap: str | Colormap | None = None,
    norm: str | Normalize | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colors: Mapping[Any, ColorType] | None = None,
    alpha: float = 0.5,
    linewidth: float = 1.0,
    legend: bool | str = True,
    circles: bool = False,
) -> Drawing:
    """Draw each agglomerate as one shape coloured by its column.

    The member circles of a selected agglomerate are filled together
    (`alpha`; overlaps are filled once) and the agglomerate's outer
    outline is drawn opaque: the outline arcs of its members, the edge
    of a hole inside a ring of particles included. Inner circle lines
    are not drawn; enclosed particles lie under the fill.

    Parameters
    ----------
    ax : Axes
        As in `particles`.
    particles : DataFrame
        The image's particle table with ``id, x, y, r`` in px and
        ``agglomerate_id``.
    agglomerates : DataFrame
        The image's agglomerate table with ``agglomerate_id`` and the
        `color_by` column.
    contacts : DataFrame
        All the image's contact pairs, from
        `agglpy.core.find_agglomerates`; they give the
        outline: only circles of a pair cover each other.
    color_by : hashable
        The agglomerate column that gives the colours, as in
        `particles`.
    select : Series of bool, optional
        The agglomerates to colour, on the agglomerate table's index;
        None selects all. Members of unselected agglomerates, and
        particles whose agglomerate is not in the table, are drawn as
        `others`.
    image : ndarray, optional
        As in `particles`.
    image_alpha : float, default 1.0
        As in `particles`.
    others : colour, mapping or None, default "grey"
        As in `particles`.
    cmap : str or Colormap, optional
        As in `particles`.
    norm : {"linear", "log"} or Normalize, optional
        As in `particles`.
    vmin, vmax : float, optional
        As in `particles`.
    colors : mapping, optional
        As in `particles`.
    alpha : float, default 0.5
        As in `particles`.
    linewidth : float, default 1.0
        As in `particles`.
    legend : bool or str, default True
        As in `particles`.
    circles : bool, default False
        Also outline every member circle of a coloured agglomerate,
        in its colour at `linewidth`.

    Returns
    -------
    Drawing
        The added artists.

    Raises
    ------
    TableError
        If a table check of `particles` fails, ``agglomerate_id`` is
        missing from either table or repeated in the agglomerate table,
        or `contacts` are not pairs of these particles.
    ParamsError
        If an option is wrong, as in `particles`.
    """
    x, y, r = _geometry(particles)
    members = _ids(particles, "particle")
    ids = _ids(agglomerates, "agglomerate")
    if len(np.unique(ids)) < len(ids):
        raise TableError("agglomerate_id repeats in the agglomerate table")
    pairs = _check_contacts(particles, contacts)
    values = _column(agglomerates, color_by)
    chosen = _selection(agglomerates, select)
    style = _Style(alpha, linewidth, image_alpha)
    others_style = _others_style(others, linewidth)
    _check_legend(legend)
    if not isinstance(circles, bool | np.bool_):
        raise ParamsError(f"circles must be True or False, got {circles!r}")
    palette = _palette(values[chosen], cmap, norm, vmin, vmax, colors)
    colored = chosen & palette.has_colour(values)

    # Row of each particle's agglomerate among the coloured ones, -1
    # for a particle drawn as others.
    shown = pd.Series(
        np.arange(int(colored.sum())), index=ids[colored], dtype=np.int64
    )
    row = shown.reindex(members).fillna(-1).to_numpy(dtype=np.int64)
    _draw_image(ax, image, style.image_alpha)
    others_artist = _others(ax, x, y, r, row < 0, others_style)

    fills = outlines = members_artist = None
    if colored.any():
        rgba = palette.rgba(values[colored])
        drawn = row >= 0
        codes = row[drawn]
        # the pairs of the coloured agglomerates: both ends are drawn
        mine = np.isin(pairs.agglomerate_id, ids[colored])
        covering = _contact_rows(
            pairs.ids[drawn], pairs.id_a[mine], pairs.id_b[mine]
        )
        fills = PathCollection(
            _union_paths(codes, x[drawn], y[drawn], r[drawn], len(rgba)),
            facecolors=_with_alpha(rgba, style.alpha),
            edgecolors="none",
        )
        outlines = PathCollection(
            _outline_paths(
                codes, x[drawn], y[drawn], r[drawn], covering, len(rgba)
            ),
            facecolors="none",
            edgecolors=rgba,
            linewidths=style.linewidth,
        )
        ax.add_collection(fills, autolim=False)
        if circles:
            members_artist = EllipseCollection(
                2 * r[drawn],
                2 * r[drawn],
                np.zeros(int(drawn.sum())),
                units="xy",
                offsets=np.column_stack([x[drawn], y[drawn]]),
                offset_transform=ax.transData,
                facecolors="none",
                edgecolors=rgba[codes],
                linewidths=style.linewidth,
            )
            ax.add_collection(members_artist, autolim=False)
        ax.add_collection(outlines, autolim=False)
    _fit(ax, x, y, r, image)
    bar, key = (
        _legend(ax, palette, color_by, legend, style)
        if colored.any()
        else (None, None)
    )
    return Drawing(fills, outlines, others_artist, bar, key, members_artist)


def color_scale(
    values: pd.Series,
    *,
    cmap: str | Colormap | None = None,
    norm: str | Normalize | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colors: Mapping[Any, ColorType] | None = None,
) -> dict[str, Any]:
    """Return the colour options that give `values` one scale.

    Pass them to `particles` / `agglomerates` for each of several
    images, so a value or label has the same colour on all:
    ``scale = color_scale(all_images.D)``, then
    ``particles(ax, p, color_by="D", **scale)`` per image.

    Parameters
    ----------
    values : Series
        The `color_by` values of every image to be drawn.
    cmap : str or Colormap, optional
        As in `particles`.
    norm : {"linear", "log"} or Normalize, optional
        As in `particles`; not modified.
    vmin, vmax : float, optional
        As in `particles`; None takes the end from `values`.
    colors : mapping, optional
        As in `particles`.

    Returns
    -------
    dict
        ``{"cmap": cmap, "norm": norm}`` with the range filled for
        numbers, ``{"colors": {label: colour}}`` for labels.

    Raises
    ------
    TableError
        If a label has no colour (more than 8 labels need `colors`).
    ParamsError
        If an option does not fit the values, as in `particles`.
    """
    palette = _palette(values, cmap, norm, vmin, vmax, colors)
    if palette.labels is not None:
        return {"colors": palette.labels}
    assert palette.scale is not None
    return {"cmap": cmap, "norm": palette.scale.norm}


# ---------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------


class _Palette:
    """Colours of one `color_by` column: a colormap or label colours."""

    def __init__(
        self,
        scale: mpl.cm.ScalarMappable | None,
        labels: dict[Any, ColorType] | None,
    ) -> None:
        self.scale = scale
        self.labels = labels

    def has_colour(self, values: pd.Series) -> NDArray[np.bool_]:
        if self.labels is not None:
            return values.isin(list(self.labels)).to_numpy(dtype=bool)
        assert self.scale is not None
        if isinstance(self.scale.norm, LogNorm):
            # no place on a log scale: drawn as others, like NaN; a
            # nullable column's <NA> compares to <NA>, not False
            return (values > 0).to_numpy(dtype=bool, na_value=False)
        return values.notna().to_numpy(dtype=bool)

    def rgba(self, values: pd.Series) -> NDArray[np.float64]:
        if self.labels is not None:
            return np.array(
                [to_rgba(self.labels[v]) for v in values], dtype=np.float64
            ).reshape(-1, 4)
        assert self.scale is not None
        return np.asarray(
            self.scale.to_rgba(values.to_numpy(dtype=np.float64)),
            dtype=np.float64,
        )


def _palette(
    values: pd.Series,
    cmap: str | Colormap | None,
    norm: str | Normalize | None,
    vmin: float | None,
    vmax: float | None,
    colors: Mapping[Any, ColorType] | None,
) -> _Palette:
    """Return the colours for the selected `values` of one call."""
    numeric = pd.api.types.is_numeric_dtype(
        values
    ) and not pd.api.types.is_bool_dtype(values)
    if numeric:
        if colors is not None:
            raise ParamsError(
                f"colors= is for label columns; {values.name!r} holds "
                "numbers (use cmap=)"
            )
        scale_norm = _norm(norm, vmin, vmax)
        present = values.dropna().to_numpy(dtype=np.float64)
        if len(present):
            scale_norm.autoscale_None(present)
        scale = mpl.cm.ScalarMappable(
            scale_norm, mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
        )
        scale.set_array(present)
        return _Palette(scale, None)

    if (
        cmap is not None
        or norm is not None
        or vmin is not None
        or (vmax is not None)
    ):
        raise ParamsError(
            f"cmap=, norm=, vmin= and vmax= are for numeric columns; "
            f"{values.name!r} holds labels (use colors=)"
        )
    found = values.dropna().unique().tolist()
    if colors is not None:
        missing = [v for v in found if v not in colors]
        if missing:
            raise TableError(f"colors= gives no colour for {_listed(missing)}")
        return _Palette(None, dict(colors))
    # category and bool: every possible label, so the colours are the
    # same in every image
    if isinstance(values.dtype, pd.CategoricalDtype):
        labels = list(values.cat.categories)
    elif pd.api.types.is_bool_dtype(values):
        labels = [False, True]
    else:
        labels = _sorted(found)
    if values.name == "segment_type" and all(
        isinstance(v, str) and v in _SEGMENT_COLORS for v in labels
    ):
        # one colour per type whichever types a drawing holds, so the
        # drawings and the docs' pictures agree
        return _Palette(
            None,
            {t: c for t, c in _SEGMENT_COLORS.items() if t in labels},
        )
    if len(labels) > len(_LABEL_COLORS):
        raise TableError(
            f"{len(labels)} labels in {values.name!r}, more than the "
            f"{len(_LABEL_COLORS)} default colours: pass "
            "colors={label: colour}"
        )
    return _Palette(None, dict(zip(labels, _LABEL_COLORS, strict=False)))


def _norm(
    norm: str | Normalize | None, vmin: float | None, vmax: float | None
) -> Normalize:
    """Return a new norm of a numeric column, its range maybe unset."""
    if isinstance(norm, Normalize):
        if vmin is not None or vmax is not None:
            raise ParamsError("pass either norm= or vmin= / vmax=")
        # A copy: matplotlib fills an unset range in place, which would
        # carry this image's range over to the next call.
        return copy.copy(norm)
    if norm is None or (isinstance(norm, str) and norm == "linear"):
        return Normalize(vmin, vmax)
    if isinstance(norm, str) and norm == "log":
        if any(v is not None and not v > 0 for v in (vmin, vmax)):
            raise ParamsError(
                "vmin and vmax must be > 0 on a log scale, got "
                f"vmin={vmin!r}, vmax={vmax!r}"
            )
        return LogNorm(vmin, vmax)
    raise ParamsError(
        f"norm must be 'linear', 'log' or a matplotlib Normalize, got {norm!r}"
    )


def _sorted(labels: list[Any]) -> list[Any]:
    try:
        return sorted(labels)
    except TypeError:  # mixed types, e.g. 1 and "a"
        return sorted(labels, key=str)


def _listed(labels: list[Any]) -> str:
    return ", ".join(repr(v) for v in labels)


def _with_alpha(
    rgba: NDArray[np.float64], alpha: float
) -> NDArray[np.float64]:
    faded = rgba.copy()
    faded[:, 3] = faded[:, 3] * alpha
    return faded


# ---------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------


def _others(
    ax: Axes,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    r: NDArray[np.float64],
    mask: NDArray[np.bool_],
    style: "_OthersStyle | None",
) -> Collection | None:
    if style is None or not mask.any():
        return None
    rgba = np.array([style.rgba], dtype=np.float64)
    outlines = EllipseCollection(
        2 * r[mask],
        2 * r[mask],
        np.zeros(int(mask.sum())),
        units="xy",
        offsets=np.column_stack([x[mask], y[mask]]),
        offset_transform=ax.transData,
        # a plain colour: outlines only, the artist as it always was
        facecolors=_with_alpha(rgba, style.alpha) if style.alpha else "none",
        edgecolors=rgba,
        linewidths=style.linewidth,
    )
    ax.add_collection(outlines, autolim=False)
    return outlines


def _union_paths(
    codes: NDArray[np.int64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    r: NDArray[np.float64],
    k: int,
) -> list[Path]:
    """Return one compound path of the member circles per agglomerate.

    Every circle runs the same way round, so the nonzero fill rule
    fills each overlap once.
    """
    unit = Path.unit_circle()
    circle = np.asarray(unit.vertices, dtype=np.float64)
    vertices = (
        circle[None] * r[:, None, None] + np.stack([x, y], axis=1)[:, None]
    )
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(k + 1))
    paths = []
    for i in range(k):
        rows = order[bounds[i] : bounds[i + 1]]
        paths.append(
            Path(
                vertices[rows].reshape(-1, 2),
                np.tile(np.asarray(unit.codes), len(rows)),
            )
        )
    return paths


def _outline_paths(
    codes: NDArray[np.int64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    r: NDArray[np.float64],
    pairs: _Contacts,
    k: int,
) -> list[Path]:
    """Return one path of the outer outline arcs per agglomerate."""
    circle, start, end = _outline_arcs(x, y, r, pairs)
    arcs: list[list[Path]] = [[] for _ in range(k)]
    for c, a, b in zip(
        circle, np.degrees(start), np.degrees(end), strict=True
    ):
        unit = Path.arc(a, b)
        arcs[codes[c]].append(
            Path(unit.vertices * r[c] + (x[c], y[c]), unit.codes)
        )
    return [
        Path.make_compound_path(*paths) if paths else Path(np.empty((0, 2)))
        for paths in arcs
    ]


def _draw_image(ax: Axes, picture: NDArray[Any] | None, alpha: float) -> None:
    if picture is not None:
        image(ax, picture, alpha=alpha)


def _fit(
    ax: Axes,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    r: NDArray[np.float64],
    image: NDArray[Any] | None,
) -> None:
    """Fit autoscaled axes to the circles; y down, equal aspect."""
    if (
        image is None
        and len(r)
        and (ax.get_autoscalex_on() or ax.get_autoscaley_on())
    ):
        ax.update_datalim(
            [
                (float((x - r).min()), float((y - r).min())),
                (float((x + r).max()), float((y + r).max())),
            ]
        )
        ax.autoscale_view()
    ax.set_aspect("equal")
    # pixel coordinates: y down, never mirrored against the image
    if not ax.yaxis_inverted():
        ax.invert_yaxis()


# ---------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class _Style:
    alpha: float
    linewidth: float
    image_alpha: float = 1.0

    def __post_init__(self) -> None:
        for name in ("alpha", "image_alpha"):
            value = getattr(self, name)
            if isinstance(value, bool) or not 0 <= value <= 1:
                raise ParamsError(f"{name} must be within 0-1, got {value!r}")
        if isinstance(self.linewidth, bool) or not self.linewidth >= 0:
            raise ParamsError(
                f"linewidth must be >= 0, got {self.linewidth!r}"
            )


def _check_legend(legend: object) -> None:
    # None or 0 would title the colorbar "None" or "0"
    if not isinstance(legend, bool | str):
        raise ParamsError(
            f"legend must be True, False or a title, got {legend!r}"
        )


@dataclass(frozen=True)
class _OthersStyle:
    """How the particles not coloured are drawn."""

    rgba: tuple[float, float, float, float]
    alpha: float
    linewidth: float


_OTHERS_KEYS = ("color", "alpha", "linewidth")


def _others_style(
    others: OthersStyle, linewidth: float
) -> _OthersStyle | None:
    """Read ``others=``: a colour, None or a mapping of three keys."""
    if others is None:
        return None
    if isinstance(others, Mapping):
        unknown = [key for key in others if key not in _OTHERS_KEYS]
        if unknown:
            raise ParamsError(
                "others takes the keys color, alpha, linewidth; got "
                f"{_listed(unknown)}"
            )
        options = dict(others)
    else:
        options = {"color": others}
    colour = options.get("color", "grey")
    try:
        rgba = to_rgba(colour)
    except (ValueError, TypeError):
        raise ParamsError(f"others: {colour!r} is not a colour") from None
    try:
        style = _Style(
            options.get("alpha", 0.0), options.get("linewidth", linewidth / 2)
        )
    except ParamsError as exc:
        raise ParamsError(f"others: {exc}") from None
    return _OthersStyle(rgba, style.alpha, style.linewidth)


def _legend(
    ax: Axes,
    palette: _Palette,
    color_by: Hashable,
    legend: bool | str,
    style: _Style,
) -> tuple[Colorbar | None, Legend | None]:
    if legend is False:
        return None, None
    title = str(color_by) if legend is True else str(legend)
    fig = ax.get_figure()
    assert isinstance(fig, Figure)
    strip = _strip(fig)
    text = _text_colour(fig)
    if palette.scale is not None:
        if strip is None:
            bar = fig.colorbar(palette.scale, ax=ax, label=title)
            _plain_log_ticks(bar)
            return bar, None
        cax = strip.inset_axes((0.1, 0.1, 0.15, 0.8))
        bar = fig.colorbar(palette.scale, cax=cax)
        _plain_log_ticks(bar)
        bar.set_label(title, color=text)
        bar.ax.tick_params(colors=text)
        bar.outline.set_edgecolor(text)
        _fit_colorbar(bar, strip)
        return bar, None
    assert palette.labels is not None
    handles = [
        Patch(
            facecolor=_with_alpha(np.array([to_rgba(c)]), style.alpha)[0],
            edgecolor=c,
            label=str(label),
        )
        for label, c in palette.labels.items()
    ]
    return None, _place_legend(ax, handles, title)


def _plain_log_ticks(bar: Colorbar) -> None:
    """Label a log scale 1, 2, 5, 10, 20, ... instead of 10⁰, 10¹.

    Over more decades one tick per decade, so the labels don't crowd.
    """
    norm = bar.norm
    if not isinstance(norm, LogNorm) or not norm.scaled():
        return
    assert norm.vmin is not None and norm.vmax is not None
    if math.log10(norm.vmax / norm.vmin) <= _LOG_DECADES:
        bar.locator = LogLocator(subs=(1.0, 2.0, 5.0))
    bar.formatter = FuncFormatter(_plain_number)
    bar.minorticks_off()


def _plain_number(value: float, _pos: object = None) -> str:
    """``%g``, but 2e-07 in mathtext: 2 times 10 to the -7 (m)."""
    text = f"{value:g}"
    mantissa, _, exponent = text.partition("e")
    if not exponent:
        return text
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def legend(
    ax: Axes, colors: Mapping[str, ColorType], *, title: str | None = None
) -> Legend:
    """Add a legend of labels with given colours, one line per label.

    For drawings not coloured by a column (comparisons, passes). Placed
    in the strip of `ax`'s figure when there is one, sized like the
    legends of `particles`; else inside `ax`.

    Parameters
    ----------
    ax : Axes
        The image axes.
    colors : mapping
        ``{label: colour}`` with any matplotlib colour, in legend
        order.
    title : str, optional
        The legend's title; None for none.

    Returns
    -------
    Legend
        The legend.
    """
    handles = [
        Line2D([], [], color=colour, linewidth=2, label=str(label))
        for label, colour in colors.items()
    ]
    return _place_legend(ax, handles, title)


def scale_bar(
    ax: Axes,
    pixel_size: float,
    *,
    length: float | None = None,
    loc: str = "lower left",
    fontsize: float | None = None,
) -> ScaleBar:
    """Add a scale bar to axes in image px.

    The bar is 1, 2 or 5 x 10^n m long, the longest of those within a
    quarter of the axes' visible width, labelled with an SI prefix
    (``50 nm``, ``2 µm``, ``1 mm``). Bar and label are in the text
    colour of the figure's background, on a box of the opposite colour
    at 70 % opacity, set off from the corner.

    Parameters
    ----------
    ax : Axes
        Axes in image px, e.g. from `figure`, a figure of
        ``res.draw`` or a preview.
    pixel_size : float
        The image's pixel size in m per px.
    length : float, optional
        The bar's length in m; None chooses it as above.
    loc : str, default "lower left"
        The corner or side, as matplotlib's legend locations
        (``"upper right"``, ``"lower center"``, ...).
    fontsize : float, optional
        Label size in points; None sizes it like the legend text of
        `figure`'s figures (it follows the image width).

    Returns
    -------
    ScaleBar
        The added artists; every part has the ``gid``
        ``"agglpy scale bar"``.

    Raises
    ------
    ParamsError
        If `pixel_size` or `length` is not a number > 0 or `loc` is
        not a location.

    Notes
    -----
    Restyle a drawn scale bar through its parts, e.g.
    ``sb.label.set_fontsize(12)``, or find them in a figure by
    ``fig.findobj(lambda a: a.get_gid() == "agglpy scale bar")``.
    """
    size = _positive(pixel_size, "pixel_size")
    if length is not None:
        length = _positive(length, "length")
    if not isinstance(loc, str) or loc not in AnchoredOffsetbox.codes:
        raise ParamsError(
            f"loc must be one of {_listed(sorted(AnchoredOffsetbox.codes))}, "
            f"got {loc!r}"
        )
    fig = ax.get_figure()
    assert isinstance(fig, Figure)
    if fontsize is None:
        # as _font_size: the strip's text, from the axes' width in px
        fontsize = _TEXT * _STRIP * ax.bbox.width * 72 / fig.dpi
    if length is None:
        left, right = ax.get_xlim()
        length = _nice_length(abs(right - left) * size / 4)
    text = _text_colour(fig)
    behind = "white" if text == "black" else "black"
    bar = Rectangle(
        (0, 0),
        length / size,
        0,
        linewidth=fontsize / 6,
        edgecolor=text,
        facecolor=text,
    )
    holder = AuxTransformBox(ax.transData)
    holder.add_artist(bar)
    area = TextArea(
        _si_length(length), textprops={"color": text, "fontsize": fontsize}
    )
    (label,) = area.get_children()
    assert isinstance(label, Text)
    packed = VPacker(
        children=[area, holder], align="center", pad=0, sep=fontsize * 0.3
    )
    # pad and borderpad in font sizes: inside the box, and to the corner
    box = AnchoredOffsetbox(
        loc,
        child=packed,
        pad=0.3,
        borderpad=0.5,
        frameon=True,
        prop=FontProperties(size=fontsize),
    )
    box.patch.set_facecolor(to_rgba(behind, 0.7))
    box.patch.set_edgecolor("none")
    for part in (bar, holder, area, label, packed, box, box.patch):
        part.set_gid(_SCALE_BAR_GID)
    ax.add_artist(box)
    return ScaleBar(bar, label, box)


def _positive(value: object, name: str) -> float:
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ParamsError(f"{name} must be a number > 0, got {value!r}")
    return float(value)


def _nice_length(limit: float) -> float:
    """Return the longest 1, 2 or 5 x 10^n within `limit`."""
    exponent = math.floor(math.log10(limit))
    for mantissa in (5, 2, 1):
        # from text: 5e-07 exactly, not 5 * 1e-07
        value = float(f"{mantissa}e{exponent}")
        if value <= limit * (1 + 1e-9):
            return value
    return float(f"1e{exponent}")


def _si_length(metres: float) -> str:
    """Return a length with an SI prefix: ``500 nm``, ``2 µm``."""
    for factor, unit in _SI_PREFIXES:
        if metres >= factor * (1 - 1e-9):
            break
    return f"{round(metres / factor, 9):g} {unit}"


def _place_legend(
    ax: Axes, handles: Sequence[Artist], title: str | None
) -> Legend:
    fig = ax.get_figure()
    assert isinstance(fig, Figure)
    strip = _strip(fig)
    if strip is None:
        return ax.legend(handles=handles, title=title)
    size = _font_size(fig, strip)
    key = _strip_legend(strip, handles, title, size)
    # The text size of the strip cuts long labels (counts) and tall
    # legends on a short strip: rebuilt with the text scaled to fit.
    # Small text shrinks less than its size (font hinting), hence a
    # few measured rounds, not one.
    room = strip.get_window_extent()
    for _ in range(_FIT_ROUNDS):
        box = key.get_window_extent()
        scale = min(room.width / (box.x1 - room.x0), room.height / box.height)
        if scale >= 1:
            break
        size *= scale * 0.95
        key.remove()
        key = _strip_legend(strip, handles, title, size)
    return key


def _fit_colorbar(bar: Colorbar, strip: Axes) -> None:
    """Size a colorbar's texts in the strip: its text size, or less."""
    fig = strip.get_figure()
    assert isinstance(fig, Figure)
    size = _font_size(fig, strip)
    _colorbar_text_size(bar, size)
    # As legends: long tick labels and titles do not fit the strip's
    # text size on a small image; scaled to fit in a few rounds.
    # Only the texts scale, not the ticks: measured from the labels on
    # the right, from the bar's ends above and below.
    room = strip.get_window_extent()
    for _ in range(_FIT_ROUNDS):
        box = bar.ax.get_tightbbox()
        assert box is not None
        ends = bar.ax.get_window_extent()
        start = min(
            (
                t.label1.get_window_extent().x0
                for t in bar.ax.yaxis.get_major_ticks()
                if t.label1.get_visible() and t.label1.get_text()
            ),
            default=ends.x1,
        )
        scale = min(
            _share(room.x1 - start, box.x1 - start),
            _share(room.y1 - ends.y1, box.y1 - ends.y1),
            _share(ends.y0 - room.y0, ends.y0 - box.y0),
        )
        if not 0 < scale < 1:  # fits, or no text size would
            break
        size *= scale * 0.95
        _colorbar_text_size(bar, size)


def _share(room: float, reach: float) -> float:
    """Return the share of a text's reach the room holds, 1 if all."""
    return 1.0 if reach <= max(room, 0.0) else max(room, 0.0) / reach


def _colorbar_text_size(bar: Colorbar, size: float) -> None:
    bar.ax.yaxis.label.set_fontsize(size)
    bar.ax.tick_params(labelsize=size)
    # the scale indicator (e.g. 1e-6): tick_params does not size it
    bar.ax.yaxis.get_offset_text().set_fontsize(size)


def _strip_legend(
    strip: Axes, handles: Sequence[Artist], title: str | None, size: float
) -> Legend:
    fig = strip.get_figure()
    assert isinstance(fig, Figure)
    text = _text_colour(fig)
    key = strip.legend(
        handles=handles,
        title=title,
        loc="center left",
        frameon=False,
        fontsize=size,
        title_fontsize=size,
        labelcolor=text,
        # compact: a short swatch and small gaps give the text room
        handlelength=1.0,
        handletextpad=0.4,
        borderaxespad=0.3,
        borderpad=0.2,
    )
    key.get_title().set_color(text)
    return key


def _strip(fig: Figure) -> Axes | None:
    for axes in fig.axes:
        if axes.get_label() == _STRIP_LABEL:
            return axes
    return None


def _font_size(fig: Figure, strip: Axes) -> float:
    # In points: the strip's width in file pixels x _TEXT, at 72 pt/in.
    width = strip.get_position().width * fig.get_figwidth() * fig.dpi
    return _TEXT * width * 72 / fig.dpi


def _text_colour(fig: Figure) -> str:
    red, green, blue, opacity = to_rgba(fig.get_facecolor())
    # Transparent: the background underneath is unknown, keep black.
    if opacity == 0:
        return "black"
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return "white" if luminance < 0.5 else "black"


# ---------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------


def _panels(
    shape: Sequence[int],
    count: int,
    legend: bool,
    background: ColorType | None,
    origin: tuple[float, float],
) -> tuple[Figure, list[Axes]]:
    """Make `count` image areas side by side, then the strip if set."""
    height, width = _shape(shape)
    x, y = _origin(origin)
    strip = round(_STRIP * width) if legend else 0
    total = count * width + strip
    face = "none" if background is None else background
    fig = ShownFigure(
        figsize=(total / _DPI, height / _DPI), dpi=_DPI, facecolor=face
    )
    axes: list[Axes] = []
    for i in range(count):
        first = axes[0] if axes else None
        ax = fig.add_axes(
            (i * width / total, 0.0, width / total, 1.0),
            sharex=first,
            sharey=first,
        )
        ax.set_facecolor(face)
        ax.set_xlim(x - 0.5, x + width - 0.5)
        ax.set_ylim(y + height - 0.5, y - 0.5)
        ax.set_aspect("equal")
        ax.set_axis_off()
        axes.append(ax)
    if legend:
        side = fig.add_axes(
            (count * width / total, 0.0, strip / total, 1.0),
            label=_STRIP_LABEL,
        )
        side.set_axis_off()
    return fig, axes


def _shape(shape: Sequence[int]) -> tuple[int, int]:
    try:
        height, width = tuple(shape)[:2]
    except (TypeError, ValueError):  # not a sequence, or too short
        height = width = 0
    if not all(
        isinstance(v, numbers.Integral) and not isinstance(v, bool) and v >= 1
        for v in (height, width)
    ):
        raise ParamsError(
            f"shape must start with (height, width) >= 1, got {shape!r}"
        )
    return int(height), int(width)


def _origin(origin: object) -> tuple[float, float]:
    values = (
        tuple(origin)
        if isinstance(origin, Sequence) and not isinstance(origin, str)
        else ()
    )
    if len(values) != 2 or not all(
        isinstance(v, numbers.Real)
        and not isinstance(v, bool)
        and math.isfinite(v)
        for v in values
    ):
        raise ParamsError(
            f"origin must be two finite numbers (x, y), got {origin!r}"
        )
    x, y = values
    return float(x), float(y)


def _geometry(
    table: pd.DataFrame,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    missing = [c for c in ("x", "y", "r") if c not in table.columns]
    if missing:
        raise TableError(f"the particle table has no columns {missing}")
    arrays = []
    for column in ("x", "y", "r"):
        try:
            values = pd.to_numeric(table[column]).to_numpy(dtype=np.float64)
        except (ValueError, TypeError) as exc:
            raise TableError(f"column {column!r} must be numeric") from exc
        if not np.isfinite(values).all():
            raise TableError(f"column {column!r} must be finite")
        arrays.append(values)
    x, y, r = arrays
    if (r <= 0).any():
        raise TableError("column 'r' must be > 0")
    return x, y, r


def _ids(table: pd.DataFrame, name: str) -> NDArray[np.int64]:
    if "agglomerate_id" not in table.columns:
        raise TableError(
            f"the {name} table has no column 'agglomerate_id' "
            "(find_agglomerates adds it)"
        )
    return table["agglomerate_id"].to_numpy(dtype=np.int64)


def _column(table: pd.DataFrame, column: Hashable) -> pd.Series:
    if column not in table.columns:
        raise TableError(f"color_by: no column {column!r} in the table")
    values: pd.Series = table[column]
    return values


def _selection(
    table: pd.DataFrame, select: pd.Series | None
) -> NDArray[np.bool_]:
    if select is None:
        return np.ones(len(table), dtype=bool)
    if isinstance(select, pd.Series) and pd.api.types.is_bool_dtype(select):
        if select.index.equals(table.index):
            return select.to_numpy(dtype=bool)
        # the same rows in another order
        if (
            len(select) == len(table)
            and not table.index.has_duplicates
            and not select.index.has_duplicates
            and select.index.isin(table.index).all()
        ):
            return select.reindex(table.index).to_numpy(dtype=bool)
    raise TableError(
        "select must be a boolean Series on the table's index, "
        "e.g. table['D'] > 5"
    )
