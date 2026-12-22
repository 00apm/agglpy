"""`Results.gallery`: chosen agglomerates as tiles on one scale."""

import math
import numbers
from collections.abc import Hashable, Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import matplotlib as mpl
import pandas as pd
from matplotlib.colors import Colormap, Normalize
from matplotlib.typing import ColorType

from agglpy import _grid
from agglpy import draw as _draw
from agglpy._export import _check_replaceable
from agglpy._notebook import ShownFigure
from agglpy.app._files import replace_file
from agglpy.app._sheets import (
    Sheet,
    draw_sheet,
    image_rows,
    read_checked,
    sheet,
    unit_of,
)
from agglpy.app._sources import PathLike
from agglpy.app._work import check_dpi, export_folder
from agglpy.core._images import names
from agglpy.core._region import Bounds
from agglpy.errors import OutputExistsError, ParamsError, TableError

if TYPE_CHECKING:
    from agglpy.app._results import Results

__all__ = ["Gallery"]


class GalleryStyle(TypedDict, total=False):
    """The style options of `Results.gallery`, as in `Results.draw`."""

    color_by: Hashable
    cmap: str | Colormap | None
    norm: str | Normalize | None
    vmin: float | None
    vmax: float | None
    colors: Mapping[Any, ColorType] | None
    alpha: float
    linewidth: float
    others: _draw.OthersStyle
    circles: bool
    image_alpha: float
    background: ColorType | None
    legend: bool | str
    scale_bar: bool


# The article's look: the image faded on white, the object coloured by
# its member count, neighbours filled grey, member circles, a scale bar.
_DEFAULTS: dict[str, Any] = {
    "color_by": "member_count",
    "cmap": "plasma",
    "alpha": 0.6,
    "linewidth": 0.5,
    "others": {"color": "#3c3c3c", "alpha": 0.5},
    "circles": True,
    "image_alpha": 0.35,
    "background": "white",
    "legend": True,
    "scale_bar": True,
}
# res.draw's options that have no place in a gallery, and why.
_REFUSED = {
    "select": "pick the rows in pandas: res.gallery(res.agglomerates[...])",
    "window": "each tile is a frame around its object: set its size with "
    "frame_size=",
    "what": "the gallery draws agglomerates",
    "image": "the gallery always draws the image: image_alpha=0 hides it",
}
# Margin around the largest object of a default frame.
_MARGIN = 1.1
# Characters a file name can't hold on Windows.
_NOT_IN_NAMES = frozenset('<>:"/\\|?*')
# Unknown keys named in an error before "and k more".
_SHOWN = 5


class Gallery(ShownFigure):
    """The figure of `Results.gallery`, with `~agglpy.Gallery.export`.

    Made by `Results.gallery`; not created directly. A matplotlib
    ``Figure``: ``fig.axes``, ``fig.savefig`` and the rest work as on
    any figure.

    Parameters
    ----------
    *args
        Passed to ``matplotlib.figure.Figure``.
    collection : Path
        The collection folder: the default export folder lies in
        it, and its work folder is refused.
    **kwargs
        Passed to ``matplotlib.figure.Figure``.

    See Also
    --------
    Results.gallery : Make the gallery.
    """

    def __init__(self, *args: Any, collection: Path, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._collection = collection

    def export(
        self,
        folder: PathLike | None = None,
        *,
        name: str = "gallery",
        dpi: float = _grid._DPI,
        overwrite: bool = False,
    ) -> Path:
        """Write the gallery as ``<name>.png`` into a folder.

        Parameters
        ----------
        folder : str or Path, optional
            The folder to write into; created with its parents.
            None gives ``exports/galleries`` in the collection. A
            relative path is taken from the current working
            directory.
        name : str, default "gallery"
            The file's name, with or without ``.png``: a second
            gallery in one folder needs a name of its own.
        dpi : float, default 200
            Resolution of the PNG; 200 is the figure as shown.
        overwrite : bool, default False
            Replace a PNG of this name already there.

        Returns
        -------
        Path
            The PNG file, absolute.

        Raises
        ------
        ParamsError
            If `name` is not a file name, `dpi` is not a number > 0
            or `folder` lies in the collection's work folder
            ``agglpy/``.
        OutputExistsError
            If the PNG is there and `overwrite` is False.
        OutputLockedError
            If the PNG to replace is open in another program;
            nothing is changed.
        """
        file = _file_name(name)
        dpi = check_dpi(dpi)
        folder = export_folder(self._collection, folder, "galleries")
        path = folder / file
        if path.exists():
            if not overwrite:
                raise OutputExistsError(
                    f"{path} already exists; pass overwrite=True to "
                    "replace it, or another name="
                )
            _check_replaceable([path])
        folder.mkdir(parents=True, exist_ok=True)
        replace_file(path, partial(self.savefig, format="png", dpi=dpi))
        return path


def _file_name(name: object) -> str:
    """Return ``<name>.png``; `name` without a folder."""
    # the characters Windows refuses, refused on every OS alike
    if (
        not isinstance(name, str)
        or name.removesuffix(".png").removesuffix(".PNG") in ("", ".", "..")
        or any(c in _NOT_IN_NAMES or ord(c) < 32 for c in name)
    ):
        raise ParamsError(
            f"name must be a file name without a folder, got {name!r}"
        )
    return name if name.lower().endswith(".png") else f"{name}.png"


def round_up(value: float) -> float:
    """Round `value` > 0 up to 2 significant digits: 12.32 → 13."""
    exponent = math.floor(math.log10(value)) - 1
    # round first: 1.2e-5 / 1e-6 is 12.000000000000002, not 12
    digits = math.ceil(round(value / 10.0**exponent, 9))
    return float(f"{digits}e{exponent}")


def gallery(
    res: "Results",
    rows: pd.DataFrame,
    *,
    frame_size: float | None,
    caption: Hashable | None,
    by: str | Iterable[str] | None,
    ncols: int,
    style: Mapping[str, Any],
) -> Gallery:
    """Draw one tile per row of `rows` (`Results.gallery`)."""
    positions = _positions(res, rows)
    if (
        not isinstance(ncols, numbers.Integral)
        or isinstance(ncols, bool)
        or ncols < 1
    ):
        raise ParamsError(f"ncols must be an integer >= 1, got {ncols!r}")
    if frame_size is not None:
        frame_size = _frame_size(frame_size)
    if caption is not None and not _has_column(rows, caption):
        raise TableError(f"caption: no column {caption!r} in rows")
    by_names = names(by, "by")
    for name in by_names:
        if name not in rows.columns and name not in res.images.columns:
            raise TableError(f"by: no column {name!r} in rows or res.images")
    options = _options(rows, style)

    # every check done: the layout, then each image read once
    boxes = _boxes(res, rows)
    side = frame_size or round_up(_MARGIN * max(s for *_, s in boxes))
    groups = _groups(rows, res.images, by_names)
    order = [i for _, members in groups for i in members]
    captions = (
        [_caption(rows[caption].iloc[i]) for i in order]
        if caption is not None
        else None
    )
    color_by = options["color_by"]
    values = rows[color_by]
    palette = _draw._palette(
        values,
        options["cmap"],
        options["norm"],
        options["vmin"],
        options["vmax"],
        options["colors"],
    )
    key = options["legend"] is not False and bool(
        palette.has_colour(values).any()
    )
    grid = _grid.grid(
        [(heading, len(members)) for heading, members in groups],
        ncols=ncols,
        captions=captions,
        key=key,
        background=options["background"],
        figure_class=partial(Gallery, collection=res._origin.collection),
    )
    per_image = image_rows(res, (boxes[i][0] for i in order))
    tiles: list[tuple[Any, str, Sheet, Bounds]] = []
    for ax, i in zip(grid.tiles, order, strict=True):
        image, x, y, _ = boxes[i]
        rows_of = per_image[image]
        half = side / rows_of.pixel_size / 2
        frame = Bounds(x - half, y - half, x + half, y + half)
        # on the image's agglomerates only, not the whole table
        label = res.agglomerates.index[positions[i]]
        index = rows_of.agglomerates.index
        chosen = pd.Series(index == label, index=index)
        # the row's value on its agglomerate's label, its dtype kept
        value = values.iloc[[i]].set_axis([label]).reindex(index)
        tiles.append(
            (
                ax,
                image,
                sheet(
                    rows_of,
                    "agglomerates",
                    value,
                    chosen,
                    frame,
                    region_only=True,
                ),
                frame,
            )
        )
    drawing = options["drawing"]
    fontsize = float(mpl.rcParams["font.size"])
    first = tiles[0][0]
    for image in dict.fromkeys(boxes[i][0] for i in order):
        mine = [t for t in tiles if t[1] == image]
        picture = read_checked(mine[0][2])
        for ax, _, tile, frame in mine:
            # the frame, y down; set before drawing, so nothing rescales
            ax.set_xlim(frame.x_min, frame.x_max)
            ax.set_ylim(frame.y_max, frame.y_min)
            drawn = draw_sheet(
                ax,
                tile,
                picture,
                drawing,
                scale_bar=options["scale_bar"] and ax is first,
                fontsize=fontsize,
            )
            if drawn is not None:
                # resampled once when written: tiles are not pixel exact
                drawn.set_interpolation("antialiased")
    if key:
        title = (
            str(color_by)
            if options["legend"] is True
            else str(options["legend"])
        )
        if palette.labels is not None:
            _grid.legend_below(grid, palette.labels, options["alpha"], title)
        else:
            assert palette.scale is not None
            unit = unit_of(color_by) if options["legend"] is True else None
            _grid.colorbar_below(grid, palette.scale, title, unit)
    assert isinstance(grid.figure, Gallery)
    return grid.figure


def _positions(res: "Results", rows: object) -> list[int]:
    """Return the row positions in ``res.agglomerates`` of `rows`."""
    if not isinstance(rows, pd.DataFrame):
        raise TableError(
            "rows must be a DataFrame: rows of res.agglomerates, e.g. "
            'res.agglomerates.nlargest(12, "D")'
        )
    if not {"image", "agglomerate_id"} <= set(rows.columns):
        raise TableError("rows need the columns image, agglomerate_id")
    if rows.empty:
        raise ParamsError("no rows to draw")
    keys = rows[["image", "agglomerate_id"]]
    if keys.isna().any().any():
        raise TableError(
            "rows: image and agglomerate_id must have no missing values"
        )
    for aid in keys.agglomerate_id:
        # int() would match 0.6 or "1" to an agglomerate silently
        whole = isinstance(aid, numbers.Integral) or (
            isinstance(aid, float) and aid.is_integer()
        )
        if not whole or isinstance(aid, bool):
            raise TableError(
                f"rows: agglomerate_id must be whole numbers, got {aid!r}"
            )
    ag = res.agglomerates
    where = {
        (image, int(aid)): i
        for i, (image, aid) in enumerate(
            zip(ag.image, ag.agglomerate_id, strict=True)
        )
    }
    found = [
        where.get((image, int(aid)))
        for image, aid in zip(keys.image, keys.agglomerate_id, strict=True)
    ]
    unknown = [
        f"({image}, {aid})"
        for (image, aid), at in zip(
            zip(keys.image, keys.agglomerate_id, strict=True),
            found,
            strict=True,
        )
        if at is None
    ]
    if unknown:
        more = len(unknown) - _SHOWN
        listed = ", ".join(unknown[:_SHOWN])
        raise TableError(
            f"rows hold agglomerates not in these results: {listed}"
            + (f" and {more} more" if more > 0 else "")
        )
    return [at for at in found if at is not None]


def _frame_size(value: object) -> float:
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ParamsError(
            f"frame_size must be a number > 0 (in m), got {value!r}"
        )
    return float(value)


def _options(rows: pd.DataFrame, style: Mapping[str, Any]) -> dict[str, Any]:
    """Check the style options; return them with the gallery's defaults.

    ``"drawing"`` holds the options of the draw functions, the colour
    scale over the values of `rows` included.
    """
    for name in style:
        if name in _REFUSED:
            raise ParamsError(
                f"{name}= is not a gallery option: {_REFUSED[name]}"
            )
    allowed = sorted(GalleryStyle.__optional_keys__)
    for name in style:
        if name not in allowed:
            raise ParamsError(
                f"unknown style option {name!r}; allowed: {', '.join(allowed)}"
            )
    options = {
        "norm": None,
        "vmin": None,
        "vmax": None,
        "colors": None,
        **_DEFAULTS,
        **style,
    }
    color_by = options["color_by"]
    if not _has_column(rows, color_by):
        raise TableError(f"color_by: no column {color_by!r} in rows")
    values = rows[color_by]
    numeric = pd.api.types.is_numeric_dtype(
        values
    ) and not pd.api.types.is_bool_dtype(values)
    if not numeric and "cmap" not in style:
        options["cmap"] = None  # plasma is for numbers
    _draw._Style(
        options["alpha"], options["linewidth"], options["image_alpha"]
    )
    _draw._others_style(options["others"], options["linewidth"])
    _draw._check_legend(options["legend"])
    for name in ("circles", "scale_bar"):
        if not isinstance(options[name], bool):
            raise ParamsError(
                f"{name} must be True or False, got {options[name]!r}"
            )
    scale = _draw.color_scale(
        values,
        cmap=options["cmap"],
        norm=options["norm"],
        vmin=options["vmin"],
        vmax=options["vmax"],
        colors=options["colors"],
    )
    options["drawing"] = {
        **scale,
        "image_alpha": options["image_alpha"],
        "others": options["others"],
        "alpha": options["alpha"],
        "linewidth": options["linewidth"],
        "circles": options["circles"],
        "legend": False,
    }
    return options


def _boxes(
    res: "Results", rows: pd.DataFrame
) -> list[tuple[str, float, float, float]]:
    """Per row: image, bounding-box centre in px, larger side in m."""
    p = res.particles
    parts = pd.DataFrame(
        {
            "image": p.image,
            "agglomerate_id": p.agglomerate_id,
            "x0": p.x - p.r,
            "x1": p.x + p.r,
            "y0": p.y - p.r,
            "y1": p.y + p.r,
        }
    )
    box = parts.groupby(["image", "agglomerate_id"]).agg(
        x0=("x0", "min"), x1=("x1", "max"), y0=("y0", "min"), y1=("y1", "max")
    )
    size = res.images.set_index("image").pixel_size
    out = []
    for image, aid in zip(rows.image, rows.agglomerate_id, strict=True):
        b = box.loc[(image, int(aid))]
        s = float(size[image])
        out.append(
            (
                str(image),
                float(b.x0 + b.x1) / 2 / s,
                float(b.y0 + b.y1) / 2 / s,
                float(max(b.x1 - b.x0, b.y1 - b.y0)),
            )
        )
    return out


def _groups(
    rows: pd.DataFrame, images: pd.DataFrame, by: list[str]
) -> list[tuple[str | None, list[int]]]:
    """Return (heading, row positions) per group, first seen first."""
    if not by:
        return [(None, list(range(len(rows))))]
    table = pd.DataFrame(index=range(len(rows)))
    per_image = images.set_index("image")
    for name in by:
        if name in rows.columns:
            table[name] = rows[name].to_numpy()
        else:
            table[name] = rows.image.map(per_image[name]).to_numpy()
    out: list[tuple[str | None, list[int]]] = []
    for key, part in table.groupby(by, sort=False, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        out.append((" · ".join(str(v) for v in values), list(part.index)))
    return out


def _has_column(table: pd.DataFrame, name: object) -> bool:
    try:
        return name in table.columns
    except TypeError:  # unhashable, e.g. a list of names
        return False


def _caption(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if value is pd.NA or value is pd.NaT:
        return ""
    return str(value)
