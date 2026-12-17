"""`Drawings`: the figures of `Results.draw`, one per image."""

import base64
import html
import io
from collections.abc import Iterator, Mapping
from functools import partial
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure
from matplotlib.typing import ColorType

from agglpy import draw as _draw
from agglpy._export import _check_replaceable
from agglpy.app._files import replace_file
from agglpy.app._sheets import (
    Sheet,
    check_file,
    check_size,
    draw_sheet,
    read_checked,
)
from agglpy.app._sources import PathLike
from agglpy.app._work import check_dpi, export_folder
from agglpy.errors import OutputExistsError
from agglpy.io import read_image_metadata

__all__ = ["Drawings"]


# Figures a notebook shows inline; all of a collection: tens of MB.
_THUMBNAILS = 4


class Drawings(Mapping[str, Figure]):
    """Figures of results, one per image, made when looked at.

    Made by `Results.draw`; not created directly. A read-only mapping
    image name → matplotlib ``Figure``, in the order of the results:
    ``d["D7-017"]``, ``list(d)``, ``len(d)``. Each access makes a new
    figure from the rows copied at `Results.draw`; with ``image=True``
    the image file is read then.

    Parameters
    ----------
    sheets : mapping
        Per image name, its rows in px, its size, file and the area
        drawn.
    image : bool
        Draw the image file underneath.
    scale_bar : bool
        Add a scale bar to each figure.
    background : color or None
        The figure's colour; None for transparent.
    collection : Path
        The collection folder: the default export folder lies in
        it, and its work folder is refused.
    options : mapping
        The drawing options of `agglpy.draw.particles` /
        `agglpy.draw.agglomerates`, the colour scale included.

    See Also
    --------
    Results.draw : Make the drawings.
    """

    def __init__(
        self,
        sheets: Mapping[str, Sheet],
        *,
        image: bool,
        scale_bar: bool,
        background: ColorType | None,
        collection: Path,
        options: Mapping[str, Any],
    ) -> None:
        self._sheets = dict(sheets)
        self._image = image
        self._scale_bar = scale_bar
        self._background = background
        # where exports go by default, and where they must not go
        self._collection = collection
        self._options = dict(options)

    def __getitem__(self, name: str) -> Figure:
        """Make a new figure of image `name`.

        Raises
        ------
        KeyError
            If `name` was not drawn.
        FileNotFoundError
            If the image file is gone
            (``image=True``).
        ImageError
            If the image file no longer has the analysed
            size.
        """
        sheet = self._sheets[name]
        a = sheet.area
        x, y = round(a.x_min + 0.5), round(a.y_min + 0.5)
        height, width = round(a.y_max - a.y_min), round(a.x_max - a.x_min)
        fig, ax = _draw.figure(
            (height, width),
            legend=self._options["legend"] is not False,
            background=self._background,
            origin=(x, y),
        )
        picture = read_checked(sheet) if self._image else None
        draw_sheet(
            ax, sheet, picture, self._options, scale_bar=self._scale_bar
        )
        return fig

    def __iter__(self) -> Iterator[str]:
        return iter(self._sheets)

    def __len__(self) -> int:
        return len(self._sheets)

    def __contains__(self, name: object) -> bool:
        # Mapping's default calls d[name]: a figure and a file read
        return name in self._sheets

    def __repr__(self) -> str:
        names = list(self)
        shown = ", ".join(names[:_THUMBNAILS])
        more = ", ..." if len(names) > _THUMBNAILS else ""
        noun = "image" if len(names) == 1 else "images"
        return f"Drawings({len(names)} {noun}: {shown}{more})"

    def export(
        self,
        folder: PathLike | None = None,
        *,
        dpi: float = 72,
        overwrite: bool = False,
    ) -> list[Path]:
        """Write one ``<image>.png`` per image into a folder.

        At the default 72 dpi a PNG has one pixel per image pixel: with
        ``legend=False`` it lies pixel for pixel over the area drawn
        (``window`` of `Results.draw`). No record is
        written: export next to `Results.export` of the same
        results, whose record covers the drawings.

        Parameters
        ----------
        folder : str or Path, optional
            The folder to write into; created with its parents.
            None gives ``exports/drawings`` in the collection, where
            a repeated export needs ``overwrite=True``. A relative
            path is taken from the current working directory.
        dpi : float, default 72
            Resolution of the PNGs: 288 makes each 4 times as wide
            and high, circles and texts included.
        overwrite : bool, default False
            Replace PNGs of these images already there.

        Returns
        -------
        list of Path
            The PNG files, absolute, in the order of the results.

        Raises
        ------
        ParamsError
            If `folder` lies in the collection's work
            folder ``agglpy/`` or `dpi` is not a number > 0.
        OutputExistsError
            If a PNG of a drawn image is there and
            `overwrite` is False; nothing is written.
        OutputLockedError
            If a PNG to replace is open in another
            program; nothing is changed.
        FileNotFoundError
            If an image file is gone (``image=True``);
            nothing is written.
        ImageError
            If an image file no longer has the analysed
            size; nothing is written.
        """
        dpi = check_dpi(dpi)
        folder = export_folder(self._collection, folder, "drawings")
        paths = [folder / f"{name}.png" for name in self]
        existing = [p for p in paths if p.exists()]
        if existing and not overwrite:
            names = ", ".join(p.name for p in existing)
            raise OutputExistsError(
                f"{folder} already holds {names}; pass overwrite=True to "
                "replace them"
            )
        _check_replaceable(existing)
        if self._image:
            # headers only: a changed image stops it before any PNG
            for sheet in self._sheets.values():
                check_file(sheet)
                meta = read_image_metadata(sheet.path)
                check_size(sheet, meta.width, meta.height)
        folder.mkdir(parents=True, exist_ok=True)
        made: list[Path] = []
        try:
            for name, path in zip(self, paths, strict=True):
                fig = self[name]
                new = not path.exists()
                replace_file(path, partial(fig.savefig, format="png", dpi=dpi))
                if new:
                    made.append(path)
        except BaseException:
            # the new files only: a replaced PNG can't be put back
            for path in made:
                path.unlink(missing_ok=True)
            raise
        return paths

    def _repr_html_(self) -> str:
        """Show the first figures in a notebook, and how to see more."""
        names = list(self)
        parts = []
        for name in names[:_THUMBNAILS]:
            buffer = io.BytesIO()
            self[name].savefig(buffer, format="png", dpi="figure")
            data = base64.b64encode(buffer.getvalue()).decode("ascii")
            parts.append(
                f"<p>{html.escape(name)}</p>"
                f'<img src="data:image/png;base64,{data}" '
                'style="max-width:100%">'
            )
        rest = names[_THUMBNAILS:]
        if rest:
            hint = html.escape(f'd["{rest[0]}"]', quote=False)
            parts.append(
                f"<p>and {len(rest)} more: {hint} or d.export(folder)</p>"
            )
        return "".join(parts)
