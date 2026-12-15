"""`Results`: what `Collection.analyze` found, as plain tables."""

import base64
import dataclasses
import html
import io
import warnings
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, Unpack

import numpy as np
import pandas as pd
from matplotlib.colors import Colormap, Normalize
from matplotlib.figure import Figure
from matplotlib.typing import ColorType
from numpy.typing import ArrayLike

from agglpy import draw as _draw
from agglpy._export import _check_replaceable, write_results
from agglpy.app._files import replace_file
from agglpy.app._gallery import GalleryStyle, gallery
from agglpy.app._report import reemit
from agglpy.app._sheets import (
    Sheet,
    check_file,
    check_size,
    draw_sheet,
    image_rows,
    read_checked,
    sheet,
)
from agglpy.app._sources import PathLike
from agglpy.app._window import Window, window_bounds
from agglpy.app._work import check_dpi, export_folder
from agglpy.core import _distributions as distributions
from agglpy.core import _metrics
from agglpy.core._agglomerates import select_agglomerates
from agglpy.core._images import names
from agglpy.core._properties import DIMENSIONS
from agglpy.core._structure import (
    AGGLOMERATE_COLUMNS,
    PARTICLE_COLUMNS,
    structure_properties,
)
from agglpy.errors import (
    OutputExistsError,
    ParamsError,
    TableError,
)
from agglpy.io import read_image_metadata

__all__ = ["Drawings", "Origin", "Results"]


@dataclass(frozen=True)
class Origin:
    """What a `Results` was made from, for its export record.

    Attributes
    ----------
    analyzed : str
        When ``analyze()`` ran (ISO 8601).
    collection : Path
        The collection folder.
    sheet : str
        The sheet's file name.
    images : mapping
        The record entry of each image, as plain YAML data.
    files : mapping
        The image files, resolved, for drawing them.
    excluded : tuple of mapping
        The sheet rows with ``include`` false: ``image`` and
        ``note``.
    particle_set : {None, "hct", "corrected"}
        The particle set ``analyze()`` was given.
    omitted : tuple of mapping
        The included images it left out for lack of that set:
        ``image`` and ``reason``.
    steps : tuple of mapping
        The subset steps taken, in order.
    names : tuple of str
        Every image of the sheet.
    structure : mapping, optional
        The settings of `Results.with_structure`, or None.
    """

    analyzed: str
    collection: Path
    sheet: str
    images: Mapping[str, Mapping[str, object]]
    files: Mapping[str, Path]
    excluded: tuple[Mapping[str, str], ...]
    particle_set: str | None
    omitted: tuple[Mapping[str, str], ...]
    steps: tuple[Mapping[str, object], ...]
    names: tuple[str, ...]
    structure: Mapping[str, object] | None = None


_TABLES = ("particles", "agglomerates")

_SI = {1: "m", 2: "m²", 3: "m³"}
_GEOMETRY = {"x": 1, "y": 1, "r": 1}
_IMAGES_UNITS = {
    "pixel_size": "m",
    "fov_area": "m²",
    "width": "px",
    "height": "px",
}


class Results:
    """The particles and agglomerates of a collection, in SI units.

    Made by `Collection.analyze`, `subset` and `with_structure`; not
    created directly. Lengths are in m, areas in m², volumes in m³,
    ``pixel_size`` in m per pixel. The tables are the stored frames,
    not copies: columns added to them are seen by the methods, `draw`
    and `subset`; rows and agglpy's columns are not changed by hand
    (a `subset` leaves images or agglomerates out).

    Parameters
    ----------
    images, particles, agglomerates, contacts : DataFrame
        The tables, kept as the attributes of the same names.
    origin : Origin
        What the results were made from, for the export record.

    Attributes
    ----------
    images : DataFrame
        One row per analysed image: agglpy's columns, the
        user columns of the sheet, then ``note``.
    particles : DataFrame
        One row per particle, keyed by ``(image, id)``.
    agglomerates : DataFrame
        One row per agglomerate, keyed by ``(image,
        agglomerate_id)``. Ids are unique only within an image
        and change with a new detection or correction.
    contacts : DataFrame
        One row per possible contact: ``image``,
        ``agglomerate_id``, the particle ids ``id_a`` (the larger)
        and ``id_b``, ``inside`` (``id_b`` lies inside ``id_a``).

    See Also
    --------
    agglpy.Collection.analyze : Make the results of a collection.

    Notes
    -----
    See :doc:`/user-guide/how-to/results/index`. Every column of the
    tables with its unit and meaning: :doc:`/reference/result-tables`.
    """

    def __init__(
        self,
        images: pd.DataFrame,
        particles: pd.DataFrame,
        agglomerates: pd.DataFrame,
        contacts: pd.DataFrame,
        origin: Origin,
    ) -> None:
        self.images = images
        self.particles = particles
        self.agglomerates = agglomerates
        self.contacts = contacts
        self._origin = origin

    def __repr__(self) -> str:
        steps = len(self._origin.steps)
        return (
            f"Results({len(self.images)} images, {len(self.particles)} "
            f"particles, {len(self.agglomerates)} agglomerates; {steps} "
            f"subset {'step' if steps == 1 else 'steps'})"
        )

    def summary(
        self,
        by: str | Iterable[str] | None = None,
        *,
        metrics: str | Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Compute the built-in metrics of each group of images, pooled.

        As `agglpy.core.summary` on these tables.

        Parameters
        ----------
        by : str or iterable of str, optional
            ``"image"``, a column of `images` (a sheet column groups
            images directly) or a list of them; None gives one row.
        metrics : str or iterable of str, optional
            Family or column names, in the order given
            (`agglpy.metric_names`); None gives every family,
            ``"structure"`` only when the tables have its columns.

        Returns
        -------
        DataFrame
            One row per group: the `by` columns, ``n_images``, then
            the metrics.

        Raises
        ------
        TableError
            If ``"structure"`` or one of its columns is chosen on
            results without the structure columns (`with_structure`
            adds them), or a `by` column is missing or has the name of
            an output column.
        ParamsError
            If a metric name is unknown.

        See Also
        --------
        agglpy.core.summary : The computation and the metrics.

        Notes
        -----
        Every metric with its unit and meaning:
        :doc:`/reference/summary-statistics`.
        """
        metrics = self._check_structure(metrics)
        return self._core(
            _metrics.summary,
            self.images,
            self.particles,
            self.agglomerates,
            by,
            metrics=metrics,
        )

    def distribution(
        self,
        table: str,
        column: str,
        edges: ArrayLike,
        by: str | Iterable[str] | None = None,
        *,
        closed: str = "right",
        weights: str | Iterable[str] = (),
    ) -> pd.DataFrame:
        """Compute the distribution of a column over size classes.

        As `agglpy.core.distribution` on `images` and one
        of the tables.

        Parameters
        ----------
        table : {"particles", "agglomerates"}
            The table that holds `column`.
        column : str
            The column to classify, e.g. ``"D"`` (m).
        edges : array_like
            Increasing class edges, in the unit of `column` (e.g.
            `agglpy.size_classes`).
        by : str or iterable of str, optional
            As in `summary`.
        closed : {"right", "left"}, default "right"
            Classes ``(a, b]`` or ``[a, b)``.
        weights : str or iterable of str, default ()
            Columns to weight by, e.g. ``"volume"``; each adds one
            ``basis``.

        Returns
        -------
        DataFrame
            A long table: the `by` columns, ``left, mid, right,
            width``, ``basis``, ``amount``, ``fraction``,
            ``cumulative``, ``density``, ``log_density``.

        Raises
        ------
        ParamsError
            If `table` is another name, `edges` or `closed` is
            invalid, or a weight column is called ``"number"``.
        TableError
            If a column is missing or not numeric, a weight is not
            finite on a counted value, or a `by` column has the name
            of an output column.

        Warns
        -----
        ValuesNotCountedWarning
            If values were left out (outside the classes or NaN).

        See Also
        --------
        agglpy.core.distribution : The computation and
            the output columns.
        """
        return self._core(
            distributions.distribution,
            self.images,
            self._table(table),
            column,
            edges,
            by,
            closed=closed,
            weights=weights,
        )

    def subset(
        self,
        *,
        images: pd.Series | str | Sequence[str] | None = None,
        agglomerates: pd.Series | None = None,
        label: str | None = None,
    ) -> "Results":
        """Return a part of the results, the step kept for the export.

        `images` keeps those images with their particles, agglomerates
        and contacts; `agglomerates` keeps those agglomerates with
        their member particles and contacts, and every image (an image
        with nothing left counts as zeros). Both: one step, images
        first. The results it is called on stay as they are.

        Parameters
        ----------
        images : Series of bool or str or sequence of str, optional
            A True / False Series on the index of `images`, e.g.
            ``res.images.series == "a"``, or a name or list of
            names (kept in the order of the results).
        agglomerates : Series of bool, optional
            A True / False Series on the index of `agglomerates`,
            e.g. ``~res.agglomerates.touches_edge``.
        label : str, optional
            Names the step in the export record.

        Returns
        -------
        Results
            New results, their tables renumbered from 0.

        Raises
        ------
        ParamsError
            If neither `images` nor `agglomerates` is given, a name
            is not in these results, or no image is left.
        TableError
            If a mask is not a True / False Series on its
            table's index.
        """
        if images is None and agglomerates is None:
            raise ParamsError("subset needs images= or agglomerates=")
        table, particles, aggls, contacts = (
            self.images,
            self.particles,
            self.agglomerates,
            self.contacts,
        )
        keep = None if images is None else self._image_mask(images)
        if agglomerates is not None:
            # the same rows as images first: both keep an intersection
            particles, aggls = select_agglomerates(
                particles, aggls, agglomerates
            )
            key = ["image", "agglomerate_id"]
            contacts = contacts[
                pd.MultiIndex.from_frame(contacts[key]).isin(
                    pd.MultiIndex.from_frame(aggls[key])
                )
            ]
        if keep is not None:
            if not keep.any():
                raise ParamsError("no image left")
            table = table[keep]
            particles = particles[particles.image.isin(table.image)]
            aggls = aggls[aggls.image.isin(table.image)]
            contacts = contacts[contacts.image.isin(table.image)]
        step = {
            "label": label,
            "images": _kept(table, self.images),
            "agglomerates": _kept(aggls, self.agglomerates),
            "particles": _kept(particles, self.particles),
        }
        names = set(table.image)
        origin = dataclasses.replace(
            self._origin,
            images={
                k: v for k, v in self._origin.images.items() if k in names
            },
            files={k: v for k, v in self._origin.files.items() if k in names},
            steps=(*self._origin.steps, step),
        )
        return Results(
            table.reset_index(drop=True),
            particles.reset_index(drop=True),
            aggls.reset_index(drop=True),
            contacts.reset_index(drop=True),
            origin,
        )

    def with_structure(self, *, min_core_members: int = 7) -> "Results":
        """Return new results with the structure columns added.

        The columns `agglpy.core.structure_properties` adds, image by
        image; lengths are in m. Columns from an earlier call are
        replaced; the results it is called on stay as they are.

        Parameters
        ----------
        min_core_members : int, default 7
            Particles a group of triangles needs to be a core; 3 or
            more.

        Returns
        -------
        Results
            New results with the structure columns.

        Raises
        ------
        ParamsError
            If `min_core_members` is not an integer of 3 or more.

        See Also
        --------
        agglpy.core.structure_properties : The computation.

        Notes
        -----
        `subset` keeps whole agglomerates, so the columns stay valid
        after it; ``segment_id`` then keeps its numbers, while `subset`
        first numbers them from 0. Draw the segments with
        ``draw(what="particles", color_by="segment_type")``. See
        :doc:`/user-guide/explanation/agglomerate-structure`.
        """
        particles: list[pd.DataFrame] = []
        aggls: list[pd.DataFrame] = []
        p_rows = self.particles.groupby("image").indices
        a_rows = self.agglomerates.groupby("image").indices
        c_rows = self.contacts.groupby("image").indices
        none = np.empty(0, dtype=np.intp)
        for name in self.images.image:
            p, a = structure_properties(
                self.particles.iloc[p_rows.get(name, none)],
                self.agglomerates.iloc[a_rows.get(name, none)],
                self.contacts.iloc[c_rows.get(name, none)].drop(
                    columns="image"
                ),
                min_core_members=min_core_members,
            )
            particles.append(p)
            aggls.append(a)
        origin = dataclasses.replace(
            self._origin,
            structure={
                "min_core_members": int(min_core_members),
                "base": "largest member, ties: lower id",
            },
        )
        return Results(
            self.images.copy(),
            _in_order(particles, self.particles),
            _in_order(aggls, self.agglomerates),
            self.contacts.copy(),
            origin,
        )

    def export(
        self,
        folder: PathLike | None = None,
        *,
        tables: Mapping[str, pd.DataFrame] | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Write the tables, their units and a record into a folder.

        Writes ``results.xlsx`` (the sheets ``images``,
        ``agglomerates``, ``particles``, ``contacts``, the extra
        `tables`, then ``units`` and ``info``), ``csv/`` (one CSV per
        table and ``units.csv``) and ``record.yml``, the record of
        where the numbers come from.

        Parameters
        ----------
        folder : str or Path, optional
            The folder to write into; created if missing. A
            folder named for each export is the recommended way;
            None gives ``exports/results`` in the collection, where
            a repeated export needs ``overwrite=True``. A relative
            path is taken from the current working directory.
        tables : mapping of str to DataFrame, optional
            Extra tables made from these results, e.g.
            ``{"summary": res.summary(by="series")}``; written
            after the four, without units. Names: letters, digits,
            ``_`` and ``-``, at most 31 characters (Excel's sheet
            limit).
        overwrite : bool, default False
            Replace an earlier export in `folder`.

        Returns
        -------
        Path
            The folder, absolute.

        Raises
        ------
        ParamsError
            If an extra table is called ``images``,
            ``agglomerates``, ``particles`` or ``contacts``, or
            `folder` lies in the collection's work folder
            ``agglpy/``.
        TableError
            If an extra table's name breaks the rule above, is
            ``info`` or ``units``, or the table is not a DataFrame
            with plain column names.
        OutputExistsError
            If `folder` has an export and `overwrite` is False.
        OutputLockedError
            If a file to replace is open in another program.

        See Also
        --------
        Drawings.export : Drawings of the same results, for a folder
            next to this one.

        Notes
        -----
        See :doc:`/user-guide/how-to/results/exporting`.
        """
        folder = export_folder(self._origin.collection, folder, "results")
        extra = dict(tables or {})
        written = {
            "images": self.images,
            "agglomerates": self.agglomerates,
            "particles": self.particles,
            "contacts": self.contacts,
        }
        for name in written:
            if name in extra:
                raise ParamsError(
                    f"tables: {name!r} is a table of the results; give "
                    "the extra table another name"
                )
        origin = self._origin
        record = {
            "analysis": {
                "analyzed": origin.analyzed,
                "collection": origin.collection.as_posix(),
                "sheet": origin.sheet,
                "unit": "m",
            },
            "images": dict(origin.images),
            "excluded": list(origin.excluded),
            "particle_set": {
                "chosen": origin.particle_set,
                "omitted": list(origin.omitted),
            },
            "subset": list(origin.steps),
        }
        if origin.structure is not None:
            record["structure"] = dict(origin.structure)
        units = {
            "images": {
                c: u for c, u in _IMAGES_UNITS.items() if c in self.images
            },
            "agglomerates": _si_units(self.agglomerates),
            "particles": _si_units(self.particles),
        }
        return write_results(
            folder,
            {**written, **extra},
            record=record,
            units=units,
            overwrite=overwrite,
        )

    def draw(
        self,
        images: str | Sequence[str] | None = None,
        what: Literal["particles", "agglomerates"] = "agglomerates",
        *,
        color_by: Hashable,
        select: pd.Series | None = None,
        image: bool = True,
        image_alpha: float = 1.0,
        background: ColorType | None = "white",
        others: _draw.OthersStyle = "grey",
        cmap: str | Colormap | None = None,
        norm: str | Normalize | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        colors: Mapping[Any, ColorType] | None = None,
        alpha: float = 0.5,
        linewidth: float = 1.0,
        legend: bool | str = True,
        circles: bool = False,
        scale_bar: bool = False,
        window: Window = "region",
    ) -> "Drawings":
        """Draw the particles or agglomerates of each image, in px.

        One colour scale for all drawn images: numbers share one
        `vmin` / `vmax` over the selected values of every image
        (unless given), labels one label → colour mapping, so a series
        compares at a glance (draw one with ``res.subset(images=...)``
        first).

        Parameters
        ----------
        images : str or sequence of str, optional
            A name or list of names; None draws every image.
        what : {"particles", "agglomerates"}, default "agglomerates"
            ``"particles"`` (each particle coloured by a column
            of `particles`) or ``"agglomerates"`` (each
            agglomerate by a column of `agglomerates`).
        color_by : Hashable
            The column of that table that gives the colours.
            A column of `images` has to be merged onto the table
            first.
        select : Series of bool, optional
            A True / False Series on that table's index; the
            others are drawn as thin `others` outlines.
        image : bool, default True
            Draw the image file underneath, read when a figure
            is made.
        image_alpha : float, default 1.0
            Opacity of the image, 0 to 1: below 1 the
            background shows through, e.g. ``background="black",
            image_alpha=0.4`` darkens the image so the circles
            stand out.
        background : color or None, default "white"
            The figure's colour, under the image: any
            matplotlib colour (``"white"``, ``"#FF000033"``, ``(0,
            1, 0, 0.47)`` with values in 0-1) or None for a
            transparent figure.
        others : color, mapping or None, default "grey"
            As in `agglpy.draw.particles`: thin outlines, or
            ``{"color": "grey", "alpha": 0.5}`` to fill them.
        cmap : str or Colormap, optional
            As in `agglpy.draw.particles`.
        norm : {"linear", "log"} or Normalize, optional
            As in `agglpy.draw.particles`: ``"log"`` for a log
            scale.
        vmin : float, optional
            As in `agglpy.draw.particles`; the smallest selected
            value of all drawn images when None.
        vmax : float, optional
            As in `agglpy.draw.particles`; the largest selected
            value of all drawn images when None.
        colors : mapping, optional
            As in `agglpy.draw.particles`.
        alpha : float, default 0.5
            As in `agglpy.draw.particles`.
        linewidth : float, default 1.0
            As in `agglpy.draw.particles`.
        legend : bool or str, default True
            A colorbar or legend in a strip right of the image;
            a string titles it; False draws the figure without the
            strip, the image's size exactly.
        circles : bool, default False
            Also outline every member circle of a coloured
            agglomerate (``what="agglomerates"`` only).
        scale_bar : bool, default False
            Add a scale bar at the lower left of each image
            (`agglpy.draw.scale_bar`).
        window : {"region", "image"} or tuple of int, default "region"
            The area drawn, circles cut at its edge: the
            analysed region (of the params ``analyze()`` used), the
            whole image, or ``(x, y, width, height)`` in px of the
            image, from the top-left pixel ``(x, y)`` on, lying
            inside every drawn image. The colour scale stays that
            of all drawn rows, so a colour means the same in a
            window and in the whole region.

        Returns
        -------
        Drawings
            The figures: image name → figure.

        Raises
        ------
        ParamsError
            If no image or a name not in these results is
            given, `what` is another name, `color_by` is a column
            of `images` only, `image`, `circles` or `scale_bar` is
            not True / False, `circles` comes with
            ``what="particles"``,
            `window` is not a window of every drawn image,
            `alpha` / `image_alpha` is not within 0-1,
            `linewidth` is negative, or an option does not fit the
            column.
        TableError
            If `color_by` is not a column of the table or
            `select` not a True / False Series on its index.

        See Also
        --------
        agglpy.draw.particles : Draw one image's particles.
        agglpy.draw.agglomerates : Draw one image's agglomerates.

        Notes
        -----
        The figures are made when looked at (``d[name]``) or
        exported, not held: a figure changed by hand is saved with
        ``fig.savefig``. See :doc:`/user-guide/how-to/results/drawing`.
        """
        names = (
            list(self.images.image)
            if images is None
            else list(self.images.image[self._image_mask(images)])
        )
        if not names:
            raise ParamsError("no image to draw")
        if what not in _TABLES:
            raise ParamsError(
                f"what must be 'particles' or 'agglomerates', got {what!r}"
            )
        table = self._table(what)
        if color_by not in table.columns:
            if color_by in self.images.columns:
                raise ParamsError(
                    f"{color_by!r} is a column of res.images: merge it onto "
                    f"res.{what} first (res.{what}.merge(res.images"
                    f'[["image", {color_by!r}]])), or draw a series with '
                    "res.subset(images=...)"
                )
            raise TableError(f"no column {color_by!r} in res.{what}")
        if select is None:
            chosen = pd.Series(True, index=table.index)
        elif (
            isinstance(select, pd.Series)
            and pd.api.types.is_bool_dtype(select)
            and select.index.equals(table.index)
        ):
            chosen = select
        else:
            raise TableError(
                f"select must be a True / False Series on res.{what}' "
                f"index, e.g. res.{what}.D > 1e-7"
            )
        if not isinstance(image, bool):
            raise ParamsError(
                "image must be True or False: res.draw reads the image "
                "file itself"
            )
        # the edge's own check, here so no figure is made first
        _draw._Style(alpha, linewidth, image_alpha)
        _draw._others_style(others, linewidth)
        _draw._check_legend(legend)
        for name, value in (("circles", circles), ("scale_bar", scale_bar)):
            if not isinstance(value, bool):
                raise ParamsError(
                    f"{name} must be True or False, got {value!r}"
                )
        if circles and what == "particles":
            raise ParamsError(
                "circles= outlines the members of agglomerates: draw "
                'with what="agglomerates"'
            )
        drawn = table.image.isin(names)
        scale = _draw.color_scale(
            table[color_by][drawn & chosen],
            cmap=cmap,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            colors=colors,
        )
        sheets = {}
        for name, rows in image_rows(self, names).items():
            area = window_bounds(
                window, rows.width, rows.height, rows.region, name
            )
            sheets[name] = sheet(rows, what, table[color_by], chosen, area)
        return Drawings(
            sheets,
            image=image,
            scale_bar=scale_bar,
            background=background,
            collection=self._origin.collection,
            options={
                **scale,
                "image_alpha": image_alpha,
                "others": others,
                "alpha": alpha,
                "linewidth": linewidth,
                "legend": str(color_by) if legend is True else legend,
                # draw.particles takes no circles=
                **({"circles": circles} if what == "agglomerates" else {}),
            },
        )

    def gallery(
        self,
        rows: pd.DataFrame,
        *,
        frame_size: float | None = None,
        caption: Hashable | None = None,
        by: str | Iterable[str] | None = None,
        ncols: int = 6,
        **style: Unpack[GalleryStyle],
    ) -> Figure:
        """Draw chosen agglomerates as square tiles on one scale.

        One tile per row of `rows`, in row order: a frame of the
        same size in m around each agglomerate, centred on its
        bounding box, with the image faded underneath, the
        agglomerate filled and outlined in its colour, its
        neighbours grey and a scale bar on the first tile.

        Parameters
        ----------
        rows : DataFrame
            Rows of `agglomerates`, chosen in pandas (e.g.
            ``res.agglomerates.nlargest(12, "D")``), from these
            results or another `Results` of the same analysis (a
            subset); read by ``image`` and ``agglomerate_id``, not
            by the index. A repeated row is drawn twice.
        frame_size : float, optional
            The tile's side in m, the same for every tile; an
            agglomerate larger than it is cut at the frame. None
            takes the largest bounding-box side of the agglomerates
            in `rows` times 1.1, rounded up to 2 significant digits
            (12.32 µm → 13 µm).
        caption : hashable, optional
            A column of `rows` shown under each tile, formatted
            in pandas first (mathtext works); NaN shows nothing.
            Captions don't wrap: break a long one into lines
            (about 14 characters fit a tile at 10 pt).
        by : str or iterable of str, optional
            As ``summary(by=)``: a column of `rows` or of `images`
            (``"image"``, a sheet column) or a list of them. Each
            group starts a new row of tiles under a heading (its
            values joined by " · "), in order of first appearance;
            one frame size and colour scale for all groups.
        ncols : int, default 6
            Tiles per row; fewer rows give fewer columns.
        **style
            `draw`'s styling options, the same names and meanings,
            with the gallery's defaults: ``color_by="member_count"``
            (a column of `rows`; NaN drawn as a neighbour),
            ``cmap="plasma"`` (numbers only), ``norm`` linear
            (``"log"`` for a log scale), ``vmin`` / ``vmax`` from
            the values in `rows`, ``colors=None``, ``alpha=0.6``,
            ``linewidth=0.5`` (points), ``others={"color":
            "#3c3c3c", "alpha": 0.5}``, ``circles=True``,
            ``image_alpha=0.35``, ``background="white"``,
            ``legend=True`` (a colorbar below, titled with the
            column name; a legend for labels), ``scale_bar=True``.

        Returns
        -------
        Figure
            A matplotlib figure, shown in a notebook as the last
            expression of a cell; save it with ``fig.savefig``.

        Raises
        ------
        TableError
            If `rows` is not a DataFrame with ``image`` and
            ``agglomerate_id`` without missing values, holds
            agglomerates not in these results, or `caption`,
            `color_by` or a `by` column is missing.
        ParamsError
            If `rows` is empty, `frame_size` is not a number > 0,
            `ncols` not an integer >= 1, a style option is unknown,
            is ``select`` / ``window`` / ``what`` / ``image``, or
            has a wrong value (as in `draw`).
        FileNotFoundError
            If an image file is gone.
        ImageError
            If an image file no longer has the analysed size.

        See Also
        --------
        draw : One figure per image.
        agglpy.draw.scale_bar : A scale bar on any image axes.

        Notes
        -----
        Every check comes before the first image is read; each image
        file is read once. A tile shows the analysed region only:
        beyond it, and beyond the image, `background` fills it.
        Neighbours are the agglomerates of the results the gallery
        is called on: ``res.subset(...).gallery(rows)`` leaves out
        those not in the subset.

        The figure is a plain matplotlib figure, 30 mm per tile:

        - ``fig.axes[:len(rows)]`` are the tiles in layout order (by
          group with `by`, else the row order);
        - fonts: ``with mpl.rc_context({"font.size": 8}):`` around
          the call, or a style sheet;
        - the scale bar: restyle it through
          ``fig.findobj(lambda a: a.get_gid() == "agglpy scale
          bar")``, or draw with ``scale_bar=False`` and add one with
          ``agglpy.draw.scale_bar(fig.axes[0], pixel_size)``;
        - ``ax.spines[:].set_visible(False)`` removes a tile's
          outline;
        - two galleries to compare need the same `frame_size` (and
          `vmin` / `vmax`).

        Print at any resolution with ``fig.savefig("gallery.png",
        dpi=300)``.
        """
        return gallery(
            self,
            rows,
            frame_size=frame_size,
            caption=caption,
            by=by,
            ncols=ncols,
            style=style,
        )

    def _image_mask(
        self, images: pd.Series | str | Sequence[str]
    ) -> pd.Series:
        """Turn ``images=`` of `subset` into a mask on `images`."""
        if isinstance(images, pd.Series):
            if (
                not images.index.equals(self.images.index)
                or images.isna().any()
                or not pd.api.types.is_bool_dtype(images)
            ):
                raise TableError(
                    "images must be a True / False Series on res.images' "
                    "index, e.g. res.images.series == 'a'"
                )
            return images
        names = [images] if isinstance(images, str) else list(images)
        present = set(self.images.image)
        for name in names:
            if name in present:
                continue
            if name in self._origin.names:
                raise ParamsError(
                    f"{name!r} is not in these results: {self._why_not(name)}"
                )
            raise ParamsError(f"no image {name!r} in the collection")
        return self.images.image.isin(names)

    def _why_not(self, name: str) -> str:
        """Say why a sheet image is not in these results."""
        origin = self._origin
        if any(e["image"] == name for e in origin.excluded):
            return "excluded on the sheet"
        for e in origin.omitted:
            if e["image"] == name:
                return (
                    f"omitted by particle_set={origin.particle_set!r} "
                    f"({e['reason']})"
                )
        return "left out by an earlier subset"

    def _check_structure(
        self, metrics: str | Iterable[str] | None
    ) -> list[str] | None:
        """Read the metric names once.

        Refuse the family ``"structure"`` or one of its columns on
        results without the structure columns.
        """
        if metrics is None:
            return None
        chosen = names(metrics, "metrics")
        present = set(PARTICLE_COLUMNS) <= set(self.particles.columns) and set(
            AGGLOMERATE_COLUMNS
        ) <= set(self.agglomerates.columns)
        structure = set(_metrics._FAMILIES["structure"])
        if structure & set(_metrics._expand(chosen)) and not present:
            raise TableError(
                "metrics 'structure' needs the structure columns: call "
                "res.with_structure() first"
            )
        return chosen

    def _table(self, name: str) -> pd.DataFrame:
        if name not in _TABLES:
            raise ParamsError(
                f"table must be 'particles' or 'agglomerates', got {name!r}"
            )
        table: pd.DataFrame = getattr(self, name)
        return table

    @staticmethod
    def _core(
        function: Callable[..., pd.DataFrame], *args: object, **kwargs: object
    ) -> pd.DataFrame:
        """Call a core function, its warnings at the user's line."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = function(*args, **kwargs)
        # 4: past reemit, this helper and the public method
        reemit(caught, stacklevel=4)
        return out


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


def _in_order(parts: list[pd.DataFrame], of: pd.DataFrame) -> pd.DataFrame:
    """Join `parts` (row subsets of `of`) in the rows' order."""
    joined = pd.concat(parts)
    # The index of each part is the rows' index in ``of``.
    position = of.index.get_indexer(joined.index)
    return joined.iloc[np.argsort(position, kind="stable")]


def _kept(table: pd.DataFrame, of: pd.DataFrame) -> dict[str, int]:
    return {"kept": len(table), "of": len(of)}


def _si_units(table: pd.DataFrame) -> dict[str, str]:
    """Return the SI unit of each of agglpy's columns in `table`."""
    dimensions = {**_GEOMETRY, **DIMENSIONS}
    return {
        column: _SI[dimensions[column]]
        for column in table.columns
        if dimensions.get(column, 0) > 0
    }
