"""res.gallery: one tile per chosen agglomerate, one physical scale.

On analysis_col: D7-017 two single discs at 2.5 nm per px, D7-018 a
touching pair and a single at 5.12 nm per px (Zeiss tag: 1 µm per
1024 px on a 200 px image).
"""

import warnings
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
import tifffile
from matplotlib.collections import EllipseCollection, PathCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from PIL import Image

import agglpy.app._sheets as sheets
from agglpy._notebook import ShownFigure
from agglpy.app import Collection, Gallery
from agglpy.app._gallery import round_up
from agglpy.app._results import Results
from agglpy.errors import (
    ImageError,
    OutputExistsError,
    OutputLockedError,
    ParamsError,
    TableError,
)

from support.render import render

GREY = to_rgba("#3c3c3c", 0.5)


@pytest.fixture
def res(analysis_col: Collection) -> Results:
    return analysis_col.analyze(progress=False)


def _cut(col: Collection, bottom_fraction: float) -> Results:
    col.set_params(region={"bottom_fraction": bottom_fraction})
    with warnings.catch_warnings():
        # outdated detections, circles outside the region
        warnings.simplefilter("ignore")
        return col.analyze(progress=False)


def _boxes(res: Results, rows: pd.DataFrame) -> list[tuple[float, ...]]:
    """Per row: the object's bounding-box centre in px and side in m."""
    out = []
    size = res.images.set_index("image").pixel_size
    for image, aid in zip(rows.image, rows.agglomerate_id, strict=True):
        p = res.particles[
            (res.particles.image == image)
            & (res.particles.agglomerate_id == aid)
        ]
        x0, x1 = (p.x - p.r).min(), (p.x + p.r).max()
        y0, y1 = (p.y - p.r).min(), (p.y + p.r).max()
        s = size[image]
        out.append(
            ((x0 + x1) / 2 / s, (y0 + y1) / 2 / s, max(x1 - x0, y1 - y0))
        )
    return out


def _centre(ax) -> tuple[float, float]:
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return (x0 + x1) / 2, (y0 + y1) / 2


def _tile(fig: Figure, ax) -> np.ndarray:
    """The rendered pixels of one tile."""
    image = render(fig)
    box = ax.get_window_extent()
    height = image.shape[0]
    rows = slice(max(round(height - box.y1), 0), round(height - box.y0))
    return image[rows, round(box.x0) : round(box.x1)]


def _row(res: Results, image: str, x_px: float) -> pd.DataFrame:
    """The agglomerate of `image` with a particle nearest to `x_px`."""
    size = res.images.set_index("image").pixel_size[image]
    p = res.particles[res.particles.image == image]
    aid = p.agglomerate_id[(p.x / size - x_px).abs().idxmin()]
    ag = res.agglomerates
    return ag[(ag.image == image) & (ag.agglomerate_id == aid)]


def test_round_up_two_digits() -> None:
    assert round_up(12.32e-6) == 1.3e-5
    assert round_up(0.237e-6) == 2.4e-7
    assert round_up(1.2e-5) == 1.2e-5  # already 2 digits: unchanged
    assert round_up(9.99e-7) == 1e-6


def test_one_tile_per_row_centred_on_its_object(res: Results) -> None:
    rows = res.agglomerates
    fig = res.gallery(rows)
    assert isinstance(fig, ShownFigure)
    tiles = fig.axes[: len(rows)]
    for ax, (x, y, _) in zip(tiles, _boxes(res, rows), strict=True):
        assert _centre(ax) == (pytest.approx(x), pytest.approx(y))
    back = res.gallery(rows.iloc[::-1])
    assert [_centre(ax) for ax in back.axes[: len(rows)]] == [
        _centre(ax) for ax in tiles[::-1]
    ]


def test_default_frame_size_one_scale(res: Results) -> None:
    rows = res.agglomerates
    side = round_up(1.1 * max(s for *_, s in _boxes(res, rows)))
    size = res.images.set_index("image").pixel_size
    fig = res.gallery(rows)
    for ax, image in zip(fig.axes, rows.image, strict=False):
        x0, x1 = ax.get_xlim()
        assert (x1 - x0) * size[image] == pytest.approx(side)
    fig = res.gallery(rows, frame_size=200e-9)
    spans = {
        image: ax.get_xlim()[1] - ax.get_xlim()[0]
        for ax, image in zip(fig.axes, rows.image, strict=False)
    }
    assert spans["D7-017"] == pytest.approx(80)
    assert spans["D7-018"] == pytest.approx(200 / 5.12)


def test_frame_past_the_image_edge_shows_background(res: Results) -> None:
    rows = _row(res, "D7-017", 60)  # its disc lies at x = 60 px
    # 160 px wide: x from -20, the left 12 % beyond the image
    fig = res.gallery(
        rows,
        frame_size=400e-9,
        background="red",
        image_alpha=1.0,
        legend=False,
        scale_bar=False,
    )
    tile = _tile(fig, fig.axes[0])
    height, width = tile.shape[:2]
    np.testing.assert_array_equal(
        tile[height // 2, int(0.05 * width)], [255, 0, 0, 255]
    )
    assert (tile[height // 2, width // 2, :3] != [255, 0, 0]).any()


def test_only_the_analysed_region(analysis_col: Collection) -> None:
    res = _cut(analysis_col, 0.1)  # region 144 px high
    rows = _row(res, "D7-017", 150)  # disc at y = 110.7 px
    # 80 px: y up to 150.7, the bottom 9 % below the region
    fig = res.gallery(
        rows,
        frame_size=200e-9,
        background="red",
        image_alpha=1.0,
        legend=False,
        scale_bar=False,
    )
    tile = _tile(fig, fig.axes[0])
    height, width = tile.shape[:2]
    np.testing.assert_array_equal(
        tile[int(0.97 * height), int(0.1 * width)], [255, 0, 0, 255]
    )
    assert (tile[int(0.8 * height), int(0.1 * width), :3] != 255).any()


def test_a_frame_outside_the_region_shows_background(
    analysis_col: Collection,
) -> None:
    # region 104 px high: D7-017's second disc (y 96.5-124.9) reaches
    # into it, its centre (y 110.7) lies below it
    res = _cut(analysis_col, 0.35)
    rows = _row(res, "D7-017", 150)
    fig = res.gallery(rows, frame_size=10e-9, background="red")
    (ax, _bar) = fig.axes
    assert not ax.images  # no pixel of the region in the frame
    tile = _tile(fig, ax)
    assert (tile[tile.shape[0] // 2, tile.shape[1] // 2, :3] != 255).any()


def test_neighbours_are_others(res: Results) -> None:
    ag = res.agglomerates
    pair = ag[(ag.image == "D7-018") & (ag.member_count == 2)]
    # 1 µm: about 195 px, the single beside the pair inside
    fig = res.gallery(pair, frame_size=1e-6)
    filled = [
        c
        for c in fig.axes[0].collections
        if isinstance(c, EllipseCollection)
        and len(c.get_facecolors())
        and np.allclose(c.get_facecolors(), GREY)
    ]
    assert len(filled) == 1 and len(filled[0].get_offsets()) == 1
    # a subset without the single shows no neighbour
    sub = res.subset(agglomerates=ag.member_count == 2)
    fig = sub.gallery(pair, frame_size=1e-6)
    assert not [
        c
        for c in fig.axes[0].collections
        if isinstance(c, EllipseCollection)
        and len(c.get_facecolors())
        and np.allclose(c.get_facecolors(), GREY)
    ]


def test_caption_and_by(res: Results) -> None:
    rows = res.agglomerates.assign(
        cap="n = " + res.agglomerates.member_count.astype(str)
    )
    rows.loc[rows.index[0], "cap"] = None
    fig = res.gallery(rows, caption="cap", by="image")
    texts = [t.get_text() for t in fig.texts]
    assert texts[0] == "D7-017" and "D7-018" in texts
    assert "n = 2" in texts
    assert "None" not in texts and "nan" not in texts
    # D7-018's tiles start a new row
    first_018 = list(rows.image).index("D7-018")
    tiles = fig.axes[: len(rows)]
    assert tiles[first_018].get_position().x0 == tiles[0].get_position().x0
    fig = res.gallery(rows, by=["series", "flow_rate"])  # from res.images
    (heading,) = (t.get_text() for t in fig.texts)
    assert heading.startswith("a · 2500")


def _key(fig: Figure, n: int):
    (key,) = fig.axes[n:]
    return key


def test_colour_scale_from_rows(res: Results) -> None:
    rows = res.agglomerates
    n = len(rows)
    key = _key(res.gallery(rows), n)
    assert key.get_xlim() == (
        pytest.approx(rows.member_count.min()),
        pytest.approx(rows.member_count.max()),
    )
    assert key.get_xlabel() == "member_count [-]"
    # the gallery's texts take font.size, not the drawings' key size
    tick = key.get_xticklabels()[0]
    assert tick.get_fontsize() == pytest.approx(mpl.rcParams["font.size"])
    # agglpy's columns get their SI unit, own columns keep the name
    key = _key(res.gallery(rows, color_by="D"), n)
    assert key.get_xlabel().startswith("D [$\\times10^{")
    assert key.get_xlabel().endswith("$ m]")
    um = rows.assign(D_um=rows.D * 1e6)
    assert _key(res.gallery(um, color_by="D_um"), n).get_xlabel() == "D_um"
    key = _key(res.gallery(rows, vmin=1, vmax=10, legend="n"), n)
    assert key.get_xlim() == (pytest.approx(1), pytest.approx(10))
    assert key.get_xlabel() == "n"
    key = _key(res.gallery(rows, norm="log"), n)
    assert key.xaxis.get_scale() == "log"
    assert len(res.gallery(rows, legend=False).axes) == n


def test_label_column_gets_a_legend_below(res: Results) -> None:
    ag = res.agglomerates
    rows = ag.assign(kind=np.where(ag.member_count > 1, "pair", "single"))
    fig = res.gallery(rows, color_by="kind")
    legend = _key(fig, len(rows)).get_legend()
    assert [t.get_text() for t in legend.get_texts()] == ["pair", "single"]


def test_log_scale_on_a_nullable_column(res: Results) -> None:
    # the neighbours of each tile have no value: <NA> in an Int64 column
    rows = res.agglomerates.astype({"member_count": "Int64"})
    fig = res.gallery(rows, frame_size=1e-6, norm="log")
    assert len(fig.axes) == len(rows) + 1  # and the colorbar


def test_log_scale_without_positive_values(res: Results) -> None:
    rows = res.agglomerates.assign(v=0.0)
    fig = res.gallery(rows, color_by="v", norm="log")
    assert len(fig.axes) == len(rows)  # no colorbar
    for ax in fig.axes:
        assert not [c for c in ax.collections if isinstance(c, PathCollection)]


def test_defaults(res: Results) -> None:
    rows = res.agglomerates
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the gallery warns about nothing
        fig = res.gallery(rows)
    first = fig.axes[0]
    assert first.images[0].get_alpha() == 0.35
    assert first.images[0].get_interpolation() == "antialiased"
    members = [
        c
        for c in first.collections
        if isinstance(c, EllipseCollection) and c.get_linewidths()[0] == 0.5
    ]
    assert members  # circles=True at 0.5 pt

    def bars(ax) -> list:
        return ax.findobj(lambda a: a.get_gid() == "agglpy scale bar")

    assert bars(first)
    assert not any(bars(ax) for ax in fig.axes[1 : len(rows)])
    assert fig.dpi == 200


def test_rows_by_keys_not_index(res: Results) -> None:
    rows = res.agglomerates.sort_values("D", ascending=False)
    rows = pd.concat([rows, rows.iloc[:1]])
    rows.index = [f"r{i}" for i in range(len(rows))]
    fig = res.gallery(rows)
    tiles = fig.axes[: len(rows)]
    assert len(tiles) == len(rows)
    for ax, (x, y, _) in zip(tiles, _boxes(res, rows), strict=True):
        assert _centre(ax) == (pytest.approx(x), pytest.approx(y))


def test_nan_color_by_drawn_as_others(res: Results) -> None:
    rows = res.agglomerates.assign(v=1.0)
    rows.loc[rows.index[0], "v"] = np.nan
    fig = res.gallery(rows, color_by="v")

    def fills(ax) -> list:
        return [c for c in ax.collections if isinstance(c, PathCollection)]

    assert not fills(fig.axes[0])
    assert fills(fig.axes[1])


def test_rows_from_a_subset(res: Results) -> None:
    sub = res.subset(images="D7-018")
    fig = res.gallery(sub.agglomerates)
    assert len(fig.axes) == len(sub.agglomerates) + 1  # and the colorbar


def _unknown_keys(n: int) -> pd.DataFrame:
    return pd.DataFrame({"image": "X", "agglomerate_id": range(1, n + 1)})


def _key_as(res: Results, value: object) -> pd.DataFrame:
    """The first row with agglomerate_id alue (0.6 must not match 0)."""
    rows = res.agglomerates.iloc[:1].astype({"agglomerate_id": object})
    rows.loc[rows.index[0], "agglomerate_id"] = value
    return rows


def _nan_key(res: Results) -> pd.DataFrame:
    rows = res.agglomerates.astype({"agglomerate_id": float})
    rows.loc[rows.index[0], "agglomerate_id"] = np.nan
    return rows


@pytest.mark.parametrize(
    "call, error, match",
    [
        (lambda r: r.gallery([1, 2]), TableError, "rows must be a DataFrame"),
        (
            lambda r: r.gallery(r.agglomerates.drop(columns="image")),
            TableError,
            "image, agglomerate_id",
        ),
        (lambda r: r.gallery(r.agglomerates.iloc[:0]), ParamsError, "no rows"),
        (lambda r: r.gallery(_nan_key(r)), TableError, "missing values"),
        (lambda r: r.gallery(_unknown_keys(7)), TableError, "and 2 more"),
        (lambda r: r.gallery(_key_as(r, 0.6)), TableError, "whole numbers"),
        (lambda r: r.gallery(_key_as(r, "1")), TableError, "whole numbers"),
        (
            lambda r: r.gallery(r.agglomerates, frame_size=0),
            ParamsError,
            "frame_size must be a number > 0",
        ),
        (
            lambda r: r.gallery(r.agglomerates, frame_size=True),
            ParamsError,
            "frame_size",
        ),
        (
            lambda r: r.gallery(r.agglomerates, caption="no"),
            TableError,
            "caption",
        ),
        (
            lambda r: r.gallery(r.agglomerates, caption=["D"]),
            TableError,
            "caption: no column",
        ),
        (
            lambda r: r.gallery(r.agglomerates, color_by=["D"]),
            TableError,
            "color_by: no column",
        ),
        (lambda r: r.gallery(r.agglomerates, by="no"), TableError, "by"),
        (
            lambda r: r.gallery(r.agglomerates, ncols=0),
            ParamsError,
            "ncols must be an integer >= 1",
        ),
        (
            lambda r: r.gallery(r.agglomerates, ncols=1.5),
            ParamsError,
            "ncols",
        ),
        (
            lambda r: r.gallery(r.agglomerates, select=None),
            ParamsError,
            "pick the rows in pandas",
        ),
        (
            lambda r: r.gallery(r.agglomerates, window="image"),
            ParamsError,
            "frame_size=",
        ),
        (
            lambda r: r.gallery(r.agglomerates, what="particles"),
            ParamsError,
            "draws agglomerates",
        ),
        (
            lambda r: r.gallery(r.agglomerates, image=False),
            ParamsError,
            "image_alpha=0",
        ),
        (
            lambda r: r.gallery(r.agglomerates, colour="red"),
            ParamsError,
            "allowed: alpha, background",
        ),
        (
            lambda r: r.gallery(r.agglomerates, color_by="no"),
            TableError,
            "color_by",
        ),
        (
            lambda r: r.gallery(r.agglomerates, others={"edge": "k"}),
            ParamsError,
            "others takes the keys",
        ),
        (
            lambda r: r.gallery(r.agglomerates, legend=None),
            ParamsError,
            "legend must be True, False or a title",
        ),
        (
            lambda r: r.gallery(r.agglomerates, circles="yes"),
            ParamsError,
            "circles must be True or False",
        ),
    ],
)
def test_checks(res: Results, call, error, match) -> None:
    with pytest.raises(error, match=match):
        call(res)


def test_checks_come_before_reading_images(
    res: Results, analysis_col: Collection
) -> None:
    (analysis_col.folder.parent / "images" / "D7-017.tif").unlink()
    with pytest.raises(ParamsError, match="ncols"):
        res.gallery(res.agglomerates, ncols=0)


def test_missing_or_resized_image(
    res: Results, analysis_col: Collection
) -> None:
    path = analysis_col.folder.parent / "images" / "D7-017.tif"
    path.unlink()
    with pytest.raises(FileNotFoundError, match=r"D7-017\.tif"):
        res.gallery(res.agglomerates)
    tifffile.imwrite(path, np.zeros((80, 100), np.uint8))
    with pytest.raises(ImageError, match="now 100 x 80 px"):
        res.gallery(res.agglomerates)


def test_each_image_read_once(
    res: Results, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    read = sheets.read_image

    def counted(path):
        calls.append(path.name)
        return read(path)

    monkeypatch.setattr(sheets, "read_image", counted)
    rows = res.agglomerates
    res.gallery(pd.concat([rows, rows]))
    assert sorted(calls) == ["D7-017.tif", "D7-018.tif"]


def test_gallery_export_default_folder_and_name(
    res: Results, analysis_col: Collection
) -> None:
    g = res.gallery(res.agglomerates)
    assert isinstance(g, Gallery)
    path = g.export()
    folder = (analysis_col.folder / "exports" / "galleries").resolve()
    assert path == folder / "gallery.png"
    # the figure as shown: 200 dpi (matplotlib cuts to whole px)
    width, height = g.get_size_inches() * 200
    with Image.open(path) as png:
        assert png.size == (
            pytest.approx(width, abs=1),
            pytest.approx(height, abs=1),
        )
    with pytest.raises(OutputExistsError, match=r"gallery\.png"):
        g.export()
    path.write_bytes(b"old")
    assert g.export(overwrite=True) == path
    assert path.read_bytes() != b"old"
    # no temporary files left
    assert [p.name for p in folder.iterdir()] == ["gallery.png"]


def test_gallery_export_folder_name_dpi(res: Results, tmp_path: Path) -> None:
    g = res.gallery(res.agglomerates)
    assert g.export(tmp_path / "a", name="largest") == (
        tmp_path / "a" / "largest.png"
    )
    # a name with the extension gives the same file
    with pytest.raises(OutputExistsError, match=r"largest\.png"):
        g.export(tmp_path / "a", name="largest.png")
    large = g.export(tmp_path / "b", dpi=400)
    with Image.open(tmp_path / "a" / "largest.png") as small:
        with Image.open(large) as png:
            assert png.size[0] == pytest.approx(2 * small.size[0], abs=1)
    for name in ("", "x/y", "a\\b", "a:b", "a*b", "a\tb", ".png", "..", 3):
        with pytest.raises(ParamsError, match="name must be a file name"):
            g.export(tmp_path / "c", name=name)
    with pytest.raises(ParamsError, match="dpi must be a number > 0"):
        g.export(tmp_path / "c", dpi=0)
    assert not (tmp_path / "c").exists()


def test_gallery_export_refuses_the_work_folder(
    res: Results, analysis_col: Collection
) -> None:
    g = res.gallery(res.agglomerates)
    with pytest.raises(ParamsError, match="work folder"):
        g.export(analysis_col.folder / "agglpy" / "galleries")


def test_gallery_export_locked_png_changes_nothing(
    res: Results, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = res.gallery(res.agglomerates)
    path = g.export(tmp_path)
    before = path.read_bytes()
    rename = Path.rename

    def locked(self: Path, target: Path) -> Path:
        if self.name == "gallery.png":  # open in an image viewer
            raise PermissionError(13, "in use", str(self))
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", locked)
    with pytest.raises(OutputLockedError, match=r"gallery\.png"):
        g.export(tmp_path, overwrite=True, dpi=100)
    assert path.read_bytes() == before
