"""``res.draw``: one figure per image, one colour scale, made on access.

``Drawings.export`` writes one PNG per image; a notebook shows four.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from matplotlib.axes import Axes
from matplotlib.collections import EllipseCollection
from matplotlib.figure import Figure
from matplotlib.text import Text
from PIL import Image

from agglpy import _yaml
from agglpy.app import Collection, Drawings
from agglpy.app._results import Results
from agglpy.errors import (
    ImageError,
    OutputExistsError,
    OutputLockedError,
    ParamsError,
    TableError,
)
from agglpy.io import read_particles

from support.collection import DISCS, HCT, work, write_disc_image
from support.render import render


@pytest.fixture
def res(analysis_col: Collection) -> Results:
    return analysis_col.analyze(progress=False)


def _strip(fig: Figure) -> Axes:
    (strip,) = (a for a in fig.axes if a.get_label() == "agglpy legend")
    return strip


def _norm(fig: Figure) -> tuple[float, float]:
    """The range of the colorbar in the strip."""
    (bar,) = _strip(fig).child_axes
    low, high = bar.get_ylim()
    return float(low), float(high)


def _legend(fig: Figure) -> list[str]:
    key = _strip(fig).get_legend()
    return [t.get_text() for t in key.get_texts()]


@pytest.mark.parametrize(
    "color_by, title",
    [
        ("D", "D [m]"),
        ("area", "area [m²]"),
        ("member_count", "member_count [-]"),
        ("D_um", "D_um"),  # an own column: its name alone
    ],
)
def test_colorbar_title_has_the_si_unit(
    res: Results, color_by: str, title: str
) -> None:
    res.agglomerates["D_um"] = res.agglomerates.D * 1e6
    (bar,) = _strip(res.draw(color_by=color_by)["D7-017"]).child_axes
    assert bar.get_ylabel() == title


def test_labels_and_own_titles_have_no_unit(res: Results) -> None:
    # touches_edge is agglpy's, but drawn as labels: a legend
    fig = res.draw(color_by="touches_edge")["D7-017"]
    assert _strip(fig).get_legend().get_title().get_text() == "touches_edge"
    (bar,) = _strip(
        res.draw(color_by="D", legend="D [µm]")["D7-017"]
    ).child_axes
    assert bar.get_ylabel() == "D [µm]"


def test_one_scale_over_the_drawn_images(res: Results) -> None:
    d = res.draw(color_by="D")
    assert isinstance(d, Drawings)
    assert _norm(d["D7-017"]) == _norm(d["D7-018"])
    assert _norm(d["D7-017"]) == pytest.approx(
        (res.agglomerates.D.min(), res.agglomerates.D.max())
    )
    res.agglomerates["kind"] = np.where(
        res.agglomerates.member_count > 1, "pair", "single"
    )
    d = res.draw(color_by="kind")
    # D7-017 has only single discs and still lists "pair"
    assert _legend(d["D7-017"]) == _legend(d["D7-018"]) == ["pair", "single"]
    assert list(d) == ["D7-017", "D7-018", "D7-019"]
    assert "D7-020" not in d and len(d) == 3
    assert repr(d) == "Drawings(3 images: D7-017, D7-018, D7-019)"
    with pytest.raises(KeyError, match="D7-020"):
        d["D7-020"]
    # a new figure on each access, none held
    assert d["D7-018"] is not d["D7-018"]


def test_draw_takes_norm_strings(res: Results) -> None:
    (bar,) = _strip(res.draw(color_by="D", norm="log")["D7-018"]).child_axes
    assert bar.yaxis.get_scale() == "log"


def test_draw_circles(res: Results) -> None:
    fig = res.draw("D7-018", color_by="D", circles=True)["D7-018"]
    (circles,) = (
        c for c in fig.axes[0].collections if isinstance(c, EllipseCollection)
    )
    assert len(circles.get_offsets()) == 3  # the pair and the single
    with pytest.raises(ParamsError, match="circles= outlines the members"):
        res.draw(what="particles", color_by="D", circles=True)


def _scale_label(fig: Figure) -> str:
    (text,) = (
        t for t in fig.findobj(Text) if t.get_gid() == "agglpy scale bar"
    )
    return text.get_text()


def test_draw_scale_bar(res: Results) -> None:
    d = res.draw(color_by="D", scale_bar=True)
    assert _scale_label(d["D7-017"]) == "100 nm"  # 200 px x 2.5 nm
    # the Zeiss tag: 1 µm per 1024 px, so 200 px are 1024 nm
    assert _scale_label(d["D7-018"]) == "200 nm"
    plain = res.draw(color_by="D")["D7-017"]
    assert not plain.findobj(lambda a: a.get_gid() == "agglpy scale bar")
    with pytest.raises(ParamsError, match="scale_bar must be True or False"):
        res.draw(color_by="D", scale_bar="yes")


def test_px_round_trip(res: Results, analysis_col: Collection) -> None:
    # color_by="r": the colours come from m, the circles stay in px
    d = res.draw("D7-018", what="particles", color_by="r", image=False)
    assert list(d) == ["D7-018"]
    (ax, _) = d["D7-018"].axes
    (fills,) = (c for c in ax.collections if len(c.get_offsets()) == 3)
    # _widths: half the diameters (get_widths needs matplotlib 3.9)
    drawn = np.column_stack([fills.get_offsets(), fills._widths])
    stored = read_particles(
        work(analysis_col, "D7-018") / "particles_corrected.csv"
    )
    expected = stored[["x", "y", "r"]].to_numpy()
    np.testing.assert_allclose(
        np.sort(drawn, axis=0), np.sort(expected, axis=0), rtol=0, atol=1e-9
    )


def test_draw_refuses_before_rendering(res: Results) -> None:
    with pytest.raises(ParamsError, match=r"column of res.images.*merge"):
        res.draw(color_by="flow_rate")
    with pytest.raises(ParamsError, match="what"):
        res.draw(what="images", color_by="D")  # type: ignore[arg-type]
    with pytest.raises(
        TableError, match=r"no column 'Q' in res\.agglomerates"
    ):
        res.draw(color_by="Q")
    with pytest.raises(ParamsError, match="no image 'X'"):
        res.draw("X", color_by="D")
    with pytest.raises(ParamsError, match="no image to draw"):
        res.draw([], color_by="D")
    with pytest.raises(TableError, match="select"):
        res.draw(color_by="D", select=res.particles.D > 0)
    # the shared scale's checks: labels take no vmin
    res.agglomerates["kind"] = "single"
    with pytest.raises(ParamsError, match="vmin"):
        res.draw(color_by="kind", vmin=0)
    with pytest.raises(ParamsError, match="image_alpha"):
        res.draw(color_by="D", image_alpha=2)
    with pytest.raises(ParamsError, match="reads the image file"):
        res.draw(color_by="D", image=np.zeros((160, 200), np.uint8))
    with pytest.raises(ParamsError, match="others takes the keys"):
        res.draw(color_by="D", others={"edge": "k"})
    with pytest.raises(ParamsError, match="legend must be True, False"):
        res.draw(color_by="D", legend=None)


def test_image_underneath_read_on_access(
    res: Results, analysis_col: Collection
) -> None:
    d = res.draw("D7-017", color_by="D")
    (ax, _) = d["D7-017"].axes
    assert len(ax.images) == 1  # the image underneath
    plain = render(d["D7-017"])[5, 5, :3].astype(float)
    dimmed = res.draw(
        "D7-017", color_by="D", background="black", image_alpha=0.4
    )
    np.testing.assert_allclose(
        render(dimmed["D7-017"])[5, 5, :3], 0.4 * plain, atol=1
    )
    images = analysis_col.folder.parent / "images"
    (images / "D7-017.tif").unlink()
    assert "D7-017" in d  # without making a figure
    # image=False never reads the file
    for background in ("white", "#FF000033", (0, 1, 0, 0.47), None):
        fig = res.draw(
            "D7-017", color_by="D", image=False, background=background
        )["D7-017"]
        assert not fig.axes[0].images
    with pytest.raises(FileNotFoundError, match=r"D7-017\.tif"):
        d["D7-017"]
    tifffile.imwrite(images / "D7-017.tif", np.zeros((80, 100), np.uint8))
    with pytest.raises(
        ImageError, match=r"now 100 x 80 px, analysed at 200 x 160.*analyze"
    ):
        d["D7-017"]


def test_added_column_and_select_can_be_drawn(res: Results) -> None:
    res.agglomerates["dense"] = res.agglomerates.member_count > 1
    single = res.agglomerates.member_count == 1
    d = res.draw(color_by="dense", select=single)
    assert _legend(d["D7-018"]) == ["False", "True"]
    # changing the table afterwards does not change the drawings
    del res.agglomerates["dense"]
    assert isinstance(d["D7-018"], Figure)


def _images(analysis_col: Collection) -> Path:
    return analysis_col.folder.parent / "images"


def test_drawings_export_one_png_per_image(
    res: Results, tmp_path: Path
) -> None:
    d = res.draw(color_by="D", legend=False)
    folder = tmp_path / "png" / "a"
    paths = d.export(folder)
    assert [p.name for p in paths] == [
        "D7-017.png",
        "D7-018.png",
        "D7-019.png",
    ]
    with Image.open(paths[0]) as png:
        assert png.size == (200, 160)  # pixel for pixel, no strip
    assert len(d["D7-017"].axes) == 1
    with pytest.raises(OutputExistsError, match=r"D7-017\.png"):
        d.export(folder)
    before = paths[1].read_bytes()
    paths[1].write_bytes(b"old")
    assert d.export(folder, overwrite=True) == paths
    assert paths[1].read_bytes() == before  # replaced by the drawing
    # no temporary files left
    assert sorted(p.name for p in folder.iterdir()) == [p.name for p in paths]
    # dpi=288: 4 times as wide and high, the checks as before
    with pytest.raises(OutputExistsError, match=r"D7-017\.png"):
        d.export(folder, dpi=288)
    large = d.export(tmp_path / "png" / "b", dpi=288)
    with Image.open(large[0]) as png:
        assert png.size == (800, 640)
    with pytest.raises(ParamsError, match="dpi must be a number > 0"):
        d.export(tmp_path / "png" / "c", dpi=0)
    assert not (tmp_path / "png" / "c").exists()


def test_drawings_export_stops_on_a_missing_or_changed_image(
    res: Results, analysis_col: Collection, tmp_path: Path
) -> None:
    d = res.draw(color_by="D")
    images = _images(analysis_col)
    (images / "D7-018.tif").unlink()
    with pytest.raises(FileNotFoundError, match=r"D7-018\.tif"):
        d.export(tmp_path / "png")
    assert not (tmp_path / "png").exists()  # checked before any PNG
    # a resized image too: its header is read before any PNG
    tifffile.imwrite(images / "D7-018.tif", np.zeros((80, 100), np.uint8))
    with pytest.raises(ImageError, match=r"D7-018\.tif is now 100 x 80"):
        d.export(tmp_path / "png", overwrite=True)
    assert not (tmp_path / "png").exists()
    # without the image, no file is needed
    assert len(res.draw(color_by="D", image=False).export(tmp_path / "b")) == 3


def test_drawings_export_locked_png_changes_nothing(
    res: Results, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = res.draw(color_by="D")
    folder = tmp_path / "png"
    d.export(folder)
    before = {p: p.read_bytes() for p in folder.iterdir()}
    rename = Path.rename

    def locked(self: Path, target: Path) -> Path:
        if self.name == "D7-018.png":  # open in an image viewer
            raise PermissionError(13, "in use", str(self))
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", locked)
    with pytest.raises(OutputLockedError, match=r"D7-018\.png"):
        d.export(folder, overwrite=True)
    assert {p: p.read_bytes() for p in folder.iterdir()} == before


NAMES = ["D7-017", "D7-018", "D7-019 ł", "D7-021", "D7-022"]


@pytest.fixture
def five(tmp_path: Path) -> Results:
    """Five detected disc images, one named with a Polish letter."""
    tmp_path = tmp_path / "five"  # beside analysis_col's folders
    folder = tmp_path / "images"
    for name, discs in zip(NAMES, [*DISCS.values(), *DISCS.values()]):
        write_disc_image(folder / f"{name}.tif", discs)
    col = Collection.create(tmp_path / "col", images=folder)
    col.set_params(hct=HCT)
    sheet = col.read_sheet()
    sheet["pixel_size_nm"] = 2.5
    col.write_sheet(sheet)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        col.detect(progress=False)
    return col.analyze(progress=False)


def test_drawings_export_non_ascii_name(five: Results, tmp_path: Path) -> None:
    paths = five.draw("D7-019 ł", color_by="D").export(tmp_path / "png")
    assert [p.name for p in paths] == ["D7-019 ł.png"]
    out = five.export(tmp_path / "results")
    sheet = pd.read_excel(out / "results.xlsx", sheet_name="images")
    assert "D7-019 ł" in list(sheet.image)
    assert "D7-019 ł" in _yaml.load(out / "record.yml")["images"]


def test_repr_html_shows_four_then_more(five: Results, res: Results) -> None:
    d = five.draw(color_by="D")
    assert repr(d) == (
        "Drawings(5 images: D7-017, D7-018, D7-019 ł, D7-021, ...)"
    )
    html = d._repr_html_()
    assert html.count("<img ") == 4
    assert "D7-019 ł" in html and "and 1 more" in html
    assert 'd["D7-022"]' in html
    html = res.draw(color_by="D")._repr_html_()
    assert html.count("<img ") == 3 and "more" not in html


@pytest.fixture
def cut_res(analysis_col: Collection) -> Results:
    """Analysed with the bottom 10 % cut: 200 x 144 px regions."""
    analysis_col.set_params(region={"bottom_fraction": 0.1})
    with warnings.catch_warnings():
        # outdated detections, circles outside the region
        warnings.simplefilter("ignore")
        return analysis_col.analyze(progress=False)


def test_drawings_show_the_analysed_region(
    cut_res: Results, tmp_path: Path
) -> None:
    d = cut_res.draw(color_by="D", legend=False)
    assert render(d["D7-017"]).shape[:2] == (144, 200)
    full = cut_res.draw(color_by="D", legend=False, window="image")
    assert render(full["D7-017"]).shape[:2] == (160, 200)
    path, *_ = d.export(tmp_path / "out")
    assert Image.open(path).size == (200, 144)


def test_a_whole_image_region_draws_the_whole_image(res: Results) -> None:
    d = res.draw(color_by="D", legend=False)
    assert render(d["D7-017"]).shape[:2] == (160, 200)


@pytest.mark.parametrize("what", ["agglomerates", "particles"])
def test_a_window_draws_what_reaches_into_it(res: Results, what: str) -> None:
    # D7-018: the pair at x 30-68, the single at x 112-128; the window
    # x 55-94, y 20-59 holds part of the pair only
    window = (55, 20, 40, 40)
    options = {"what": what, "color_by": "D", "legend": False}
    whole = res.draw("D7-018", **options)
    d = res.draw("D7-018", **options, window=window)
    sheet = d._sheets["D7-018"]
    # the pair whole, so its outline stays right; the single left out
    assert list(sheet.particles.id) == [1, 2]
    assert len(sheet.select) == (1 if what == "agglomerates" else 2)
    if what == "agglomerates":
        assert len(sheet.contacts) == 1
    shown = render(d["D7-018"])
    assert shown.shape[:2] == (40, 40)
    # the same pixels, image and colours, as that area of the region
    # (antialiasing where an outline crosses the edge: off by 1)
    same = render(whole["D7-018"])[20:60, 55:95]
    np.testing.assert_allclose(shown.astype(int), same.astype(int), atol=1)


def test_a_window_keeps_the_colour_scale_of_all_rows(res: Results) -> None:
    d = res.draw(color_by="D", window=(55, 20, 40, 40))
    assert _norm(d["D7-018"]) == pytest.approx(
        (res.agglomerates.D.min(), res.agglomerates.D.max())
    )
    # nothing reaches into this one: the image and the colorbar only
    for what in ("agglomerates", "particles"):
        empty = res.draw(
            "D7-018", what=what, color_by="D", window=(150, 120, 30, 30)
        )
        assert empty._sheets["D7-018"].particles.empty
        assert empty._sheets["D7-018"].select.empty
        assert render(empty["D7-018"]).shape[:2] == (30, 30 + 5)


def test_a_window_must_lie_in_every_drawn_image(res: Results) -> None:
    with pytest.raises(ParamsError, match="window must be 'region', 'image'"):
        res.draw(color_by="D", window="no")
    with pytest.raises(
        ParamsError, match=r"must lie inside D7-017 \(200 x 160 px"
    ):
        res.draw(color_by="D", window=(190, 0, 20, 10))
