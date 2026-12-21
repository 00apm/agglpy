"""The gallery's figure: 30 mm tiles in rows, headings, captions and the
colour key below (agglpy._grid, private)."""

import matplotlib as mpl
import pytest
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize, to_rgba
from matplotlib.figure import Figure

from agglpy import _grid
from agglpy._notebook import ShownFigure

MM = 25.4


def _mm(fig: Figure, ax) -> tuple[float, float, float, float]:
    """``(x, y, width, height)`` of an axes in mm, y up."""
    box = ax.get_position()
    width, height = fig.get_size_inches() * MM
    return (
        box.x0 * width,
        box.y0 * height,
        box.width * width,
        box.height * height,
    )


def _grid_of(groups, ncols=6, captions=None, key=False, background="white"):
    return _grid.grid(
        groups, ncols=ncols, captions=captions, key=key, background=background
    )


def test_rows_of_30_mm_tiles():
    g = _grid_of([(None, 7)], key=True)
    assert g.figure.get_figwidth() * MM == pytest.approx(187.5)
    assert g.figure.dpi == 200
    assert isinstance(g.figure, ShownFigure)
    assert g.figure.axes[:7] == g.tiles
    sizes = [_mm(g.figure, ax) for ax in g.tiles]
    for _, _, w, h in sizes:
        assert (w, h) == (pytest.approx(30), pytest.approx(30))
    assert sizes[1][0] == pytest.approx(31.5)  # 1.5 mm gap
    assert sizes[6][0] == pytest.approx(sizes[0][0])  # second row
    assert sizes[6][1] < sizes[0][1] - 30
    assert g.key is not None
    narrow = _grid_of([(None, 3)])
    assert narrow.figure.get_figwidth() * MM == pytest.approx(93)
    assert narrow.key is None


def test_groups_start_new_rows_under_headings():
    g = _grid_of([("a", 2), ("b", 3)], ncols=2)
    # rows: a a / b b / b
    first, second, third = (_mm(g.figure, g.tiles[i]) for i in (0, 2, 4))
    assert second[0] == pytest.approx(first[0])
    assert first[1] > second[1] > third[1]
    assert [t.get_text() for t in g.figure.texts] == ["a", "b"]
    # the heading lies above its group's first row
    g.figure.canvas.draw()
    heading = g.figure.texts[1].get_window_extent()
    assert heading.y0 >= g.tiles[2].get_window_extent().y1


def test_a_heading_stands_apart_from_the_captions_above():
    g = _grid_of([("a", 1), ("b", 1)], ncols=1, captions=["x", "y"])
    g.figure.canvas.draw()
    heading, caption = (
        next(t for t in g.figure.texts if t.get_text() == text)
        for text in ("b", "x")
    )
    gap = caption.get_window_extent().y0 - heading.get_window_extent().y1
    # in mm: clearly more than the gap between a tile and its caption
    assert gap / g.figure.dpi * MM >= 3


def test_captions_take_room_and_follow_font_size():
    none = _grid_of([(None, 2)], ncols=2)
    one = _grid_of([(None, 2)], ncols=2, captions=["x", "y"])
    two = _grid_of([(None, 2)], ncols=2, captions=["x", "two\nlines"])
    heights = [g.figure.get_figheight() for g in (none, one, two)]
    assert heights[0] < heights[1] < heights[2]
    assert [t.get_text() for t in two.figure.texts] == ["x", "two\nlines"]
    with mpl.rc_context({"font.size": 14}):
        big = _grid_of([("h", 1)], ncols=1, captions=["x"])
    small = _grid_of([("h", 1)], ncols=1, captions=["x"])
    assert big.figure.texts[0].get_fontsize() == 14
    assert big.figure.get_figheight() > small.figure.get_figheight()


@pytest.mark.parametrize(
    "background, text",
    [("white", "black"), ("black", "white"), (None, "black")],
)
def test_tile_outline_and_texts_follow_the_background(background, text):
    g = _grid_of([("h", 1)], ncols=1, captions=["x"], background=background)
    (tile,) = g.tiles
    assert not tile.get_xticks().size and not tile.get_yticks().size
    for spine in tile.spines.values():
        assert spine.get_visible()
        assert spine.get_linewidth() == 0.5
        assert spine.get_edgecolor() == to_rgba(text, 0.3)
    assert all(to_rgba(t.get_color()) == to_rgba(text) for t in g.figure.texts)
    if background is None:
        assert g.figure.get_facecolor()[3] == 0


def test_colorbar_below_is_centred():
    g = _grid_of([(None, 6)], key=True)
    scale = ScalarMappable(LogNorm(2, 400), "plasma")
    bar = _grid.colorbar_below(g, scale, "member_count")
    x, _, w, _ = _mm(g.figure, bar.ax)
    assert w == pytest.approx(0.6 * 187.5)
    assert x + w / 2 == pytest.approx(187.5 / 2)
    assert bar.orientation == "horizontal"
    assert bar.ax.get_xlabel() == "member_count"
    # below the tiles
    assert _mm(g.figure, bar.ax)[1] < _mm(g.figure, g.tiles[0])[1]


@pytest.mark.parametrize(
    "norm, unit, title",
    [
        # values in m: the factor goes into the title, not beside it,
        # in front of the unit
        (Normalize(1e-8, 5e-8), None, r"D ($\times10^{-8}$)"),
        (Normalize(1e-8, 5e-8), "m", r"D [$\times10^{-8}$ m]"),
        (Normalize(1e-15, 5e-15), "m²", r"D [$\times10^{-15}$ m²]"),
        # ticks off the bar (0, 1e-14) do not count, as in matplotlib
        (Normalize(2e-15, 8e-15), "m²", r"D [$\times10^{-15}$ m²]"),
        (Normalize(1e6, 5e6), "-", r"D [$\times10^{6}$]"),
        (Normalize(2, 25), None, "D"),  # no factor
        (Normalize(2, 25), "-", "D [-]"),
        (LogNorm(1e-8, 5e-8), "m", "D [m]"),  # plain log labels carry it
        # close values far from 0: no hidden "+1e5" offset either
        (Normalize(100000, 100003), None, "D"),
    ],
)
def test_the_scale_factor_is_in_the_title(norm, unit, title):
    g = _grid_of([(None, 1)], ncols=1, key=True)  # an 18 mm key
    bar = _grid.colorbar_below(g, ScalarMappable(norm, "plasma"), "D", unit)
    g.figure.canvas.draw()
    assert bar.ax.get_xlabel() == title
    # nothing beside the bar: the labels carry the whole value
    formatter = bar.ax.xaxis.get_major_formatter()
    formatter.format_ticks(bar.ax.get_xticks())
    assert formatter.get_offset() == ""


def test_legend_below_lists_the_labels():
    g = _grid_of([(None, 2)], ncols=2, key=True)
    key = _grid.legend_below(g, {"a": "red", "b": "blue"}, 0.6, "kind")
    assert [t.get_text() for t in key.get_texts()] == ["a", "b"]
    assert key.get_title().get_text() == "kind"
