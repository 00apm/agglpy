"""draw.scale_bar: a 1-2-5 length on any axes in image px."""

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.offsetbox import AnchoredOffsetbox

from agglpy import draw
from agglpy.errors import ParamsError

from support.render import render


def axes(background="white"):
    """A 200 x 100 px figure: 200 px visible width."""
    return draw.figure((100, 200), legend=False, background=background)


@pytest.mark.parametrize(
    "pixel_size, label, bar_px",
    [
        (1e-8, "500 nm", 50.0),  # 2 µm wide: at most 0.5 µm
        (2.5e-9, "100 nm", 40.0),  # 500 nm wide: at most 125 nm
        (1e-7, "5 µm", 50.0),
        (3e-5, "1 mm", 1e-3 / 3e-5),
    ],
)
def test_length_is_1_2_5_times_a_power_of_ten(pixel_size, label, bar_px):
    _, ax = axes()
    sb = draw.scale_bar(ax, pixel_size)
    assert sb.label.get_text() == label
    assert sb.bar.get_width() == pytest.approx(bar_px)


def test_given_length_size_and_parts():
    fig, ax = axes()
    sb = draw.scale_bar(ax, 1e-8, length=2e-7)
    assert sb.label.get_text() == "200 nm"
    tagged = fig.findobj(lambda a: a.get_gid() == "agglpy scale bar")
    assert {sb.bar, sb.label, sb.box} <= set(tagged)
    assert sb.box.loc == AnchoredOffsetbox.codes["lower left"]
    # the legend text of a px figure: 0.15 x 0.16 x the width
    assert sb.label.get_fontsize() == pytest.approx(0.15 * 0.16 * 200)
    assert draw.scale_bar(ax, 1e-8, fontsize=10).label.get_fontsize() == 10


def test_the_box_stands_clear_of_the_corner():
    fig, ax = axes()
    sb = draw.scale_bar(ax, 1e-8, fontsize=10)
    render(fig)  # lays the box out
    box = sb.box.get_window_extent()
    corner = ax.get_window_extent()
    # padding between the box and the axes' lower-left corner
    assert box.x0 > corner.x0 + 1 and box.y0 > corner.y0 + 1
    # and between the box edge and the label inside it
    inside = sb.label.get_window_extent()
    assert inside.x0 > box.x0 + 1 and inside.y1 < box.y1 - 1


@pytest.mark.parametrize(
    "background, text, box",
    [("white", "black", (1, 1, 1, 0.7)), ("black", "white", (0, 0, 0, 0.7))],
)
def test_colours_follow_the_background(background, text, box):
    fig, ax = axes(background)
    sb = draw.scale_bar(ax, 1e-8, fontsize=10)
    assert to_rgba(sb.label.get_color()) == to_rgba(text)
    assert to_rgba(sb.bar.get_edgecolor()) == to_rgba(text)
    np.testing.assert_allclose(sb.box.patch.get_facecolor(), box)
    image = render(fig)
    # the label is drawn at the lower left, in the text colour
    where = sb.label.get_window_extent()
    assert where.x1 < 100 and where.y1 < 50  # display px: y up
    rows = slice(100 - int(where.y1), 100 - int(where.y0))
    columns = slice(int(where.x0), int(where.x1) + 1)
    ink = np.asarray(to_rgba(text)[:3]) * 255
    assert (np.abs(image[rows, columns, :3] - ink).max(axis=2) < 60).any()


@pytest.mark.parametrize(
    "args, message",
    [
        ({"pixel_size": 0}, "pixel_size must be a number > 0"),
        ({"pixel_size": float("nan")}, "pixel_size must be a number > 0"),
        ({"pixel_size": True}, "pixel_size must be a number > 0"),
        ({"pixel_size": 1e-8, "length": -1}, "length must be a number > 0"),
        ({"pixel_size": 1e-8, "loc": "middle"}, "loc must be one of"),
    ],
)
def test_scale_bar_checks(args, message):
    _, ax = axes()
    with pytest.raises(ParamsError, match=message):
        draw.scale_bar(ax, **args)
