"""Label columns (text, category, bool): one colour each, a legend."""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

from agglpy import draw
from agglpy.core import SEGMENT_TYPES
from agglpy.errors import ParamsError, TableError

from support.render import render, rgba

OKABE_ITO = [
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
    "#999999",
]

SEGMENTS = {
    "core": "#0072B2",
    "small core": "#56B4E9",
    "link": "#D55E00",
    "loop": "#009E73",
    "dangling end": "#E69F00",
    "no core": "#999999",
}


def colour(i: int) -> np.ndarray:
    """Label colour ``i`` as the PNG stores it."""
    return rgba(matplotlib.colors.to_rgba(OKABE_ITO[i]))


def table(labels) -> pd.DataFrame:
    """Three separate particles with the given labels."""
    return pd.DataFrame(
        {
            "x": [30.0, 70.0, 50.0],
            "y": [40.0, 40.0, 90.0],
            "r": [10.0, 10.0, 5.0],
            "type": labels,
        }
    )


def drawn(p: pd.DataFrame, **options) -> tuple[np.ndarray, draw.Drawing]:
    fig, ax = draw.figure((120, 100))
    drawing = draw.particles(ax, p, color_by="type", alpha=1.0, **options)
    return render(fig), drawing


def legend_labels(drawing: draw.Drawing) -> list[str]:
    return [t.get_text() for t in drawing.legend.get_texts()]


def test_sorted_labels_get_the_okabe_ito_colours():
    image, drawing = drawn(table(["similar", "collector", "similar"]))
    np.testing.assert_array_equal(image[40, 30], colour(1))  # similar
    np.testing.assert_array_equal(image[40, 70], colour(0))  # collector
    assert legend_labels(drawing) == ["collector", "similar"]
    assert drawing.legend.get_title().get_text() == "type"


def test_category_colours_do_not_depend_on_the_labels_present():
    kinds = ["collector", "similar", "separate"]
    one = table(pd.Categorical(["separate"] * 3, categories=kinds))
    two = table(
        pd.Categorical(["similar", "separate", "similar"], categories=kinds)
    )
    image_one, drawing_one = drawn(one)
    image_two, drawing_two = drawn(two)
    # "separate" is the third category in both images
    np.testing.assert_array_equal(image_one[40, 30], colour(2))
    np.testing.assert_array_equal(image_two[40, 70], colour(2))
    # identical legends, absent categories included
    assert legend_labels(drawing_one) == legend_labels(drawing_two) == kinds


def test_colors_map_labels_to_colours():
    colors = {"a": "red", "b": "blue", "c": "green"}
    image, drawing = drawn(table(["a", "b", "a"]), colors=colors)
    np.testing.assert_array_equal(image[40, 30], [255, 0, 0, 255])
    np.testing.assert_array_equal(image[40, 70], [0, 0, 255, 255])
    assert legend_labels(drawing) == ["a", "b", "c"]  # every key


def test_bool_column_is_labels():
    image, drawing = drawn(table([True, False, True]))
    np.testing.assert_array_equal(image[40, 70], colour(0))  # False
    assert legend_labels(drawing) == ["False", "True"]


def test_a_missing_label_is_drawn_as_others():
    image, _ = drawn(table(["a", None, "a"]), linewidth=6)
    np.testing.assert_array_equal(image[40, 70], [255, 255, 255, 255])
    assert (image[40, 80] != 255).any()  # grey outline


def test_a_label_without_a_colour_raises():
    with pytest.raises(TableError, match="'b'"):
        drawn(table(["a", "b", "a"]), colors={"a": "red"})


def labelled(count: int) -> pd.DataFrame:
    """``count`` separate particles in a row, labelled t0, t1, ..."""
    return pd.DataFrame(
        {
            "x": np.arange(count) * 9.0 + 5,
            "y": np.full(count, 50.0),
            "r": np.full(count, 3.0),
            "type": [f"t{i}" for i in range(count)],
        }
    )


def test_more_than_eight_labels_need_colors():
    with pytest.raises(TableError, match="more than the 8 default colours"):
        drawn(labelled(9))
    image, _ = drawn(labelled(8))
    for i in range(8):
        np.testing.assert_array_equal(image[50, i * 9 + 5], colour(i))


def test_numeric_options_do_not_fit_labels():
    with pytest.raises(ParamsError, match="colors="):
        drawn(table(["a", "b", "a"]), vmax=3)


def test_legend_without_strip_goes_into_the_axes():
    _fig, ax = draw.figure((120, 100), legend=False)
    drawing = draw.particles(ax, table(["a", "b", "a"]), color_by="type")
    assert drawing.legend is not None and drawing.legend.axes is ax


def test_legend_text_is_white_on_a_dark_background():
    _fig, ax = draw.figure((120, 100), background="black")
    drawing = draw.particles(ax, table(["a", "b", "a"]), color_by="type")
    for text in [drawing.legend.get_title(), *drawing.legend.get_texts()]:
        assert matplotlib.colors.to_rgba(text.get_color()) == (1, 1, 1, 1)


def test_an_empty_selection_has_no_legend():
    p = table(pd.Categorical(["a", "b", "a"], categories=["a", "b"]))
    _, drawing = drawn(p, select=p["x"] > 1000)
    assert drawing.legend is None


def test_bool_colours_do_not_depend_on_the_values_present():
    image_one, drawing_one = drawn(table([True, True, True]))
    image_two, drawing_two = drawn(table([False, True, True]))
    # True keeps the second colour also where no False is drawn
    np.testing.assert_array_equal(image_one[40, 30], colour(1))
    np.testing.assert_array_equal(image_two[40, 70], colour(1))
    assert legend_labels(drawing_one) == legend_labels(drawing_two)
    assert legend_labels(drawing_one) == ["False", "True"]


def test_legend_from_colours():
    colours = {"new (3)": "lime", "gone (1)": "red", "same (40)": "grey"}
    _, ax = draw.figure((200, 300))
    key = draw.legend(ax, colours, title="circles")
    assert key.axes.get_label() == "agglpy legend"
    assert [t.get_text() for t in key.get_texts()] == list(colours)
    assert [
        matplotlib.colors.to_rgba(h.get_color()) for h in key.legend_handles
    ] == [matplotlib.colors.to_rgba(c) for c in colours.values()]
    assert key.get_title().get_text() == "circles"
    # a legend that fits the strip: the text 2.4 % of the image width
    _, ax = draw.figure((200, 300))
    short = draw.legend(ax, {"a": "red"})
    assert short.get_texts()[0].get_fontsize() == pytest.approx(7.2)
    # without a strip: in the axes, no title
    _, ax = draw.figure((200, 300), legend=False)
    key = draw.legend(ax, {"edges": "white"})
    assert key.axes is ax
    assert key.get_title().get_text() == ""


def _inside(fig, key) -> bool:
    """Legend box in file px lies within the figure (after render)."""
    box = key.get_window_extent()
    width, height = fig.get_size_inches() * fig.dpi
    return box.x0 >= 0 and box.y0 >= 0 and box.x1 <= width and box.y1 <= height


def test_a_long_legend_shrinks_into_the_strip():
    fig, ax = draw.figure((300, 300))
    key = draw.legend(ax, {"gone (1213)": "red", "same (12345)": "grey"})
    render(fig)
    assert _inside(fig, key)
    assert key.get_texts()[0].get_fontsize() < 7.2  # below the 2.4 % size


def test_a_legend_fits_a_short_strip():
    fig, ax = draw.figure((12, 300))  # 12 rows: 3 entries are too tall
    key = draw.legend(ax, {"a": "red", "b": "grey", "c": "blue"})
    render(fig)
    assert _inside(fig, key)


@pytest.mark.parametrize(
    ("shape", "count"), [((20, 300), 3), ((30, 3072), 3), ((60, 3072), 10)]
)
def test_a_titled_legend_fits_a_short_strip(shape, count):
    # below a few pt a legend shrinks less than its text: one rebuild
    # at the scaled size was not enough
    fig, ax = draw.figure(shape)
    colours = {f"label {i}": "red" for i in range(count)}
    key = draw.legend(ax, colours, title="title here")
    render(fig)
    assert _inside(fig, key)


def test_a_legend_fits_the_strip_of_a_pair():
    fig, _, right = draw.figure_pair((300, 300))
    key = draw.legend(right, {"gone (1213)": "red"})
    render(fig)
    assert _inside(fig, key)


def test_segment_types_keep_their_colours():
    p = table(["link", "core", "link"]).rename(
        columns={"type": "segment_type"}
    )
    fig, ax = draw.figure((120, 100))
    drawing = draw.particles(ax, p, color_by="segment_type", alpha=1.0)
    image = render(fig)
    link, core = (to_rgba(SEGMENTS[k]) for k in ("link", "core"))
    np.testing.assert_array_equal(image[40, 30], rgba(link))
    np.testing.assert_array_equal(image[40, 70], rgba(core))
    assert legend_labels(drawing) == ["core", "link"]  # type order, present


def test_every_segment_type_has_its_colour():
    values = pd.Series(list(SEGMENT_TYPES)[::-1], name="segment_type")
    colors = draw.color_scale(values)["colors"]
    assert list(colors) == list(SEGMENT_TYPES)
    assert {k: to_rgba(v) for k, v in colors.items()} == {
        k: to_rgba(v) for k, v in SEGMENTS.items()
    }


def test_other_labels_in_a_segment_type_column_take_the_label_colours():
    values = pd.Series(["mine", "core"], name="segment_type")
    colors = draw.color_scale(values)["colors"]
    assert list(colors) == ["core", "mine"]  # sorted, as any label column
    assert to_rgba(colors["core"]) == to_rgba(OKABE_ITO[0])


def test_long_labels_keep_a_readable_size():
    # the segment types' legend on a full-size image: shrunk into the
    # strip, still at least 1.6 % of the image width
    fig, ax = draw.figure((1152, 1536))
    key = draw.legend(ax, {t: "grey" for t in SEGMENT_TYPES}, title="type")
    render(fig)
    assert key.get_texts()[0].get_fontsize() >= 0.016 * 1536
