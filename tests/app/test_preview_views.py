"""The views of a tuning preview: one full-size figure each."""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from agglpy._pipeline import detect_particles
from agglpy.app import Collection, Preview
from agglpy.app import _preview as preview_module
from agglpy.core._detect import hct_edges
from agglpy.errors import ParamsError
from agglpy.io import read_image
from agglpy.params import HCTRange

from support.render import render

PASS_COLOURS = [
    np.round(np.asarray(matplotlib.colors.to_rgb(c)) * 255)
    for c in (
        "#E69F00",
        "#56B4E9",
        "#009E73",
        "#F0E442",
        "#0072B2",
        "#D55E00",
        "#CC79A7",
        "#999999",
    )
]


@pytest.fixture
def p(tuning_col: Collection) -> Preview:
    return tuning_col["T1"].preview(progress=False)


def _legend_texts(fig: Figure) -> list[str]:
    for ax in fig.axes:
        key = ax.get_legend()
        if key is not None:
            return [t.get_text() for t in key.get_texts()]
    return []


def test_view_sizes_and_stage_names(p: Preview) -> None:
    # the image whole, the views the region: 200 x 144 px
    assert render(p.image()).shape[:2] == (160, 200)
    assert render(p.edges(1)).shape[:2] == (144, 200)  # no strip
    assert render(p.circles()).shape[:2] == (144, 232)  # legend strip
    stage = render(p.stage("rolling ball"))
    assert stage.shape[:2] == (144, 200)
    held = {s.name: s.image for s in p._state.prepared.stages}
    np.testing.assert_array_equal(stage[:, :, 0], held["rolling ball"])
    # the raw image, with the region outlined in yellow
    raw = render(p.image())
    image = p._state.prepared.raw
    np.testing.assert_array_equal(raw[1:140, 1:-1, 0], image[1:140, 1:-1])
    edge = raw[142:146, 100, :3].astype(int)
    assert any(r > 150 and g > 150 and b < 100 for r, g, b in edge)
    with pytest.raises(
        ParamsError,
        match="no stage 'blur': T1 ran median, rolling ball, clahe",
    ):
        p.stage("blur")
    with pytest.raises(ParamsError, match="T1 ran no preprocessing"):
        p.change_preprocess(
            median_blur=None, rolling_ball=None, clahe=None
        ).stage("median")
    with pytest.raises(ParamsError, match="range 3 does not exist"):
        p.edges(3)
    with pytest.raises(ParamsError, match="range 0 does not exist"):
        p.circles(0)


def test_edges_view_is_hct_edges(p: Preview) -> None:
    final = p._state.prepared.final
    assert p.params.hct is not None
    for k, hct in enumerate(p.params.hct.ranges, start=1):
        shown = render(p.edges(k))
        expected = hct_edges(final, hct) > 0
        assert expected.any()
        # white on black
        np.testing.assert_array_equal(shown[:, :, 0] > 127, expected)
    # over the raw image: yellow edges, the image elsewhere
    over = render(p.edges(1, image="raw"))
    yy, xx = np.nonzero(hct_edges(final, p.params.hct.ranges[0]))
    assert (over[yy, xx, :3] == [255, 255, 0]).all()
    raw = p._state.prepared.raw
    off = ~(hct_edges(final, p.params.hct.ranges[0]) > 0)
    np.testing.assert_array_equal(over[:, :, 2][off], raw[:144][off])
    # the arrays behind the view: one range, or every range together
    first, second = (hct_edges(final, r) for r in p.params.hct.ranges)
    np.testing.assert_array_equal(p.edges_array(1), first)
    np.testing.assert_array_equal(p.edges_array(2), second)
    together = p.edges_array()
    np.testing.assert_array_equal(together, np.maximum(first, second))
    assert together.dtype == np.uint8 and together.shape == (144, 200)
    assert set(np.unique(together)) == {0, 255}


def test_circles_display_defaults_and_options(p: Preview) -> None:
    # the small disc at (30.3, 30.6), r 6: found by range 1
    centre = (30, 30)
    raw = p._state.prepared.raw
    shown = render(p.circles())
    # outlines only, over the raw image
    np.testing.assert_array_equal(shown[centre][:3], [raw[centre]] * 3)
    ring = shown[30, 35:40, :3].astype(float)
    # antialiased between pixels; any grey is >= 230 away from it
    assert np.abs(ring - PASS_COLOURS[0]).sum(axis=1).min() < 150
    assert _legend_texts(p.circles()) == ["range 1 (4)", "range 2 (3)"]
    # on the background
    assert (render(p.circles(image=None))[centre][:3] == 0).all()
    # a filled circle: tinted, neither the image nor the background
    filled = render(p.circles(alpha=0.5))[centre][:3].astype(int)
    assert not (filled == raw[centre]).all()
    assert not (filled == 0).all()
    # over the preprocessed region
    final = p._state.prepared.final
    np.testing.assert_array_equal(
        render(p.circles(image="preprocessed"))[centre][:3],
        [final[centre]] * 3,
    )
    # one pass, in its own colour
    assert _legend_texts(p.circles(2)) == ["range 2 (3)"]
    second = render(p.circles(2))
    np.testing.assert_array_equal(second[centre][:3], [raw[centre]] * 3)
    gap = np.abs(second[30, 35:40, :3] - PASS_COLOURS[0]).sum(axis=1)
    assert gap.min() > 150
    with pytest.raises(ParamsError, match="image must be"):
        p.circles(image="stage")  # type: ignore[arg-type]


def test_views_without_ranges(p: Preview) -> None:
    none = p.remove_range(1).remove_range(1)
    assert render(none.image()).shape[:2] == (160, 200)
    for view in (none.circles, lambda: none.edges(1)):
        with pytest.raises(ParamsError, match="T1 has no HCT ranges"):
            view()


# -----------------------------------------------------------------
# Comparison: two previews of T1 whose range 1 differs in canny
# -----------------------------------------------------------------

# Range 1's circles (region frame) by canny threshold: one found by
# both, one only at 200 (gone), one only at 150 (new)
SAME, GONE, NEW = (30.0, 30.0, 6.0), (100.0, 40.0, 8.0), (150.0, 100.0, 9.0)
FAKE_CIRCLES = {200.0: [SAME, GONE], 150.0: [SAME, NEW]}
# Range 1's edge pixels (row, column) by canny threshold
# BOTH_PX below the panel labels in the top-left corner
BOTH_PX, GONE_PX, NEW_PX = (35, 10), (20, 20), (30, 30)
FAKE_EDGES = {200.0: [BOTH_PX, GONE_PX], 150.0: [BOTH_PX, NEW_PX]}
LIME, RED = [0, 255, 0], [255, 0, 0]


@pytest.fixture
def pair(
    tuning_col: Collection, monkeypatch: pytest.MonkeyPatch
) -> tuple[Preview, Preview]:
    """``(p, q)``: ``q`` with canny 200 in range 1, ``p`` with 150.

    HCT passes and edge images are fixed by the threshold; range 2
    finds one circle far from the others.
    """

    def fake_pass(image: np.ndarray, hct: HCTRange) -> np.ndarray:
        if hct.d_min != 8:
            return np.array([[60.0, 120.0, 12.0]], np.float32)
        return np.array(FAKE_CIRCLES[hct.canny_threshold], np.float32)

    def fake_edges(image: np.ndarray, hct: HCTRange) -> np.ndarray:
        edges = np.zeros(image.shape, np.uint8)
        for row, column in FAKE_EDGES[hct.canny_threshold]:
            edges[row, column] = 255
        return edges

    monkeypatch.setattr(preview_module, "hct_pass", fake_pass)
    monkeypatch.setattr(preview_module, "hct_edges", fake_edges)
    q = tuning_col["T1"].preview(progress=False)
    return q.change_hct(range=1, canny_threshold=150), q


def _near(
    shown: np.ndarray, circle: tuple[float, float, float], colour: list[int]
) -> bool:
    """Whether the outline at ``circle``'s right has ``colour``."""
    x, y, r = (round(v) for v in circle)
    ring = shown[y, x + r - 2 : x + r + 3, :3].astype(float)
    return bool(np.abs(ring - colour).sum(axis=1).min() < 100)


def _panel_texts(ax: Axes) -> list[str]:
    return [t.get_text() for t in ax.texts]


def _image_axes(fig: Figure) -> list[Axes]:
    return [ax for ax in fig.axes if ax.get_label() != "agglpy legend"]


def test_stage_side_by_side_and_compare(p: Preview) -> None:
    held = {s.name: s.image for s in p._state.prepared.stages}
    raw = p._state.prepared.raw
    # the raw region | the step, zoomed together
    fig = p.stage("median", side_by_side=True)
    left, right = _image_axes(fig)
    assert left.get_shared_x_axes().joined(left, right)
    assert left.get_shared_y_axes().joined(left, right)
    assert (_panel_texts(left), _panel_texts(right)) == (["raw"], ["median"])
    shown = render(fig)
    assert shown.shape[:2] == (144, 400)  # no strip
    np.testing.assert_array_equal(
        shown[30:100, 30:170, 0], raw[30:100, 30:170]
    )
    np.testing.assert_array_equal(
        shown[30:100, 230:370, 0], held["median"][30:100, 30:170]
    )
    # compare: its step | this step, side by side whatever side_by_side
    q = p.change_preprocess(median_blur=5)
    fig = q.stage("median", compare=p)
    left, right = _image_axes(fig)
    assert _panel_texts(left) == ["before"]
    assert _panel_texts(right) == ["preprocess.median_blur 3 → 5"]
    shown = render(fig)
    np.testing.assert_array_equal(
        shown[30:100, 30:170, 0], held["median"][30:100, 30:170]
    )
    mine = {s.name: s.image for s in q._state.prepared.stages}["median"]
    np.testing.assert_array_equal(
        shown[30:100, 230:370, 0], mine[30:100, 30:170]
    )
    with pytest.raises(
        ParamsError, match="no stage 'median' in compare: it ran rolling"
    ):
        q.stage("median", compare=p.change_preprocess(median_blur=None))
    with pytest.raises(ParamsError, match="compare must be another Preview"):
        q.stage("median", compare="p")  # type: ignore[arg-type]
    assert "on stage, edges and circles" in repr(p)


def test_stage_preprocessed_is_what_hct_sees(p: Preview) -> None:
    held = {s.name: s.image for s in p._state.prepared.stages}
    np.testing.assert_array_equal(
        render(p.stage("preprocessed"))[:, :, 0], held["clahe"]
    )
    # the arrays behind the views, the analysed region
    array = p.stage_array("preprocessed")
    assert array.dtype == np.uint8 and array.shape == (144, 200)
    np.testing.assert_array_equal(array, held["clahe"])
    for name in ("median", "rolling ball", "clahe"):
        np.testing.assert_array_equal(p.stage_array(name), held[name])
    # no preprocessing: the raw region
    off = p.change_preprocess(median_blur=None, rolling_ball=None, clahe=None)
    np.testing.assert_array_equal(
        render(off.stage("preprocessed"))[:, :, 0],
        p._state.prepared.raw[:144],
    )
    np.testing.assert_array_equal(
        off.stage_array("preprocessed"), p._state.prepared.raw[:144]
    )
    fig = off.stage("preprocessed", compare=p)
    shown = render(fig)  # inner windows: the panel labels sit top left
    np.testing.assert_array_equal(
        shown[30:140, 30:190, 0], held["clahe"][30:140, 30:190]
    )
    np.testing.assert_array_equal(
        shown[30:140, 230:390, 0], p._state.prepared.raw[30:140, 30:190]
    )
    assert 'p.stage("clahe") · p.stage("preprocessed")' in repr(p)
    assert 'p.stage("preprocessed")' in repr(off)
    with pytest.raises(ParamsError, match='"preprocessed": the image HCT'):
        p.stage("blur")


def test_arrays_are_copies(p: Preview) -> None:
    for get in (lambda: p.stage_array("preprocessed"), p.edges_array):
        before = get().copy()
        array = get()
        assert array.flags.writeable
        array[:] = 7
        np.testing.assert_array_equal(get(), before)
    held = {s.name: s.image for s in p._state.prepared.stages}
    np.testing.assert_array_equal(
        render(p.stage("preprocessed"))[:, :, 0], held["clahe"]
    )


def test_array_errors_match_the_views(p: Preview) -> None:
    with pytest.raises(
        ParamsError,
        match="no stage 'blur': T1 ran median, rolling ball, clahe",
    ):
        p.stage_array("blur")
    for k, message in [
        (0, "range 0 does not exist"),
        (3, "range 3 does not exist"),
        (True, "range must be an int"),
    ]:
        with pytest.raises(ParamsError, match=message):
            p.edges(k)
        with pytest.raises(ParamsError, match=message):
            p.edges_array(k)


def test_circles_compare_overlay(pair: tuple[Preview, Preview]) -> None:
    p, q = pair
    fig = p.circles(1, compare=q)
    assert _legend_texts(fig) == ["new (1)", "gone (1)", "same (1)"]
    shown = render(fig)
    assert shown.shape[:2] == (144, 232)
    assert _near(shown, NEW, LIME)
    assert _near(shown, GONE, RED)
    assert _near(shown, SAME, [128, 128, 128])
    assert not _near(shown, SAME, LIME) and not _near(shown, SAME, RED)
    # over the raw image by default, as the plain view
    raw = p._state.prepared.raw
    np.testing.assert_array_equal(shown[30, 30, :3], [raw[30, 30]] * 3)
    # every range: range 2's circle is the same in both
    assert _legend_texts(p.circles(compare=q)) == [
        "new (1)",
        "gone (1)",
        "same (2)",
    ]
    # the other way round: new and gone swap
    assert _legend_texts(q.circles(1, compare=p)) == [
        "new (1)",
        "gone (1)",
        "same (1)",
    ]
    assert _near(render(q.circles(1, compare=p)), NEW, RED)


def test_edges_compare_overlay(pair: tuple[Preview, Preview]) -> None:
    p, q = pair
    fig = p.edges(1, compare=q)
    assert _legend_texts(fig) == [
        "new (1 px)",
        "gone (1 px)",
        "same (1 px)",
    ]
    shown = render(fig)
    assert shown.shape[:2] == (144, 232)
    assert list(shown[BOTH_PX][:3]) == [255, 255, 255]
    assert list(shown[NEW_PX][:3]) == LIME
    assert list(shown[GONE_PX][:3]) == RED
    assert (shown[40:, :200, :3] == 0).all()  # on black
    # over the raw image: the image between the edges
    over = render(p.edges(1, compare=q, image="raw"))
    raw = p._state.prepared.raw
    assert list(over[NEW_PX][:3]) == LIME
    np.testing.assert_array_equal(over[50, 50, :3], [raw[50, 50]] * 3)


def test_side_by_side(pair: tuple[Preview, Preview]) -> None:
    p, q = pair
    fig = p.circles(1, compare=q, side_by_side=True)
    left, right = _image_axes(fig)
    assert left.get_shared_x_axes().joined(left, right)
    assert left.get_shared_y_axes().joined(left, right)
    shown = render(fig)
    assert shown.shape[:2] == (144, 432)  # two panels + strip
    assert _legend_texts(fig) == ["new (1)", "gone (1)", "same (1)"]
    # left: q's view (gone + same), right: p's view (new + same)
    left_px, right_px = shown[:, :200], shown[:, 200:400]
    assert _near(left_px, GONE, RED) and not _near(left_px, NEW, LIME)
    assert _near(right_px, NEW, LIME) and not _near(right_px, GONE, RED)
    assert _near(left_px, SAME, [128, 128, 128])
    assert _near(right_px, SAME, [128, 128, 128])
    assert _panel_texts(left) == ["before"]
    assert _panel_texts(right) == ["ranges[1].canny_threshold 200 → 150"]
    assert _panel_texts(
        _image_axes(q.circles(1, compare=q, side_by_side=True))[1]
    ) == ["same params"]
    # edges side by side: each panel its edges, both white
    edges = render(p.edges(1, compare=q, side_by_side=True))
    assert list(edges[GONE_PX][:3]) == RED
    assert list(edges[NEW_PX[0], 200 + NEW_PX[1]][:3]) == LIME
    assert list(edges[BOTH_PX[0], 200 + BOTH_PX[1]][:3]) == [255] * 3
    assert list(edges[NEW_PX][:3]) == [0, 0, 0]
    # without compare: the image | the view on the background
    plain = p.circles(1, side_by_side=True)
    left, right = _image_axes(plain)
    assert (_panel_texts(left), _panel_texts(right)) == (["raw"], ["circles"])
    shown = render(plain)
    raw = p._state.prepared.raw
    np.testing.assert_array_equal(shown[30, 30, :3], [raw[30, 30]] * 3)
    assert (shown[30, 230, :3] == 0).all()  # circle's centre on black
    assert _near(shown[:, 200:400], NEW, PASS_COLOURS[0])
    assert _legend_texts(plain) == ["range 1 (2)"]
    edges = p.edges(1, side_by_side=True, image="preprocessed")
    left, right = _image_axes(edges)
    assert (_panel_texts(left), _panel_texts(right)) == (
        ["preprocessed"],
        ["edges"],
    )
    assert render(edges).shape[:2] == (144, 400)  # no strip


def test_compare_mismatches(tuning_col: Collection) -> None:
    p = tuning_col["T1"].preview(progress=False)
    other = tuning_col["T2"].preview(progress=False)
    for view in (
        p.circles,
        lambda **kw: p.edges(1, **kw),
        lambda **kw: p.stage("clahe", **kw),
    ):
        with pytest.raises(ParamsError, match="preview of T1, got one of T2"):
            view(compare=other)
        with pytest.raises(ParamsError, match="must be another Preview"):
            view(compare="T2")
    one = p.remove_range(2)
    message = (
        "range 2 does not exist in compare: T1 has 2 ranges, 1 in compare"
    )
    with pytest.raises(ParamsError, match=message):
        p.edges(2, compare=one)
    with pytest.raises(ParamsError, match=message):
        p.circles(2, compare=one)


# -----------------------------------------------------------------
# The area shown: the region, the whole image or a window
# -----------------------------------------------------------------


def _yellow(pixels: np.ndarray) -> bool:
    """Whether any of the pixels is the outline's yellow."""
    rgb = pixels[..., :3].reshape(-1, 3).astype(int)
    return bool(
        ((rgb[:, 0] > 150) & (rgb[:, 1] > 150) & (rgb[:, 2] < 100)).any()
    )


def test_window_image_shows_the_whole_image_with_the_region_outlined(
    p: Preview,
) -> None:
    shown = render(p.circles(window="image"))
    assert shown.shape[:2] == (160, 232)
    assert _yellow(shown[142:146, 100])
    assert render(p.stage("clahe", window="image")).shape[:2] == (160, 200)
    pair = render(p.stage("clahe", side_by_side=True, window="image"))
    assert pair.shape[:2] == (160, 400)
    assert _yellow(pair[142:146, 100]) and _yellow(pair[142:146, 300])
    assert render(p.edges(1, window="image")).shape[:2] == (160, 200)
    # the raw cut, no outline
    cut = render(p.image(window="region"))
    np.testing.assert_array_equal(cut[:, :, 0], p._state.prepared.raw[:144])


def test_a_window_shows_that_area_of_the_image(p: Preview) -> None:
    # x 10-89, y 100-159: the region (rows 0-143) ends inside it
    window = (10, 100, 80, 60)
    raw = render(p.image(window=window))
    assert raw.shape[:2] == (60, 80)
    image = p._state.prepared.raw
    np.testing.assert_array_equal(raw[:42, :, 0], image[100:142, 10:90])
    assert _yellow(raw[42:46, 40])  # the region's bottom edge
    stage = render(p.stage("clahe", window=window))
    held = {s.name: s.image for s in p._state.prepared.stages}
    np.testing.assert_array_equal(
        stage[:42, :, 0], held["clahe"][100:142, 10:90]
    )
    assert not stage[46:, :, :3].any()  # below the region: black
    pair = render(p.edges(1, side_by_side=True, window=window))
    assert pair.shape[:2] == (60, 160)
    # numpy integers count as whole px, in a tuple or an array
    assert np.array_equal(
        render(p.stage("clahe", window=np.array(window))), stage
    )
    shown = render(p.stage("clahe", window=tuple(np.int64(v) for v in window)))
    np.testing.assert_array_equal(shown, stage)


def test_a_window_wins_over_both_regions_of_compare(p: Preview) -> None:
    q = p.change_region(bottom_fraction=0.2)
    # x 60-109, y 20-59: no region edge passes through it
    shown = render(q.stage("clahe", compare=p, window=(60, 20, 50, 40)))
    assert shown.shape[:2] == (40, 100)
    assert not _yellow(shown)


def test_a_whole_image_region_shows_no_outline(p: Preview) -> None:
    whole = p.change_region(bottom_fraction=0)
    for fig in (whole.circles(image=None), whole.image()):
        shown = render(fig)
        assert shown.shape[:2] in ((160, 232), (160, 200))
        assert not _yellow(shown[:, :200])


def test_comparing_different_regions_shows_both(p: Preview) -> None:
    q = p.change_region(bottom_fraction=0.2)  # 128 rows
    for fig in (
        q.circles(1, compare=p, image=None),
        p.circles(1, compare=q, image=None),
    ):
        shown = render(fig)
        assert shown.shape[:2] == (144, 232)  # the larger region
        assert _yellow(shown[126:129, 100])  # q's bottom edge
        assert not _yellow(shown[142:144, 100])  # the figure's edge
    pair = render(q.edges(1, compare=p, side_by_side=True))
    assert pair.shape[:2] == (144, 432)
    assert _yellow(pair[126:129, 100]) and _yellow(pair[126:129, 300])
    for fig in (q.stage("clahe", compare=p), p.stage("clahe", compare=q)):
        shown = render(fig)
        assert shown.shape[:2] == (144, 400)
        assert _yellow(shown[126:129, 100]) and _yellow(shown[126:129, 300])
        assert not _yellow(shown[142:144, :])


def test_comparing_equal_regions_draws_no_outline(
    pair: tuple[Preview, Preview],
) -> None:
    p, q = pair
    shown = render(p.circles(1, compare=q, image=None))
    assert not _yellow(shown[:, :200])


@pytest.mark.parametrize("view", ["image", "stage", "edges", "circles"])
@pytest.mark.parametrize(
    ("window", "message"),
    [
        ("yes", "window must be 'region', 'image' or"),
        (True, "window must be 'region', 'image' or"),
        ((0, 0, 10), "window must be 'region', 'image' or"),
        ((0, 0, 10.0, 10), "window must be 'region', 'image' or"),
        ((0, 0, 0, 10), "at least 1 px wide and high"),
        ((-1, 0, 10, 10), r"inside T1 \(200 x 160 px: x \+ width <= 200"),
        ((190, 0, 20, 10), r"inside T1 \(200 x 160 px: x \+ width <= 200"),
        ((0, 150, 10, 11), r"inside T1 \(200 x 160 px: x \+ width <= 200"),
    ],
)
def test_a_window_must_lie_in_the_image(
    p: Preview, view: str, window: object, message: str
) -> None:
    call = {
        "image": lambda: p.image(window=window),
        "stage": lambda: p.stage("clahe", window=window),
        "edges": lambda: p.edges(1, window=window),
        "circles": lambda: p.circles(window=window),
    }[view]
    with pytest.raises(ParamsError, match=message):
        call()


def test_range_boundary_duplicate_is_left_out_of_views(
    tuning_col: Collection,
) -> None:
    # with d 8-18, range 1 reports the r 8.5 disc at its upper limit:
    # dropped, range 2's circle stays
    p = (
        tuning_col["T1"]
        .preview(progress=False)
        .set_ranges([(8, 18), (16, 44)])
    )
    assert len(p.particles) == 6
    assert p.warnings == ()
    assert _legend_texts(p.circles()) == ["range 1 (3)", "range 2 (3)"]
    assert _legend_texts(p.circles(1)) == ["range 1 (3)"]
    assert "near-identical" not in repr(p)
    record = p._export_record(window="region")
    assert [r["circles"] for r in record["ranges"]] == [3, 3]
    image = read_image(tuning_col.folder.parent / "images" / "T1.tif")

    def detected(preview: Preview) -> pd.DataFrame:
        params = preview.params
        return detect_particles(
            image,
            region=params.region,
            preprocess=params.preprocess,
            hct=params.hct,
        )

    pd.testing.assert_frame_equal(p.particles, detected(p))
    # a change that reuses range 1's pass recomputes the drop
    q = p.change_hct(range=2, accumulator_threshold=21)
    assert q._state.passes[0].reused
    pd.testing.assert_frame_equal(q.particles, detected(q))
    # without range 2's partner, the reused range 1 circle comes back
    alone = p.remove_range(2)
    assert alone._state.passes[0].reused
    assert len(alone.particles) == 4
    pd.testing.assert_frame_equal(alone.particles, detected(alone))


def test_panel_labels_as_large_as_the_legend_text(p: Preview) -> None:
    fig = p.circles(side_by_side=True)
    (label,) = [
        t for ax in fig.axes for t in ax.texts if t.get_text() == "circles"
    ]
    panel = label.axes
    width = panel.get_position().width * fig.get_figwidth() * fig.dpi
    # the key text: 2.4 % of the panel width, in points
    assert label.get_fontsize() == pytest.approx(0.024 * width * 72 / fig.dpi)
