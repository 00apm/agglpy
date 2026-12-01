"""The area of one image drawn on one axes, shared by res.draw and
res.gallery: here the pixel cut."""

import numpy as np

from agglpy.app._sheets import cut
from agglpy.core import Bounds


def test_cut_takes_the_pixels_overlapping_the_area() -> None:
    image = (np.arange(600) % 256).astype(np.uint8).reshape(20, 30)
    whole = cut(image, Bounds(-0.5, -0.5, 29.5, 19.5))
    assert whole is not None
    assert whole[0].shape == (20, 30) and whole[1] == (0, 0)
    part = cut(image, Bounds(2.0, 3.2, 5.0, 6.0))
    assert part is not None
    assert part[0].shape == (4, 4) and part[1] == (2, 3)
    np.testing.assert_array_equal(part[0], image[3:7, 2:6])
    # past the image's top-left corner: only the pixels inside
    edge = cut(image, Bounds(-10, -10, 1.2, 0.3))
    assert edge is not None
    assert edge[0].shape == (1, 2) and edge[1] == (0, 0)
    assert cut(image, Bounds(40, 0, 50, 5)) is None
