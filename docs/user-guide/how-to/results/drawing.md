---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Drawing the agglomerates

`analyze()` returns the results of all analysed images of a collection
together. The results hold tables of the images, the primary particles,
the agglomerates and the contacts
({ref}`What the results hold <results-what-they-hold>`).

The table `res.agglomerates` gives the properties of each agglomerate as
numbers, for example its diameter or the number of its primary
particles. You can visualize these numbers by drawing the agglomerates
over their image, each agglomerate filled with a colour that stands for
the value of one property. The drawing shows how the values are spread
over the image, and you can evaluate the analysis by eye.

`res.draw()` makes these drawings. This page shows how to:

1. draw the agglomerates of one image;
2. colour the agglomerates by another property;
3. draw the primary particles;
4. draw several images;
5. save the drawings.

```{code-cell} python
:tags: [remove-cell]

# Unpack the download, as the reader does (docs/_data/make_my_analysis.py).
import base64
import html
import io
import os
import sys
import tempfile
from pathlib import Path

from IPython import get_ipython

from agglpy import Drawings

sys.path.insert(0, str(Path("../../../_data").resolve()))
import make_my_analysis as example

os.chdir(tempfile.mkdtemp())
example.open_download()


def half_size(drawings):
    """Show drawings as half-size JPEGs.

    The full-size PNGs are about 7 MB each and would make the page too
    large to load; the reader's notebook shows them as they are.
    """
    parts = []
    for name in drawings:
        buffer = io.BytesIO()
        drawings[name].savefig(buffer, format="jpg", dpi=36)
        data = base64.b64encode(buffer.getvalue()).decode("ascii")
        parts.append(
            f"<p>{html.escape(name)}</p>"
            f'<img src="data:image/jpeg;base64,{data}" style="max-width:100%">'
        )
    return "".join(parts)


get_ipython().display_formatter.formatters["text/html"].for_type(
    Drawings, half_size
)
```

## Start from the results

This guide works on the collection `my-analysis`, as
{doc}`Correcting the particles </user-guide/how-to/correcting>` leaves the
collection. {ref}`Open the collection <results-open-collection>` shows
where to get the collection and how to open it. Open the collection and
analyse it:

```{code-cell} python
from agglpy import Collection

res = Collection("my-analysis").analyze()
```

## Draw the agglomerates of one image

Call `res.draw()` with the name of the image to draw. `color_by` takes the
name of the column of `res.agglomerates` whose values set the colours.
Here the column is `member_count`, the number of primary particles in
each agglomerate:

```{code-cell} python
res.draw("sample-B_01", color_by="member_count", legend="member_count [-]")
```

The colorbar on the right shows the colour scale. The scale runs from
the smallest to the largest `member_count` of the drawn agglomerates and
gives each value a colour. Each agglomerate is filled with the colour
that the scale gives to its `member_count`.

`legend=` sets the title of the colorbar, here the column name with its
unit, `[-]` for a number without a unit. Without `legend=`, the title is
the column name alone.

`res.agglomerates` also lists the single primary particles, those that
touch no other primary particle, with a `member_count` of 1. The drawing
fills them with the colour of 1 on the scale.

```{code-cell} python
:tags: [remove-cell]

# The text above describes this picture.
b01 = res.agglomerates[res.agglomerates["image"] == "sample-B_01"]
assert (b01["member_count"] == 1).any()
```

The drawing shows the analysed region of the image, the image without
the info bar that `bottom_fraction` in
{doc}`agglpy.yml </reference/agglpy-yml>` cuts off. `window="image"`
draws the whole image, and `window=(x, y, width, height)` a rectangle of
it, in pixels, with `(x, y)` its top-left corner.

`circles=True` also outlines the circle of each primary particle in the
coloured agglomerates.

`norm="log"` makes the colour scale logarithmic, so that equal ratios of
values, such as 1 to 10 and 10 to 100, take equal steps of colour. A
logarithmic scale suits values that span a wide range, as `member_count`
does in the analysed images of `my-analysis`, from 1 to 71.

```{code-cell} python
:tags: [remove-cell]

# The text above describes these values.
assert res.agglomerates["member_count"].min() == 1
assert res.agglomerates["member_count"].max() == 71
```

## Colour the agglomerates by another property

`color_by` takes any column of `res.agglomerates`. The column `D` is the
volume-equivalent diameter of each agglomerate
({doc}`Method </user-guide/explanation/method>` says how it is
calculated), in m, like every length in the results.

```{code-cell} python
res.agglomerates["D_um"] = res.agglomerates["D"] * 1e6  # m → µm
res.draw("sample-B_01", color_by="D_um", legend="D [µm]", image_alpha=0.4)
```

`image_alpha=0.4` makes the image partly transparent, so the white
background of the figure shows through and the image turns light grey.
The coloured agglomerates stand out against the lighter image.

To colour only some of the agglomerates, pass `select=` a True / False
value for each row of `res.agglomerates`. For example,
`select=res.agglomerates["member_count"] > 10` colours the agglomerates
of more than ten primary particles and outlines the other agglomerates
in grey. {doc}`Selecting results <selecting>` shows how to write other
conditions on the columns.

## Draw the primary particles

`what="particles"` draws the primary particles instead of the
agglomerates. `color_by` then takes a column of `res.particles`, and each
primary particle is filled with the colour that the scale gives to its
value. Here the column is the diameter of each primary particle in µm:

```{code-cell} python
res.particles["D_um"] = res.particles["D"] * 1e6  # m → µm
res.draw("sample-B_01", what="particles", color_by="D_um", legend="D [µm]")
```

The drawing shows where the small and the large primary particles lie.

## Draw several images

Without a name, `res.draw()` draws every image of the results:

```{code-cell} python
res.draw(
    color_by="D_um",
    legend="D [µm]",
    cmap="plasma",
    image=False,
    alpha=1,
)
```

All the drawings share one colour scale. The scale runs from the
smallest to the largest `D_um` of the agglomerates in all the drawn
images, so a colour stands for the same diameter in every drawing, and
the drawings can be compared.

`cmap=` sets the colour map of the scale, here `plasma`. It takes the
name of any
[matplotlib colormap](https://matplotlib.org/stable/users/explain/colors/colormaps.html).

`image=False` leaves out the image, so the agglomerates are drawn on a
plain white background.

`alpha=1` fills the agglomerates with the full colours of the scale. By
default the fills are half transparent (`alpha=0.5`), so that the image
shows through them; on a white background they would look pale.

To draw only the images of one sample, select the images first with
`res.subset(images=...)`
({ref}`Selecting results <selecting-by-image>`) and call `draw()` on the
selected results.

## Save the drawings

`res.draw()` returns the drawings, one figure per image. `export()` of
the drawings saves one PNG file per image into
`my-analysis/exports/drawings/`:

```{code-cell} python
d = res.draw(
    color_by="D_um",
    legend="D [µm]",
    cmap="plasma",
    image=False,
    alpha=1,
)
paths = d.export()
[p.name for p in paths]
```

`export()` can also write into a folder you name in the call, for
example `d.export("figures")`. A relative path starts
from the current folder, the notebook's folder when you work in a
notebook. `export()` creates the folder if it does not exist.

`export()` stops with an error instead of replacing PNG files saved
earlier; `export(overwrite=True)` replaces them.

By default, the image keeps its size in each PNG, one pixel of the PNG
for each pixel of the image. A higher `dpi=` gives a larger PNG, for
example `export(dpi=200)`, with the lines and the text drawn in more
pixels.

`scale_bar=True` in `res.draw()` adds a scale bar to each drawing.

```{seealso}
A {doc}`gallery of agglomerates <gallery>` shows agglomerates you select
side by side, in tiles of one size.
```
