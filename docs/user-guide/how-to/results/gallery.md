---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Gallery of agglomerates

`analyze()` returns the results of all analysed images of a collection
together. The results hold tables of the images, the primary particles,
the agglomerates and the contacts
({ref}`What the results hold <results-what-they-hold>`).

A gallery shows the agglomerates you select side by side, each in a
square tile cut out of its image. All tiles show an area of the same
size, so the sizes and the shapes of the agglomerates can be compared.
The gallery is one figure, ready for a report.

`res.gallery()` makes the gallery. This page shows how to:

1. select agglomerates for the gallery by a rule;
2. select agglomerates for the gallery by their ids;
3. save the gallery.

```{code-cell} python
:tags: [remove-cell]

# Unpack the download, as the reader does (docs/_data/make_my_analysis.py).
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path("../../../_data").resolve()))
import make_my_analysis as example

os.chdir(tempfile.mkdtemp())
example.open_download()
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

The galleries on this page show the agglomerates of the image
`sample-B_01`. `res.subset()` selects the results of that image
({ref}`Selecting results <selecting-by-image>`):

```{code-cell} python
b01 = res.subset(images="sample-B_01")
```

## Select agglomerates by a rule

`res.gallery()` takes rows of the table `res.agglomerates`, one row per
agglomerate, and shows one tile for each row. Select the rows with
pandas. Here `nlargest()` selects the 12 agglomerates with the most
primary particles, the largest `member_count`:

```{code-cell} python
a = b01.agglomerates
largest = a.nlargest(12, "member_count")
b01.gallery(largest, color_by="member_count", legend="member_count [-]")
```

`color_by=` and `legend=` work as in `res.draw()`
({doc}`Drawing the agglomerates <drawing>`). Each agglomerate is filled
with the colour that the scale gives to its `member_count`, and the
colorbar below the tiles shows the scale.

The tiles follow the order of the rows of `largest`, so the agglomerate
with the most primary particles comes first.

Every tile shows an area of the same size, large enough for the largest
of the selected agglomerates. The scale bar on the first tile holds for
every tile. A tile shows only the analysed region of the image; where
the tile reaches beyond the region, it shows a white background.

To compare two galleries, for example the largest agglomerates of
`sample-B_01` and of `sample-B_02`, give both galleries the same tile
size. `frame_size=` sets the side of the tiles, in m:

```{code-cell} python
b02 = res.subset(images="sample-B_02")
largest_b02 = b02.agglomerates.nlargest(12, "member_count")

gallery_b01 = b01.gallery(largest, frame_size=15e-6)  # 15 µm in m
gallery_b02 = b02.gallery(largest_b02, frame_size=15e-6)
```

A condition selects rows too, for example
`a[a["member_count"] > 10]`, the agglomerates of more than 10 primary
particles. {doc}`Selecting results <selecting>` shows how to write other
conditions on the columns.

The other options of `res.draw()` that set the look of a drawing work in
`res.gallery()` too, for example `cmap=` and `alpha=`. Their defaults
differ: a gallery outlines the circle of each primary particle, fills
the other agglomerates in grey and shows the image fainter.

`by=` groups the tiles by a column of the selected rows or of
`res.images`, for example `by="sample"`. Each
group starts a new row of tiles under a heading, and all groups share
one tile size and one colour scale.

```{code-cell} python
:tags: [remove-cell]

# The text above describes this selection.
assert len(largest) == 12
assert list(largest["member_count"]) == sorted(largest["member_count"], reverse=True)
```

## Select agglomerates by their ids

`res.gallery()` shows any rows of `res.agglomerates`, so you can also
select agglomerates one by one. `agglomerate_id` numbers the agglomerates
of each image, and `res.agglomerates` lists the `agglomerate_id` of every
agglomerate with its properties. To find the ids of the agglomerates you
want, filter or sort `res.agglomerates` by their properties and read the
`agglomerate_id` of the rows. Here six agglomerates of different
shapes, coloured by their diameter `D`:

```{code-cell} python
a["D_um"] = a["D"] * 1e6  # m → µm
a["caption"] = (
    "ID = " + a["agglomerate_id"].astype(str)
    + "\nD = " + a["D_um"].map("{:.1f} µm".format)
)
chosen = a[a["agglomerate_id"].isin([20, 31, 88, 200, 242, 325])]
b01.gallery(
    chosen,
    color_by="D_um",
    legend="D [µm]",
    caption="caption",
    ncols=4,
)
```

`isin()` selects the rows whose `agglomerate_id` is in the list.

`caption=` takes the name of a column of the selected rows and writes the
value of the column under each tile. Here the column `caption` holds a
text made with pandas from the `agglomerate_id` and the diameter `D_um`
of each agglomerate. A caption does not wrap; `\n` starts a new line.

`ncols=` sets the number of tiles in a row, here 4; the default is 6.

```{code-cell} python
:tags: [remove-cell]

# The text above describes this selection.
assert len(chosen) == 6
```

## Save the gallery

`res.gallery()` returns the gallery. `export()` of the gallery saves it
as one PNG file into `my-analysis/exports/galleries/`. This example
saves the two galleries of the largest agglomerates of `sample-B_01` and
`sample-B_02`:

```{code-cell} python
:tags: [remove-output]

gallery_b01.export(name="sample-B_01 largest")
gallery_b02.export(name="sample-B_02 largest")
```

`name=` gives the name of the file, here `sample-B_01 largest.png` and
`sample-B_02 largest.png`. Without `name=`, the file is `gallery.png`,
so each gallery saved into one folder needs a name of its own.

```{code-cell} python
:tags: [remove-cell]

# The text above describes these files.
saved = sorted(p.name for p in Path("my-analysis/exports/galleries").iterdir())
assert saved == ["sample-B_01 largest.png", "sample-B_02 largest.png"]
```

`export()` can also write into a folder you name in the call, as for
{doc}`drawings <drawing>`. `export()` stops with an error instead of
replacing a PNG file saved earlier; `export(overwrite=True)` replaces
it.

By default, the PNG has 200 dpi, the gallery as you see it in the
notebook. A higher `dpi=` gives a larger PNG with sharper lines and
text, for example `export(dpi=300)`.

```{seealso}
{py:meth}`agglpy.Results.gallery` lists every option of
`res.gallery()`.
```
