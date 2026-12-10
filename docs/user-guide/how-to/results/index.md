---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Analysing results

`analyze()` groups the primary particles of each image into agglomerates
and measures both. It returns the results: tables of numbers to work with
in Python, and methods that summarise, select, draw and export them. This
page shows what `analyze()` gives; the pages listed at its end take the
next steps.

```{code-cell} python
:tags: [remove-cell]

# The collection as "Correcting the particles" leaves it
# (docs/_data/make_my_analysis.py).
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path("../../../_data").resolve()))
import make_my_analysis as example

os.chdir(tempfile.mkdtemp())
example.after_correcting()
```

## Analyse the collection

This guide analyses the collection `my-analysis` as
{doc}`Correcting the particles </user-guide/how-to/correcting>` leaves it:
four images of two samples, `sample-A` and `sample-B`, with the circles of
`sample-B_01` corrected by hand.

```{code-cell} python
from agglpy import Collection

col = Collection("my-analysis")
res = col.analyze()
```

`analyze()` uses the images the sheet includes, here `sample-A_01`,
`sample-B_01` and `sample-B_02` (`sample-A_02` is excluded). For each image
it uses the corrected circles if the image has a correction, and the
detected circles otherwise. It writes nothing, so after a change to the
collection, such as a new correction, run it again.

If an image is not ready, for example not detected yet, `analyze()` stops
before it measures anything and lists each such image with what to do
({ref}`Before analyze() <status-before-analyze>` in Collection status).

## The tables

`res` holds four tables (pandas DataFrames), linked by the column `image`:

| Table | One row per |
|---|---|
| `res.images` | analysed image: its pixel size, the circles used (`particle_set`) and your columns from the sheet |
| `res.particles` | primary particle: its centre, its size and the agglomerate it belongs to (`agglomerate_id`) |
| `res.agglomerates` | agglomerate: the number of its primary particles (`member_count`), its size and shape |
| `res.contacts` | pair of primary particles that touch or overlap in the image |

A primary particle that touches no other is an agglomerate of one, with
`member_count` 1. The numbers `id` (of a primary particle) and
`agglomerate_id` start again in each image, so a row is found by `image`
together with its number.

`res.images` holds your columns from the sheet, here `sample`
({doc}`Creating a collection </user-guide/how-to/creating-a-collection>`):

```{code-cell} python
res.images[["image", "sample", "particle_set"]]
```

The sizes are in SI units (m, m², m³). Here the first agglomerates, with
their diameter `D`, the diameter of a sphere with the agglomerate's volume:

```{code-cell} python
a = res.agglomerates
a["D_um"] = a["D"] * 1e6  # m → µm
a[["image", "agglomerate_id", "member_count", "D_um"]].head().round(2)
```

```{code-cell} python
:tags: [remove-cell]

# The text above describes these results.
assert list(res.images["image"]) == ["sample-A_01", "sample-B_01", "sample-B_02"]
assert list(res.images["particle_set"]) == ["hct", "corrected", "hct"]
assert (a["member_count"] == 1).any()
assert set(res.contacts["image"]) <= set(res.images["image"])
```

## Statistics over all images

`summary()` gives statistics over the images. By default it takes all of
them together, as one population of primary particles and agglomerates:

```{code-cell} python
s = res.summary(metrics=["N_primary", "particle_D50"])
s["particle_D50"] *= 1e6  # m → µm
s.round(2)
```

`n_images` is the number of images, `N_primary` the number of primary
particles and `particle_D50` their median diameter. Without `metrics=`,
`summary()` gives every value it has; {doc}`Metrics </reference/metrics>`
lists them with their meaning.

## Group or select images

A collection often holds images of several samples. Images of one sample,
taken under the same conditions, belong together, and their statistics
are calculated together. agglpy offers two ways to do this.

To **group**, give `summary()` a column of `res.images` as `by=`, for
example your column `sample`. It gives one row per group:

```{code-cell} python
s = res.summary(by="sample", metrics=["N_primary", "particle_D50"])
s["particle_D50"] *= 1e6  # m → µm
s.round(2)
```

The tables stay as they are; only the statistics are split
({doc}`Statistics per group <statistics>`).

To **select**, `res.subset()` returns results with only part of the
images or agglomerates, for example the images of `sample-B`. Their
tables have fewer rows, and the drawings and the export work on them as on
`res` ({doc}`Selecting results <selecting>`).

```{code-cell} python
:tags: [remove-cell]

# The text above describes these numbers.
by_sample = res.summary(by="sample", metrics=["N_primary"])
assert by_sample["N_primary"].sum() == len(res.particles)
assert list(by_sample["n_images"]) == [1, 2]
```

## The next steps

- {doc}`Selecting results <selecting>`: the results of one sample, of the
  agglomerates of a size, or of a rule of your own.
- {doc}`Statistics per group <statistics>`: statistics per sample or any
  other group of images, and how to choose the values.
- {doc}`Size distributions <size-distributions>`: how the sizes of the
  primary particles and of the agglomerates are distributed.
- {doc}`Drawing the agglomerates <drawing>`: the agglomerates over their
  images, coloured by a value.
- {doc}`The gallery <gallery>`: chosen agglomerates side by side, at one
  scale.
- {doc}`Exporting results <exporting>`: the tables in Excel and CSV files,
  with a record of what they were made from.

```{toctree}
:hidden:

selecting
statistics
size-distributions
drawing
gallery
exporting
```
