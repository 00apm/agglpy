---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Analysing results

Once a collection holds the primary particles of its images, the circles
found by the detection or corrected by hand, agglpy can analyse how they
are connected. `analyze()` does two things:

- it finds the agglomerates: groups of primary particles connected to
  each other;
- it calculates properties that help to understand the primary particles
  and the structure of the agglomerates.

`analyze()` returns the results, an {py:class}`agglpy.Results` object. It
gives you:

- tables of the images, primary particles, agglomerates and contacts;
- methods that summarise, select, draw and export these data.

This page shows briefly how to use `analyze()` and directs you to the
detailed guides on each part of the analysis.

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

(results-open-collection)=
## Open the collection

The guides of this section work on the collection `my-analysis`: four SEM
images of two samples, `sample-A` and `sample-B`. It is the collection as
{doc}`Correcting the particles </user-guide/how-to/correcting>` leaves it. The primary
particles of every image except `sample-A_02`, which is
excluded, are detected, and those of `sample-B_01` are corrected by hand.

If you followed the earlier guides, you have the folder `my-analysis`
already. Otherwise,
{download}`download agglpy-my-analysis.zip <../../../_generated/agglpy-my-analysis.zip>`
and unzip it. It holds the folder `my-analysis`.

`Collection("my-analysis")` opens the collection in that folder. Run the
code in the folder that holds `my-analysis`:

```{code-cell} python
from agglpy import Collection

col = Collection("my-analysis")
```

## Analyse the collection

```{code-cell} python
res = col.analyze()
```

`sample-A_02` is excluded in `images.xlsx`, the list of the collection's
images, so `res` holds the results of the other three images.

## The tables

`res` holds four tables, pandas DataFrames:

| Table | One row per | Identified by |
|---|---|---|
| `res.images` | analysed image | `image` |
| `res.particles` | primary particle | `image`, `id` |
| `res.agglomerates` | agglomerate | `image`, `agglomerate_id` |
| `res.contacts` | pair of primary particles that touch or overlap in the image | `image`, `id_a`, `id_b` |

The tables are linked by these columns. Each primary particle carries the
`agglomerate_id` of its agglomerate. Each contact carries the `id` of its
two primary particles, as `id_a` and `id_b`, and the `agglomerate_id` of
their agglomerate.

The numbers `id` and `agglomerate_id` start again in each image. A primary
particle or an agglomerate is therefore identified by its number together
with its `image`.

A primary particle that touches no other is an agglomerate of its own. Its
`member_count`, the number of primary particles in the agglomerate, is 1.

Besides these columns, each table holds what agglpy measured, in SI units
(m, m², m³). Here the first rows of `res.agglomerates`, with the diameter
`D`, the diameter of a sphere with the agglomerate's volume:

```{code-cell} python
a = res.agglomerates
a["D_um"] = a["D"] * 1e6  # m → µm
a[["image", "agglomerate_id", "member_count", "D_um"]].head().round(2)
```

```{code-cell} python
:tags: [remove-cell]

# The text above describes these results.
assert list(res.images["image"]) == ["sample-A_01", "sample-B_01", "sample-B_02"]
assert list(res.contacts.columns[:4]) == ["image", "agglomerate_id", "id_a", "id_b"]
assert (a["member_count"] == 1).any()
```

## Statistics over all images

`summary()` calculates statistics over the images of the results. By
default it takes all of them together, as if they were one large image:

```{code-cell} python
s = res.summary(metrics=["N_primary", "particle_D50"])
s["particle_D50"] *= 1e6  # m → µm
s.round(2)
```

`n_images` is the number of images, `N_primary` the number of primary
particles and `particle_D50` their median diameter.

`metrics=` chooses the values; without it, `summary()` gives all of them.
{doc}`Metrics </reference/metrics>` lists every value with its meaning.

## Group or select images

A collection often holds images of several samples. The images of one
sample, taken under the same conditions, belong together, and their
statistics are calculated together. agglpy offers two ways to do this:
grouping and selecting.

### Group

`summary(by=...)` groups the images by a column of `res.images`. The
columns you added to `images.xlsx` are there, here `sample`
({doc}`Creating a collection </user-guide/how-to/creating-a-collection>`):

```{code-cell} python
res.images[["image", "sample"]]
```

Grouped by `sample`, `summary()` gives one row per sample:

```{code-cell} python
s = res.summary(by="sample", metrics=["N_primary", "particle_D50"])
s["particle_D50"] *= 1e6  # m → µm
s.round(2)
```

Grouping changes only the statistics; the tables stay as they are.
{doc}`Statistics per group <statistics>` shows how to group and which
values to choose.

### Select

`res.subset()` returns new results that hold only some of the images or
agglomerates, here the images of `sample-B`:

```{code-cell} python
sample_b = res.subset(images=res.images["sample"] == "sample-B")
s = sample_b.summary(metrics=["N_primary", "particle_D50"])
s["particle_D50"] *= 1e6  # m → µm
s.round(2)
```

The tables of `sample_b` hold only the rows of these two images, and its
statistics cover only them. The drawings and the export work on
`sample_b` as on `res`. {doc}`Selecting results <selecting>` shows how to
select by image, by agglomerate or by a column of your own.

```{code-cell} python
:tags: [remove-cell]

# The text above describes these numbers.
by_sample = res.summary(by="sample", metrics=["N_primary"])
assert by_sample["N_primary"].sum() == len(res.particles)
assert list(by_sample["n_images"]) == [1, 2]
assert sample_b.summary(metrics=["N_primary"]).loc[0, "N_primary"] == by_sample.loc[1, "N_primary"]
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
