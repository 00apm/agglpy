---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Analysing results

Once a
{doc}`collection </user-guide/how-to/creating-a-collection>` holds the
primary particles of its images, the circles found by the
{doc}`detection </user-guide/how-to/detecting>` or
{doc}`corrected by hand </user-guide/how-to/correcting>`, agglpy can
analyse how they are connected. `analyze()` does two things:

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

The guides of *Analysing results* work on `my-analysis`, the collection of
the earlier guides. It holds four SEM images of two samples, `sample-A`
and `sample-B`.

These guides start from the collection as
{doc}`Correcting the particles </user-guide/how-to/correcting>` leaves it.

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

(results-analyse)=
## Analyse the collection

```{code-cell} python
res = col.analyze()
```

`res.images` lists the analysed images:

```{code-cell} python
res.images[["image", "particle_set"]]
```

`sample-A_02` is excluded in `images.xlsx`, the list of the collection's
images, so it is not analysed. `particle_set` shows which circles were
analysed: the corrected ones for `sample-B_01`, the detected ones (`hct`)
for the other two images.

```{code-cell} python
:tags: [remove-cell]

# The text above describes this table.
assert list(res.images["image"]) == ["sample-A_01", "sample-B_01", "sample-B_02"]
assert list(res.images["particle_set"]) == ["hct", "corrected", "hct"]
```

(results-what-they-hold)=
## What the results hold

`res` holds four tables, pandas DataFrames:

- `res.images`: one row per analysed image, with its pixel size, its
  size and the columns you added to `images.xlsx`;
- `res.particles`: one row per primary particle, with its position,
  diameter, volume and agglomerate;
- `res.agglomerates`: one row per agglomerate or single primary
  particle, with its number of primary particles, size, volume and shape;
- `res.contacts`: one row per pair of primary particles that may touch
  each other.

{doc}`Result tables </reference/result-tables>` lists every column of the
four tables with its unit and meaning.

The values are in SI units (m, m², m³). Here the first rows of
`res.agglomerates`, with the volume-equivalent diameter `D` of each
agglomerate
({ref}`Method <method-size>` says how it is
calculated):

```{code-cell} python
a = res.agglomerates
a["D_um"] = a["D"] * 1e6  # m → µm
a[["image", "agglomerate_id", "member_count", "D_um"]].head().round(2)
```

`member_count` is the number of primary particles in the agglomerate. A
primary particle that touches no other has a row too, with a
`member_count` of 1.

```{code-cell} python
:tags: [remove-cell]

# The text above describes these rows.
assert (a["member_count"].head() == 1).any()
```

## Statistics over all images

`summary()` calculates statistics of the primary particles and the
agglomerates, for example the mean number of primary particles per
agglomerate, the median and quantiles of the diameters, and the numbers
per area of the image.

By default `summary()` takes all images of the results together, as if
they were one large image:

```{code-cell} python
s = res.summary(metrics=["N_primary", "particle_D50"])
s["particle_D50"] *= 1e6  # m → µm
s.round(2)
```

`n_images` is the number of images, `N_primary` the number of primary
particles and `particle_D50` their median diameter.

`metrics=` chooses the values; without it, `summary()` gives all of them.
{doc}`Summary statistics </reference/summary-statistics>` lists every
value with its meaning.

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
{doc}`Summarising results <summarising>` shows how to group and which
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
- {doc}`Summarising results <summarising>`: statistics per sample or any
  other group of images, and how to choose the values.
- {doc}`Size distributions <size-distributions>`: how the sizes of the
  primary particles and of the agglomerates are distributed.
- {doc}`Drawing the agglomerates <drawing>`: the agglomerates over their
  images, coloured by a value.
- {doc}`Gallery of agglomerates <gallery>`: agglomerates you
  select side by side, in tiles of one size.
- {doc}`Exporting results <exporting>`: the tables in Excel and CSV files,
  with a record of what they were made from.

```{toctree}
:hidden:

selecting
summarising
size-distributions
drawing
gallery
exporting
```
