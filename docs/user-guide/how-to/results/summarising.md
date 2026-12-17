---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Summarising results

`analyze()` returns the results of all analysed images of a collection
together. The results hold tables of the images, the primary particles,
the agglomerates and the contacts
({ref}`What the results hold <results-what-they-hold>`).

A collection often holds images of several samples. To compare the
samples, you need statistics of each sample: how many primary particles
the images hold, how many primary particles an agglomerate holds on
average, how large the primary particles are.

`res.summary()` calculates such statistics. This page shows how to:

1. calculate the statistics of all images together;
2. choose the statistics;
3. calculate the statistics per sample;
4. calculate the statistics by other columns of your own;
5. calculate the statistics per image.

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

## Calculate the statistics of all images

Without arguments, `res.summary()` takes all analysed images together and
gives one row:

```{code-cell} python
res.summary()
```

The row starts with `n_images`, the number of images. Each other column
is one statistic, in SI units, for example diameters in m and numbers
per area in m⁻².
{doc}`Summary statistics </reference/summary-statistics>` lists every
statistic with its unit and meaning.

## Choose the statistics

`metrics=` chooses the statistics, in the order given:

```{code-cell} python
s = res.summary(metrics=["N_primary", "n_ppA", "particle_D50"])
s["particle_D50"] *= 1e6  # m → µm
s.round(2)
```

`N_primary` is the number of primary particles, `n_ppA` the mean number
of primary particles per agglomerate and `particle_D50` the median
diameter of the primary particles.

The statistics are grouped in families. Each family describes one
property of the particles:

- `counts`: the numbers of primary particles, agglomerates and single
  primary particles;
- `ratios`: how strongly the primary particles are agglomerated;
- `contacts`: how densely the primary particles of the agglomerates touch
  each other;
- `structure`: what the agglomerates are built of, for results of
  `res.with_structure()`
  ({doc}`Agglomerate structure </user-guide/explanation/agglomerate-structure>`);
- `per_area`: the numbers of particles per area of the images, and the
  share of the area they cover;
- `particle_size`: the diameters of the primary particles;
- `aerosol_size`: the diameters of the aerosol particles, the
  agglomerates and the single primary particles together;
- `member_count`: how many primary particles the agglomerates hold.

`metrics=` takes the name of a family and gives all its statistics, here
the family `ratios`:

```{code-cell} python
res.summary(metrics=["ratios"]).round(3)
```

Families and single statistics can be mixed, for example
`metrics=["counts", "particle_D50"]`.
{doc}`Summary statistics </reference/summary-statistics>` lists the
statistics of each family with their meanings.

## Calculate the statistics per sample

`by=` groups the images by a column of `res.images`. The columns you
added to `images.xlsx` are there, here `sample` and `temperature_C`
({doc}`Creating a collection </user-guide/how-to/creating-a-collection>`):

```{code-cell} python
res.images[["image", "sample", "temperature_C"]]
```

Grouped by `sample`, `summary()` gives one row per sample:

```{code-cell} python
s = res.summary(by="sample", metrics=["N_primary", "n_ppA", "particle_D50"])
s["particle_D50"] *= 1e6  # m → µm
s.round(2)
```

`n_images` is the number of images of each sample. The statistics of a
sample take all its images together, as if they were one large image.

```{code-cell} python
:tags: [remove-cell]

# The text above describes this table.
assert list(s["sample"]) == ["sample-A", "sample-B"]
assert list(s["n_images"]) == [1, 2]
assert s["N_primary"].sum() == len(res.particles)
```

## Calculate the statistics by other columns

Any of your columns groups the images the same way: a temperature, the
date of the measurement, the operator. Here the column `temperature_C`:

```{code-cell} python
s = res.summary(by="temperature_C", metrics=["N_primary", "n_ppA"])
s.round(2)
```

In this collection the images of each sample were made at one
temperature, so the rows hold the same numbers as the rows per sample.

`by=` takes a list of columns too. `summary()` then gives one row per
combination of their values: for samples made at several temperatures,
`by=["sample", "temperature_C"]` gives one row per sample and
temperature.

```{code-cell} python
:tags: [remove-cell]

# The text above describes this table.
assert list(s["temperature_C"]) == [800, 900]
assert list(s["n_images"]) == [1, 2]
per_sample = res.summary(by="sample", metrics=["N_primary", "n_ppA"])
numbers = ["n_images", "N_primary", "n_ppA"]
assert s[numbers].equals(per_sample[numbers])
```

## Calculate the statistics per image

`image` is a column of `res.images` too. Grouped by `image`, `summary()`
gives one row per image:

```{code-cell} python
per_image = res.summary(
    by="image", metrics=["agglomerated_fraction", "coverage"]
)
per_image.round(3)
```

`agglomerated_fraction` is the number of primary particles that belong to
agglomerates, relative to the total number of primary particles.
`coverage` is the share of the analysed area of the image that the
primary particles cover.

```{code-cell} python
:tags: [remove-cell]

# The text above describes this table.
assert list(per_image["image"]) == ["sample-A_01", "sample-B_01", "sample-B_02"]
```

## Statistics of a part of the results

To calculate the statistics of a part of the results, for example of
the agglomerates of a given size, select the part first
({doc}`Selecting results <selecting>`) and call `summary()` on the
selection. {doc}`Exporting results <exporting>` shows how to save a
summary table together with the results.
