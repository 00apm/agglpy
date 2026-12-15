---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Quickstart

This page takes one SEM image through a complete analysis, the same steps
you would run on your own images. The image shows spherical primary
particles deposited on a substrate. agglpy detects each primary particle,
groups the touching ones into agglomerates and measures both. The steps:

1. create a collection, the folder agglpy works in;
2. detect the primary particles;
3. check the detection and, if needed, correct it by hand;
4. group the primary particles into agglomerates and measure them;
5. look at the results and export them.

To run it yourself,
{download}`download agglpy-quickstart.zip <../_generated/agglpy-quickstart.zip>`,
unzip it and open `quickstart.ipynb` in JupyterLab, Jupyter Notebook or
VS Code, with agglpy {doc}`installed </getting-started/installation>`.

```{code-cell} python
:tags: [remove-cell]

# Run in a fresh folder holding the two data files, as the reader does.
import os
import shutil
import tempfile
from pathlib import Path

data = Path("../_data/quickstart").resolve()
os.chdir(tempfile.mkdtemp())
for file in sorted(data.iterdir()):
    shutil.copy(file, file.name)
```

## Create a collection

agglpy works on a collection: a folder for a set of images and everything
made from them. It holds a sheet listing the images (`images.xlsx`, one row
per image), the detection settings (`agglpy.yml`) and agglpy's own files
(`agglpy/`, for example the detected circles). The pixel size is read from
the image file, so the results come out in physical units, not in pixels.

```{code-cell} python
from agglpy import Collection

col = Collection.create("my-collection", "sem-image.tif")
```

## Detect the primary particles

The detection finds the edges of the particles in the image and records
each primary particle as a circle (with the Hough Circle Transform): its
centre `x`, `y` and radius `r`, in pixels.

It needs a few settings; the ones below suit this image, and
{doc}`Detecting particles </user-guide/how-to/detecting>` shows how to find
them for yours.

```{code-cell} python
ranges = [
    dict(d_min=3, d_max=68, canny_threshold=120, accumulator_threshold=15),
    dict(d_min=68, d_max=116, canny_threshold=160, accumulator_threshold=16),
    dict(d_min=116, d_max=300, canny_threshold=180, accumulator_threshold=23),
]
col.set_params(preprocess={"median_blur": 5}, hct={"ranges": ranges})
col.detect()
```

`detect()` saves the circles in the collection, in
`my-collection/agglpy/sem-image/particles_hct.csv`: one row per circle,
with the columns `id`, `x`, `y` and `r`. A correction by hand starts from
this file.

## Check the detection

The circles alone don't show the agglomerates. `analyze()` finds which
primary particles touch and groups them into agglomerates. `draw()` draws
the agglomerates over the image, each in one colour: here by
`member_count`, the number of primary particles in the agglomerate.

```{code-cell} python
res = col.analyze()
res.draw(color_by="member_count")
```

```{code-cell} python
:tags: [remove-cell]

# The text below describes this picture.
assert len(res.particles) == 138
assert res.agglomerates["member_count"].max() == 42
```

Most primary particles are found, but not all: some small ones are missing,
and a missing particle can split an agglomerate in two. Some circles are too
small or too large. For some uses the automatic detection is enough; where
it is not, correct it by hand.

## Correct the detection

You can correct the circles in any program you like. agglpy reads them back
from a CSV table, either in its own format (the columns `id`, `x`, `y`, `r`,
as in `particles_hct.csv`) or as saved by agglpy's Fiji macros. Fiji works
well for the task: {doc}`Correcting the particles
</user-guide/how-to/correcting>` shows how. The correction here was made in
Fiji, starting from `particles_hct.csv`.

```{code-cell} python
col.import_particles("sem-image", "sem-image_corrected.csv")
```

## See the corrected result

Analysed again, the results come from the corrected circles:

```{code-cell} python
res = col.analyze()
res.draw(color_by="member_count")
```

```{code-cell} python
:tags: [remove-cell]

# The text below describes this picture.
assert len(res.particles) == 200
assert res.agglomerates["member_count"].max() == 67
```

The missing primary particles are included now, and the cluster at the top
right is one agglomerate.

## Measure

`res` holds the results as tables (pandas DataFrames). `res.agglomerates`
has one row per agglomerate, with the properties `analyze()` measured; here
the five with the most primary particles:

```{code-cell} python
a = res.agglomerates
a["D_um"] = a["D"] * 1e6  # the tables are in SI units: m → µm
a.nlargest(5, "member_count")[["member_count", "D_um", "touches_edge"]].round(2)
```

`summary()` gives statistics over a set of images (for example several
images of one sample), such as the median diameter of the primary
particles, `particle_D50`:

```{code-cell} python
s = res.summary(metrics=["particle_D50"])
s["particle_D50"] *= 1e6  # m → µm
s.round(2)
```

:::{seealso}
Every value `summary()` can give, with its meaning:
{doc}`Summary statistics </reference/summary-statistics>`. Grouping
images and choosing values:
{doc}`Statistics per group </user-guide/how-to/results/statistics>`.
:::

## Gallery

A gallery shows chosen agglomerates side by side, at one scale; here the
six largest:

```{code-cell} python
res.gallery(a.nlargest(6, "member_count"), ncols=3)
```

## Export

`export()` writes the tables to an Excel workbook and to CSV files, into
`my-collection/exports/results/`:

```{code-cell} python
folder = res.export()
sorted(p.name for p in folder.iterdir())
```

## With your own images

- {doc}`/user-guide/how-to/creating-a-collection`:
  the sheet, your own columns, the pixel size.
- {doc}`Detecting particles </user-guide/how-to/detecting>`: settings for
  your images.
- {doc}`Correcting the particles </user-guide/how-to/correcting>`: the Fiji
  macros.
- {doc}`Analysing results </user-guide/how-to/results/index>`: statistics
  per sample, size distributions, drawings, the gallery and the export.
