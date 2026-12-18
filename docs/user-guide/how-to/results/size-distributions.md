---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Size distributions

`analyze()` returns the results of all analysed images of a collection
together. The results hold tables of the images, the primary particles,
the agglomerates and the contacts
({ref}`What the results hold <results-what-they-hold>`).

A size distribution shows how the sizes of particles are spread. It
gives the share of the particles in each size class, a range of
diameters. The share is counted in one of these ways:

- the number size distribution of the primary particles: the share of
  the number of primary particles in each class;
- the surface or volume size distribution of the primary particles: the
  share of their surface or volume in each class;
- the size distribution of the agglomerates: the share of the
  agglomerates in each class, by their volume-equivalent diameter.

`res.distribution()` calculates these distributions. This page shows how
to:

1. choose the size classes;
2. calculate the primary particle size distribution for the entire
   collection;
3. calculate the primary particle size distribution per sample;
4. calculate the primary particle volume size distribution;
5. calculate the agglomerate size distributions.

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

## Choose the size classes

To calculate a size distribution, divide the range of diameters into
size classes. A size class is a range of diameters between two
boundaries, its edges. `size_classes()` gives the edges, here from 0.1 to
100 µm, four classes per decade on a log scale:

```{code-cell} python
from agglpy import size_classes

edges = size_classes(0.1e-6, 100e-6, step=10**0.25, scale="log")
(edges * 1e6).round(2)  # m → µm
```

The edges are in m, like the diameters in the results. For classes of
equal width, use `scale="linear"`; any increasing list of edges works
too. A particle with a diameter outside the classes is not counted, and a
warning says how many were left out.

## Primary particle size distribution for the entire collection

`res.distribution()` takes the table, the column and the edges. The
column `D` of `res.particles` is the diameter of each primary particle.
The distribution counts the primary particles in each class, so it is
the number size distribution:

```{code-cell} python
d = res.distribution("particles", "D", edges)
d[["left", "right"]] *= 1e6  # m → µm
d[["left", "right", "amount", "fraction", "cumulative"]].round(3)
```

Each row is one size class, from `left` to `right`. `amount` is the
number of primary particles in the class, `fraction` their share of all
primary particles and `cumulative` the share up to the class's right
edge.

```{code-cell} python
:tags: [remove-cell]

# The text above describes this table: every primary particle counted.
assert d["amount"].sum() == len(res.particles)
```

## Primary particle size distribution per sample

Without `by=`, `res.distribution()` calculates one distribution of all
primary particles of the analysed images
({ref}`Analyse the collection <results-analyse>`). If your collection
holds several samples, for example made under different experimental
conditions, group the results
({doc}`Summarising results <summarising>`). `by=` groups the images by a
column of `res.images`. Grouped by `sample`, the shares are calculated
within each sample, so samples with different numbers of primary
particles can be compared:

```{code-cell} python
d = res.distribution("particles", "D", edges, by="sample")
d["mid"] = (d["mid"] * 1e6).round(2)  # m → µm
number_psd = d.pivot(index="mid", columns="sample", values="fraction")
number_psd.round(3)
```

`pivot` puts the samples side by side, one row per size class; `mid` is
the middle of the class, halfway between `left` and `right`. Plotted, the two distributions are easier to
compare:

```{code-cell} python
number_psd.plot(
    logx=True, marker="o", xlabel="D (µm)", ylabel="number fraction"
);
```

The primary particles of `sample-B` are smaller: most of them fall into
the class around 0.78 µm, those of `sample-A` into the class around
1.39 µm.

```{code-cell} python
:tags: [remove-cell]

# The text above describes this table.
assert list(number_psd.columns) == ["sample-A", "sample-B"]
assert number_psd["sample-A"].idxmax() == 1.39
assert number_psd["sample-B"].idxmax() == 0.78
```

Any data visualisation library can plot the distribution tables, for
example [matplotlib](https://matplotlib.org),
[seaborn](https://seaborn.pydata.org) or
[plotly](https://plotly.com/python/). The figure below, made with
matplotlib, shows the same distributions as bars per size class, with
the cumulative share as lines.
{doc}`Plotting a particle size distribution
</user-guide/how-to/recipes/plot_distribution>` shows how to draw it.

```{code-cell} python
:tags: [remove-input]

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
cumulative = ax.twinx()
for i, (sample, rows) in enumerate(d.groupby("sample")):
    left, right = rows["left"] * 1e6, rows["right"] * 1e6  # m → µm
    ax.bar(
        left,
        rows["fraction"],
        width=right - left,
        align="edge",
        color=f"C{i}",
        alpha=0.4,
        edgecolor=f"C{i}",
        label=sample,
    )
    cumulative.plot(
        [left.iloc[0], *right], [0, *rows["cumulative"]], color=f"C{i}"
    )
ax.set_xscale("log")
ax.set_xlabel("D (µm)")
ax.set_ylabel("number fraction")
cumulative.set_ylabel("cumulative number fraction")
cumulative.set_ylim(0, 1.05)
ax.legend(title="sample", loc="upper left")
plt.show()
```

## Primary particle volume size distribution

The examples above show number size distributions. `res.distribution()`
can also give the share of the surface or of the volume of the primary
particles in each class. `weights="volume"` gives the volume size
distribution. The table holds the number size distribution too: the
column `basis` is `"number"` in its rows and `"volume"` in the rows of
the volume size distribution. In those rows, `fraction` is the share of
the volume of all primary particles in each class:

```{code-cell} python
d = res.distribution("particles", "D", edges, by="sample", weights="volume")
d["mid"] = (d["mid"] * 1e6).round(2)  # m → µm
volume = d[d["basis"] == "volume"]
volume_psd = volume.pivot(index="mid", columns="sample", values="fraction")
volume_psd.round(3)
```

`weights="surface"` gives the surface size distribution the same way.

## Agglomerate size distributions

The column `D` of `res.agglomerates` is the volume-equivalent diameter
of each agglomerate, the diameter of a sphere of the same volume
({doc}`Result tables </reference/result-tables>`):

```{code-cell} python
d = res.distribution("agglomerates", "D", edges, by="sample")
d["mid"] = (d["mid"] * 1e6).round(2)  # m → µm
d.pivot(index="mid", columns="sample", values="fraction").round(3)
```

`res.agglomerates` lists the agglomerates and the single primary
particles, those touching no other (`member_count` 1), so this is the
distribution of both together. For the agglomerates alone, select the
rows with two or more primary particles first
({doc}`Selecting results <selecting>`):

```{code-cell} python
aggl = res.subset(agglomerates=res.agglomerates["member_count"] >= 2)
d = aggl.distribution("agglomerates", "D", edges, by="sample")
d["mid"] = (d["mid"] * 1e6).round(2)  # m → µm
d.pivot(index="mid", columns="sample", values="fraction").round(3)
```

```{code-cell} python
:tags: [remove-cell]

# The text above describes this table.
assert (aggl.agglomerates["member_count"] >= 2).all()
assert len(aggl.agglomerates) == 264
```

Any column with numbers works the same way, for example `D_feret_max`,
the largest width of each agglomerate.

## Size distributions for part of the results

To calculate the distributions of a part of the results, for example of
the agglomerates formed by many primary particles, select the part
first ({doc}`Selecting results <selecting>`) and call `distribution()`
on the selection. {doc}`Exporting results <exporting>` shows how to save
a distribution table together with the results.
