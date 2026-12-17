---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Selecting results

`analyze()` returns the results of all analysed images of a collection
together. The results hold tables of the images, the primary particles,
the agglomerates and the contacts, and methods that summarise, draw and
export these tables
({ref}`What the results hold <results-what-they-hold>`).

Often you need only a part of the results: the images of one sample, or
only the agglomerates of a given size.

`res.subset()` selects such a part. This page shows how to select:

1. images, by their names or by the columns you added to `images.xlsx`;
2. agglomerates, by the properties agglpy measured;
3. agglomerates, by a value you calculate yourself;
4. images and agglomerates together.

```{code-cell} python
:tags: [remove-cell]

# Unpack the download, as the reader does (docs/_data/make_my_analysis.py).
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path("../../../_data").resolve()))
import make_my_analysis as example

os.chdir(tempfile.mkdtemp())
example.open_download()


def row_counts(**results):
    """Rows of each table, one column per results."""
    tables = ["images", "particles", "agglomerates", "contacts"]
    counts = {
        name: [len(getattr(r, t)) for t in tables]
        for name, r in results.items()
    }
    return pd.DataFrame(counts, index=tables)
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

The four tables of `res` have these numbers of rows:

```{code-cell} python
:tags: [remove-input]

row_counts(res=res)
```

The selections below are compared with these numbers.

(selecting-by-image)=
## Select images by name or by your columns

`res.images` lists the analysed images, one row per image, with the
columns you added to `images.xlsx`
({doc}`Creating a collection </user-guide/how-to/creating-a-collection>`),
here `sample` and `temperature_C`:

```{code-cell} python
res.images[["image", "sample", "temperature_C"]]
```

To keep some of the images, give the names of the images to `images=`:

```{code-cell} python
two_images = res.subset(images=["sample-B_01", "sample-B_02"])
```

For one image, give the image's name alone: `images="sample-B_01"`.

`res.subset()` returns new results, an {py:class}`agglpy.Results` object,
here `two_images`. The tables of `two_images` keep only the rows of
`sample-B_01` and `sample-B_02`, and `res` stays whole:

```{code-cell} python
:tags: [remove-input]

row_counts(res=res, two_images=two_images)
```

Every method of `res` works on `two_images` too, and covers only the two
images.

Your columns of `images.xlsx` select images too, without listing the
names of the images. Compare a column with a value, and you get True or
False for each image:

```{code-cell} python
res.images["sample"] == "sample-B"
```

Given to `images=`, the comparison keeps the images marked True, here the
images of `sample-B`:

```{code-cell} python
sample_b = res.subset(images=res.images["sample"] == "sample-B")
sample_b.images[["image", "sample"]]
```

Any of your columns selects images the same way, for example the
temperature:

```{code-cell} python
at_900 = res.subset(images=res.images["temperature_C"] == 900)
at_900.images[["image", "temperature_C"]]
```

```{code-cell} python
:tags: [remove-cell]

# The text above describes these selections.
assert len(res.images) == 3
assert list(two_images.images["image"]) == ["sample-B_01", "sample-B_02"]
assert list(sample_b.images["image"]) == ["sample-B_01", "sample-B_02"]
assert list(at_900.images["image"]) == ["sample-B_01", "sample-B_02"]
assert list(res.subset(images="sample-B_01").images["image"]) == ["sample-B_01"]
```

## Select agglomerates by their properties

`res.agglomerates` lists the agglomerates, one row per agglomerate, with
the properties agglpy measured
({doc}`Result tables </reference/result-tables>` lists every property
with its unit and meaning). Here the first rows, with the number of
primary particles in each agglomerate, `member_count`, and the diameter
`D`:

```{code-cell} python
a = res.agglomerates
a["D_um"] = a["D"] * 1e6  # m → µm
a[["image", "agglomerate_id", "member_count", "D_um"]].head().round(2)
```

Select agglomerates the way you selected images
({ref}`Select images <selecting-by-image>`). Compare a column of
`res.agglomerates` with a value, and give the comparison to
`agglomerates=`. Here the agglomerates of more than 10 primary particles:

```{code-cell} python
many = res.subset(agglomerates=a["member_count"] > 10)
```

The selection keeps each selected agglomerate whole, with all primary
particles of the agglomerate and the contacts between the primary
particles. Every image stays in the results:

```{code-cell} python
:tags: [remove-input]

row_counts(res=res, many=many)
```

`many` is results like `res`, so `many.subset()` selects a part of `many`.
Compare a column of `many.agglomerates`, the table of the results you
select from. Here, of the agglomerates of more than 10 primary particles,
the agglomerates of 5 µm or more:

```{code-cell} python
m = many.agglomerates
many_large = many.subset(agglomerates=m["D"] >= 5e-6)  # 5 µm in m
```

Several conditions also combine in one selection, with `&` (and), each
condition in brackets. This selection keeps the same agglomerates as
`many_large`:

```{code-cell} python
many_large = res.subset(
    agglomerates=(a["member_count"] > 10) & (a["D"] >= 5e-6)
)
```

An agglomerate that touches the edge of the image, or the line where the
info bar is cut off, may go on outside the analysed image, so the
agglomerate may be measured too small. The column `touches_edge` marks such
agglomerates. To leave out the agglomerates at the edge, select the
agglomerates whose `touches_edge` is False. `~` turns True into False and
False into True:

```{code-cell} python
inside = res.subset(agglomerates=~a["touches_edge"])
```

The rows that `many`, `many_large` and `inside` keep:

```{code-cell} python
:tags: [remove-input]

row_counts(res=res, many=many, many_large=many_large, inside=inside)
```

```{code-cell} python
:tags: [remove-cell]

# The text above describes these selections.
assert set(many.images["image"]) == set(res.images["image"])
assert (many.agglomerates["member_count"] > 10).all()
chained = many.subset(agglomerates=m["D"] >= 5e-6)
keys = ["image", "agglomerate_id"]
assert chained.agglomerates[keys].equals(many_large.agglomerates[keys])
assert 1 < len(many_large.agglomerates) < len(many.agglomerates)
assert not inside.agglomerates["touches_edge"].any()
assert len(res.agglomerates) == len(a)  # res stays whole
members = many.particles.merge(
    many.agglomerates[["image", "agglomerate_id", "member_count"]]
)
assert (members.groupby(["image", "agglomerate_id"]).size()
        == members.groupby(["image", "agglomerate_id"])["member_count"].first()).all()
```

## Select agglomerates by a value you calculate

The columns of `res.agglomerates` hold what agglpy measures. A study often
needs a value of its own, for example one that depends on the material of
the particles. Calculate the value from the columns of
`res.agglomerates`, add the value as a new column, and select
agglomerates by the new column.

Here the specific surface: the surface of the primary particles per unit
of mass. For each agglomerate, agglpy gives the `volume` and the
`surface` of the primary particles, as spheres, added up. The mass is the
volume times the density of the material, here 1000 kg/m³:

```{code-cell} python
density = 1000  # kg/m³
a["mass"] = density * a["volume"]  # kg
a["specific_surface"] = a["surface"] / a["mass"]  # m²/kg
```

Select by `specific_surface` as by any other column, here the
agglomerates of 10 m²/g or more:

```{code-cell} python
high_surface = res.subset(
    agglomerates=a["specific_surface"] >= 10e3  # 10 m²/g in m²/kg
)
```

```{code-cell} python
:tags: [remove-input]

row_counts(res=res, high_surface=high_surface)
```

`a` is the table `res.agglomerates` itself, not a copy, so the new
columns are columns of `res.agglomerates`. The columns `mass` and
`specific_surface` stay in the new results, so `specific_surface` can
colour a {doc}`drawing <drawing>` or go into the
{doc}`export <exporting>`. The example
{doc}`Agglomerate types </user-guide/how-to/examples/agglomerate_types>`
adds a column the same way: it sorts every agglomerate into one of three
types by a rule of its own.

```{code-cell} python
:tags: [remove-cell]

# The text above describes this selection.
kept = high_surface.agglomerates
assert {"mass", "specific_surface"} <= set(kept.columns)
assert (kept["specific_surface"] >= 10e3).all()
assert 0 < len(kept) < len(a)
```

## Select images and agglomerates together

`images=` and `agglomerates=` can be given together. `label=` names the
selection:

```{code-cell} python
selected = res.subset(
    images=res.images["sample"] == "sample-B",
    agglomerates=a["member_count"] > 10,
    label="sample-B, more than 10 primary particles",
)
```

The export records the label, so the exported files say which part of the
results the files hold.

```{code-cell} python
:tags: [remove-cell]

assert list(selected.images["image"]) == ["sample-B_01", "sample-B_02"]
assert (selected.agglomerates["member_count"] > 10).all()
```
