---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Selecting results

A study often concerns only part of what the images show: one sample, the
agglomerates of some size, or the agglomerates that meet a rule of your
own. `res.subset()` selects such a part. It returns new results that hold
only that part, and `res` stays whole.

The new results work as `res` does. `summary()`, the drawings and the
export use them the same way.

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

This guide works on the results of the collection `my-analysis`.
{ref}`Open the collection <results-open-collection>` shows where to get
it and how to open it.

```{code-cell} python
from agglpy import Collection

res = Collection("my-analysis").analyze()
```

## By image

`images=` selects images. It takes one True or False for each row of
`res.images`, and True keeps the image. Here the images of `sample-B`, by
the column `sample` you added to `images.xlsx`
({doc}`Creating a collection </user-guide/how-to/creating-a-collection>`):

```{code-cell} python
sample_b = res.subset(images=res.images["sample"] == "sample-B")
sample_b.images[["image", "sample"]]
```

`images=` also takes the name of an image or a list of names, for example
`res.subset(images=["sample-B_01", "sample-B_02"])`.

The tables of `sample_b` keep only the rows of these two images:

```{code-cell} python
:tags: [remove-input]

row_counts(res=res, sample_b=sample_b)
```

## By agglomerate

`agglomerates=` selects agglomerates. It takes one True or False for each
row of `res.agglomerates`. Here the agglomerates of two or more primary
particles:

```{code-cell} python
a = res.agglomerates
two_or_more = res.subset(agglomerates=a["member_count"] >= 2)
```

The selection keeps each selected agglomerate whole, with all its primary
particles and the contacts between them. Every image stays in the
results:

```{code-cell} python
:tags: [remove-input]

row_counts(res=res, two_or_more=two_or_more)
```

The statistics of the new results count only what is selected, here the
primary particles of these agglomerates
({doc}`Statistics per group <statistics>` shows the statistics in full):

```{code-cell} python
s = two_or_more.summary(metrics=["N_primary", "particle_D50"])
s["particle_D50"] *= 1e6  # m → µm
s.round(2)
```

A selection of agglomerates always keeps whole agglomerates.
{doc}`Size distributions <size-distributions>` shows how the sizes of the
primary particles themselves are distributed.

By size, here the agglomerates with a diameter `D` of 2 µm or more. `D` is
the diameter of a sphere with the agglomerate's volume, in m:

```{code-cell} python
large = res.subset(agglomerates=a["D"] >= 2e-6)  # 2 µm in m
```

An agglomerate that touches the edge of the image, or the line where the
info bar is cut off, lies partly outside the analysed image and is
measured too small. To leave such agglomerates out, select those whose
`touches_edge` is False. `~` turns True into False and False into True:

```{code-cell} python
inside = res.subset(agglomerates=~a["touches_edge"])
```

The rows these two selections keep:

```{code-cell} python
:tags: [remove-input]

row_counts(res=res, large=large, inside=inside)
```

```{code-cell} python
:tags: [remove-cell]

# The text above describes these selections.
assert set(two_or_more.images["image"]) == set(res.images["image"])
assert len(two_or_more.contacts) == len(res.contacts)
assert (large.agglomerates["D"] >= 2e-6).all()
assert not inside.agglomerates["touches_edge"].any()
assert len(res.agglomerates) == len(a)  # res stays whole
members = two_or_more.particles.merge(
    two_or_more.agglomerates[["image", "agglomerate_id", "member_count"]]
)
assert (members.groupby(["image", "agglomerate_id"]).size()
        == members.groupby(["image", "agglomerate_id"])["member_count"].first()).all()
```

## By your own column

You can add your own columns to `res.agglomerates` and select by them.
Here a rule of your own marks the collectors, agglomerates of one large
primary particle with much smaller ones. The rule uses `size_ratio`, the
diameter of the second largest primary particle of an agglomerate divided
by that of its largest:

```{code-cell} python
a["collector"] = a["size_ratio"] <= 0.5
collectors = res.subset(agglomerates=a["collector"])
collectors.agglomerates[["image", "member_count", "size_ratio", "collector"]].head().round(2)
```

Your column stays in the new results, so it can colour a
{doc}`drawing <drawing>` or go into the {doc}`export <exporting>`. The
example {doc}`Agglomerate types </user-guide/how-to/examples/agglomerate_types>`
sorts every agglomerate into one of three types by such a rule.

```{code-cell} python
:tags: [remove-cell]

assert collectors.agglomerates["collector"].all()
assert (collectors.agglomerates["member_count"] >= 2).all()
```

## Images and agglomerates together

`images=` and `agglomerates=` can be given together. `label=` names the
selection:

```{code-cell} python
selected = res.subset(
    images=res.images["sample"] == "sample-B",
    agglomerates=a["member_count"] >= 2,
    label="sample-B, two or more primary particles",
)
```

The export records the label, so the exported files say which part of the
results they hold ({doc}`Exporting results <exporting>`: what the export
records).

```{code-cell} python
:tags: [remove-cell]

assert list(selected.images["image"]) == ["sample-B_01", "sample-B_02"]
assert (selected.agglomerates["member_count"] >= 2).all()
```
