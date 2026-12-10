---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Selecting results

You often study only part of what the images show: one sample, the
agglomerates of some size, or those that meet a rule of your own.
`res.subset()` returns results with only that part. `res` stays whole, and
the selected results work like `res`: `summary()`, the drawings and the
export use them the same way.

```{code-cell} python
:tags: [remove-cell]

# The collection as "Correcting the particles" leaves it
# (docs/_data/make_my_analysis.py).
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path("../../../_data").resolve()))
import make_my_analysis as example

os.chdir(tempfile.mkdtemp())
example.after_correcting()


def row_counts(**results):
    """Rows of each table, one column per results."""
    tables = ["images", "particles", "agglomerates", "contacts"]
    counts = {
        name: [len(getattr(r, t)) for t in tables]
        for name, r in results.items()
    }
    return pd.DataFrame(counts, index=pd.Index(tables, name="rows"))
```

This guide selects from the results of the collection `my-analysis`, as
{doc}`Analysing results <index>` makes them:

```{code-cell} python
from agglpy import Collection

res = Collection("my-analysis").analyze()
```

## By image

`images=` takes True or False for each row of `res.images`. Here the
images of `sample-B`, by `sample`, your column from the sheet
({doc}`Creating a collection </user-guide/how-to/creating-a-collection>`):

```{code-cell} python
sample_b = res.subset(images=res.images["sample"] == "sample-B")
sample_b.images[["image", "sample"]]
```

`images=` also takes the name of an image, or a list of names:
`res.subset(images=["sample-B_01", "sample-B_02"])`.

All four tables lose the rows of the images left out:

```{code-cell} python
:tags: [remove-input]

row_counts(res=res, sample_b=sample_b)
```

## By agglomerate

`agglomerates=` takes True or False for each row of `res.agglomerates`.
Here the agglomerates of two or more primary particles:

```{code-cell} python
a = res.agglomerates
two_or_more = res.subset(agglomerates=a["member_count"] >= 2)
```

A selection keeps whole agglomerates, each with all of its primary
particles and their contacts. Every image stays:

```{code-cell} python
:tags: [remove-input]

row_counts(res=res, two_or_more=two_or_more)
```

The statistics of the selected results count only what was selected,
here the primary particles of the selected agglomerates
({doc}`Statistics per group <statistics>`):

```{code-cell} python
s = two_or_more.summary(metrics=["N_primary", "particle_D50"])
s["particle_D50"] *= 1e6  # m → µm
s.round(2)
```

For the sizes of the primary particles alone, not of whole agglomerates,
see {doc}`Size distributions <size-distributions>`.

By size, here the agglomerates with a diameter `D` of 2 µm or more (`D` is
the diameter of a sphere with the agglomerate's volume):

```{code-cell} python
large = res.subset(agglomerates=a["D"] >= 2e-6)  # 2 µm, in m
```

An agglomerate that touches the edge of the image, or the line above the
cut-off info bar, is measured too small, since part of it lies beyond
that edge. `~a["touches_edge"]` leaves these out (`~` swaps True and
False):

```{code-cell} python
inside = res.subset(agglomerates=~a["touches_edge"])
```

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

Add a column to `res.agglomerates` and select by it. Here a rule of your
own marks the collectors, agglomerates of one large primary particle with
much smaller ones. It uses `size_ratio`, the diameter of an agglomerate's
second largest primary particle divided by that of its largest:

```{code-cell} python
a["collector"] = a["size_ratio"] <= 0.5
collectors = res.subset(agglomerates=a["collector"])
collectors.agglomerates[["image", "member_count", "size_ratio", "collector"]].head().round(2)
```

The column goes along into the selected results, so it can colour a
{doc}`drawing <drawing>` or go into the {doc}`export <exporting>`. The
example {doc}`Agglomerate types </user-guide/how-to/examples/agglomerate_types>`
gives a fuller rule.

```{code-cell} python
:tags: [remove-cell]

assert collectors.agglomerates["collector"].all()
assert (collectors.agglomerates["member_count"] >= 2).all()
```

## Images and agglomerates together

`images=` and `agglomerates=` work together in one call. `label=` names
the selection:

```{code-cell} python
selected = res.subset(
    images=res.images["sample"] == "sample-B",
    agglomerates=a["member_count"] >= 2,
    label="sample-B, two or more primary particles",
)
```

The export records the label, so the exported numbers say what they cover
({doc}`Exporting results <exporting>`: what the export records).

```{code-cell} python
:tags: [remove-cell]

assert list(selected.images["image"]) == ["sample-B_01", "sample-B_02"]
assert (selected.agglomerates["member_count"] >= 2).all()
```
