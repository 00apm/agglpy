---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Summary statistics

Every value `Results.summary()` gives, with its family, unit and meaning.
`summary(metrics=...)` chooses which values; in Python,
`agglpy.metric_names()` returns the same table. The units are SI, as in
the tables of `Results`. The columns of the
tables, one value per primary particle or agglomerate, are listed in
{doc}`Result tables <result-tables>`.

The counts tell agglomerates from single primary particles. An
agglomerate is a group of two or more primary particles joined by
touching or overlapping circles. A single primary particle touches no
other. Agglomerates and single primary particles together are aerosol
particles: `N_aerosol` counts them all, `N_aggl` the agglomerates and
`N_pp1` the single primary particles. In `res.agglomerates`, each
aerosol particle has a row; a single primary particle has a
`member_count` of 1.

```{code-cell} python
:tags: [remove-input]

import pandas as pd

import agglpy

pd.set_option("display.max_rows", None)
agglpy.metric_names().style.hide(axis="index")
```
