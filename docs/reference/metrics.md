---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Metrics

Every value `Results.summary()` gives, with its family, unit and meaning.
The units are SI, as in the tables of `Results`. In Python,
`agglpy.metric_names()` returns the same table.

```{code-cell} python
:tags: [remove-input]

import pandas as pd

import agglpy

pd.set_option("display.max_rows", None)
agglpy.metric_names().style.hide(axis="index")
```
