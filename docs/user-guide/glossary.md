---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Glossary

## Terms

:::{note}
This section is being written.
:::

## Metrics

Every column of `Results.summary()`.

```{code-cell} python
:tags: [remove-input]

import pandas as pd

import agglpy

pd.set_option("display.max_rows", None)
agglpy.metric_names().style.hide(axis="index")
```
