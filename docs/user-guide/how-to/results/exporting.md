---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Exporting results

`analyze()` returns the results of all analysed images of a collection
together. The results hold tables of the images, the primary particles,
the agglomerates and the contacts
({ref}`What the results hold <results-what-they-hold>`).

To open the tables in Excel or another program, or to keep them with a
report, export them to files. The export also writes a record of what
the numbers came from.

`res.export()` writes the files. This page shows how to:

1. export the results;
2. export a part of the results;
3. add your own tables to the export.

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

## Export the results

`res.export()` writes the tables into the folder `exports/results` of the
collection and returns the path of the folder:

```{code-cell} python
folder = res.export()
```

```text
my-analysis/
    exports/
        results/
            csv/
                agglomerates.csv
                contacts.csv
                images.csv
                particles.csv
                units.csv
            record.yml
            results.xlsx
```

`results.xlsx` holds one sheet per table: `images`, `agglomerates`,
`particles` and `contacts`. The sheet `units` gives the unit of each
column, and the sheet `info` repeats the record. `csv/` holds the same
tables as CSV files.

```{code-cell} python
:tags: [remove-cell]

# The text above describes these files.
csv_files = sorted(p.name for p in (folder / "csv").iterdir())
assert csv_files == [
    "agglomerates.csv",
    "contacts.csv",
    "images.csv",
    "particles.csv",
    "units.csv",
]
sheets = pd.ExcelFile(folder / "results.xlsx").sheet_names
assert sheets == [
    "images", "agglomerates", "particles", "contacts", "units", "info"
]
```

The values are in SI units, as in the results: lengths in m, areas in
m², volumes in m³. A column you add to a table yourself, such as the
diameter in µm `D_um`
({ref}`What the results hold <results-what-they-hold>`), goes into the
export too, but the sheet `units` gives no unit for it.

`record.yml` notes what the numbers came from: the images, the particles
and settings of each image, the images left out of the analysis and the
label of a selection.

`export()` stops with an error instead of replacing an earlier export in
the same folder; `export(overwrite=True)` replaces it. If a file of the
export is open in Excel, `export()` stops before it writes anything;
close the file and export again.

## Export a part of the results

`res.subset()` selects a part of the results, for example the images of
one sample ({doc}`Selecting results <selecting>`). The export of this
part holds only its images, primary particles, agglomerates and
contacts.

`export()` writes into the folder you name in the call. Without a
folder, as in the first step, `export()` writes into `exports/results`.
Export a part of the results into a folder of its own, so that the
export of all results in `exports/results` stays as it is.

This example selects the images of `sample-B`, names the selection with
`label=` and exports it into the folder `exports/sample-B` of the
collection:

```{code-cell} python
sample_b = res.subset(
    images=res.images["sample"] == "sample-B",
    label="sample-B",
)
folder = sample_b.export("my-analysis/exports/sample-B")
```

```text
my-analysis/
    exports/
        results/
        sample-B/
            csv/
            record.yml
            results.xlsx
```

The folder can be a full path or a path relative to the current folder,
the notebook's folder when you work in a notebook. `export()` creates
the folder if it does not exist.

The record of this export notes the label `sample-B`, so the files say
which part of the results they hold.

```{code-cell} python
:tags: [remove-cell]

# The text above describes this export.
assert folder.parent.name == "exports"
assert "label: sample-B" in (folder / "record.yml").read_text("utf-8")
```

## Add your own tables to the export

`tables=` adds tables to the export, each under a name you choose. A
table is a pandas DataFrame, made by an agglpy method such as
`summary()` or `distribution()`, or by you; its rows and columns need
not match the tables of the results. This example adds the statistics
of each sample, made by `res.summary()`
({doc}`Summarising results <summarising>`):

```{code-cell} python
by_sample = res.summary(by="sample")
folder = res.export(tables={"summary": by_sample}, overwrite=True)
```

`exports/results` holds the export of the first step already, so
`overwrite=True` replaces it.

The table `summary` goes into `results.xlsx` as a sheet after the four
tables of the results, and into `csv/` as `summary.csv`. The sheet
`units` gives no units for added tables;
{doc}`Summary statistics </reference/summary-statistics>` gives the unit
of each statistic.

```{code-cell} python
:tags: [remove-cell]

# The text above describes these files.
sheets = pd.ExcelFile(folder / "results.xlsx").sheet_names
assert sheets[4] == "summary"
assert (folder / "csv" / "summary.csv").is_file()
```

```{seealso}
{doc}`Result tables </reference/result-tables>` lists the columns of each
table and their units. {doc}`Drawing the agglomerates <drawing>` and
{doc}`The gallery <gallery>` show how to save drawings as PNG files.
```
