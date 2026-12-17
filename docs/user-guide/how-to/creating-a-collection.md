---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Creating a collection from your images

A collection is the folder agglpy works in for one set of images. This guide
shows how to create one from a folder of SEM images and prepare it for the
analysis:

1. create the collection from the folder;
2. describe the images in the sheet, with your own columns;
3. set the pixel size of each image;
4. choose the images to analyse;
5. add more images later.

To follow the steps yourself,
{download}`download the example images <../../_generated/agglpy-example-images.zip>`
and unzip them into a folder `my-analysis`; keep `sample-B_02.tif` aside
for the last step.

```{code-cell} python
:tags: [remove-cell]

# The folder as the reader has it: the example images of the docs, one
# exported as PNG without its calibration (docs/_data/make_my_analysis.py).
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path("../../_data").resolve()))
import make_my_analysis as example

os.chdir(tempfile.mkdtemp())
example.start()
```

## Create the collection from a folder of images

Here the images chosen for the analysis were copied into a folder of
their own, `my-analysis`: two images of sample A and one of sample B,
exported as PNG:

```
my-analysis/
    sample-A_01.tif
    sample-A_02.tif
    sample-B_01.png
```

`create()` makes this folder a collection and lists every image in it:

```{code-cell} python
from agglpy import Collection

col = Collection.create("my-analysis")
```

Next to the images, the folder now holds:

- `images.xlsx`, the sheet: one row per image, with the path of its file.
  It tells agglpy which images belong to the collection and describes them;
  the next sections fill it in.
- `agglpy.yml`, the detection settings: how agglpy finds the primary
  particles, the same for every image unless one needs its own.
  {doc}`Detecting particles </user-guide/how-to/detecting>` explains them.
- `agglpy/`, agglpy's own files, such as the detected circles. agglpy
  manages this folder and may replace or delete what is in it: keep your own
  files outside it.

agglpy never changes the images. The whole analysis lives in one folder,
which you can move, copy or archive as a whole. Images can also stay in
another folder, or sit in subfolders: see
[Other folder layouts](#other-folder-layouts).

The sheet, as agglpy reads it:

```{code-cell} python
col.read_sheet()
```

Each image gets its name from the file name.

## Describe your images: your own columns

You can add information about your images to the sheet: the sample name,
experimental conditions (temperature, velocity), the date of the
measurement. Any column you add is yours: agglpy reads it and carries it
into the results, where your columns select images and group the
statistics.

Type the columns into `images.xlsx` in Excel, or set them from Python:

```{code-cell} python
sheet = col.read_sheet()
sheet["sample"] = ["sample-A", "sample-A", "sample-B"]
sheet["temperature_C"] = [800, 800, 900]
col.write_sheet(sheet)
```

:::{note}
agglpy writes to the sheet too, as in the steps below: close `images.xlsx`
in Excel before running code that changes it.
:::

```{code-cell} python
:tags: [remove-cell]

sheet = col.read_sheet()
assert sheet["include"].tolist() == [True] * 3
assert list(sheet["sample"]) == ["sample-A", "sample-A", "sample-B"]
assert list(sheet["temperature_C"].astype(int)) == [800, 800, 900]
```

## Set the pixel size

The results are given in physical units, so agglpy needs the size of a
pixel of each image. By default agglpy tries to read it from the image file: the
tags written by Zeiss and Thermo Fisher (FEI) microscopes, or an ImageJ
calibration.

`status()` shows the pixel size of each image and where it came from:

```{code-cell} python
col.status()[["image", "pixel_size_nm", "pixel_size_source"]]
```

```{code-cell} python
:tags: [remove-cell]

status = col.status().set_index("image")
assert status.loc["sample-B_01", "pixel_size_source"] == "none"
```

`sample-B_01.png` has no pixel size: the export to PNG dropped it. Enter
it in the sheet's `pixel_size_nm` column, in nanometres, as the microscope
reports it for that image (a value in the sheet also replaces one read from the file):

```{code-cell} python
sheet = col.read_sheet()
sheet.loc[sheet["image"] == "sample-B_01", "pixel_size_nm"] = 39.06
col.write_sheet(sheet)

col.status()[["image", "pixel_size_nm", "pixel_size_source"]]
```

```{code-cell} python
:tags: [remove-cell]

# The text above says the PNG has no pixel size until the sheet gives it.
status = col.status().set_index("image")
assert status.loc["sample-B_01", "pixel_size_source"] == "images.xlsx"
assert (status.loc[["sample-A_01", "sample-A_02"], "pixel_size_source"]
        == "image file").all()
```

## Choose the images to analyse

A new image has `include` true: it is analysed. To leave one out, set its
`include` cell in the sheet to false, or use `exclude()`, which also notes
why:

```{code-cell} python
col.exclude("sample-A_02", note="poor quality")
```

`include()` takes it back. The image stays in the collection either way.

## Add more images later

When new images arrive in the collection folder, `add_images()` adds the
files that are not yet in the sheet.

When the file names hold information about the images, agglpy can fill a
column from them as it lists the images:
`columns_from_path` takes a regular expression, and its named group
(`sample` here) fills the column of that name:

```{code-cell} python
:tags: [remove-cell]

example.add_later()
```

```{code-cell} python
col.add_images(columns_from_path=r"(?P<sample>sample-\w)_")
col.read_sheet()
```

`columns_from_path` fills only `sample`: the `temperature_C` cell of
`sample-B_02` is empty. Fill it as before:

```{code-cell} python
sheet = col.read_sheet()
sheet.loc[sheet["image"] == "sample-B_02", "temperature_C"] = 900
col.write_sheet(sheet)
```

```{code-cell} python
:tags: [remove-cell]

sheet = col.read_sheet().set_index("image")
assert sheet.loc["sample-B_02", "sample"] == "sample-B"
assert sheet.loc["sample-B_02", "temperature_C"] == 900
assert sheet.loc["sample-A_02", "note"] == "poor quality"

# The next pages start from this collection, rebuilt by the helper.
here, page_folder = col.read_sheet(), Path.cwd()
os.chdir(tempfile.mkdtemp())
rebuilt = example.after_creating().read_sheet()
assert rebuilt.equals(here), (rebuilt, here)
os.chdir(page_folder)
```

## Other folder layouts

**Images in another folder**, for example the microscope's folder, used
without copying the images:

```
sem-images/           the images, left as they are
    sample-A_01.tif
    sample-A_02.tif
my-collection/        made by create()
    images.xlsx
    agglpy.yml
    agglpy/
```

`Collection.create("my-collection", "sem-images")` makes the folder
`my-collection` and lists the images in `sem-images`. The sheet stores their
paths relative to the collection (`../sem-images/sample-A_01.tif`), so keep
the two folders in place or move them together.

**Images in subfolders**, for example one per sample:

```
my-analysis/
    sample-A/
        sample-A_01.tif
        sample-A_02.tif
    sample-B/
        sample-B_01.tif
```

`pattern="**/*.tif"` lists the images in every subfolder, and
`columns_from_path` can fill a column from the folder name:

```python
col = Collection.create(
    "my-analysis",
    pattern="**/*.tif",
    columns_from_path=r"(?P<sample>[^/]+)/",
)
```

Image names come from the file names, so they must differ between the
subfolders.

```{code-cell} python
:tags: [remove-cell]

# Both layouts work as the text says.
os.chdir(tempfile.mkdtemp())
for path in ["sem-images/sample-A_01.tif",
             "nested/sample-A/sample-A_01.tif",
             "nested/sample-B/sample-B_01.tif"]:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(example.IMAGES / "sample-A_01.tif", path)
other = Collection.create("my-collection", "sem-images")
assert list(other.read_sheet()["file"]) == ["../sem-images/sample-A_01.tif"]
nested = Collection.create(
    "nested",
    pattern="**/*.tif",
    columns_from_path=r"(?P<sample>[^/]+)/",
)
assert list(nested.read_sheet()["sample"]) == ["sample-A", "sample-B"]
```

Next, {doc}`Detecting particles </user-guide/how-to/detecting>` shows how to
set the detection for your images and run it.
