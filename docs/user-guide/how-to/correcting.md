---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Correcting the particles

The detection rarely gets every primary particle right: it misses some,
finds some that are not there and gives some the wrong size. A missing
particle can split an agglomerate in two. Where this matters, correct the
circles by hand. The correction is a round trip:

1. agglpy gives you the circles it detected, in a CSV file;
2. you correct them over the image, in a program of your choice;
3. agglpy reads the corrected circles back from a CSV file and uses them
   from then on.

This guide corrects the image `sample-B_01` of the collection
`my-analysis`, as {doc}`Detecting particles </user-guide/how-to/detecting>`
leaves it. Its detected circles are in
`my-analysis/agglpy/sample-B_01/particles_hct.csv`: one row per circle,
with its centre `x`, `y` and radius `r`, in pixels.

```{code-cell} python
:tags: [remove-cell]

# The collection as "Detecting particles" leaves it
# (docs/_data/make_my_analysis.py).
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

sys.path.insert(0, str(Path("../../_data").resolve()))
import make_my_analysis as example

os.chdir(tempfile.mkdtemp())
example.after_detecting()
```

## Correct in Fiji

[Fiji](https://imagej.net/software/fiji/) is a free program for
scientific images, built on ImageJ. Install it as its
[download page](https://imagej.net/software/fiji/downloads) describes.
agglpy provides three Fiji macros, small scripts that Fiji runs, which
carry the circles into Fiji and back without rounding or shifting them.

**Add the macros** (once):
{download}`download agglpy-fiji-macros.zip <../../_generated/agglpy-fiji-macros.zip>`
and unzip it into the `plugins` folder inside Fiji's installation folder.
The zip holds a folder `agglpy` with the three macros. After a restart,
Fiji lists them under Plugins > agglpy: *import circles*, *save circles*
and *quicksave circles*.
To run a macro by one key, add a shortcut: Plugins > Shortcuts >
Add Shortcut…, then choose the macro and a key, for example F5.

**Correct an image:**

1. Open the image file in Fiji: `my-analysis/sample-B_01.png`, the
   original, not a cut or resized copy, so that the circles fall on their
   particles.
2. Run *import circles* and choose the .csv file of detected circles,
   `my-analysis/agglpy/sample-B_01/particles_hct.csv`. The circles are
   drawn on the image and listed in the ROI Manager, Fiji's list of
   selections.
3. Correct the circles:
   - a false circle: click it, then *Delete* in the ROI Manager;
   - a circle of the wrong size or place: click it, drag it or its handles
     until it fits (hold Shift while dragging a handle, so it stays a
     circle), then *Update* in the ROI Manager;
   - a missed particle: with the point tool, click three points on its
     edge, holding Shift from the second point on, then choose
     Edit > Selection > Fit Circle and press `t` to add the circle to the
     ROI Manager. Give Fit Circle a shortcut too, as for the macros: you
     will use it for every missed particle.
4. Run *save circles*. It saves the circles of the ROI Manager as a CSV
   file named `sample-B_01_correction.csv`. Create a new folder,
   `my-analysis/corrections/`, and save it there, as {ref}`Import the
   correction <import-the-correction>` explains.
5. Close the image without saving it. *import circles* removed its scale
   (the pixel size), so that Fiji measures in pixels.

:::{warning}
Save the circles with *save circles*, not with ROI Manager > More >> >
List. List rounds every circle to whole pixels, which lowers the accuracy
of your correction.
:::

To keep a backup while you correct, run *quicksave circles*. It saves the
ROI Manager as `sample-B_01_correction.zip`, in a folder it asks for the
first time. To go on later, open the zip with ROI Manager > More >> >
Open…. agglpy reads only the CSV file.

## Correct in another program

Any program that gives the centres and radii of circles drawn over an
image works. Load the circles of `particles_hct.csv` into it, correct them
and save them as a CSV file with the same columns: `id` (a unique whole
number per circle), `x`, `y` and `r`, in pixels of the image file.

:::{note}
agglpy places the centre of the top-left pixel at `x` = 0, `y` = 0. Some
programs, ImageJ among them, place the corner of that pixel there, and its
centre at 0.5. Subtract 0.5 from their `x` and `y`. The Fiji macros make
this shift themselves.
:::

(import-the-correction)=
## Import the correction

Place the correction files inside the collection folder, ideally in a
folder of their own, here `corrections/`:

```
my-analysis/
    corrections/
        sample-B_01_correction.csv
    agglpy/
    agglpy.yml
    images.xlsx
    sample-A_01.tif
    ...
```

agglpy notes where the file is, so that it can tell when you change it.
Inside the collection, the note stays valid when you move or copy the
collection folder. You can also keep the files anywhere else and give
`import_particles()` their path. Keeping the two folders linked is then up
to you, and the link breaks when you move the files.

To follow this guide without correcting the particles yourself,
{download}`download sample-B_01_correction.csv <../../_generated/sample-B_01_correction.csv>`,
a correction of `sample-B_01` made in Fiji, and save it in
`my-analysis/corrections/`.

```{code-cell} python
:tags: [remove-cell]

Path("my-analysis/corrections").mkdir()
shutil.copy(example.CORRECTION, "my-analysis/corrections")
```

`import_particles()` reads the corrected circles of one image from a CSV
file with one row per circle, either with the columns `id`, `x`, `y`, `r`
or with Fiji's columns `Index`, `Type`, `X`, `Y`, `Width`, `Height` (each
circle an `Oval` and its bounding box), and reports what it did:

```{code-cell} python
from agglpy import Collection

col = Collection("my-analysis")
col.import_particles(
    "sample-B_01", "my-analysis/corrections/sample-B_01_correction.csv"
)
```

`Collection("my-analysis")` opens the collection as
{doc}`Detecting particles </user-guide/how-to/detecting>` left it.

`import_particles()` writes the corrected circles into the image's folder in `agglpy/`, next
to the detected ones, in the same format:

```
my-analysis/
    agglpy/
        sample-B_01/
            particles_corrected.csv
            particles_corrected_record.yml
            particles_hct.csv
            particles_hct_record.yml
```

The record, `particles_corrected_record.yml`, notes the file the circles
came from. From now on, `analyze()` uses the corrected circles of
`sample-B_01` when it groups the circles into agglomerates and measures
them.

`status()` shows which circles each image uses:

```{code-cell} python
col.status()[["image", "particle_set", "particle_count", "correction_state"]]
```

```{code-cell} python
:tags: [remove-cell]

status = col.status().set_index("image")
assert status.loc["sample-B_01", "particle_set"] == "corrected"
assert status.loc["sample-B_01", "correction_state"] == "up to date"
assert status.drop(["sample-A_02", "sample-B_01"])["particle_set"].eq("hct").all()
with warnings.catch_warnings():
    warnings.simplefilter("error")  # a corrected image skips quietly
    detected = col.detect().set_index("image")
assert detected.loc["sample-B_01", "outcome"] == "skipped"
```

`sample-B_01` uses the corrected circles (`corrected`), the other
detected images the detected ones (`hct`). `correction_state` is
`up to date`, so the correction matches its file in `corrections/`.

Each image keeps its detected circles too, and
{py:meth}`analyze() <agglpy.Collection.analyze>` can choose between the
two. `col.analyze(particle_set="corrected")` analyzes only the corrected
images, and `col.analyze(particle_set="hct")` the detected circles of every
image, the corrected images included.

## Change a correction

To change a correction, start from the corrected file and save the changes
as a new version:

1. In Fiji, open the image and run *import circles* on
   `my-analysis/corrections/sample-B_01_correction.csv`.
2. Correct the circles.
3. Run *save circles* and save them as
   `my-analysis/corrections/sample-B_01_correction_v2.csv`.

Then import the new version:

```python
col.import_particles(
    "sample-B_01", "my-analysis/corrections/sample-B_01_correction_v2.csv"
)
```

It replaces the correction agglpy uses. The first version stays in
`corrections/` as it was.

```{code-cell} python
:tags: [remove-cell]

# Version 2 saved from Fiji: one circle fewer.
v1 = Path("my-analysis/corrections/sample-B_01_correction.csv")
v2 = v1.with_name("sample-B_01_correction_v2.csv")
first = v1.read_bytes()
v2.write_text("".join(v1.read_text().splitlines(True)[:-1]))
again = col.import_particles("sample-B_01", v2)
assert v1.read_bytes() == first  # "The first version stays ... as it was"
assert again.loc[0, "outcome"] == "replaced", again
status = col.status().set_index("image")
assert status.loc["sample-B_01", "correction_state"] == "up to date"
assert status.loc["sample-B_01", "particle_count"] == len(example.corrected("sample-B_01")) - 1
```

{doc}`Collection status </reference/collection-status>` lists every state
`status()` reports and what to do about it. Next,
{doc}`Analysing results </user-guide/how-to/results/index>` shows how to
measure the agglomerates and save the results.
