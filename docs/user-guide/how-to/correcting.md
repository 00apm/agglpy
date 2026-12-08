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

from agglpy.errors import CorrectionMismatchWarning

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
The zip holds a folder `agglpy` with the three macros. After a restart, Fiji lists them under
Plugins > agglpy: *import circles*, *save circles* and *quicksave circles*.
To run a macro by one key, add a shortcut: Plugins > Shortcuts >
Add Shortcut…, then choose the macro and a key, for example F5.

**Correct an image:**

1. Open the image file in Fiji: `my-analysis/sample-B_01.png`, the
   original, not a cut or resized copy, so that the circles fall on their
   particles.
2. Run *import circles* and choose the detected circles,
   `my-analysis/agglpy/sample-B_01/particles_hct.csv`. The circles are
   drawn on the image and listed in the ROI Manager, Fiji's list of
   selections.
3. Correct the circles:
   - a false circle: click it, then *Delete* in the ROI Manager;
   - a circle of the wrong size or place: click it, drag it or its handles
     until it fits, then *Update* in the ROI Manager;
   - a missed particle: draw it with the oval tool, holding Shift for a
     circle, then press `t` to add it to the ROI Manager.
4. Run *save circles*. It saves the circles of the ROI Manager as a CSV
   file, named `sample-B_01_correction.csv`; save it in a new folder
   `my-analysis/corrections/`, as {ref}`Import the correction
   <import-the-correction>` explains.
5. Close the image without saving it: *import circles* removed its scale
   (the pixel size), so that Fiji measures in pixels.

:::{warning}
Save the circles with *save circles*, not with ROI Manager > More >> >
List: List rounds every circle to whole pixels, which moves the circles by
up to half a pixel and changes their sizes in steps of two pixels.
:::

To keep a backup while you correct, run *quicksave circles*: it saves the
ROI Manager as `sample-B_01_correction.zip`, in a folder it asks for the
first time. To go on later, open the zip
with ROI Manager > More >> > Open…. agglpy reads only the CSV file.

## Correct in another program

Any program that can draw circles over an image works. Load the circles of
`particles_hct.csv` into it, correct them and save them as a CSV file with
the same columns: `id` (a unique whole number per circle), `x`, `y` and
`r`, in pixels of the image file. agglpy places the centre of the top-left
pixel at `x` = 0, `y` = 0. Some programs, ImageJ among them, place the
corner of that pixel there, and its centre at 0.5: subtract 0.5 from their
`x` and `y`. The Fiji macros make this shift themselves.

(import-the-correction)=
## Import the correction

The corrected file can lie anywhere, but keep it in a folder of your own
inside the collection, here `corrections/`:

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
Inside the collection, that note stays valid when you move or copy the
collection folder.

To follow this guide without Fiji,
{download}`download sample-B_01_correction.csv <../../_generated/sample-B_01_correction.csv>`,
a correction of `sample-B_01` made in Fiji, and save it in
`my-analysis/corrections/`.

```{code-cell} python
:tags: [remove-cell]

Path("my-analysis/corrections").mkdir()
shutil.copy(example.CORRECTION, "my-analysis/corrections")
```

`import_particles()` reads the corrected circles of one image, from the
file *save circles* writes or from one with agglpy's columns `id`, `x`,
`y`, `r` (it tells them apart by their columns), and reports what it did:

```{code-cell} python
from agglpy import Collection

col = Collection("my-analysis")
col.import_particles(
    "sample-B_01", "my-analysis/corrections/sample-B_01_correction.csv"
)
```

It writes the corrected circles into the image's folder in `agglpy/`, next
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
came from. From now on, agglpy uses the corrected circles of the image:
`analyze()`, which groups the circles into agglomerates and measures them,
takes them, and `detect()` leaves the image as it is.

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
    warnings.simplefilter("ignore")  # IncompleteRunWarning: 1 skipped
    detected = col.detect().set_index("image")
assert detected.loc["sample-B_01", "outcome"] == "skipped"
```

`sample-B_01` uses the corrected circles (`corrected`), the other
detected images the detected ones (`hct`). `correction_state` is
`up to date`: the correction matches its file in `corrections/`. The
detected circles stay: {py:meth}`analyze(particle_set="hct")
<agglpy.Collection.analyze>` uses them instead of the corrected ones.

agglpy checks that the corrected circles belong to the image: when they
match fewer than half of the detected circles, or some lie outside the
image, `import_particles()` warns with `CorrectionMismatchWarning`.

## Change a correction

To change a correction in Fiji, open the image and run *import circles*
on `agglpy/sample-B_01/particles_corrected.csv` (it reads agglpy's
format, not the file *save circles* writes), or open your backup zip.
Correct, then run *save circles* into the same file,
`corrections/sample-B_01_correction.csv`. The `correction_state` of the
image in `status()` is now `source changed`: the file differs from the
circles imported. Import it
again with the same call:

```python
col.import_particles(
    "sample-B_01", "my-analysis/corrections/sample-B_01_correction.csv"
)
```

It replaces the correction. Save your changes into the file in
`corrections/`, never into `particles_corrected.csv`: agglpy keeps a
`particles_corrected.csv` changed by hand and replaces it only with
`force=True`.

```{code-cell} python
:tags: [remove-cell]

# A change saved from Fiji: one circle fewer.
source = Path("my-analysis/corrections/sample-B_01_correction.csv")
source.write_text("".join(source.read_text().splitlines(True)[:-1]))
assert col.status().set_index("image").loc["sample-B_01", "correction_state"] == "source changed"
again = col.import_particles("sample-B_01", source)
assert again.loc[0, "outcome"] == "replaced", again
assert col.status().set_index("image").loc["sample-B_01", "correction_state"] == "up to date"
# The correction of another image warns.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    col.import_particles("sample-B_02", example.CORRECTION)
assert [type(w.message) for w in caught] == [CorrectionMismatchWarning], caught
```

{doc}`Collection status </reference/collection-status>` lists every state
`status()` reports and what to do about it. Next,
{doc}`Analysing and exporting results </user-guide/how-to/results>` shows
how to measure the agglomerates and save the results.
