---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Detecting particles

The detection finds the primary particles in each image and records each
one as a circle: its centre `x`, `y` and radius `r`, in pixels. agglpy
finds the circles with the Hough Circle Transform (HCT) of
[OpenCV](https://opencv.org), a library for image analysis;
{doc}`Method </user-guide/explanation/method>` explains how it works. This
guide shows how to set the detection and run it on the images of a
collection:

1. detect with the default settings;
2. detect with advanced settings;
3. change the settings of specific images;
4. detect again after a change.

```{code-cell} python
:tags: [remove-cell]

# The collection as "Creating a collection" leaves it
# (docs/_data/make_my_analysis.py).
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path("../../_data").resolve()))
import make_my_analysis as example

os.chdir(tempfile.mkdtemp())
setup = example.after_creating()
# The text says every image is "params not set" before set_params().
assert setup.status()["detection_state"].eq("params not set").all()


def found(name, particles):
    """Count the circles corrected by hand that a detected circle matches."""
    truth = example.corrected(name)
    distance, index = cKDTree(truth[["x", "y"]].to_numpy()).query(
        particles[["x", "y"]].to_numpy()
    )
    r = truth["r"].to_numpy()[index]
    close = (distance < 0.35 * r) & (abs(particles["r"].to_numpy() - r) < 0.3 * r)
    return len(np.unique(index[close]))
```

## Detect with the default settings

The detection searches for circles whose diameter lies in a range, from
`d_min` to `d_max` pixels. That range is the one setting it needs; every
other setting has a default. Measure the smallest and the largest primary
particle in one of your images (in Fiji, for example, with the line tool)
and take a range a little wider.

In the images of the collection `my-analysis`, from
{doc}`Creating a collection </user-guide/how-to/creating-a-collection>`,
the primary particles measure from about 3 to 330 pixels across:

```{code-cell} python
from agglpy import Collection

col = Collection("my-analysis")
col.set_params(hct={"ranges": [{"d_min": 3, "d_max": 340}]})
```

`Collection("my-analysis")` opens the collection created on the previous
page. `set_params()` writes the settings into `agglpy.yml`, the settings
file in the collection folder. Settings written this way apply to every image. You
can also edit the file in a text editor: agglpy keeps your comments when it
writes to it. {doc}`agglpy.yml </reference/agglpy-yml>` lists every
setting with its default.

**The info bar.** SEM images usually carry a bar with the microscope's data
at the bottom. Cut it off before the detection, so that agglpy neither
searches it for circles nor counts it in the area of the image:
`bottom_fraction` is the fraction of the image height to leave out, the
height of the bar divided by the height of the image. In these images the
bar takes the bottom tenth:

```{code-cell} python
col.set_params(region={"bottom_fraction": 0.1})
```

`detect()` runs the detection on each image with `include` true and
reports what it did:

```{code-cell} python
col.detect()
```

```{code-cell} python
:tags: [remove-cell]

one_range = {name: found(name, col[name].particles)
             for name in ["sample-B_01", "sample-B_02"]}
```

`sample-A_02`, left out of the analysis on the previous page, is not
detected. For each image, `detect()` writes two files into `agglpy/`, in a
folder named after the image:

```
my-analysis/
    agglpy/
        sample-A_01/
            particles_hct.csv
            particles_hct_record.yml
        sample-B_01/
        ...
```

`particles_hct.csv` holds the circles, one row per circle, with the columns
`id`, `x`, `y` and `r`. The record, `particles_hct_record.yml`, notes the
settings and the image file the circles came from.

With the record, agglpy can tell whether the circles of an image still
match its settings and its file. `status()` returns a table (a pandas
DataFrame) with the state of each image; these columns show its detection:

```{code-cell} python
col.status()[["image", "include", "particle_count", "detection_state"]]
```

```{code-cell} python
:tags: [remove-cell]

status = col.status().set_index("image")
assert status.loc["sample-A_02", "detection_state"] == "not detected"
assert status.drop("sample-A_02")["detection_state"].eq("up to date").all()
```

The detected images are `up to date`; `sample-A_02` is `not detected`.
Before the first `set_params()`, every image was `params not set`.

## Detect with advanced settings

The default settings are a starting point: in most images they miss
primary particles or find false ones. Good values depend on the image, on
its contrast and noise, its background and the sizes of its particles, so
they can differ a lot between sets of images. The settings below adapt the
detection to your images. Each is optional, with a default that applies
until you set it.

**Sensitivity.** Two thresholds set how readily circles are found:

- `canny_threshold` (default 200) sets how sensitive the edge detection
  is: the higher it is, the fewer edges the algorithm sees. Fewer edges
  generally suit large particles, more edges small ones.
- `accumulator_threshold` (default 15) sets how readily the algorithm
  accepts a proposed circle: each edge votes for the centres of the circles
  it may belong to, and a centre needs this many votes. Lower values find
  more circles, and more false ones.

**Removing duplicates.** HCT tends to find several nearly concentric
circles on one particle. Of two circles whose centres lie closer than a
minimum distance, only one is kept. `min_dist_ratio` (default 0.4) sets
that distance as a fraction of the largest radius searched, `d_max` / 2. A
higher value removes more duplicates, and also more of the small particles
lying close together.

**Several ranges.** Small and large primary particles have edges of
different strength, so one sensitivity rarely suits all sizes. Several
ranges split the sizes, each range with settings tuned for its sizes. The
ranges should meet at their limits, so that every size is searched.

**Preprocessing.** Three optional steps prepare the image before the
search, in this order: `median_blur` smooths the noise (the size of the
filter in pixels, an odd number), `rolling_ball` evens out an uneven
background, and `clahe` raises the local contrast. All three are off by
default; `set_params(preprocess={"median_blur": 5})`, for example, turns
the first one on, and {doc}`agglpy.yml </reference/agglpy-yml>` lists the
values of each.

In the images of the collection `my-analysis`, two ranges with thresholds
of their own find more of the primary particles than the one range of the
first `detect()`:

```{code-cell} python
ranges = [
    dict(d_min=3, d_max=40, canny_threshold=220, accumulator_threshold=13),
    dict(d_min=40, d_max=340, canny_threshold=250, accumulator_threshold=24),
]
col.set_params(hct={"ranges": ranges})
```

The new list of ranges replaces the old one as a whole.

```{code-cell} python
:tags: [remove-cell]

# preview() detects in memory: the files stay as the reader's code left them
two_ranges = {name: found(name, col[name].preview().particles)
              for name in one_range}
assert all(two_ranges[n] > one_range[n] + 100 for n in one_range), (
    one_range, two_ranges)
```

### The settings and OpenCV

Each range is one call of OpenCV's
[`HoughCircles`](https://docs.opencv.org/4.x/dd/d1a/group__imgproc__feature.html#ga47849c3be0d0406ad3ca45db65a25d2d),
with the method `HOUGH_GRADIENT` and `dp=1`. The settings of a range are
its parameters under other names:

| agglpy | OpenCV |
|---|---|
| `d_min`, `d_max` (diameters) | `minRadius` = `d_min` / 2 rounded down, `maxRadius` = `d_max` / 2 rounded up |
| `min_dist_ratio` | `minDist` = `min_dist_ratio` × `d_max` / 2 |
| `canny_threshold` | `param1`, the upper threshold of the Canny edge detector (the lower one is half of it) |
| `accumulator_threshold` | `param2`, the accumulator threshold for the circle centres |

What agglpy adds: the sizes are diameters, the minimum distance between
centres follows the size of the range, and the circles of all ranges go
into one table. A particle larger than a range is found by that range at
its largest radius; when another range found the particle too, agglpy drops
the circle at the largest radius. The region and the preprocessing are applied to the image
before the HCT detection.

### Finding good values

Fine-tuning the settings takes trial and error: change a value, look at
the circles, change it again. agglpy provides a tool for it:
{py:meth}`preview() <agglpy.Image.preview>` runs the detection on one
image in memory, without writing files, and the preview's
{py:meth}`circles() <agglpy.Preview.circles>` draws its circles over the
image:

```python
p = col["sample-B_01"].preview()
p.circles()
```

```{code-cell} python
:tags: [remove-cell]

# The two lines above run as shown.
p = col["sample-B_01"].preview()
assert p.circles().axes
```

What the settings cannot fix, you correct by hand at the end:
{doc}`Correcting the particles </user-guide/how-to/correcting>` shows how.

## Change the settings of specific images

Some images need settings of their own, for example images taken at
another magnification or saved at another resolution, where the same
particles span a different number of pixels. `image=` writes the settings
of one image; here the images of sample B get ranges of their own:

```{code-cell} python
ranges_b = [
    dict(d_min=3, d_max=60, canny_threshold=220, accumulator_threshold=13),
    dict(d_min=60, d_max=250, canny_threshold=250, accumulator_threshold=24),
]
for name in ["sample-B_01", "sample-B_02"]:
    col.set_params(image=name, hct={"ranges": ranges_b})
```

`agglpy.yml` keeps them under `images`, apart from the settings of every
image under `defaults`, and only what differs from the defaults:

```{code-cell} python
:tags: [remove-input]

text = Path("my-analysis/agglpy.yml").read_text(encoding="utf-8")
print(text[text.index("images:"):])
```

An image takes everything else from the defaults. A list, however,
replaces the default list as a whole: to change one range for an image,
give all its `ranges`.

`col.reset_params("sample-B_01")` removes the image's own settings, and
the image takes the defaults again.

## Detect again after a change

When the settings of an image change, its circles no longer match them, and
`status()` reports `params changed`. Here the defaults changed for every
image, and the images of sample B have settings of their own:

```{code-cell} python
col.status()[["image", "particle_count", "detection_state"]]
```

```{code-cell} python
:tags: [remove-cell]

status = col.status().set_index("image")
assert status["detection_state"].drop("sample-A_02").eq("params changed").all()
```

`detect()` detects these images again:

```{code-cell} python
col.detect()
```

```{code-cell} python
:tags: [remove-cell]

# _ = the table the cell above shows: the included images, all detected
assert len(_) == 3 and _["outcome"].eq("detected").all(), _
```

It skips images that are `up to date`, so it can run after any change: it
redoes only the images the change affects.

To detect only some images, name
them: `col.detect(["sample-A_01", "sample-B_01"])`. `force=True` detects
the images again even when they are up to date.

```{code-cell} python
:tags: [remove-cell]

status = col.status().set_index("image")
assert status["detection_state"].drop("sample-A_02").eq("up to date").all()
assert col.detect()["outcome"].eq("skipped").all()
# Their own ranges find more of the particles of sample B.
assert all(found(n, col[n].particles) > two_ranges[n] for n in one_range)

# The next page starts from this collection, rebuilt by the helper.
names = col.status()["image"]
here = col.status(), [col[name].params for name in names]
page_folder = Path.cwd()
os.chdir(tempfile.mkdtemp())
rebuilt = example.after_detecting()
assert rebuilt.status().equals(here[0]), (rebuilt.status(), here[0])
assert [rebuilt[name].params for name in names] == here[1]
os.chdir(page_folder)
```

{doc}`Collection status </reference/collection-status>` lists every state
`status()` reports and what to do about it. Next,
{doc}`Correcting the particles </user-guide/how-to/correcting>` shows how
to correct by hand what the detection got wrong.
