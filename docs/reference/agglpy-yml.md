# agglpy.yml

`agglpy.yml`, in the collection folder, holds the detection settings of the
collection's images. `Collection.create()` writes it; `set_params()`,
`reset_params()` and `Preview.keep()` change it, and you can edit it in a
text editor. agglpy keeps your comments when it writes to the file.
Lengths are in pixels.
{doc}`Detecting particles </user-guide/how-to/detecting>` shows how the
settings are used.

## A new file

`Collection.create()` writes:

```yaml
# agglpy parameters. Lengths in px.
# "defaults" apply to every image; "images" lists per-image differences only.
# A list given for one image replaces the default list.
defaults:
  region:
    bottom_fraction: 0.0        # fraction of the height cut off at the bottom (info bar)
  preprocess:
    median_blur: null           # odd kernel size in px, e.g. 3; null = off
    rolling_ball: null          # {radius: <px>, light_background: false, presmooth: true}; null = off
    clahe: null                 # e.g. {clip_limit: 2.0, tile_grid: [8, 8]}; null = off
  hct:
    ranges: []                  # required before detection, e.g.
                                # - {d_min: 8, d_max: 30}
images: {}
```

The diameter ranges are empty: `detect()` skips every image, and
`status()` reports `params not set`, until at least one range is set.

## Example

Every setting, with example values:

```yaml
defaults:
  region:
    bottom_fraction: 0.07
  preprocess:
    median_blur: 5
    rolling_ball: {radius: 200, light_background: false, presmooth: true}
    clahe: {clip_limit: 2.0, tile_grid: [8, 8]}
  hct:
    ranges:
    - {d_min: 3, d_max: 68, min_dist_ratio: 0.4, canny_threshold: 120, accumulator_threshold: 15}
    - {d_min: 68, d_max: 300, min_dist_ratio: 0.4, canny_threshold: 180, accumulator_threshold: 23}
images:
  sample-B_02:
    preprocess:
      median_blur: 3
      rolling_ball: null
    hct:
      ranges:
      - {d_min: 3, d_max: 60, min_dist_ratio: 0.4, canny_threshold: 220, accumulator_threshold: 13}
      - {d_min: 60, d_max: 250, min_dist_ratio: 0.4, canny_threshold: 250, accumulator_threshold: 24}
  sample-A_02:
    region:
      bottom_fraction: 0.1
```

## Defaults and images

An image's settings come in three layers. A key that a layer does not set
takes its value from the layer below:

1. agglpy's default values, in the tables below;
2. `defaults`: your settings for every image;
3. `images`: under an image's name, only what differs for that image.

A mapping is merged key by key; a list (`ranges`, `tile_grid`) replaces
the list below it as a whole; `null` switches a step off. `ranges: []` for
one image leaves its detection not set.

A range list under `images` therefore takes nothing from the ranges under
`defaults`; a key it leaves out gets agglpy's default value. In this file:

```yaml
defaults:
  hct:
    ranges:
    - {d_min: 3, d_max: 68, canny_threshold: 120, accumulator_threshold: 18}
images:
  sample-B_01:
    hct:
      ranges:
      - {d_min: 3, d_max: 60}
```

`sample-B_01` is detected with:

| Key | Value | From |
|---|---|---|
| `d_min`, `d_max` | 3, 60 | `images` |
| `min_dist_ratio` | 0.4 | agglpy's default value |
| `canny_threshold` | 200, not 120 | agglpy's default value |
| `accumulator_threshold` | 15, not 18 | agglpy's default value |

Write every key of a range under `images`, as in the example above.

agglpy checks the whole file before it detects or writes anything; a
problem raises `ParamsError` with the path of the key, for example
`images.sample-B_02.hct.ranges[0]`.

## region

The part of the image that is analysed ({py:class}`~agglpy.params.RegionParams`).

| Key | Default value | Meaning |
|---|---|---|
| `bottom_fraction` | `0.0` | Fraction of the image height cut off at the bottom (the info bar), from 0 up to, not including, 1 |

## preprocess

Steps that prepare the image before the HCT detection, in this order;
`null` = off ({py:class}`~agglpy.params.PreprocessParams`).

| Key | Default value | Meaning |
|---|---|---|
| `median_blur` | `null` | Median filter against noise: its size in pixels, an odd number of 3 or more |
| `rolling_ball` | `null` | Subtracts an uneven background ({py:class}`~agglpy.params.RollingBallParams`), the keys below |
| `clahe` | `null` | Raises the local contrast ({py:class}`~agglpy.params.ClaheParams`), the keys below |

`rolling_ball`:

| Key | Default value | Meaning |
|---|---|---|
| `radius` | required | Radius of the ball in pixels |
| `light_background` | `false` | `true` when the particles are darker than the background |
| `presmooth` | `true` | Estimate the background on a copy smoothed by a 3 × 3 mean filter, so noise affects it less; the image itself is not smoothed |

`clahe`:

| Key | Default value | Meaning |
|---|---|---|
| `clip_limit` | required | Contrast limit, above 0; higher values raise the contrast more, and the noise with it |
| `tile_grid` | required | Number of tiles, `[columns, rows]` |

## hct

The Hough Circle Transform (HCT) detection settings: a list of `ranges`,
each one detecting particles over a span of diameters with its own
sensitivity settings ({py:class}`~agglpy.params.HCTRange`). At least one
range is needed.

| Key | Default value | Meaning |
|---|---|---|
| `d_min` | required | Smallest diameter searched, in pixels, 1 or more |
| `d_max` | required | Largest diameter searched, in pixels, above `d_min` |
| `min_dist_ratio` | `0.4` | Minimum distance between the centres of two circles, as a fraction of the largest radius, `d_max` / 2 |
| `canny_threshold` | `200` | How sensitive the edge detection is: the higher, the fewer edges the algorithm sees (the upper threshold of the Canny edge detector; the lower one is half of it) |
| `accumulator_threshold` | `15` | How readily a proposed circle is accepted: the votes its centre needs. Lower values find more circles, and more false ones |

```{seealso}
- {doc}`Detecting particles </user-guide/how-to/detecting>`: how to
  choose the settings for your images and check what they find.
- {doc}`Method </user-guide/explanation/method>`: what the preprocessing
  filters and the Hough Circle Transform do with the image.
```
