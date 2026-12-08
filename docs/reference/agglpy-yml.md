# agglpy.yml

`agglpy.yml`, in the collection folder, holds the detection settings of the
collection's images. `Collection.create()` writes it with every setting at
its default and no diameter ranges yet; `set_params()`, `reset_params()`
and `Preview.keep()` change it, and you can edit it in a text editor.
agglpy keeps your comments when it writes to the file. Lengths are in
pixels.
{doc}`Detecting particles </user-guide/how-to/detecting>` shows how the
settings are used.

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
    - {d_min: 68, d_max: 300, canny_threshold: 180, accumulator_threshold: 23}
images:
  sample-B_02:
    preprocess:
      median_blur: 3
      rolling_ball: null
  '007':
    region:
      bottom_fraction: 0.1
```

## Defaults and images

- `defaults` apply to every image.
- `images` holds, under each image's name, only what differs from the
  defaults. A mapping is merged into the defaults key by key; a list
  (`ranges`, `tile_grid`) replaces the default list as a whole; `null`
  switches a step off for that image.
- An image name that YAML would read as a number or as true / false is
  quoted (`'007'`).
- `ranges: []` means the detection is not set: `detect()` skips the image,
  and `status()` reports `params not set`.

agglpy checks the whole file before it detects or writes anything; a
problem raises `ParamsError` with the path of the key, for example
`images.sample-B_02.hct.ranges[0]`.

## region

The part of the image that is analysed ({py:class}`~agglpy.params.RegionParams`).

| Key | Default | Meaning |
|---|---|---|
| `bottom_fraction` | `0.0` | Fraction of the image height cut off at the bottom (the info bar), from 0 up to, not including, 1 |

## preprocess

Steps that prepare the image before the search, in this order; `null` = off
({py:class}`~agglpy.params.PreprocessParams`).

| Key | Default | Meaning |
|---|---|---|
| `median_blur` | `null` | Median filter against noise: its size in pixels, an odd number of 3 or more |
| `rolling_ball` | `null` | Subtracts an uneven background ({py:class}`~agglpy.params.RollingBallParams`), the keys below |
| `clahe` | `null` | Raises the local contrast ({py:class}`~agglpy.params.ClaheParams`), the keys below |

`rolling_ball`:

| Key | Default | Meaning |
|---|---|---|
| `radius` | required | Radius of the ball in pixels, larger than the largest particle |
| `light_background` | `false` | `true` when the particles are darker than the background |
| `presmooth` | `true` | Estimate the background on a slightly blurred copy, less sensitive to noise |

`clahe`:

| Key | Default | Meaning |
|---|---|---|
| `clip_limit` | required | Contrast limit, above 0 |
| `tile_grid` | required | Number of tiles, `[columns, rows]` |

## hct

The search for circles: a list of `ranges`, each one search over a span of
diameters with its own sensitivity ({py:class}`~agglpy.params.HCTRange`).
At least one range is needed.

| Key | Default | Meaning |
|---|---|---|
| `d_min` | required | Smallest diameter searched, in pixels, 1 or more |
| `d_max` | required | Largest diameter searched, in pixels, above `d_min` |
| `min_dist_ratio` | `0.4` | Minimum distance between the centres of two circles, as a fraction of the largest radius, `d_max` / 2 |
| `canny_threshold` | `200` | How sharp an edge must be to count (the upper threshold of the Canny edge detector) |
| `accumulator_threshold` | `15` | Votes a circle's centre needs before the circle is accepted; lower values find more circles, and more false ones |
