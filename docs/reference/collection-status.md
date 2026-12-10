# Collection status

`col.status()` returns a table with one row per image of the sheet. agglpy
works it out from the files as they are now and writes nothing. This page
lists the columns and, for the columns that hold a label, what each label
means and what to do about it.

## The columns

| Column | Content |
|---|---|
| `image` | The image's name, from the sheet |
| `include` | Whether `analyze()` uses the image, from the sheet |
| `image_file_state` | Whether the image file reads ({ref}`labels <status-image-file-state>`) |
| `pixel_size_nm` | The pixel size agglpy uses, in nanometres |
| `pixel_size_source` | Where the pixel size comes from ({ref}`labels <status-pixel-size-source>`) |
| `particle_set` | Which circles agglpy uses ({ref}`labels <status-particle-set>`) |
| `particle_count` | The number of circles in use; empty if their file does not read |
| `particles_outside_image` | The number of circles in use lying entirely outside the image; `analyze()` leaves them out and warns |
| `detection_state` | The state of the detected circles ({ref}`labels <status-detection-state>`) |
| `correction_state` | The state of the corrected circles ({ref}`labels <status-correction-state>`) |
| `correction_base` | Which detection the correction started from ({ref}`labels <status-correction-base>`) |
| `particle_set_warnings` | The warnings noted when the circles in use were detected or imported, by name (see {py:mod}`agglpy.errors`) |

(status-image-file-state)=
## `image_file_state`

The image file is the one the sheet's `file` column names
({doc}`Creating a collection </user-guide/how-to/creating-a-collection>`).

| Label | Meaning | What to do |
|---|---|---|
| `ok` | The file is there and reads | Nothing |
| `missing` | No file at the path in the sheet | Move the file back, or correct its path in the sheet |
| `unreadable` | The file is there but does not read as an image | Replace it with a copy that reads |

(status-pixel-size-source)=
## `pixel_size_source`

A pixel size in the sheet comes before one read from the image file
(*Set the pixel size* in
{doc}`Creating a collection </user-guide/how-to/creating-a-collection>`).

| Label | Meaning | What to do |
|---|---|---|
| `images.xlsx` or `images.csv` | The sheet's `pixel_size_nm` cell | Nothing |
| `image file` | Read from the image file's tags; when the image file is missing or does not read, the value agglpy noted when it last read it | Nothing |
| `none` | No pixel size | Enter it in the sheet's `pixel_size_nm` column |

(status-particle-set)=
## `particle_set`

Which circles `analyze()` uses for the image by default. These are the
corrected circles where the image has a correction, otherwise the detected
ones.
`analyze(particle_set=…)` can choose the other set
({doc}`Correcting the particles </user-guide/how-to/correcting>`).

| Label | Meaning | What to do |
|---|---|---|
| `corrected` | The circles imported by `import_particles()`, `particles_corrected.csv` | Nothing |
| `hct` | The circles found by `detect()`, `particles_hct.csv` | Nothing |
| `none` | The image has neither file, so it has no circles yet | Run `detect()`, or import a correction |

(status-detection-state)=
## `detection_state`

The state of `particles_hct.csv` against its record,
`particles_hct_record.yml`, which notes the settings and the image file the
circles came from
({doc}`Detecting particles </user-guide/how-to/detecting>`). `detect()`
skips the images that are `up to date`, and the images that have a
correction. It also leaves a file in one of the last three states alone.
`detect(force=True)` detects all of these images again; a correction stays
in use.

| Label | Meaning | What to do |
|---|---|---|
| `params not set` | The image's settings in `agglpy.yml` have no detection ranges | Set them with `set_params()` |
| `not detected` | The ranges are set, and no circles were detected yet | Run `detect()` |
| `up to date` | The circles match the image's settings and its image file | Nothing |
| `params changed` | The image's settings changed since the detection | Run `detect()` |
| `image changed` | The image file is not the one detected | Run `detect()`; if the file was replaced by mistake, check the sheet's `file` path |
| `edited outside agglpy` | `particles_hct.csv` was changed after `detect()` wrote it | Run `detect(force=True)`; to change circles by hand, make a correction |
| `no record` | The record is missing or does not read | Run `detect(force=True)` |
| `file unreadable` | `particles_hct.csv` does not read | Run `detect(force=True)` |

(status-correction-state)=
## `correction_state`

The state of `particles_corrected.csv` against its record,
`particles_corrected_record.yml`, and of the file the circles were imported
from, the source
({doc}`Correcting the particles </user-guide/how-to/correcting>`). agglpy
uses `particles_corrected.csv` as it is; a change to the source counts only
after it is imported again.

| Label | Meaning | What to do |
|---|---|---|
| (empty) | No correction | Nothing |
| `up to date` | The correction matches its record and its source | Nothing |
| `source changed` | The source changed since the import | Import the source again with `import_particles()` |
| `source missing` | The source is not at the path the record notes (moved or deleted) | Nothing, or move it back |
| `source unreadable` | The source is there but does not open, for example because another program holds it | Close it in that program |
| `edited outside agglpy` | `particles_corrected.csv` was changed after the import | Import the source again with `force=True` |
| `no record` | The record is missing or does not read | Import the source again with `force=True` |
| `file unreadable` | `particles_corrected.csv` does not read | Import the source again with `force=True` |

(status-correction-base)=
## `correction_base`

When it imports a correction, agglpy compares its circles with the
detection of the image, `particles_hct.csv`.

| Label | Meaning | What to do |
|---|---|---|
| (empty) | No correction, or `correction_state` is `edited outside agglpy`, `no record` or `file unreadable` | See `correction_state` |
| `current detection` | The correction started from the `particles_hct.csv` present now | Nothing |
| `older detection` | The correction started from a detection that was replaced or deleted since | Check that the correction still fits the image |
| `no detection` | There was no detection at the import, or the correction kept fewer than half of the detected circles | Check that it is the correction of this image |

(status-before-analyze)=
## Before `analyze()`

`analyze()` checks every image with `include` true before it measures
anything. It stops with a `NotReadyError`, which lists each image and the
fix, while an image has

- `image_file_state` `missing` or `unreadable`,
- `pixel_size_source` `none`,
- `particle_set` `none`,
- circles in use whose file does not read (`file unreadable`).

Set `include` to false to leave such an image out for now.

It measures, but warns with an `OutdatedParticlesWarning`, when the circles
in use no longer match their inputs: detected circles with
`detection_state` `params changed` or `image changed`, and corrected
circles with `correction_state` `source changed`.
