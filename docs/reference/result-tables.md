# Result tables

`analyze()` returns the results of a collection, an
{py:class}`agglpy.Results` object. The results hold four tables, pandas
DataFrames: `res.images`, `res.particles`, `res.agglomerates` and
`res.contacts`. This page lists the columns of each table with their
units and meanings.
{doc}`Analysing results </user-guide/how-to/results/index>` shows how to
work with the tables. `summary()` computes summary statistics from these
tables, listed in {doc}`Summary statistics <summary-statistics>`.

The values are in SI units: lengths in m, areas in m², volumes in m³.
Each primary particle is described as a sphere whose projection on the
image is its circle ({doc}`Method </user-guide/explanation/method>`).

The tables are linked by their keys. `image` names the image in every
table. Within one image, `id` names a primary particle and
`agglomerate_id` an agglomerate. A primary particle's `agglomerate_id`
names the agglomerate the primary particle belongs to, and a contact's
`id_a` and `id_b` name the two primary particles of the contact. The IDs
are numbered within each image, `agglomerate_id` from 0, so two images
can each have a primary particle with `id` 1; `image` and `id` together
name one primary particle.

Columns you add to a table yourself come after the columns listed here
({doc}`Selecting results </user-guide/how-to/results/selecting>`).

## `images`

One row per analysed image. The analysed region is the part of the image
that agglpy analyses, set by `region` in
{doc}`agglpy.yml <agglpy-yml>`, for example the image without its info
bar.

| Column | Unit | Meaning |
|---|---|---|
| `image` | — | The name of the image, from `images.xlsx` |
| `pixel_size` | m | The size of one pixel, used to convert the circles from px to m |
| `pixel_size_source` | — | Where the pixel size comes from: `images.xlsx` (or `images.csv`) or `image file` ({ref}`labels <status-pixel-size-source>`) |
| `fov_area` | m² | The area of the analysed region, the field of view to which the numbers per area refer |
| `width` | px | The width of the image |
| `height` | px | The height of the image |
| `particle_set` | — | The circles analysed: `corrected` (imported after a correction by hand) or `hct` (found by the detection) ({ref}`labels <status-particle-set>`) |
| `particles_outside_region` | — | The number of circles left out because they lie entirely outside the analysed region |
| *your columns* | — | The columns you added to `images.xlsx`, for example `sample` |
| `note` | — | The note on the image in `images.xlsx` |

## `particles`

One row per primary particle.

| Column | Unit | Meaning |
|---|---|---|
| `image` | — | The name of the image |
| `id` | — | The ID of the primary particle, unique within the image |
| `x` | m | The horizontal position of the centre, from the image's top-left pixel, to the right |
| `y` | m | The vertical position of the centre, from the image's top-left pixel, downwards |
| `r` | m | The radius of the primary particle |
| `agglomerate_id` | — | The agglomerate the primary particle belongs to |
| `enclosed` | — | True when the circle lies entirely inside the circle of another primary particle, so the primary particle lies on the visible side of the larger one ({ref}`Method <method-hidden>`) |
| `coordination` | — | The number of possible contacts of the primary particle (see {ref}`contacts <result-tables-contacts>`) |
| `D` | m | The primary particle diameter, `2 r` |
| `area` | m² | The area of the primary particle projection |
| `volume` | m³ | The volume of the primary particle (sphere) |
| `surface` | m² | The surface of the primary particle (sphere) |
| `touches_edge` | — | True when the primary particle reaches the edge of the analysed region |

## `agglomerates`

One row per aerosol particle (agglomerate or single primary particle).

An agglomerate is a group of two or more primary particles joined by
touching or overlapping circles; its members are all of its primary
particles, the enclosed ones included. A single primary particle touches
no other; its row has a `member_count` of 1. Together they are called
aerosol particles, the word the
{doc}`summary statistics <summary-statistics>` use.

| Column | Unit | Meaning |
|---|---|---|
| `image` | — | The name of the image |
| `agglomerate_id` | — | The ID number of the agglomerate, unique within the image; it changes with a new detection or correction |
| `member_count` | — | The number of primary particles in the agglomerate |
| `enclosed_count` | — | The number of enclosed primary particles in the agglomerate |
| `contact_count` | — | The number of possible contacts between the primary particles |
| `loop_count` | — | The contacts beyond the ones that hold the agglomerate together, `contact_count - member_count + 1`; 0 for any chain, straight or branched |
| `volume` | m³ | The volume of the primary particles, added up |
| `D` | m | The agglomerate volume-equivalent diameter: the diameter of a sphere of the same `volume` ({ref}`Method <method-size>`) |
| `surface` | m² | The surface of the primary particles, added up |
| `D_mean` | m | The mean diameter of the primary particles |
| `D_std` | m | The standard deviation of the diameters of the primary particles; NaN for a single primary particle |
| `D_largest` | m | The diameter of the largest primary particle |
| `size_ratio` | — | The diameter of the second largest primary particle divided by the diameter of the largest; NaN for a single primary particle |
| `volume_with_hidden` | m³ | `volume` with each enclosed primary particle counted twice, an estimate of the primary particles hidden on the far side ({ref}`Method <method-hidden>`) |
| `D_with_hidden` | m | The volume-equivalent diameter of `volume_with_hidden` |
| `member_count_with_hidden` | — | `member_count + enclosed_count` |
| `surface_with_hidden` | m² | `surface` with each enclosed primary particle counted twice |
| `x_com` | m | The x position of the centre of mass, the primary particles weighted by their volume |
| `y_com` | m | The y position of the centre of mass |
| `rg` | m | The radius of gyration about the centre of mass, from the positions in the image; a lower bound of the value in 3D |
| `area` | m² | The projected area: the area covered by the circles, overlaps counted once |
| `D_pa` | m | The projected-area diameter: the diameter of a circle of the same `area` |
| `D_feret_x` | m | The [Feret diameter](https://en.wikipedia.org/wiki/Feret_diameter) along x: the width of the agglomerate along x |
| `D_feret_y` | m | The Feret diameter along y |
| `D_feret_max` | m | The largest Feret diameter: the largest width of the agglomerate in any direction |
| `touches_edge` | — | True when any primary particle of the agglomerate reaches the edge of the analysed region, so the agglomerate may go on outside it |

(result-tables-contacts)=
## `contacts`

One row per possible contact: a pair of primary particles whose circles
touch or overlap. Of three nested circles, the outer and the inner one
cannot touch, so that pair is left out.

| Column | Unit | Meaning |
|---|---|---|
| `image` | — | The name of the image |
| `agglomerate_id` | — | The agglomerate ID of the two primary particles |
| `id_a` | — | The larger primary particle; of two of the same size, the one with the lower ID |
| `id_b` | — | The other primary particle |
| `inside` | — | True when the circle of `id_b` lies entirely inside the circle of `id_a` |

(result-tables-structure)=
## Added by `with_structure()`

`res.with_structure()` returns new results with columns that describe the
structure of each agglomerate
({doc}`Agglomerate structure </user-guide/explanation/agglomerate-structure>`).
The structure follows the contacts from one primary particle to the
next. The base of an agglomerate is its largest primary particle; of two
of the same size, the one with the lower ID. A length is the sum of the
diameters of the primary particles along a path of contacts.

### `particles`

| Column | Unit | Meaning |
|---|---|---|
| `segment_type` | — | The part of the agglomerate the primary particle belongs to ({ref}`labels <segment-type-labels>`) |
| `segment_id` | — | The ID number of the segment ({ref}`segment types <segment-type-labels>`); unique within the image |
| `branch_depth` | — | The fewest contacts from the base to the primary particle; 0 at the base |
| `branch_length` | m | The shortest length from the base to the primary particle, the base not counted; 0 at the base |
| `tip` | — | True when no neighbour lies deeper, so the primary particle ends a branch; never the base |
| `dangling_end_depth` | — | In a dangling end, the contacts from the primary particle the end hangs on; 1 for the first primary particle of the end; NaN outside dangling ends |
| `dangling_end_length` | m | In a dangling end, the length from the first primary particle of the end, both ends counted; NaN outside dangling ends |

(segment-type-labels)=
The labels of `segment_type`; a core needs at least `min_core_members`
primary particles, 7 unless `with_structure(min_core_members=...)` says
otherwise:

| Label | Meaning |
|---|---|
| `core` | A dense part: a connected group of at least `min_core_members` primary particles joined by triangles of contacts |
| `small core` | In an agglomerate without a core, the part with loops: a ring, or a group of triangles smaller than a core |
| `link` | A chain of primary particles that joins two or more cores |
| `loop` | A chain of primary particles attached to one core at two or more places |
| `dangling end` | A group of primary particles that hangs on the rest of the agglomerate by a single contact and holds no core primary particle |
| `no core` | Every primary particle of an agglomerate without a loop (a chain, branched or not, or a pair), and every single primary particle |

### `agglomerates`

| Column | Unit | Meaning |
|---|---|---|
| `longest_chain` | — | The largest number of contacts between two primary particles, each pair counted along its path of fewest contacts; 0 for a single primary particle |
| `longest_chain_length` | m | The largest length between two primary particles, each pair along its shortest path, both ends counted; for a single primary particle, its diameter |
| `branch_count` | — | The number of tips |
| `branch_depth_max` | — | The largest `branch_depth`; NaN for a single primary particle |
| `branch_length_max` | m | The largest `branch_length`; NaN for a single primary particle |
| `core_count` | — | The number of cores |
| `core_member_count` | — | The number of primary particles in cores |
| `small_core_member_count` | — | The number of primary particles in the small core |
| `link_count` | — | The number of links |
| `dangling_end_count` | — | The number of dangling ends |
| `dangling_end_member_count` | — | The number of primary particles in dangling ends |
| `dangling_end_depth_max` | — | The largest `dangling_end_depth`; NaN without a dangling end |
| `dangling_end_length_max` | m | The largest `dangling_end_length`; NaN without a dangling end |

```{seealso}
- {doc}`Method </user-guide/explanation/method>`: how agglpy finds the
  primary particles and the agglomerates and how their sizes are
  defined.
- {doc}`Agglomerate structure </user-guide/explanation/agglomerate-structure>`:
  what the segment types and the longest chain describe, with pictures.
- {doc}`Exporting results </user-guide/how-to/results/exporting>`: how to
  save the tables to Excel and CSV files, with their units.
```
