# Summary statistics

`res.summary()` describes the primary particles and agglomerates of a
set of images with summary statistics: counts, ratios, mean values and
quantiles. This page lists every statistic with its unit and meaning.
In Python, `agglpy.metric_names()` lists the same names with a short
meaning. The columns the statistics are computed from are listed in
{doc}`Result tables <result-tables>`.

`summary()` gives one row per group of images, chosen by `by=`, or one
row for all images. The statistics pool the images of a group: they are
computed over all primary particles and agglomerates of the group
together, as if the images were one large image. The row starts with
`n_images`, the number of images in the group. The values are in SI
units, and they use the visible primary particles only, never the
`*_with_hidden` columns.

An agglomerate is a group of two or more primary particles joined by
touching or overlapping circles. A single primary particle touches no
other. Together they are called aerosol particles.

## Families

The statistics are grouped in families, one section each. A family
holds the statistics that answer one question about the particles:

- `counts`: how many primary particles, agglomerates and single primary
  particles the images hold.
- `ratios`: how strongly the particles are agglomerated, measured in
  several ways.
- `contacts`: how densely the primary particles of the agglomerates
  touch each other.
- `structure`: what the agglomerates are built of: dense cores, chains
  between them and dangling ends.
- `per_area`: how densely the particles cover the field of view, to
  compare groups whose images cover different areas.
- `particle_size`: how large the primary particles are.
- `aerosol_size`: how large the aerosol particles are.
- `member_count`: how many primary particles the aerosol particles hold.

`summary(metrics=[...])` chooses whole families, single statistics or
both, for example `metrics=["counts", "particle_D50"]`; without
`metrics=`, `summary()` gives every family.

## `counts`

| Name | Unit | Meaning |
|---|---|---|
| `N_primary` | — | The total number of primary particles |
| `N_aerosol` | — | The number of aerosol particles: agglomerates and single primary particles |
| `N_pp1` | — | The number of single primary particles |
| `N_ppA` | — | The number of primary particles in agglomerates, `N_primary - N_pp1` |
| `N_aggl` | — | The number of agglomerates, `N_aerosol - N_pp1` |
| `N_merges` | — | The number of merges that joined the primary particles into the aerosol particles, `N_primary - N_aerosol`; a merge joins two aerosol particles into one |

## `ratios`

| Name | Unit | Meaning |
|---|---|---|
| `n_ppP` | — | The mean number of primary particles per aerosol particle, `N_primary / N_aerosol`, single primary particles included ({ref}`Method <method-degree>`) |
| `n_ppA` | — | The mean number of primary particles per agglomerate, `N_ppA / N_aggl`, single primary particles left out; NaN without agglomerates ({ref}`Method <method-degree>`) |
| `agglomerated_fraction` | — | The share of the primary particles that lie in agglomerates, `N_ppA / N_primary` ({ref}`Method <method-degree>`) |
| `merge_ratio` | — | The degree of agglomeration, `N_merges / (N_primary - 1)`: 0 when every primary particle is single, 1 when all form one agglomerate, higher with every merge; NaN for fewer than 2 primary particles ({ref}`Method <method-degree>`) |
| `Ra` | — | The agglomeration ratio of Gotoh et al., `N_aggl / N_primary`; between 0 and 0.5, and it falls when agglomerates join each other |

## `contacts`

The possible contacts ({ref}`contacts <result-tables-contacts>`) include
pairs that may not touch, so these values are upper bounds.

| Name | Unit | Meaning |
|---|---|---|
| `N_contacts` | — | The number of possible contacts, the `contact_count` of the agglomerates added up |
| `N_loops` | — | The contacts beyond the ones that hold the agglomerates together, `N_contacts - N_merges` |
| `coordination_mean` | — | The mean number of possible contacts of a primary particle, `2 N_contacts / N_primary` (a contact has two primary particles) |

(summary-statistics-structure)=
## `structure`

Computed from the columns `res.with_structure()` adds
({ref}`segment types <segment-type-labels>`). Without `metrics=`,
`summary()` gives them only for results of `with_structure()`. The six
fractions add up to 1.

| Name | Unit | Meaning |
|---|---|---|
| `N_cores` | — | The number of cores |
| `N_small_cores` | — | The number of agglomerates with a small core |
| `N_links` | — | The number of links |
| `N_dangling_ends` | — | The number of dangling ends |
| `core_fraction` | — | The share of the primary particles that lie in cores |
| `small_core_fraction` | — | The share of the primary particles that lie in small cores |
| `link_fraction` | — | The share of the primary particles that lie in links |
| `loop_fraction` | — | The share of the primary particles that lie in loops |
| `dangling_end_fraction` | — | The share of the primary particles that lie in dangling ends |
| `no_core_fraction` | — | The share of the primary particles labelled `no core`: in agglomerates without a loop, and the single primary particles |

## `per_area`

Per area of the field of view: the `fov_area` of the images of the
group, added up.

| Name | Unit | Meaning |
|---|---|---|
| `coverage` | — | The share of the field of view covered by the primary particles: the projected `area` of the aerosol particles, added up, divided by the field of view |
| `N_primary_per_area` | m⁻² | The number of primary particles per area |
| `N_aerosol_per_area` | m⁻² | The number of aerosol particles per area |
| `N_aggl_per_area` | m⁻² | The number of agglomerates per area |

## `particle_size`

The diameters `D` of the primary particles. The standard deviation is
the sample standard deviation (divided by n − 1); the quantiles
interpolate linearly between the sorted values.

| Name | Unit | Meaning |
|---|---|---|
| `particle_D_mean` | m | The mean diameter |
| `particle_D_std` | m | The standard deviation of the diameters |
| `particle_D10` | m | The diameter below which lie 10 % of the primary particles |
| `particle_D50` | m | The median diameter |
| `particle_D90` | m | The diameter below which lie 90 % of the primary particles |
| `particle_SMD` | m | The Sauter mean diameter, `sum D³ / sum D²`: the diameter of a sphere with the same ratio of volume to surface as all primary particles together |

## `aerosol_size`

The volume-equivalent diameters `D` of the aerosol particles, the `D`
column of `res.agglomerates`; single primary particles included.
Standard deviation and quantiles as in `particle_size`.

| Name | Unit | Meaning |
|---|---|---|
| `aerosol_D_mean` | m | The mean diameter |
| `aerosol_D_std` | m | The standard deviation of the diameters |
| `aerosol_D10` | m | The diameter below which lie 10 % of the aerosol particles |
| `aerosol_D50` | m | The median diameter |
| `aerosol_D90` | m | The diameter below which lie 90 % of the aerosol particles |

## `member_count`

The numbers of primary particles of the aerosol particles, the
`member_count` column of `res.agglomerates`; single primary particles
included. Their mean is `n_ppP`. Standard deviation and quantiles as in
`particle_size`.

| Name | Unit | Meaning |
|---|---|---|
| `aerosol_member_count_std` | — | The standard deviation of the numbers of primary particles |
| `aerosol_member_count_q10` | — | The number of primary particles below which lie 10 % of the aerosol particles |
| `aerosol_member_count_q50` | — | The median number of primary particles |
| `aerosol_member_count_q90` | — | The number of primary particles below which lie 90 % of the aerosol particles |

```{seealso}
- {doc}`Summarising results </user-guide/how-to/results/summarising>`:
  how to calculate the summary statistics per sample or other group of
  images, and how to choose them.
- {ref}`Method <method-degree>`: what `n_ppP`, `agglomerated_fraction`
  and `merge_ratio` measure and how they differ.
```
