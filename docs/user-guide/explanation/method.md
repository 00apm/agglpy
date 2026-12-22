# Method

agglpy implements the method of Marchewicz (2026) for the detection and quantitative characterization of
agglomerates in microscope images (SEM, TEM) of particles built of spherical primary particles. The method has two
stages. The first, **detection of the primary particles**, finds the position and the diameter of every primary
particle in the image. The second, **identification of the agglomerates**, determines which primary particles are
connected and groups them into agglomerates. The parameters of the particles and of their degree of agglomeration
are calculated from the result.

Each primary particle is described as a sphere. A sphere projects onto a circle of its own diameter in every
direction, so the circle found in the image gives the diameter of the primary particle, and with it the volume and
the surface of the sphere. All values agglpy reports describe this model of circles and spheres.

The method proceeds in six steps:

1. preprocessing of the image;
2. edge detection;
3. detection of circles with the Hough Circle Transform;
4. correction of the detection by hand (optional);
5. determination of the connected primary particles;
6. grouping of the connected primary particles into agglomerates.

```{figure} method/steps.jpg
:alt: Six panels of one fragment of an SEM image: the image with its right half after preprocessing, its edges, the circles found by the Hough Circle Transform, the circles after correction, red lines joining the centres of connected particles, and the agglomerates in colour with the single particles grey.

The steps of the method on a fragment of an SEM image of fly ash particles: (a) the image, its right half after
preprocessing; (b) the edges found by the Canny detector; (c) the circles found by the Hough Circle Transform;
(d) the circles after correction by hand; (e) the connected primary particles, each connection drawn as a line
between the two centres; (f) the aerosol particles: each agglomerate in its own colour, with the outlines of its
primary particles, and each single primary particle grey.
```

## Detection of the primary particles

### Preprocessing

Electron microscope images are noisy because of the acquisition of the electron signal, and may
carry bright areas where the sample charges under the beam. Three optional filters prepare the image for edge
detection. A median filter reduces the noise and keeps the edges sharp. The rolling-ball algorithm (Sternberg, 1983)
estimates the slowly varying background, such as uneven illumination or charging, as the surface traced by a ball
rolled under the intensity profile, and subtracts it. CLAHE, contrast limited adaptive histogram equalization
(Zuiderveld, 1994), evens out the contrast across the image, so that the edges of particles in dark and bright parts
of the image are found with the same thresholds.

### Edge detection

The Canny detector (Canny, 1986) converts the image into a binary map of the particle edges. It
computes the intensity gradient (magnitude and direction), keeps the pixels where the gradient is steepest across
an edge, and links them into continuous contours with two thresholds (hysteresis).

(method-hct)=
### Hough Circle Transform

A circle with centre $(a, b)$ and radius $r$ satisfies

$$(x - a)^2 + (y - b)^2 = r^2 .$$

The Hough Circle Transform (HCT) finds $(a, b, r)$ for each primary particle by voting. In its classical form
(Kimme et al., 1975), every edge pixel votes for all the points at distance $r$ from it, the possible centres; the
votes are summed in an accumulator, and its peaks are the most probable centres. agglpy uses the gradient form of
the HCT implemented in OpenCV (Yuen et al., 1990). The centre of a circle lies on the normal to its contour, which is
the gradient direction at an edge pixel, so each edge pixel votes only for the points along its gradient direction.
A point with enough votes is taken as a centre, and the radius is the distance at which the edge pixels
around that centre lie densest along the circle. Because the votes for a circle grow with its circumference, primary particles of widely
different sizes are searched in several {doc}`ranges of diameter </user-guide/how-to/detecting>`, each with its own thresholds.

### Correction by hand

The automatic detection misses primary particles whose contour is weak or incomplete: in
images of low contrast, in areas saturated by charging or out of focus, and where small particles overlap each
other or lie on a larger one. Conversely, edges that do not belong to a spherical particle (irregular particles,
defects of the substrate, noise) can be detected as circles. The detected circles can therefore be checked against
the image and {doc}`corrected by hand in Fiji </user-guide/how-to/correcting>`: missed primary particles added,
wrong circles corrected or removed. The corrected circles then replace the detection of that image.

## Identification of the agglomerates

### Connected primary particles

Two primary particles $k$ and $l$ are connected when their circles touch, overlap
or one lies inside the other, that is, when the distance $s_{kl}$ between their centres does not exceed the sum of
their radii:

$$s_{kl} \le r_k + r_l .$$

The criterion is a simplification: in the projection, two circles may overlap although the spheres lie at
different heights and do not touch.

To avoid comparing every pair of primary particles in the image, each primary
particle is compared only with the primary particles not larger than itself whose centres lie within twice its
radius; this finds every connection.

### Grouping into agglomerates

Primary particles connected directly, or indirectly through a chain of connected
primary particles, form one agglomerate. The grouping starts from a primary particle not yet assigned and adds all
primary particles connected to it, then all primary particles connected to those, and so on, until no new primary
particle is reached; the group found is one agglomerate. The next unassigned primary particle starts the next
agglomerate, until every primary particle is assigned. In graph terms, the agglomerates are the connected
components of the graph whose nodes are the primary particles and whose edges are the connections.

An **agglomerate** is a group of two or more connected primary particles. A primary particle connected to no other
is a **single primary particle**. Agglomerates and single primary particles together are the **aerosol
particles**.

## Parameters of the particles

(method-size)=
### Size

The diameter $d_{pp}$ of a primary particle (`D` in `res.particles`) is the diameter of its circle. The number of primary
particles $n_{pp,i}$ of the aerosol particle $i$ (`member_count`) is counted directly: 1 for a single primary particle, at least 2
for an agglomerate. No power-law relation between $n_{pp,i}$ and the size of the agglomerate is assumed: $n_{pp,i}$
is counted from the circles. The size of an aerosol particle is its volume-equivalent
diameter $d_{VA,i}$ (`D` in `res.agglomerates`), the diameter of a sphere with the total volume $V_i$ (`volume`)
of its primary particles:

$$d_{VA,i} = \left(\frac{6 V_i}{\pi}\right)^{1/3} = \left( \sum_{k=1}^{n_{pp,i}} d_{pp,k}^{3} \right)^{1/3}.$$

For a single primary particle, $d_{VA,i} = d_{pp}$.

(method-hidden)=
### Hidden primary particles

A microscope image shows one side of each particle; primary particles on the far side of a
larger one are not seen, so the number and volume of the primary particles of an agglomerate are underestimated. A
primary particle whose circle lies entirely inside the circle of a larger one is called enclosed (`enclosed`): it lies on the
visible side of the larger one. If the particles deposit without a preferred direction, the far side carries,
statistically, the same primary particles as the visible side. The with-hidden values therefore count each
enclosed primary particle twice, the second time for its unseen counterpart:

$$n_{pp,i}^\text{hidden} = n_{pp,i} + n_{\text{enclosed},i}, \qquad
V_i^\text{hidden} = V_i + \sum_{k \in \text{enclosed}} V_{pp,k} ,$$

with $d_{VA,i}^\text{hidden}$ calculated from $V_i^\text{hidden}$ as $d_{VA,i}$ is from $V_i$
(`member_count_with_hidden`, `volume_with_hidden`, `D_with_hidden`). The second count
stands for a different particle, which the image cannot show; it is an estimate, not a double count. The summary
statistics use the visible primary particles only.

(method-degree)=
### Degree of agglomeration

For a group of images, agglpy counts the primary particles $N_\text{primary}$, the
single primary particles $N_\text{pp1}$, the primary particles in agglomerates
$N_\text{ppA} = N_\text{primary} - N_\text{pp1}$, the agglomerates $N_\text{aggl}$ and the aerosol particles
$N_\text{aerosol} = N_\text{aggl} + N_\text{pp1}$. The counts (`N_primary`, `N_pp1`, `N_ppA`, `N_aggl`, `N_aerosol`) are summed over all images of the group. Four
measures describe the degree of agglomeration:

- The mean number of primary particles per agglomerate, $N_\text{ppA} / N_\text{aggl}$ (`n_ppA`), the mean of
  $n_{pp,i}$ over the agglomerates, describes the agglomerates alone.
- The mean number of primary particles per aerosol particle, $N_\text{primary} / N_\text{aerosol}$ (`n_ppP`), the
  mean of $n_{pp,i}$ over all aerosol particles, is 1 when no primary particles are connected, and grows both when more primary particles are bound in
  agglomerates and when the agglomerates hold more primary particles.
- The agglomerated fraction $F = N_\text{ppA} / N_\text{primary}$ (`agglomerated_fraction`) is the share of the
  primary particles bound in agglomerates: 0 when all are single, 1 when all are in agglomerates, whatever the size
  of the agglomerates (all in pairs, or all in one).
- The merge ratio $M = (N_\text{primary} - N_\text{aerosol}) / (N_\text{primary} - 1)$ (`merge_ratio`) is the share of the possible merges that happened. Each merge of two
  aerosol particles, single or agglomerated, lowers the number of aerosol particles by one, so
  $N_\text{primary} - N_\text{aerosol}$ is the number of merges that joined the primary particles into the aerosol
  particles, and $N_\text{primary} - 1$ is the number needed to join all of them into one agglomerate. $M$ rises
  from 0, when all primary particles are single, to 1, when they form one agglomerate; when all agglomerates are
  pairs, $M \approx 0.5$.

The other summary statistics are defined on {doc}`Summary statistics </reference/summary-statistics>`.

```{seealso}
- {doc}`Result tables </reference/result-tables>`: every value agglpy
  reports for the images, primary particles, agglomerates and contacts,
  with its unit.
- {doc}`Agglomerate structure </user-guide/explanation/agglomerate-structure>`:
  how agglpy describes what an agglomerate is built of, from its contacts.
```

(method-citing)=
## Citing agglpy

If you use agglpy in published work, please cite the article that describes the method:

> Marchewicz, A., 2026. Automated image analysis for detection and quantitative characterization of aerosol
> particle agglomerates. Powder Technology 469, 121908. <https://doi.org/10.1016/j.powtec.2025.121908>

The article used agglpy 0.4, whose interface was entirely different and is not documented here; the method it
describes is the one on this page.

## References

- Canny, J., 1986. A computational approach to edge detection. IEEE Transactions on Pattern Analysis and Machine
  Intelligence PAMI-8, 679–698. <https://doi.org/10.1109/TPAMI.1986.4767851>
- Kimme, C., Ballard, D., Sklansky, J., 1975. Finding circles by an array of accumulators. Communications of the
  ACM 18, 120–122. <https://doi.org/10.1145/360666.360677>
- Marchewicz, A., 2026. Automated image analysis for detection and quantitative characterization of aerosol
  particle agglomerates. Powder Technology 469, 121908. <https://doi.org/10.1016/j.powtec.2025.121908>
- Sternberg, S.R., 1983. Biomedical image processing. Computer 16, 22–34. <https://doi.org/10.1109/MC.1983.1654163>
- Yuen, H.K., Princen, J., Illingworth, J., Kittler, J., 1990. Comparative study of Hough transform methods for
  circle finding. Image and Vision Computing 8, 71–77. <https://doi.org/10.1016/0262-8856(90)90059-E>
- Zuiderveld, K., 1994. Contrast limited adaptive histogram equalization, in: Graphics Gems IV. Academic Press,
  474–485. <https://doi.org/10.1016/B978-0-12-336156-1.50061-6>
