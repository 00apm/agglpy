# Agglomerate structure

Two agglomerates with the same number of primary particles can be built
differently: one a compact group, the other a chain that branches out.
`res.with_structure()` describes how each agglomerate is built. It
follows the contacts between the primary particles of the agglomerate:
two primary particles are in contact when their circles touch, overlap
or one lies inside the other
({ref}`the contacts table <result-tables-contacts>`). From the contacts,
`with_structure()` finds the dense parts of each agglomerate, the chains
between them and the longest chain.

`res.with_structure()` returns new results with the structure columns
added to `particles` and `agglomerates`; `res` stays as it is. Drawing
the primary particles coloured by the column `segment_type` shows the
parts of each agglomerate on the image:

```python
s = res.with_structure()
s.draw("sample-B_01", what="particles", color_by="segment_type")
```

## The parts of an agglomerate

`segment_type` labels each primary particle with the part of the
agglomerate it belongs to:

- `core`: a dense part, a group of at least seven primary particles
  joined by triangles of contacts (three primary particles, each in
  contact with the other two);
- `link`: a chain of primary particles that joins two or more cores;
- `loop`: a chain of primary particles attached to one core at two or
  more places;
- `dangling end`: a group of primary particles that hangs on the rest of
  the agglomerate by a single contact and holds no core primary
  particle.

```{figure} agglomerate-structure/segments.png
:alt: Six drawn agglomerates, their primary particles filled by segment type and their contacts drawn as lines: a thread on a core, a link between two cores, a loop on a core, a dangling end on a link, a small core, and a large primary particle covered by small ones.

The parts of six drawn agglomerates. Each primary particle is filled
with the colour of its segment type; each contact is drawn as a line
between the two centres.
```

An agglomerate without a core has a `small core` in its place: its part
with loops, a ring or a group of triangles smaller than a core; what
hangs on the small core by a single contact is a dangling end. Every
primary particle of an agglomerate without any loop, a chain or a pair,
is labelled `no core`, and so is every single primary particle.

## Choosing the size of a core

A core needs at least `min_core_members` primary particles, 7 unless you
set another number:

```python
s = res.with_structure(min_core_members=8)
```

The number is your choice of how to read the images, not a measurement.
Because it is a threshold, one step can relabel a whole part of an
agglomerate: the same group of seven primary particles is a core at 7
and a small core at 8.

```{figure} agglomerate-structure/cliff.png
:alt: The same agglomerate drawn twice: with min_core_members 7 its group of seven primary particles is a core, with 8 a small core; the chain of three is a dangling end in both.

One agglomerate with `min_core_members=7` (left) and
`min_core_members=8` (right).
```

Check the number on your images by drawing the primary particles
coloured by `segment_type`, and use the same number for all results you
compare. The export record notes it.

## The longest chain

`res.agglomerates` of the new results holds the longest chain of each
agglomerate in two columns:

- `longest_chain`: the number of contacts along the longest chain. For
  each pair of primary particles of the agglomerate, the chain between
  them is the path with the fewest contacts; `longest_chain` is the
  largest of these numbers.
- `longest_chain_length`: the length of the longest chain, the sum of
  the diameters of the primary particles along it, in m: the length the
  chain would have if stretched straight. For each pair, the chain is
  the path with the smallest such sum; `longest_chain_length` is the
  largest of these sums.

The longest chain by contacts and the longest chain by length can run
between different primary particles. A single primary particle has a
`longest_chain` of 0 and a `longest_chain_length` equal to its
diameter.

## Limits of a 2D image

An SEM image shows an agglomerate from one side: the 3D agglomerate
projected on a plane. agglpy reads the circles of the image, so every
value of `with_structure()` describes the agglomerate as the image shows
it.

The true contacts are those between primary particles that touch in
3D. agglpy sees only the image, so it takes two primary particles whose
circles overlap as possibly in contact: the possible contacts. Two
primary particles that touch in 3D always overlap in the image, so the
possible contacts hold nearly all the true contacts. They also hold
extra ones: primary particles that lie one above the other in 3D
without touching.

The figure shows what the extra contacts change, on a model of an
agglomerate built of spheres. A large primary particle carries smaller
ones: a row deposited on its surface, three single ones, a chain lying
across the field of view and a chain growing upward, along the electron
beam. The agglomerate lies on the substrate, and the electron beam comes
from above, so the image is its top view.

```{figure} agglomerate-structure/in-3d.png
:alt: Three views of one model agglomerate of spheres lying on a substrate: a large sphere with smaller ones on its surface, a horizontal chain and a chain rising toward the electron beam. In the side view and the top view with the true contacts, the rising chain is a dangling end; in the top view with the possible contacts, its circles overlap and it is part of the core.

A model agglomerate in 3D and in its image, all views on one scale.
(a) Side view, the primary particles labelled from the true contacts.
(b) Top view, the image the electron beam gives, labelled from the true
contacts. (c) The same top view labelled from the possible contacts, as
`with_structure()` labels it. The thick line is the longest chain.
```

The chain across the field of view is read as it is, a dangling end.
The chain growing along the electron beam shows in the image as circles
with centres close together. Each of these circles overlaps its
neighbours and the circle of the large primary particle, so the extra
contacts close triangles, and the chain becomes part of the core. The
longest chain drops from 12 contacts in 3D to 7 in the image.

The extra contacts change the values:

- The cores and small cores read larger than in 3D: extra contacts
  add triangles, so more primary particles count as core.
- Chains read as dense parts, never the other way round. A link, a loop
  or a dangling end that points along the electron beam, or lies over
  another part of the agglomerate in the image, can join a core.
- The longest chain and its length are lower bounds: an extra contact
  can only shorten a path. A chain along the electron beam shortens
  them the most.
- The numbers of cores, links and dangling ends can read higher or
  lower than in 3D: one extra contact can join two parts into one or
  close a chain into a loop.

One contact more or less can change the labels of one agglomerate.
Compare totals over many agglomerates, as the summary statistics of the
family `structure` give them: the number of cores, links and dangling
ends, and the share of the primary particles in each part
(`s.summary(metrics="structure")`). The values describe the agglomerates
as the images show them: use them to compare samples, not as the
3D structure.

```{seealso}
- {ref}`Result tables <segment-type-labels>`: every column
  `with_structure()` adds.
- {doc}`Summary statistics </reference/summary-statistics>`: the family
  `structure`.
- The recipe {doc}`Averages and ratios of agglomerate structure
  </user-guide/how-to/recipes/agglomerate_structure>`: averages over
  branches and dangling ends.
```
