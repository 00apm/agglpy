---
html_theme.sidebar_secondary.remove: true
---

# agglpy

**Examine particle and agglomerate morphology on microscope images.**

agglpy detects spherical primary particles on SEM and TEM images,
identifies the connections between them, groups them into agglomerates
and determines particle and agglomerate sizes, agglomerate structure and
size distributions.

{doc}`Installing </getting-started/installation>` with pip:

```
pip install agglpy
```

::::{grid} 1 2 2 4
:gutter: 3

:::{grid-item-card} Getting started
:link: getting-started/index
:link-type: doc
What agglpy is, installation, a first run.
:::

:::{grid-item-card} User guide
:link: user-guide/index
:link-type: doc
How-to guides and explanations.
:::

:::{grid-item-card} Reference
:link: reference/index
:link-type: doc
Settings, result tables, statistics, every public class and function.
:::

:::{grid-item-card} Contributor's guide
:link: dev/index
:link-type: doc
Development setup and the tools agglpy is built on.
:::
::::

::::{grid} 1 1 3 3
:gutter: 3
:class-container: agg-pictures

:::{grid-item-card} Drawings
:img-top: _generated/landing/drawing.png
:img-alt: Agglomerates on an SEM image, coloured by their number of primary particles
:link: user-guide/how-to/results/drawing
:link-type: doc
Agglomerates over the image, coloured by any value.
:::

:::{grid-item-card} Gallery
:img-top: _generated/landing/gallery.png
:img-alt: Six agglomerates side by side on one scale, coloured by their number of primary particles
:link: user-guide/how-to/results/gallery
:link-type: doc
Chosen agglomerates side by side, on one scale.
:::

:::{grid-item-card} Size distributions
:img-top: _generated/landing/distribution.png
:img-alt: Number size distributions of the primary particles of two samples
:link: user-guide/how-to/results/size-distributions
:link-type: doc
Of the primary particles and the agglomerates.
:::
::::

```{toctree}
:hidden:

getting-started/index
user-guide/index
reference/index
dev/index
release-notes
```
