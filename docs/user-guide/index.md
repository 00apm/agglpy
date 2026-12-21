# User guide

The how-to guides show how to work with agglpy on your own images, step
by step.

The explanations say how agglpy finds and describes the agglomerates.

## How-to guides

- {doc}`Creating a collection from your images <how-to/creating-a-collection>`:
  from the folder of microscope images to setting up the analysis with
  your own experimental data.
- {doc}`Detecting particles <how-to/detecting>`: `detect()` and its
  settings in `agglpy.yml`, for all images or for specific ones.
- {doc}`Correcting the particles <how-to/correcting>`: correcting the
  detection in Fiji or another program and importing corrected particles.
- {doc}`Analysing results <how-to/results/index>`: `analyze()`, the
  tables, and the guides to summarising, size distributions, selecting,
  drawing and exporting.
- {doc}`Analysis recipes <how-to/recipes/index>`: scripts that take the
  analysis further.

## Explanations

- {doc}`Method <explanation/method>`: how agglpy detects the primary
  particles and groups them into agglomerates, what the measured
  parameters mean, and how to cite agglpy.
- {doc}`Agglomerate structure <explanation/agglomerate-structure>`: what
  `with_structure()` adds.

```{toctree}
:caption: How-to guides
:hidden:

how-to/creating-a-collection
how-to/detecting
how-to/correcting
how-to/results/index
how-to/recipes/index
```

```{toctree}
:caption: Explanations
:hidden:

explanation/method
explanation/agglomerate-structure
```
