# Analysis recipes

A recipe takes your analysis a step beyond agglpy's own methods. It
starts from the tables that `analyze()` returns and works on them with
pandas, NumPy or matplotlib, in a few functions you can copy into your
own analysis and change to fit it.

Every recipe is a Python script that runs as it is, and it is tested
with every change to agglpy. The scripts are in the folder
[`examples/`](https://github.com/00apm/agglpy/tree/develop/examples) of
agglpy's repository; this section shows them with their output.

- {doc}`Plotting a particle size distribution <plot_distribution>`: how
  to produce matplotlib plots from `res.distribution()` tables showing
  particle size spectra.
- {doc}`Averages and ratios of agglomerate structure
  <agglomerate_structure>`: from the tables of `res.with_structure()`,
  per agglomerate: the mean and median depth and length of its branches
  and dangling ends, the share of its volume beyond a given depth, its
  longest chain and longest branch in diameters of its largest member,
  and how much of the circle around it the agglomerate fills.

```{toctree}
:hidden:

plot_distribution
agglomerate_structure
```
