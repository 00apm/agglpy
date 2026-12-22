<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://agglpy.readthedocs.io/en/latest/_static/agglpy-logo-dark.svg">
    <img alt="agglpy" src="https://agglpy.readthedocs.io/en/latest/_static/agglpy-logo-light.svg" width="420">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/00apm/agglpy/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/00apm/agglpy/actions/workflows/ci.yml/badge.svg?branch=develop"></a>
  <a href="https://agglpy.readthedocs.io/en/latest/"><img alt="Documentation" src="https://readthedocs.org/projects/agglpy/badge/?version=latest"></a>
  <img alt="Python 3.11–3.14" src="https://img.shields.io/badge/python-3.11%E2%80%933.14-blue">
  <a href="https://github.com/00apm/agglpy/blob/develop/LICENSE"><img alt="Licence: BSD-3-Clause" src="https://img.shields.io/badge/licence-BSD--3--Clause-blue"></a>
</p>

<p align="center">
  <a href="https://agglpy.readthedocs.io/en/latest/">Documentation</a> ·
  <a href="https://agglpy.readthedocs.io/en/latest/getting-started/quickstart.html">Quickstart</a> ·
  <a href="https://agglpy.readthedocs.io/en/latest/getting-started/installation.html">Installation</a> ·
  <a href="https://github.com/00apm/agglpy">Source</a>
</p>

<p align="center">
  <strong>Examine particle and agglomerate morphology on microscope images.</strong>
</p>

agglpy detects spherical primary particles on SEM and TEM images, identifies the connections between them, groups
them into agglomerates and determines particle and agglomerate sizes, agglomerate structure and size
distributions.

<p align="center">
  <a href="https://agglpy.readthedocs.io/en/latest/user-guide/how-to/results/drawing.html"><img alt="Agglomerates on an SEM image, coloured by their number of primary particles" src="https://agglpy.readthedocs.io/en/latest/_images/drawing.png" width="520"></a>
</p>

## Installation

agglpy needs Python 3.11 or newer:

```shell
pip install agglpy
```

With conda, and how to pin the version: [Installation](https://agglpy.readthedocs.io/en/latest/getting-started/installation.html).

## A first run

The [Quickstart](https://agglpy.readthedocs.io/en/latest/getting-started/quickstart.html) in brief, on its SEM
image: detect the primary particles, find the agglomerates, draw them and export the results.

```python
from agglpy import Collection

col = Collection.create("my-collection", "sem-image.tif")
ranges = [
    dict(d_min=3, d_max=68, canny_threshold=120, accumulator_threshold=15),
    dict(d_min=68, d_max=116, canny_threshold=160, accumulator_threshold=16),
    dict(d_min=116, d_max=300, canny_threshold=180, accumulator_threshold=23),
]
col.set_params(preprocess={"median_blur": 5}, hct={"ranges": ranges})
col.detect()
res = col.analyze()
res.draw(color_by="member_count")
res.export()
```

The Quickstart also corrects the detection by hand and measures the agglomerates.

## Documentation

The full documentation is at **[agglpy.readthedocs.io](https://agglpy.readthedocs.io/en/latest/)**:

- [Getting started](https://agglpy.readthedocs.io/en/latest/getting-started/index.html): what agglpy is,
  installation, a first run.
- [User guide](https://agglpy.readthedocs.io/en/latest/user-guide/index.html): how-to guides and explanations.
- [Reference](https://agglpy.readthedocs.io/en/latest/reference/index.html): settings, result tables, statistics,
  every public class and function.
- [Contributor's guide](https://agglpy.readthedocs.io/en/latest/dev/index.html): development setup and the tools
  agglpy is built on.

Questions and bugs: [issues](https://github.com/00apm/agglpy/issues).

## Citing

If you use agglpy in published work, please cite the article that describes the method:

> Marchewicz, A., 2026. Automated image analysis for detection and quantitative characterization of aerosol
> particle agglomerates. Powder Technology 469, 121908. https://doi.org/10.1016/j.powtec.2025.121908

## Licence

BSD 3-Clause, see [LICENSE](https://github.com/00apm/agglpy/blob/develop/LICENSE).
