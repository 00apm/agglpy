# Installation

agglpy is a Python library: you use it from Python code, most comfortably in
a Jupyter notebook (JupyterLab, Jupyter Notebook or VS Code). It needs
Python 3.11 or newer. Install it with pip or, in a conda environment, with
conda:

:::::{tab-set}
:sync-group: installer

::::{tab-item} pip
:sync: pip

```shell
pip install agglpy
```

Until version 1.0 a new minor version may change the API. To keep your code
working, pin the minor version you use:

```shell
pip install "agglpy>=0.5,<0.6"
```
::::

::::{tab-item} conda
:sync: conda

```shell
conda install -c conda-forge agglpy
```

Until version 1.0 a new minor version may change the API. To keep your code
working, pin the minor version you use:

```shell
conda install -c conda-forge "agglpy=0.5"
```

:::{warning}
In a conda environment, install agglpy with conda, not with pip. pip would
put a second OpenCV over conda's (both use the same folder), which can break
OpenCV for everything in that environment.
:::
::::
:::::

::::::{dropdown} Not using Jupyter yet?

Install JupyterLab in the same environment:

:::::{tab-set}
:sync-group: installer

::::{tab-item} pip
:sync: pip

```shell
pip install jupyterlab
```
::::

::::{tab-item} conda
:sync: conda

```shell
conda install -c conda-forge jupyterlab
```
::::
:::::

Then start it with `jupyter lab`; it opens in your web browser. VS Code
with its Jupyter extension works too. Jupyter's
[installation guide](https://jupyter.org/install) covers the other ways to
install it.
::::::

Next, the {doc}`Quickstart </getting-started/quickstart>` shows how to
start working with agglpy: it takes one example SEM image through a complete
analysis.
