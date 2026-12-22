# Acknowledgements

agglpy is built on the tools below, each listed with what it does for
agglpy and its licence. Thanks to their authors and maintainers.

## Image analysis and data

Installed with agglpy, each under its own licence.

| Tool | What it does for agglpy | Licence |
|---|---|---|
| [OpenCV](https://opencv.org) (`opencv-python`) | detects the circles (Hough Circle Transform); median filter, CLAHE; reads the images | Apache-2.0 |
| [scikit-image](https://scikit-image.org) | rolling-ball background subtraction | BSD-3-Clause |
| [SciPy](https://scipy.org) | finds the contacts (KD-tree), groups the agglomerates (connected components), path lengths in the agglomerate structure | BSD-3-Clause |
| [NumPy](https://numpy.org) | arrays | BSD-3-Clause |
| [pandas](https://pandas.pydata.org) | every table | BSD-3-Clause |
| [tifffile](https://github.com/cgohlke/tifffile) | the pixel size from TIFF tags | BSD-3-Clause |
| [matplotlib](https://matplotlib.org) | drawings, galleries and previews | Matplotlib licence (PSF-based) |
| [openpyxl](https://openpyxl.readthedocs.io) | the sheet `images.xlsx` and `results.xlsx` | MIT |
| [ruamel.yaml](https://pypi.org/project/ruamel.yaml/) | `agglpy.yml`, with your comments kept | MIT |
| [tqdm](https://tqdm.github.io) | progress bars | MPL-2.0 and MIT |

With `agglpy[notebook]`:

| Tool | What it does for agglpy | Licence |
|---|---|---|
| [ipykernel](https://github.com/ipython/ipykernel) | runs agglpy in Jupyter notebooks | BSD-3-Clause |
| [ipympl](https://matplotlib.org/ipympl/) | zoomable figures (`%matplotlib widget`) | BSD-3-Clause |
| [ipywidgets](https://ipywidgets.readthedocs.io) | the widgets ipympl draws on | BSD-3-Clause |
| [anywidget](https://anywidget.dev) | fits the figures to the notebook cell's width | MIT |

## Correcting by hand

| Tool | What it does for agglpy | Licence |
|---|---|---|
| [Fiji](https://imagej.net/software/fiji/) (ImageJ) | correcting the circles by hand, with agglpy's macros | GPL (components vary) |

## Development

The tools the repository and its checks run on.

| Tool | What it does for agglpy | Licence |
|---|---|---|
| [Python](https://www.python.org) | the language | PSF-2.0 |
| [setuptools](https://setuptools.pypa.io) | builds the package | MIT |
| [Git](https://git-scm.com) | version control | GPL-2.0 |
| [GitHub](https://github.com), GitHub Actions | the repository and issues; the checks of every change on Windows, Linux and macOS | service |
| [pytest](https://pytest.org), [pytest-regressions](https://github.com/ESSS/pytest-regressions) | the tests; the expected results of the golden tests | MIT |
| [ruff](https://docs.astral.sh/ruff/) | lint and formatting | MIT |
| [mypy](https://mypy-lang.org) | type checks | MIT |
| [import-linter](https://import-linter.readthedocs.io) | checks which modules may import which | BSD-2-Clause |
| [numpydoc](https://numpydoc.readthedocs.io) | checks the docstrings; renders them in the API reference | BSD-3-Clause |

## Documentation

| Tool | What it does for agglpy | Licence |
|---|---|---|
| [Sphinx](https://www.sphinx-doc.org), with the [PyData Sphinx Theme](https://pydata-sphinx-theme.readthedocs.io) | builds this site | BSD-2-Clause, BSD-3-Clause |
| [MyST](https://mystmd.org) | pages in Markdown; runs the code on the pages | MIT, BSD-3-Clause |
| [jupytext](https://jupytext.readthedocs.io) | shows the recipes as notebooks | MIT |
| [IBM Plex](https://github.com/IBM/plex) Sans and Mono | the typefaces of this site | OFL-1.1 |
| [Read the Docs](https://about.readthedocs.com) | hosts this site | service |

## AI tools

| Tool | What it does for agglpy | Licence |
|---|---|---|
| [Claude Code](https://www.anthropic.com/claude-code) | AI coding assistant: drafts parts of the code, tests and documentation | proprietary |

Claude Code drafts parts of agglpy from the author's specifications. The
author reviews and corrects every draft and delivers the final state of
the library; the design and the method are the author's.
