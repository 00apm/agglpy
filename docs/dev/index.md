# Contributor's guide

agglpy is developed on [GitHub](https://github.com/00apm/agglpy). This
page shows how to set up a development copy of agglpy and check a change
before you propose it.

## Report a problem or ask a question

Open an [issue](https://github.com/00apm/agglpy/issues). For a bug, give
the agglpy version (`pip show agglpy` shows it), what you ran and what
happened. Before larger work, open an issue first, so we can agree on
the change before you write it.

## Set up a development copy

Fork agglpy on GitHub and clone your fork. Development happens on the
branch `develop`:

```
git clone https://github.com/<your-account>/agglpy.git
cd agglpy
git switch develop
```

Install agglpy in editable mode with the development tools (tests,
type checks, linters, docs), in an environment with Python 3.11 or
newer:

::::{tab-set}

:::{tab-item} pip
```
pip install -e ".[dev]"
```
:::

:::{tab-item} conda
```
conda env create
conda activate agglpy
pip install -e . --no-deps
```

`conda env create` reads `environment.yml`, which installs every
dependency from conda-forge. `--no-deps` keeps pip from installing them
again: conda-forge's OpenCV is not the pip package `opencv-python`, so
pip would add a second OpenCV.
:::

::::

## Run the checks

CI runs these checks on every pull request; run them before you push:

```
pytest                                   # the tests
ruff check src tests examples            # lint
ruff format src tests examples           # formatting
mypy src/agglpy                          # types
lint-imports                             # which modules may import which
python -m sphinx -W --keep-going -b html docs docs/_build/html   # the docs
```

`pytest -m "not slow"` skips the tests on real images, for a quicker
run while you work. The docs build runs the code on every page and
needs a network connection.

## Propose a change

1. Create a branch from `develop`, named after the change:
   `fix/<topic>`, `feat/<topic>` or `docs/<topic>`.
2. Commit with [Conventional Commits](https://www.conventionalcommits.org)
   messages, e.g. `fix(io): read TIFF files without a resolution tag`.
   A fix comes with a test that fails without it.
3. Push the branch to your fork and open a pull request into `develop`.
   CI checks it on Windows, Linux and macOS.
