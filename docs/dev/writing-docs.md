# Writing docs

The docs are MyST Markdown pages in `docs/`, built with Sphinx. This page lists how they are written; the
{doc}`Quickstart </getting-started/quickstart>` is the example to follow.

## Each page has one job

Every page is one of four kinds, and its place on the site says which:

- **Tutorial** (Getting started): the reader learns by doing, on a given example. No background, no options.
- **How-to guide** (User guide): one task of the work, start to end, on a real case, with the options a reader
  needs for that task.
- **Explanation** (User guide): why agglpy works as it does; background and reasons live here.
- **Reference**: the API (generated from the docstrings) and the pages of agglpy's files and labels (`agglpy.yml`,
  collection status).

Before writing, name the page's purpose, and test every sentence, code line and picture against it. What does not
serve it goes, however true; if it serves another page, link to that page instead. A page that starts mixing kinds
is split.

## Words

- **Short, clear, informative.** No filler ("In this section we will…"), no praise. A sentence that tells the
  reader nothing new goes.
- **Write for a fresh user**, who knows only "I have SEM images of my particles". Plain words, physically correct;
  simplify where it explains better.
- **Say what a thing is**, not the shorthand of the code or of our talk: "the corrected circles", "statistics over
  a set of images".
- **Names from the reader's world**: `sem-image.tif`, not a sample code from a measurement series.
- **Terms**: *primary particle* where precision matters (detection finds primary particles); *agglomerate* for the
  groups.
- **The name is "agglpy"**, in lower case, even at the start of a sentence.
- **Say what agglpy is good for.** A limit is stated once, where the reader needs it, as a fact ("for spherical
  primary particles"); no lists of what agglpy does not do.
- **The most important thing first.** For example, a collection is first of all its images, then the sheet, the
  settings, agglpy's own files.
- **Introduce complexity gradually.** At first the reader knows little or nothing: bring in one concept at a time,
  each where the reader needs it, and a complex topic only when it is due. What does not serve the page's purpose
  is linked or left out.

## Page form

- **Title**: the reader's task ("Creating a collection from your images", not "Adding images to a collection").
- **Start**: a short introduction, what the page does in a sentence or two, and the steps.
- **Order**: what the reader expects next. The Quickstart shows the uncorrected drawing, then the correction, then
  the corrected drawing at once, then what else can be done.
- **End of a tutorial**: what to do with your own images, as links.
- **Callouts**: `{seealso}` for pointers to pages with more. Background in a `{dropdown}` only on pages whose
  purpose includes it, never in a tutorial.

## Code and results

- **Results come from the page's own code**, run at every build; output is never pasted. A page that runs code
  starts with:

  ```yaml
  ---
  file_format: mystnb
  kernelspec:
    name: python3
    display_name: Python 3
  ---
  ```

  and puts its code in `{code-cell}` blocks.
- **Show only what the step needs.** No arguments that serve the build (`docs/conf.py` turns the progress bars
  off), no options that would need an explanation. One value where one makes the point, with a link to the rest:
  `res.summary(metrics=["particle_D50"])`.
- **Say what each call produces** and what it is for next: "`detect()` saves the circles … one row per circle,
  with the columns `id`, `x`, `y` and `r`. A correction by hand starts from this file."
- **Units**: the tables are in SI units; a page converts the columns it shows to µm, µm², with a code comment:

  ```python
  a["D_um"] = a["D"] * 1e6  # the tables are in SI units: m → µm
  ```
- **Describe a picture only by what it shows**, in claims that stay true: "a missing particle can split an
  agglomerate in two".
- **Check what the text claims.** When the text describes a result, a hidden cell asserts it, so the build fails
  when the result changes:

  ````md
  ```{code-cell} python
  :tags: [remove-cell]

  # The text below describes this picture.
  assert len(res.particles) == 200
  ```
  ````
- **Data and pictures** come from public images only. A picture the page does not draw with its own code is made
  by a script next to it (`make_*.py`, never built as a page).

## Links

- Another page: ``{doc}`Detecting particles </user-guide/how-to/detecting>` ``.
- From a docstring: ``:doc:`/user-guide/how-to/results/index` `` (`tests/test_doc_links.py` checks that the page
  exists).

## Build

```
python -m sphinx -W --keep-going -b html docs docs/_build/html
sphinx-autobuild docs docs/_build/html     # rebuilds on save, reloads the browser
```

The build runs every page's code and treats warnings as errors, as CI and Read the Docs do. After renaming or
moving a page, build once from scratch (`-E`).
