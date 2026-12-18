# What is agglpy

agglpy is a Python library for microscope images (SEM, TEM) of particles
built of spherical primary particles. It finds the primary particles on
each image as circles, groups the connected primary particles into
agglomerates and calculates quantities that describe them.

It was written for studies of aerosol particle agglomerates and works on
any image of near-spherical primary particles.

## Results

- **Tables** of the primary particles and the agglomerates with their
  sizes, in SI units, as pandas DataFrames
  ({doc}`Result tables </reference/result-tables>`).
- **Summary statistics** per sample or any other group of images:
  counts, the degree of agglomeration, sizes and how densely the
  particles cover the image
  ({doc}`Summarising results </user-guide/how-to/results/summarising>`).
- **Size distributions** of the primary particles and of the agglomerates
  ({doc}`Size distributions </user-guide/how-to/results/size-distributions>`).
- **The structure of each agglomerate**: the agglomerate divided into
  segments that characterize its structure
  ({doc}`Agglomerate structure </user-guide/explanation/agglomerate-structure>`).
- **Drawings** of the agglomerates over the image, coloured by any value,
  and a **gallery** of chosen agglomerates side by side
  ({doc}`Drawing the agglomerates </user-guide/how-to/results/drawing>`,
  {doc}`Gallery of agglomerates </user-guide/how-to/results/gallery>`).
- **Export** to Excel and CSV, with a record of how the results were
  calculated
  ({doc}`Exporting results </user-guide/how-to/results/exporting>`).

## Working with agglpy

To start, you need only your images. agglpy turns the folder that holds
them into a collection and adds settings files, which you can change from
Python or by hand in a spreadsheet or text editor. agglpy saves its work
there too: the detected circles, your corrections and, when you export
them, the results.

agglpy reads the state of the work from these files at every step, so
you can close Python, open the collection again later and go on, rerun
or check the analysis.

The {doc}`Quickstart </getting-started/quickstart>` takes one SEM image
through a complete analysis. The {doc}`User guide </user-guide/index>`
has a guide for each step of the work.

## Method and citing

{doc}`Method </user-guide/explanation/method>` describes how agglpy
detects the primary particles, finds the agglomerates and calculates the
values it reports. It also gives the {ref}`article to cite <method-citing>`
when you publish results obtained with agglpy.
