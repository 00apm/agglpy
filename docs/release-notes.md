# Release notes

## 0.5.0 (unreleased)

The first release of the redesigned agglpy, not compatible with versions up to 0.4.0. You work on a collection:
a folder with your images, a sheet that describes them and an `agglpy.yml` file with the detection settings.
Until version 1.0 the API may change between minor versions, so pin the minor version you use:
`"agglpy>=0.5,<0.6"`.

### Highlights

1. A collection keeps everything in its files: the image sheet, the settings and the particle files with a record
   of how each was made. {doc}`Creating a collection </user-guide/how-to/creating-a-collection>`,
   {doc}`agglpy.yml </reference/agglpy-yml>`.
2. Detection with settings tuned on a preview: `img.preview()`, `col.detect()`.
   {doc}`Detecting particles </user-guide/how-to/detecting>`.
3. Correction by hand in Fiji: macros to load and save the circles, `col.import_particles()` to bring them back.
   {doc}`Correcting the particles </user-guide/how-to/correcting>`.
4. Analysis: `col.analyze()` returns the particle, agglomerate, image and contact tables in SI units.
   {doc}`Result tables </reference/result-tables>`.
5. Statistics over any set of images: `res.summary()`, `res.distribution()`, `agglpy.metric_names()`.
   {doc}`Summarising results </user-guide/how-to/results/summarising>`,
   {doc}`Size distributions </user-guide/how-to/results/size-distributions>`.
6. The structure of each agglomerate (cores, links, loops, dangling ends, the longest chain):
   `res.with_structure()`.
   {doc}`Agglomerate structure </user-guide/explanation/agglomerate-structure>`.
7. Pictures and files: `res.draw()` colours the agglomerates by a property, `res.gallery()` sets chosen
   agglomerates side by side, `res.export()` writes the tables to Excel and CSV.
   {doc}`Drawing the agglomerates </user-guide/how-to/results/drawing>`,
   {doc}`Gallery of agglomerates </user-guide/how-to/results/gallery>`,
   {doc}`Exporting results </user-guide/how-to/results/exporting>`.
8. `agglpy.core` measures circle tables from any source, without a collection.
   {doc}`API reference </reference/api/index>`.

agglpy 0.5 runs on Python 3.11 or newer (tested on 3.11 to 3.14) on Windows, Linux and macOS, with NumPy 1 or 2
and pandas 2 or 3.
