"""The three pictures of the landing page.

Each is made with the calls of the page its card links to: the
Quickstart's drawing after its correction, a gallery of six
agglomerates of the how-to collection and the number size distributions
of its two samples (the *Size distributions* figure). The docs build
writes them (``write``), each only when its bytes changed.
"""

import io
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import make_my_analysis
import matplotlib
import pandas as pd
from matplotlib.figure import Figure

from agglpy import Collection, Results, size_classes
from agglpy.errors import OmittedImagesWarning

_DOCS = Path(__file__).resolve().parents[1]
TARGET = _DOCS / "_generated/landing"
QUICKSTART = _DOCS / "_data/quickstart"
# the gallery's agglomerates (image, agglomerate_id), in tile order:
# none at the image edge, all from the hand-corrected image
GALLERY = [
    ("sample-B_01", 22),
    ("sample-B_01", 39),
    ("sample-B_01", 21),
    ("sample-B_01", 116),
    ("sample-B_01", 11),
    ("sample-B_01", 75),
]


def write(target: Path = TARGET) -> None:
    """Write drawing.png, gallery.png and distribution.png."""
    cwd = os.getcwd()
    work = tempfile.mkdtemp()
    try:
        os.chdir(work)
        pictures = {
            "drawing.png": _png(_drawing(), dpi=72),
            "gallery.png": _png(_gallery(), dpi=200),
            "distribution.png": _png(_distribution(), dpi=150),
        }
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)
    for name, content in pictures.items():
        make_my_analysis._write_if_changed(target / name, content)


def corrected_results() -> Results:
    """Unpack the how-to collection; analyse its corrected images."""
    make_my_analysis.open_download()
    with warnings.catch_warnings():
        # the images without a correction are left out, as asked
        warnings.simplefilter("ignore", OmittedImagesWarning)
        return Collection("my-analysis").analyze(
            particle_set="corrected", progress=False
        )


def gallery_rows(res: Results) -> pd.DataFrame:
    """Return the agglomerates of GALLERY, in that order."""
    keys = pd.MultiIndex.from_tuples(GALLERY)
    rows = res.agglomerates.set_index(["image", "agglomerate_id"])
    return rows.loc[keys].reset_index()


def _drawing() -> Figure:
    # the Quickstart's image with its corrected particles, no detection
    for path in sorted(QUICKSTART.iterdir()):
        shutil.copy(path, path.name)
    col = Collection.create("quickstart", "sem-image.tif")
    col.import_particles("sem-image", "sem-image_corrected.csv")
    res = col.analyze(progress=False)
    return res.draw(color_by="member_count")["sem-image"]


def _gallery() -> Figure:
    res = corrected_results()
    return res.gallery(gallery_rows(res), ncols=3)


def _distribution() -> Figure:
    # the figure of "Size distributions", at the card's aspect
    res = Collection("my-analysis").analyze(progress=False)
    edges = size_classes(0.1e-6, 100e-6, step=10**0.25, scale="log")
    d = res.distribution("particles", "D", edges, by="sample")
    # text 12 pt: read at card size
    with matplotlib.rc_context({"font.size": 12}):
        return _distribution_figure(d)


def _distribution_figure(d: pd.DataFrame) -> Figure:
    fig = Figure(figsize=(4.6, 4.2), layout="constrained")
    ax = fig.subplots()
    cumulative = ax.twinx()
    for i, (sample, rows) in enumerate(d.groupby("sample")):
        left, right = rows["left"] * 1e6, rows["right"] * 1e6  # m → µm
        ax.bar(
            left,
            rows["fraction"],
            width=right - left,
            align="edge",
            color=f"C{i}",
            alpha=0.4,
            edgecolor=f"C{i}",
            label=sample,
        )
        cumulative.plot(
            [left.iloc[0], *right], [0, *rows["cumulative"]], color=f"C{i}"
        )
    ax.set_xscale("log")
    ax.set_xlabel("D (µm)")
    ax.set_ylabel("number fraction")
    cumulative.set_ylabel("cumulative number fraction")
    cumulative.set_ylim(0, 1.05)
    # one row above the plot: inside, it would cover bars and curves
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    return fig


def _png(fig: Figure, dpi: int) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    return buffer.getvalue()
