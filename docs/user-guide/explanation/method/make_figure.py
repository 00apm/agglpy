"""Draw the figure of the method's steps (method/steps.jpg).

Usage:
    python make_figure.py <collection> <image> <left> <top> <width>
        <out> --font <IBM Plex Sans Regular .ttf>

The panels show one window of the image: ``left``, ``top`` and
``width`` in px of the analysed region, the height following the
region's aspect. The script copies the image's files into a temporary
folder and reads only the copy; the collection is never written.
The docs build does not run it: the collection is not in the repository.
"""

import argparse
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from agglpy import Collection, draw
from agglpy.core import agglomerate_properties, find_agglomerates
from agglpy.errors import DuplicateParticlesWarning
from agglpy.io import read_particles

# The figure as the page shows it: the text column, 42 em of 17 px.
# One point is one px there. The file is saved WIDTH px wide: each
# panel holds at least one file px per image px (window 750 px).
COLUMN = 42 * 17
TEXT = 17
WIDTH = 1800
COLUMNS = 2
GAP = 10
# a white margin, so on a dark page no panel or label meets the edge
MARGIN = 8
LABEL = 1.6 * TEXT

CIRCLES = "#0072B2"
# the docs' red (the Danger box), so the contacts stand out
CONTACTS = "#CF4942"
# Okabe-Ito without black, cycled over the agglomerates
LABEL_COLORS = (
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
)
LABELS = (
    "(a) SEM image | preprocessed",
    "(b) edges (Canny)",
    "(c) circles found by the HCT",
    "(d) circles after correction",
    "(e) connected primary particles",
    "(f) agglomerates",
)


def copy_image(collection, image, folder):
    """Copy the sheet, the params and one image's files to `folder`."""
    for name in ("images.xlsx", "images.csv", "agglpy.yml"):
        if (collection / name).exists():
            shutil.copy2(collection / name, folder / name)
    sheet = Collection(folder).read_sheet()
    file = sheet.loc[sheet["image"] == image, "file"].item()
    (folder / file).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(collection / file, folder / file)
    shutil.copytree(collection / "agglpy" / image, folder / "agglpy" / image)
    return Collection(folder)


def window(left, top, width, shape):
    """Return the window ``(left, top, width, height)`` in region px."""
    height = round(width * shape[0] / shape[1])
    if left + width > shape[1] or top + height > shape[0]:
        raise SystemExit(f"the window leaves the region {shape[::-1]}")
    return left, top, width, height


def axes_grid(fig, win, n):
    """Lay out `n` panels of the window's aspect, labels above."""
    _, _, w, h = win
    cols = COLUMNS
    rows = -(-n // cols)
    panel_w = (COLUMN - 2 * MARGIN - (cols - 1) * GAP) / cols
    panel_h = panel_w * h / w
    total_h = rows * (LABEL + panel_h) + (rows - 1) * GAP + 2 * MARGIN
    fig.set_size_inches(COLUMN / 72, total_h / 72)
    axes = []
    for k in range(n):
        col, row = k % cols, k // cols
        x = MARGIN + col * (panel_w + GAP)
        y = total_h - MARGIN - (row + 1) * (LABEL + panel_h) - row * GAP
        ax = fig.add_axes(
            (x / COLUMN, y / total_h, panel_w / COLUMN, panel_h / total_h)
        )
        ax.set_xlim(win[0] - 0.5, win[0] + w - 0.5)
        ax.set_ylim(win[1] + h - 0.5, win[1] - 0.5)
        ax.set_axis_off()
        axes.append(ax)
    return axes


def lines(ax, particles, contacts):
    """Each contact as a line between the two centres."""
    xy = particles.set_index("id")[["x", "y"]]
    a = xy.loc[contacts["id_a"]].to_numpy()
    b = xy.loc[contacts["id_b"]].to_numpy()
    for (x0, y0), (x1, y1) in zip(a, b, strict=True):
        ax.plot([x0, x1], [y0, y1], color=CONTACTS, lw=0.6)


def outlines(ax, particles, color, linewidth):
    """Every circle outlined in one colour."""
    draw.particles(
        ax,
        particles.assign(set="all"),
        color_by="set",
        colors={"all": color},
        alpha=0.0,
        linewidth=linewidth,
        legend=False,
    )


def read(collection, image):
    """Read the image's arrays and particle sets from a copy."""
    with tempfile.TemporaryDirectory() as tmp:
        col = copy_image(collection, image, Path(tmp))
        img = col[image]
        preview = img.preview(params=img.detection_params, progress=False)
        return {
            "raw": img.array,
            "preprocessed": preview.stage_array("preprocessed"),
            "edges": preview.edges_array(),
            "hct": read_particles(
                Path(tmp) / "agglpy" / image / "particles_hct.csv"
            ),
            "corrected": img.particles,
            "pixel_size": img.pixel_size,
        }


def make(collection, image, left, top, width, out):
    """Draw the six panels of one window and save them as a JPEG."""
    with warnings.catch_warnings():
        # the circles as found and corrected, near-identical pairs
        # included: the figure shows them as they are
        warnings.simplefilter("ignore", DuplicateParticlesWarning)
        data = read(collection, image)
        particles, contacts = find_agglomerates(data["corrected"])
    hct, corrected = data["hct"], data["corrected"]
    pixel_size, edges = data["pixel_size"], data["edges"]
    preprocessed = data["preprocessed"]
    # the region starts at the image's top-left pixel: it only cuts the
    # data bar off the bottom, so region px are image px
    region = data["raw"][: preprocessed.shape[0]]
    win = window(left, top, width, region.shape)
    agglomerates = agglomerate_properties(particles, contacts)
    order = np.arange(len(agglomerates)) % len(LABEL_COLORS)
    agglomerates["colour"] = [str(k) for k in order]
    colors = {str(k): c for k, c in enumerate(LABEL_COLORS)}

    fig = Figure(dpi=72, facecolor="white")
    FigureCanvasAgg(fig)
    a, b, c, d, e, f = axes_grid(fig, win, 6)

    # (a) the left half as taken, the right half as the HCT sees it
    middle = win[0] + win[2] // 2
    half = region.copy()
    half[:, middle:] = preprocessed[:, middle:]
    draw.image(a, half)
    a.axvline(middle - 0.5, color="white", lw=0.75)
    draw.scale_bar(a, pixel_size, length=5e-6, fontsize=0.8 * TEXT)
    draw.image(b, edges)
    draw.image(c, region)
    outlines(c, hct, CIRCLES, 0.6)
    draw.image(d, region)
    outlines(d, corrected, CIRCLES, 0.6)
    draw.image(e, region, alpha=0.45)
    outlines(e, corrected, "0.55", 0.4)
    lines(e, particles, contacts)
    draw.agglomerates(
        f,
        particles,
        agglomerates,
        contacts,
        color_by="colour",
        select=agglomerates["member_count"] > 1,
        image=region,
        others={"color": "0.6", "alpha": 0.6},
        colors=colors,
        alpha=0.6,
        linewidth=0.6,
        legend=False,
        circles=True,
    )
    for ax, label in zip((a, b, c, d, e, f), LABELS, strict=True):
        ax.text(
            0,
            1,
            label,
            transform=ax.transAxes,
            fontsize=TEXT,
            va="bottom",
            ha="left",
        )
    fig.savefig(
        out,
        dpi=72 * WIDTH / COLUMN,
        facecolor="white",
        pil_kwargs={"quality": 85, "optimize": True},
    )
    return fig


def main():
    """Read the arguments and draw the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("collection", type=Path)
    parser.add_argument("image")
    parser.add_argument("left", type=int)
    parser.add_argument("top", type=int)
    parser.add_argument("width", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    font_manager.fontManager.addfont(str(args.font))
    family = font_manager.FontProperties(fname=args.font).get_name()
    with rc_context({"font.family": family}):
        make(
            args.collection.resolve(),
            args.image,
            args.left,
            args.top,
            args.width,
            args.out,
        )


if __name__ == "__main__":
    main()
