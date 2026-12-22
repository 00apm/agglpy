"""Draw the pictures of the Agglomerate structure page into this folder.

Usage: python make_pictures.py

The agglomerates are the hand-built circle sets of the structure tests
(tests/support/structure_cases.py) and the 3D model of
tests/support/structure_3d.py, so the pictures show exactly what the
tests check.
"""

import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from agglpy import draw
from agglpy.core import chain_path, structure_properties

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "tests"))

from support.structure_3d import (  # noqa: E402 (needs the path above)
    image_tables,
    spheres,
    true_tables,
)
from support.structure_cases import (  # noqa: E402 (needs the path above)
    CASES,
    agglomerate_table,
    graph_tables,
    run_case,
    wheel,
)

COLORS = {
    "core": "#0072B2",
    "small core": "#56B4E9",
    "link": "#D55E00",
    "loop": "#009E73",
    "dangling end": "#E69F00",
    "no core": "#999999",
}

SEGMENTS = {
    "1 plain thread": "a dangling end on a core",
    "3 link between two cores": "a link between two cores",
    "4 thin ring on a core": "a loop on a core",
    "8 thread on a link": "a dangling end on a link",
    "14 triangle with a tail": "a small core with a dangling end",
    "15 collector: layer, dendrite, singles": (
        "a large primary particle: core and dangling ends"
    ),
}


def _polar(deg, d):
    a = math.radians(deg)
    return (d * math.cos(a), d * math.sin(a))


def _panel(ax, particles, contacts, title):
    draw.particles(
        ax,
        particles,
        color_by="segment_type",
        colors=COLORS,
        alpha=0.45,
        legend=False,
    )
    xy = particles.set_index("id")[["x", "y"]]
    for a, b in zip(contacts["id_a"], contacts["id_b"], strict=True):
        (x0, y0), (x1, y1) = xy.loc[a], xy.loc[b]
        ax.plot([x0, x1], [y0, y1], color="0.3", lw=0.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def _legend(fig, labels):
    handles = [
        Line2D([], [], marker="o", ls="", color=COLORS[s], label=s)
        for s in labels
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(labels))


def segments():
    fig = Figure(figsize=(10.5, 6.6), dpi=90)
    FigureCanvasAgg(fig)
    for i, (name, title) in enumerate(SEGMENTS.items()):
        _, particles, contacts = run_case(CASES[name][0])
        p, _ = structure_properties(
            particles, agglomerate_table(particles), contacts
        )
        _panel(fig.add_subplot(2, 3, i + 1), p, contacts, title)
    _legend(fig, list(COLORS)[:-1])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(HERE / "segments.png")


def cliff():
    # A wheel of 7 with a thread of 3: a core at 7, a small core at 8.
    edges = [*wheel(0, range(1, 7)), (1, 7), (7, 8), (8, 9)]
    xy = {0: (0.0, 0.0)}
    for k in range(6):
        xy[k + 1] = _polar(60 * k, 19.0)
    for k, x in enumerate((38.0, 57.0, 76.0), 7):
        xy[k] = (x, 0.0)
    particles, agglomerates, contacts = graph_tables(edges, [10.0] * 10)
    particles["x"] = [xy[i][0] + 100 for i in particles["id"]]
    particles["y"] = [100 - xy[i][1] for i in particles["id"]]
    fig = Figure(figsize=(7.5, 3.6), dpi=90)
    FigureCanvasAgg(fig)
    for i, m in enumerate((7, 8)):
        p, _ = structure_properties(
            particles, agglomerates, contacts, min_core_members=m
        )
        _panel(
            fig.add_subplot(1, 2, i + 1),
            p,
            contacts,
            f"min_core_members={m}",
        )
    _legend(fig, ["core", "small core", "dangling end"])
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(HERE / "cliff.png")


def _spheres(ax, u, v, depth, r, segment, contacts, chain, title):
    """Spheres seen from one side: the nearer drawn over the farther.

    Fills are opaque (the colour lightened), so what lies behind a
    sphere is covered, as in an image.
    """
    for i in np.argsort(depth):
        color = to_rgb(COLORS[segment[i]])
        fill = tuple(0.5 + 0.5 * c for c in color)
        ax.add_patch(Circle((u[i], v[i]), r[i], fc=fill, ec=color, lw=1.0))
    for a, b in zip(contacts["id_a"], contacts["id_b"], strict=True):
        ax.plot([u[a], u[b]], [v[a], v[b]], color="0.3", lw=0.6)
    ax.plot(u[chain], v[chain], color="k", lw=2.2, solid_capstyle="round")
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def _axes_mark(ax, origin, right, up, through, sign):
    """Coordinate axes: arrows to the right and up, the third as a sign.

    The third axis ``through`` points into the page (sign ``"⊗"``)
    or out of it (``"⊙"``); its sign sits at the origin.
    """
    u, v = origin
    # shrinkA: the arrows start at the rim of the sign, not inside it
    style = {"arrowstyle": "->", "color": "0.2", "lw": 0.8, "shrinkA": 5}
    for end, label, place in (
        ((u + 25, v), right, (u + 29, v)),
        ((u, v + 25), up, (u, v + 30)),
    ):
        ax.annotate("", xy=end, xytext=origin, arrowprops=style)
        ax.text(*place, label, fontsize=8, ha="center", va="center")
    ax.text(u, v, sign, fontsize=10, ha="center", va="center_baseline")
    ax.text(u - 6, v - 6, through, fontsize=8, ha="right", va="top")


def in_3d():
    # One 3D agglomerate: its structure from the true contacts and from
    # the possible contacts of its image (tests/support/structure_3d.py).
    model = spheres()
    x, y, z, r = (model[c].to_numpy() for c in ("x", "y", "z", "r"))
    particles, agglomerates, contacts = true_tables(model)
    true_p, _ = structure_properties(particles, agglomerates, contacts)
    true_chain = chain_path(true_p, contacts, 0)
    seen, seen_contacts = image_tables(model)
    seen_p, _ = structure_properties(
        seen, agglomerate_table(seen), seen_contacts
    )
    seen_chain = chain_path(seen_p, seen_contacts, 0)

    # Views as in a technical drawing: the top view under the side view,
    # every view on the same scale (px of the model per inch).
    across, side_z, top_y = (-80, 185), (-75, 200), (-75, 75)
    scale = 0.0165
    width = scale * (across[1] - across[0])
    side_h = scale * (side_z[1] - side_z[0])
    top_h = scale * (top_y[1] - top_y[0])
    margin, gap, title = 0.15, 0.35, 0.3
    fig_w = 2 * margin + 2 * width + gap
    fig_h = margin + top_h + side_h + 2 * title
    fig = Figure(figsize=(fig_w, fig_h), dpi=90)
    FigureCanvasAgg(fig)

    def axes(left, bottom, height):
        return fig.add_axes(
            (left / fig_w, bottom / fig_h, width / fig_w, height / fig_h)
        )

    top_true = axes(margin, margin, top_h)
    top_seen = axes(margin + width + gap, margin, top_h)
    side = axes(margin, margin + top_h + title, side_h)

    # Side view: x to the right, z up, seen along +y (nearer: lower y).
    _spheres(
        side,
        x,
        z,
        -y,
        r,
        true_p["segment_type"].to_numpy(),
        contacts,
        true_chain,
        "(a) side view, true contacts (3D)",
    )
    bottom = float((z - r).min())
    side.axhline(bottom, color="0.3", lw=0.8, ls="--")
    side.text(180, bottom - 4, "substrate", fontsize=8, ha="right", va="top")
    side.annotate(
        "electron beam",
        xy=(120, 140),
        xytext=(120, 185),
        ha="center",
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "0.3"},
    )
    _axes_mark(side, (-65, 150), "x", "z", "y", "⊗")
    # Top view: what the electron beam images (nearer: higher z).
    for ax, p, pairs, chain, title_text in (
        (
            top_true,
            true_p,
            contacts,
            true_chain,
            "(b) top view, true contacts (3D)",
        ),
        (
            top_seen,
            seen_p,
            seen_contacts,
            seen_chain,
            "(c) top view, possible contacts (2D)",
        ),
    ):
        _spheres(
            ax,
            x,
            y,
            z,
            r,
            p["segment_type"].to_numpy(),
            pairs,
            chain,
            title_text,
        )
        _axes_mark(ax, (145, -52), "x", "y", "z", "⊙")
    side.set_xlim(*across)
    side.set_ylim(*side_z)
    for ax in (top_true, top_seen):
        ax.set_xlim(*across)
        ax.set_ylim(*top_y)

    handles = [
        Line2D([], [], marker="o", ls="", color=COLORS[s], label=s)
        for s in ("core", "dangling end")
    ]
    handles += [
        Line2D([], [], color="0.3", lw=0.6, label="contact"),
        Line2D([], [], color="k", lw=2.2, label="longest chain"),
    ]
    # The legend in the free place right of the side view.
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(
            (margin + 1.5 * width + gap) / fig_w,
            (margin + top_h + title + side_h / 2) / fig_h,
        ),
    )
    fig.savefig(HERE / "in-3d.png")


if __name__ == "__main__":
    segments()
    cliff()
    in_3d()
