"""A 3D agglomerate of spheres and its image, for the structure tests.

A large collector with smaller primary particles deposited on it: a row
of particles along its surface, each touching the next (with the
collector, a core in 3D), three single particles, a chain across
the field of view and a chain growing upward, along the electron beam.
Sizes in px; the beam comes down the z axis.

``spheres()`` gives the model, ``true_tables()`` its true contacts
as agglpy tables, ``image_tables()`` the circles of its image through
``find_agglomerates``. The *Agglomerate structure* page draws it
(``make_pictures.py``); ``tests/core/test_structure.py`` pins what the
page says about it.
"""

import itertools
import warnings

import numpy as np
import pandas as pd

from agglpy.core import find_agglomerates

from support.structure_cases import graph_tables

COLLECTOR = 60.0
# Neighbours overlap by 1 % of their radii: in the image their circles
# overlap clearly, so a contact never hangs on rounding.
TOUCH = 0.99


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _rotate(v, axis, angle):
    """``v`` rotated by ``angle`` (rad) about the unit ``axis``."""
    return (
        v * np.cos(angle)
        + np.cross(axis, v) * np.sin(angle)
        + axis * np.dot(axis, v) * (1 - np.cos(angle))
    )


def _on_collector(direction, r):
    return _unit(direction) * TOUCH * (COLLECTOR + r)


def _surface_row(start, toward, radii):
    """A row of particles on the collector, each touching the next."""
    d = _unit(start)
    axis = _unit(np.cross(d, toward))
    out = [(_on_collector(d, radii[0]), radii[0])]
    for a, b in itertools.pairwise(radii):
        ra, rb = TOUCH * (COLLECTOR + a), TOUCH * (COLLECTOR + b)
        gap = TOUCH * (a + b)
        angle = np.arccos((ra**2 + rb**2 - gap**2) / (2 * ra * rb))
        d = _rotate(d, axis, angle)
        out.append((_on_collector(d, b), b))
    return out


def _chain(start, steps, radii):
    """A chain from the collector, each particle touching the last."""
    c = _on_collector(start, radii[0])
    out = [(c, radii[0])]
    for step, a, b in zip(steps, radii[:-1], radii[1:], strict=True):
        c = c + _unit(step) * TOUCH * (a + b)
        out.append((c, b))
    return out


def spheres():
    """The model: ``id, x, y, z, r, part`` (part: how it was built)."""
    rows = [(np.zeros(3), COLLECTOR, "collector")]
    row = _surface_row(
        (0.1, -0.8, 0.6), (-1.0, 0.0, 0.0), [9.0, 7.5, 10.0, 8.0, 11.0, 8.5]
    )
    rows += [(c, r, "surface row") for c, r in row]
    for direction, r in [
        ((0.6, 0.55, 0.55), 8.0),
        ((0.75, -0.55, 0.35), 9.5),
        ((-0.2, 0.9, 0.4), 7.0),
    ]:
        rows.append((_on_collector(direction, r), r, "single"))
    across = _chain(
        (1.0, 0.1, 0.15),
        [
            (1, 0.2, 0),
            (1, -0.15, -0.05),
            (1, 0.1, 0),
            (1, 0.25, 0.05),
            (1, -0.1, 0),
        ],
        [10.0, 8.0, 11.5, 9.0, 10.5, 8.0],
    )
    rows += [(c, r, "chain across") for c, r in across]
    toward = _chain(
        (-0.3, 0.2, 0.93),
        [
            (0.45, 0.05, 1),
            (0.4, -0.1, 1),
            (0.5, 0.1, 1),
            (0.45, -0.05, 1),
            (0.4, 0.1, 1),
        ],
        [9.0, 10.5, 8.0, 9.5, 11.0, 8.5],
    )
    rows += [(c, r, "chain toward") for c, r in toward]
    xyz = np.array([c for c, _, _ in rows])
    return pd.DataFrame(
        {
            "id": np.arange(len(rows), dtype=np.int64),
            "x": xyz[:, 0],
            "y": xyz[:, 1],
            "z": xyz[:, 2],
            "r": [r for _, r, _ in rows],
            "part": [p for _, _, p in rows],
        }
    )


def true_edges(model):
    """The pairs of spheres that touch in 3D, larger first.

    Raises AssertionError if two spheres that do not touch overlap:
    the model must be physically possible.
    """
    xyz = model[["x", "y", "z"]].to_numpy()
    r = model["r"].to_numpy()
    edges = []
    for i in range(len(r)):
        for j in range(i + 1, len(r)):
            gap = np.linalg.norm(xyz[i] - xyz[j]) - (r[i] + r[j])
            if gap <= 0:
                assert gap > -(1 - TOUCH) * (r[i] + r[j]) - 1e-9, (i, j)
                edges.append((i, j) if r[i] >= r[j] else (j, i))
    return sorted(edges)


def visible_share(model, step=0.5):
    """The share of each sphere's circle seen from above (the image).

    Sampled on a grid of ``step`` px: a point of a circle is seen when
    no other sphere's surface lies above it there.
    """
    x, y, z, r = (model[c].to_numpy() for c in ("x", "y", "z", "r"))
    share = []
    for i in range(len(r)):
        g = np.arange(-r[i], r[i] + step, step)
        u, v = np.meshgrid(x[i] + g, y[i] + g)
        d2 = (u - x[i]) ** 2 + (v - y[i]) ** 2
        disc = d2 < r[i] ** 2
        u, v = u[disc], v[disc]
        top = z[i] + np.sqrt(r[i] ** 2 - d2[disc])
        seen = np.ones(u.shape, dtype=bool)
        for j in range(len(r)):
            if j != i:
                dj2 = (u - x[j]) ** 2 + (v - y[j]) ** 2
                over = dj2 < r[j] ** 2
                height = z[j] + np.sqrt(np.where(over, r[j] ** 2 - dj2, 0))
                seen &= ~(over & (height > top))
        share.append(seen.mean())
    return pd.Series(share, index=model["id"])


def true_tables(model):
    """``(particles, agglomerates, contacts)`` of the true contacts."""
    return graph_tables(true_edges(model), model["r"])


def image_tables(model):
    """``(particles, contacts)`` of the image, as agglpy reads it.

    The image is the top view: ``x`` to the right, ``y`` down, so the
    model's ``y`` is turned over.
    """
    circles = pd.DataFrame(
        {
            "id": model["id"],
            "x": model["x"] + 200.0,
            "y": 200.0 - model["y"],
            "r": model["r"],
        }
    )
    with warnings.catch_warnings():
        # enclosed particles are warned about; not the point here
        warnings.simplefilter("ignore")
        particles, contacts = find_agglomerates(circles)
    assert particles["agglomerate_id"].nunique() == 1
    return particles, contacts
