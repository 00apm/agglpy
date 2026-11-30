"""Core: measure circles given in px, wherever they come from.

Pure computations over particle tables (``id, x, y, r`` in px): circles
from a collection, another program or a hand correction. By step:

- group: `find_agglomerates`, `select_agglomerates`
- measure: `particle_properties`, `agglomerate_properties`,
  `to_physical`
- structure: `structure_properties`, `chain_path`, `SEGMENT_TYPES`
- statistics: `summary`, `distribution`, `size_classes`
- region: `Bounds`, `inside_region`
"""

from agglpy.core._agglomerates import find_agglomerates, select_agglomerates
from agglpy.core._distributions import distribution, size_classes
from agglpy.core._metrics import summary
from agglpy.core._properties import (
    agglomerate_properties,
    particle_properties,
    to_physical,
)
from agglpy.core._region import Bounds, inside_region
from agglpy.core._structure import (
    SEGMENT_TYPES,
    chain_path,
    structure_properties,
)

__all__ = [
    "SEGMENT_TYPES",
    "Bounds",
    "agglomerate_properties",
    "chain_path",
    "distribution",
    "find_agglomerates",
    "inside_region",
    "particle_properties",
    "select_agglomerates",
    "size_classes",
    "structure_properties",
    "summary",
    "to_physical",
]
