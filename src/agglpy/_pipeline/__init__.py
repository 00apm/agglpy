"""Pipeline (internal): the core steps joined for one image.

Plain functions over one image's data, in px: no loops over images, no
files, no figures. Loops, progress and file handling belong to the
layer above.
"""

from agglpy._pipeline._analysis import ImageResult, analyze
from agglpy._pipeline._detection import detect_particles

__all__ = ["ImageResult", "analyze", "detect_particles"]
