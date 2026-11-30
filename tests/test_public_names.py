"""The public names of agglpy's packages and modules (their __all__)."""

import importlib
import importlib.util

import agglpy
import agglpy.core

CORE = {
    "Bounds",
    "SEGMENT_TYPES",
    "agglomerate_properties",
    "chain_path",
    "distribution",
    "find_agglomerates",
    "particle_properties",
    "select_agglomerates",
    "size_classes",
    "structure_properties",
    "summary",
    "to_physical",
}


def test_core_lists_the_measuring_job() -> None:
    assert set(agglpy.core.__all__) == CORE
    assert len(agglpy.core.__all__) == len(CORE)
    for name in CORE:
        assert getattr(agglpy.core, name) is not None


def test_detection_steps_are_not_public() -> None:
    for name in (
        "preprocess",
        "detect_hct",
        "hct_edges",
        "region_bounds",
        "region_slices",
        "PARTICLE_COLUMNS",
        "AGGLOMERATE_COLUMNS",
        "DIMENSIONS",
    ):
        assert name not in agglpy.core.__all__
        assert not hasattr(agglpy.core, name)


def test_top_level_names_unchanged() -> None:
    assert agglpy.__all__ == [
        "Collection",
        "Drawings",
        "Image",
        "Preview",
        "Results",
        "metric_names",
        "size_classes",
    ]
    assert agglpy.size_classes is agglpy.core.size_classes


def test_internal_packages() -> None:
    importlib.import_module("agglpy._export")
    importlib.import_module("agglpy._pipeline")
    assert importlib.util.find_spec("agglpy.pipeline") is None
    assert importlib.util.find_spec("agglpy.export") is None
