"""The public names of agglpy's packages and modules (their __all__)."""

import importlib
import importlib.util
from types import ModuleType

import pytest

import agglpy
import agglpy.core
from agglpy import draw, errors, io, logger, params, tables

CORE = {
    "Bounds",
    "SEGMENT_TYPES",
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
        "Gallery",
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


@pytest.mark.parametrize(
    ("module", "expected"),
    [
        (
            params,
            {
                "ClaheParams",
                "HCTParams",
                "HCTRange",
                "PreprocessParams",
                "RegionParams",
                "RollingBallParams",
            },
        ),
        (logger, {"logger"}),
        (tables, {"make_particles"}),
        (
            io,
            {
                "ImageMetadata",
                "read_image",
                "read_image_metadata",
                "read_particles",
            },
        ),
        (
            draw,
            {
                "Drawing",
                "ScaleBar",
                "agglomerates",
                "color_scale",
                "figure",
                "image",
                "legend",
                "particles",
                "scale_bar",
            },
        ),
    ],
    ids=lambda v: v.__name__ if isinstance(v, ModuleType) else "",
)
def test_root_module_lists(module: ModuleType, expected: set[str]) -> None:
    assert set(module.__all__) == expected
    assert len(module.__all__) == len(expected)
    for name in expected:
        assert hasattr(module, name)


def test_errors_lists_every_class() -> None:
    defined = {
        name
        for name, obj in vars(errors).items()
        if isinstance(obj, type)
        and obj.__module__ == "agglpy.errors"
        and issubclass(obj, (errors.AgglpyError, UserWarning))
    }
    assert set(errors.__all__) == defined
    assert "AgglpyError" in defined
    assert len(defined) == 26


def test_left_out_names_still_import() -> None:
    for module, name in [
        (tables, "find_duplicates"),
        (tables, "validate_particles"),
        (tables, "PARTICLE_COLUMNS"),
        (io, "write_particles"),
        (io, "particle_format"),
        (draw, "figure_pair"),
    ]:
        assert hasattr(module, name)
        assert name not in module.__all__
