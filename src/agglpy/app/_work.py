"""The work folder of one image and the state of its particle files."""

import math
import numbers
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeVar

import pandas as pd

from agglpy.app._records import (
    CorrectionRecord,
    DetectionRecord,
    csv_sha256,
    read_record,
)
from agglpy.app._sources import PathLike
from agglpy.errors import FileFormatError, ParamsError
from agglpy.io import read_particles

__all__ = [
    "CORRECTED_CSV",
    "CORRECTED_RECORD",
    "EXPORTS_FOLDER",
    "HCT_CSV",
    "HCT_RECORD",
    "WORK_FOLDER",
    "ParticleFile",
    "export_folder",
    "image_folder",
    "inspect",
    "particle_set",
]

WORK_FOLDER = "agglpy"
# Exports without a folder named go to exports/<kind>
EXPORTS_FOLDER = "exports"
HCT_CSV = "particles_hct.csv"
HCT_RECORD = "particles_hct_record.yml"
CORRECTED_CSV = "particles_corrected.csv"
CORRECTED_RECORD = "particles_corrected_record.yml"

State = Literal[
    "matching", "edited outside agglpy", "no record", "file unreadable"
]
R = TypeVar("R", DetectionRecord, CorrectionRecord)


@dataclass(frozen=True)
class ParticleFile:
    """A particle CSV against its record.

    Attributes
    ----------
    state : State
        ``matching``, ``edited outside agglpy`` (its hash differs from
        the record's), ``no record`` (missing or unreadable) or
        ``file unreadable`` (the CSV itself).
    record : DetectionRecord or CorrectionRecord or None
        The record, None when missing or unreadable.
    particles : DataFrame or None
        The particle table, None when the CSV is unreadable.
    sha256 : str
        The CSV's hash.
    """

    state: State
    record: DetectionRecord | CorrectionRecord | None
    particles: pd.DataFrame | None
    sha256: str


def export_folder(
    collection: Path, folder: PathLike | None, kind: str
) -> Path:
    """Return the folder an export writes into, resolved.

    None gives ``exports/<kind>`` in the collection; a relative
    ``folder`` is taken from the current working directory.

    Raises
    ------
    ParamsError
        If the folder lies in the work folder ``agglpy/``, which
        agglpy owns.
    """
    if folder is None:
        return (collection / EXPORTS_FOLDER / kind).resolve()
    chosen = Path(folder).resolve()
    if chosen.is_relative_to((collection / WORK_FOLDER).resolve()):
        raise ParamsError(
            f"{folder} is inside the collection's work folder; export "
            f"elsewhere, e.g. {(collection / EXPORTS_FOLDER).as_posix()}"
        )
    return chosen


def check_dpi(dpi: object) -> float:
    """Return the ``dpi=`` of an export, checked: a number > 0.

    A whole number comes back as an int: 72, not 72.0, in a record.

    Raises
    ------
    ParamsError
        If `dpi` is not a finite number > 0.
    """
    if (
        isinstance(dpi, bool)
        or not isinstance(dpi, numbers.Real)
        or not math.isfinite(dpi)
        or dpi <= 0
    ):
        raise ParamsError(
            f"dpi must be a number > 0 (72: one PNG pixel per image "
            f"pixel), got {dpi!r}"
        )
    value = float(dpi)
    return int(value) if value.is_integer() else value


def image_folder(collection: Path, name: str) -> Path:
    """Return the work folder of image ``name``: ``agglpy/<name>/``."""
    return collection / WORK_FOLDER / name


def inspect(
    csv: Path, record_path: Path, kind: type[R]
) -> ParticleFile | None:
    """Return the state of ``csv`` against its record; None without it.

    The reader's own warnings (duplicates, ImageJ shapes) are dropped:
    they belong to the record of the run that wrote the file.

    Warns
    -----
    UserWarning
        If the CSV does not read.
    UnreadableRecordWarning
        If the record does not read.
    """
    if not csv.is_file():
        return None
    digest = csv_sha256(csv)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            particles = read_particles(csv)
    except FileFormatError as exc:
        warnings.warn(
            f"{csv.name} in {csv.parent.name}/ does not read: {exc}",
            UserWarning,
            stacklevel=2,
        )
        record = read_record(record_path, kind)
        return ParticleFile("file unreadable", record, None, digest)
    record = read_record(record_path, kind)
    if record is None:
        return ParticleFile("no record", None, particles, digest)
    state: State = (
        "matching"
        if record.particles.sha256 == digest
        else "edited outside agglpy"
    )
    return ParticleFile(state, record, particles, digest)


def particle_set(folder: Path) -> Literal["corrected", "hct"] | None:
    """Return the particle set in use, decided by the CSVs alone."""
    if (folder / CORRECTED_CSV).is_file():
        return "corrected"
    if (folder / HCT_CSV).is_file():
        return "hct"
    return None
