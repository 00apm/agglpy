"""``Collection.analyze``: the particle sets into one ``Results``."""

import dataclasses
import warnings
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from tqdm.auto import tqdm

from agglpy._pipeline import ImageResult
from agglpy._pipeline import analyze as analyze_image
from agglpy.app._config import ImageParams, plain
from agglpy.app._config_file import ConfigFile
from agglpy.app._records import (
    CorrectionRecord,
    DetectionRecord,
    nanometres,
    now,
)
from agglpy.app._report import warning_text
from agglpy.app._results import Origin, Results
from agglpy.app._sheet import Entry, Sheet, typed_user_columns
from agglpy.app._status import ImageFacts, image_facts
from agglpy.app._work import CORRECTED_CSV, HCT_CSV
from agglpy.core._properties import to_physical
from agglpy.errors import (
    DetectionChangedWarning,
    NotReadyError,
    OmittedImagesWarning,
    OutdatedParticlesWarning,
    _listed,
)
from agglpy.logger import logger

__all__ = ["ParticleSetChoice", "run", "summary_text"]

# None = each image's set in use: the correction if there is one
ParticleSetChoice = Literal["hct", "corrected"] | None

# Images named in a summary warning; the export record has them all.
_LISTED = 10

_DTYPES: dict[str, Any] = {
    "image": object,
    "pixel_size": "float64",
    "pixel_size_source": object,
    "fov_area": "float64",
    "width": "int64",
    "height": "int64",
    "particle_set": object,
    "particles_outside_region": "int64",
}


def run(
    folder: Path,
    sheet: Sheet,
    config: ConfigFile,
    *,
    particle_set: ParticleSetChoice,
    progress: bool,
) -> tuple[Results, list[tuple[type[Warning], str]]]:
    """Analyse every included image of ``sheet``, in sheet order.

    ``particle_set="corrected"`` omits the images without a correction
    first. Every image left is checked before any is analysed. Each
    image's warnings are caught; returns the results and the summary
    warnings (outdated particles first, then the particle set's, then
    one per class) for the caller to emit at the user's line.

    Raises
    ------
    NotReadyError
        If no image is included or left, or an included image is not
        ready; the message lists them all.
    """
    included = [e for e in sheet.entries if e.include]
    if not sheet.entries:
        raise NotReadyError(f"{sheet.path.name} has no images")
    if not included:
        raise NotReadyError(
            "no image to analyse: every row of "
            f"{sheet.path.name} has include false"
        )
    params = {e.image: config.params(e.image) for e in included}
    facts = [image_facts(folder, sheet, e, params[e.image]) for e in included]
    omitted: list[dict[str, str]] = []
    changed: list[tuple[str, str]] = []
    if particle_set == "corrected":
        omitted = [
            {"image": f.entry.image, "reason": "no correction available"}
            for f in facts
            if f.corrected is None
        ]
        facts = [f for f in facts if f.corrected is not None]
        if not facts:
            raise NotReadyError(
                "no image to analyse: no included image has a correction "
                "(particle_set='corrected')"
            )
    elif particle_set == "hct":
        changed = [
            (f.entry.image, f.correction_base or "base unknown")
            for f in facts
            if f.corrected is not None
            and f.correction_base != "current detection"
        ]
        # the correction hidden: every check and value below then
        # follows the detection, as for an image without a correction
        facts = [dataclasses.replace(f, corrected=None) for f in facts]
    _check_ready(sheet, facts, particle_set)

    rows: list[dict[str, object]] = []
    particles: list[pd.DataFrame] = []
    agglomerates: list[pd.DataFrame] = []
    contacts: list[pd.DataFrame] = []
    records: dict[str, dict[str, object]] = {}
    outdated: list[tuple[str, str]] = []
    seen: dict[type[Warning], list[tuple[str, str]]] = {}
    bar = tqdm(total=len(facts), disable=not progress, unit="image")
    try:
        for f in facts:
            name = f.entry.image
            bar.set_description(name)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    result, row = _one(f, params[name])
                    p = row["pixel_size"]
                    assert isinstance(p, float)
                    for tables, table in (
                        (particles, result.particles),
                        (agglomerates, result.agglomerates),
                    ):
                        physical = to_physical(table, p)
                        physical.insert(0, "image", name)
                        tables.append(physical)
                    # ids only: nothing to convert
                    pairs = result.contacts.copy()
                    pairs.insert(0, "image", name)
                    contacts.append(pairs)
                except Exception as exc:
                    exc.add_note(f"while analysing image {name}")
                    raise
            # a metadata warning counts only when the metadata gave the
            # pixel size
            found = [
                *(f.meta_warnings if f.entry.pixel_size_nm is None else ()),
                *caught,
            ]
            for w in found:
                seen.setdefault(w.category, []).append((name, str(w.message)))
            rows.append(row)
            records[name] = _record(
                f, params[name], row, [warning_text(w) for w in found]
            )
            reason = _outdated(f, params[name])
            if reason is not None:
                outdated.append((name, reason))
                logger.warning("%s: %s", name, reason)
            logger.info(
                "%s: %d particles (%s), %d agglomerates, %d outside the "
                "region; pixel size %s nm from %s",
                name,
                len(result.particles),
                f.particle_set,
                len(result.agglomerates),
                row["particles_outside_region"],
                nanometres(p),
                f.pixel_size_source,
            )
            bar.update(1)
    finally:
        bar.close()
    logger.info("analysed %d images", len(facts))

    images = _images_table(sheet, [f.entry for f in facts], rows)
    origin = Origin(
        analyzed=now(),
        collection=folder,
        sheet=sheet.path.name,
        images=records,
        files={f.entry.image: f.path for f in facts},
        excluded=tuple(
            {"image": e.image, "note": e.note}
            for e in sheet.entries
            if not e.include
        ),
        particle_set=particle_set,
        omitted=tuple(omitted),
        steps=(),
        names=sheet.names,
    )
    results = Results(
        images,
        pd.concat(particles, ignore_index=True),
        pd.concat(agglomerates, ignore_index=True),
        # empty frames of blank images must not turn ids into object
        pd.concat(contacts, ignore_index=True).astype(
            contacts[0].dtypes.to_dict()
        ),
        origin,
    )
    first: list[tuple[type[Warning], str]] = []
    if outdated:
        first.append((OutdatedParticlesWarning, _outdated_text(outdated)))
    if omitted:
        first.append((OmittedImagesWarning, _omitted_text(omitted)))
    if changed:
        first.append((DetectionChangedWarning, _changed_text(changed)))
    summaries = [(cls, summary_text(found)) for cls, found in seen.items()]
    return results, [*first, *summaries]


def summary_text(messages: list[tuple[str, str]]) -> str:
    """Return one warning text for a class: images and messages.

    ``messages`` are ``(image, message)`` in order; the first
    ``_LISTED`` images are listed, then how many more.
    """
    images = list(dict.fromkeys(name for name, _ in messages))
    listed = set(images[:_LISTED])
    noun = "image" if len(images) == 1 else "images"
    lines = [
        f"{len(images)} {noun} (each message is in res.export's record.yml):",
        *(f"  {name}: {text}" for name, text in messages if name in listed),
    ]
    if len(images) > _LISTED:
        lines.append(f"  and {len(images) - _LISTED} more")
    return "\n".join(lines)


def _outdated(f: ImageFacts, params: ImageParams) -> str | None:
    """Return why the particles in use no longer match their input.

    With the fix; None if they still do. A missing correction source
    is not named: it can't be imported again, and the copy in use
    still is what was imported.
    """
    if f.particle_set == "corrected":
        if f.correction_state != "source changed":
            return None
        return (
            "the correction's source file changed since import_particles(); "
            "the imported copy was used; import it again"
        )
    if f.detection_state == "image changed":
        return "image file changed since detect(); run col.detect()"
    if f.detection_state != "params changed":
        return None
    if params.hct is None:
        return (
            "detection was switched off in agglpy.yml after detect(); "
            "set hct again or import_particles()"
        )
    return "params changed since detect(); run col.detect()"


def _outdated_text(outdated: list[tuple[str, str]]) -> str:
    count = len(outdated)
    were = "image was" if count == 1 else "images were"
    return "\n".join(
        [
            f"{count} {were} analysed with outdated particles:",
            *(f"  {name}: {reason}" for name, reason in outdated),
            "These results do not reflect the current inputs. Update them, "
            "then analyze() again.",
        ]
    )


def _omitted_text(omitted: list[dict[str, str]]) -> str:
    count = len(omitted)
    noun = "image" if count == 1 else "images"
    return (
        f"particle_set='corrected': {count} included {noun} omitted, no "
        "correction available: " + _listed(o["image"] for o in omitted)
    )


def _changed_text(changed: list[tuple[str, str]]) -> str:
    count = len(changed)
    noun = "image" if count == 1 else "images"
    return (
        f"particle_set='hct': {count} corrected {noun}: particles_hct.csv "
        "is not the detection their correction started from: "
        + _listed(f"{name} ({label})" for name, label in changed)
        + ". Comparing hct with corrected on them is not before vs after "
        "the correction."
    )


def _check_ready(
    sheet: Sheet, facts: list[ImageFacts], particle_set: ParticleSetChoice
) -> None:
    """Raise one ``NotReadyError`` naming every image not ready."""
    lines: list[str] = []
    fixes: dict[str, None] = {}
    where = sheet.path.name
    for f in facts:
        problems: list[str] = []
        if f.pixel_size is None:
            problems.append("no pixel size")
            fixes[f"fill pixel_size_nm in {where}"] = None
        used = f.used
        if used is None and particle_set == "hct":
            problems.append("no detection")
            fixes["run detect()"] = None
        elif used is None:
            problems.append("no particles")
            fixes["run detect() or import_particles()"] = None
        if f.image_file_state != "ok":
            state = (
                "not found"
                if f.image_file_state == "missing"
                else "does not read"
            )
            problems.append(f"image file {state}: {f.entry.file}")
            fixes[f"fix the image file or its path in {where}"] = None
        if used is not None and used.particles is None:
            csv = HCT_CSV if f.particle_set == "hct" else CORRECTED_CSV
            problems.append(f"{csv} does not read")
            fixes["import the particles again or delete the file"] = None
        if problems:
            lines.append(f"  {f.entry.image}: {'; '.join(problems)}")
    if not lines:
        return
    advice = "; ".join(
        [
            *fixes,
            "set include to false to leave an image out. col.status() "
            "shows every image.",
        ]
    )
    raise NotReadyError(
        "\n".join(
            [
                f"{len(lines)} of {len(facts)} images are not ready for "
                "analyze():",
                *lines,
                advice[0].upper() + advice[1:],
            ]
        )
    )


def _one(
    f: ImageFacts, params: ImageParams
) -> tuple[ImageResult, dict[str, object]]:
    """Analyse one ready image.

    Return the result in px and its row of the images table.
    """
    assert f.meta is not None and f.pixel_size is not None
    used = f.used
    assert used is not None and used.particles is not None
    result = analyze_image(
        used.particles,
        width=f.meta.width,
        height=f.meta.height,
        region=params.region,
    )
    assert result.fov_area is not None
    p = f.pixel_size
    row: dict[str, object] = {
        "image": f.entry.image,
        "pixel_size": p,
        "pixel_size_source": f.pixel_size_source,
        "fov_area": result.fov_area * p**2,
        "width": f.meta.width,
        "height": f.meta.height,
        "particle_set": f.particle_set,
        "particles_outside_region": len(result.outside_ids),
    }
    return result, row


def _images_table(
    sheet: Sheet, analysed: list[Entry], rows: list[dict[str, object]]
) -> pd.DataFrame:
    """Return the images table.

    The agglpy columns, then the user columns, then ``note``.
    """
    table = pd.DataFrame(rows, columns=list(_DTYPES)).astype(_DTYPES)
    # typed over the analysed rows only: an empty cell on an excluded
    # or omitted row doesn't turn an int column into float
    user = typed_user_columns(
        dataclasses.replace(sheet, entries=tuple(analysed))
    ).drop(columns="image")
    table = pd.concat([table, user], axis=1)
    table["note"] = pd.Series([e.note for e in analysed], dtype=object)
    return table


def _record(
    f: ImageFacts,
    params: ImageParams,
    row: dict[str, object],
    texts: list[str],
) -> dict[str, object]:
    """Return the image's entry in the export record, as plain data."""
    used = f.used
    assert used is not None and used.particles is not None
    return {
        "file": f.entry.file,
        "width": row["width"],
        "height": row["height"],
        "pixel_size": row["pixel_size"],
        "pixel_size_source": row["pixel_size_source"],
        "region": plain(params.region, "region"),
        "particles_outside_region": row["particles_outside_region"],
        "particle_set": row["particle_set"],
        "particles": {
            "file": HCT_CSV if f.particle_set == "hct" else CORRECTED_CSV,
            "count": len(used.particles),
            "sha256": used.sha256,
            "state": used.state,
        },
        "detection_state": f.detection_state,
        "correction_state": f.correction_state,
        "correction_base": f.correction_base,
        "made_by": _made_by(used.record),
        "warnings": texts,
    }


def _made_by(
    record: DetectionRecord | CorrectionRecord | None,
) -> dict[str, object] | None:
    """Return the key facts of the particle record used, or None."""
    if isinstance(record, DetectionRecord):
        return {
            "kind": "detection",
            "created": record.created,
            "agglpy": record.agglpy,
            "params": plain(record.params, "params"),
        }
    if isinstance(record, CorrectionRecord):
        base = record.base
        return {
            "kind": "correction",
            "created": record.created,
            "agglpy": record.agglpy,
            "source": {
                "path": record.source.path,
                "format": record.source.format,
            },
            "base": (
                None
                if base is None
                else {
                    "detected": base.detected,
                    "kept": base.kept,
                    "detection_count": base.detection_count,
                }
            ),
        }
    return None
