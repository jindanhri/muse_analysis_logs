#!/usr/bin/env python3
"""Exclude complete study rooms from a transcript with an auditable partition.

The basic mode writes a row-preserving cleaned transcript and a room-removal
ledger.  Provenance mode additionally proves that the input transcript plus
one or more earlier removal ledgers is an exact partition of an original
transcript, then writes one combined removal ledger in original row order.

Usage::

    python scripts/exclude_transcript_rooms.py \
      SOURCE_TRANSCRIPT_CSV CLEANED_TRANSCRIPT_CSV ROOM_REMOVED_CSV \
      --room-id ROOM_ID [--room-id ROOM_ID ...] [--overwrite]

    python scripts/exclude_transcript_rooms.py \
      SOURCE_TRANSCRIPT_CSV CLEANED_TRANSCRIPT_CSV ROOM_REMOVED_CSV \
      --room-id ROOM_ID \
      --original-transcript ORIGINAL_TRANSCRIPT_CSV \
      --prior-removal prior_review=PRIOR_COMBINED_REMOVED_CSV \
      --prior-removal short_phrase_review=SHORT_PHRASE_REMOVED_CSV \
      --combined-removed FINAL_COMBINED_REMOVED_CSV [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


KEY_CANDIDATES = (
    ("study_id", "transcript_relative_path", "segment_index"),
    ("study_room_id", "transcript_relative_path", "segment_index"),
    ("transcript_relative_path", "segment_index"),
    ("study_id", "media_relative_path", "segment_index"),
    ("study_room_id", "media_relative_path", "segment_index"),
    ("media_relative_path", "segment_index"),
)
ROOM_FIELD = "study_room_id"
REMOVAL_STAGE_FIELD = "removal_stage"
ROOM_STAGE = "room_exclusion"
ROOM_AUDIT_FIELDS = (
    "room_exclusion_source_csv_line",
    "room_exclusion_room_id",
    "room_exclusion_reason",
)
ROOM_EXCLUSION_REASON = "explicitly_excluded_room"
STAGE_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")


class RoomExclusionError(ValueError):
    """An inconsistency that makes the room exclusion unsafe."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class PriorRemoval:
    fallback_stage: str
    document: CsvDocument


@dataclass(frozen=True)
class RoomExclusionSummary:
    input_count: int
    excluded_count: int
    cleaned_count: int
    excluded_room_counts: tuple[tuple[str, int], ...]
    prior_removed_count: int
    combined_removed_count: int | None
    cleaned_output: Path
    room_removed_output: Path
    combined_removed_output: Path | None


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exclude every transcript row for one or more exact study room "
            "IDs and write an auditable removal ledger."
        )
    )
    parser.add_argument("source_transcript_csv", type=Path)
    parser.add_argument("cleaned_transcript_csv", type=Path)
    parser.add_argument("room_removed_csv", type=Path)
    parser.add_argument(
        "--room-id",
        action="append",
        required=True,
        dest="room_ids",
        metavar="ROOM_ID",
        help="Exact study_room_id to exclude; repeat for multiple rooms",
    )
    parser.add_argument(
        "--original-transcript",
        type=Path,
        help=(
            "Original transcript used to validate the complete pipeline "
            "partition (requires --combined-removed)"
        ),
    )
    parser.add_argument(
        "--prior-removal",
        action="append",
        default=[],
        metavar="STAGE=CSV",
        help=(
            "Earlier removal ledger and fallback stage label; repeat in "
            "pipeline order. Existing nonblank removal_stage values are kept."
        ),
    )
    parser.add_argument(
        "--combined-removed",
        type=Path,
        help="Write all prior and room-exclusion removals in original row order",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace every requested output if it already exists",
    )
    return parser.parse_args(argv)


def read_csv_document(path: Path, label: str) -> CsvDocument:
    if not path.is_file():
        raise RoomExclusionError(f"{label} CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                fields = tuple(next(reader))
            except StopIteration as error:
                raise RoomExclusionError(f"{label} CSV is empty: {path}") from error
            if not fields or any(not field for field in fields):
                raise RoomExclusionError(
                    f"{label} CSV has an empty column name: {path}"
                )
            duplicates = sorted({field for field in fields if fields.count(field) > 1})
            if duplicates:
                raise RoomExclusionError(
                    f"{label} CSV has duplicate columns: " + ", ".join(duplicates)
                )
            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(fields):
                    raise RoomExclusionError(
                        f"{label} CSV line {line_number} has {len(values)} values; "
                        f"expected {len(fields)}."
                    )
                rows.append(dict(zip(fields, values)))
    except UnicodeError as error:
        raise RoomExclusionError(
            f"{label} CSV is not valid UTF-8: {path}: {error}"
        ) from error
    except csv.Error as error:
        raise RoomExclusionError(f"Could not parse {label} CSV {path}: {error}") from error
    except OSError as error:
        raise RoomExclusionError(f"Could not read {label} CSV {path}: {error}") from error
    return CsvDocument(path, fields, tuple(rows))


def parse_prior_spec(value: str) -> tuple[str, Path]:
    stage, separator, path_text = value.partition("=")
    if not separator or not stage or not path_text:
        raise RoomExclusionError(
            f"Invalid --prior-removal {value!r}; expected STAGE=CSV."
        )
    if not STAGE_NAME.fullmatch(stage):
        raise RoomExclusionError(
            f"Invalid prior-removal stage {stage!r}; use lowercase letters, "
            "digits, and underscores, starting with a letter."
        )
    return stage, Path(path_text)


def normalize_room_ids(values: Sequence[str]) -> tuple[str, ...]:
    if any(not value for value in values):
        raise RoomExclusionError("--room-id must not be blank.")
    duplicates = sorted({value for value in values if values.count(value) > 1})
    if duplicates:
        raise RoomExclusionError(
            "Duplicate --room-id value(s): " + ", ".join(repr(v) for v in duplicates)
        )
    return tuple(values)


def choose_key_fields(fields: Sequence[str]) -> tuple[str, ...]:
    available = set(fields)
    for candidate in KEY_CANDIDATES:
        if set(candidate) <= available:
            return candidate
    raise RoomExclusionError(
        "Transcript lacks a supported stable row key. Expected "
        "transcript_relative_path (or media_relative_path) plus segment_index."
    )


def stable_key(
    row: dict[str, str], fields: Sequence[str], label: str, line_number: int
) -> tuple[str, ...]:
    values = tuple(row[field] for field in fields)
    empty = [field for field, value in zip(fields, values) if not value]
    if empty:
        raise RoomExclusionError(
            f"{label} CSV line {line_number} has blank stable-key field(s): "
            + ", ".join(empty)
        )
    return values


def format_key(fields: Sequence[str], key: Sequence[str]) -> str:
    return ", ".join(f"{field}={value!r}" for field, value in zip(fields, key))


def index_rows(
    document: CsvDocument, fields: Sequence[str], label: str
) -> dict[tuple[str, ...], tuple[int, int, dict[str, str]]]:
    indexed: dict[tuple[str, ...], tuple[int, int, dict[str, str]]] = {}
    for position, row in enumerate(document.rows):
        line_number = position + 2
        key = stable_key(row, fields, label, line_number)
        if key in indexed:
            raise RoomExclusionError(
                f"{label} CSV has duplicate stable key at lines "
                f"{indexed[key][0]} and {line_number}: {format_key(fields, key)}"
            )
        indexed[key] = (line_number, position, row)
    return indexed


def validate_source_schema(document: CsvDocument, label: str) -> None:
    if ROOM_FIELD not in document.fieldnames:
        raise RoomExclusionError(
            f"{label} CSV is missing required column: {ROOM_FIELD}"
        )
    reserved = {REMOVAL_STAGE_FIELD, *ROOM_AUDIT_FIELDS} & set(document.fieldnames)
    if reserved:
        raise RoomExclusionError(
            f"{label} CSV uses reserved room-audit column(s): "
            + ", ".join(sorted(reserved))
        )


def validate_snapshot(
    candidate: dict[str, str],
    original: dict[str, str],
    source_fields: Sequence[str],
    label: str,
    line_number: int,
) -> None:
    for field in source_fields:
        if candidate[field] != original[field]:
            raise RoomExclusionError(
                f"{label} CSV line {line_number} has stale {field!r}: "
                f"expected {original[field]!r}, got {candidate[field]!r}."
            )


def validate_output_paths(
    input_paths: Sequence[Path], output_paths: Sequence[Path], overwrite: bool
) -> None:
    resolved_inputs = {path.resolve(strict=False) for path in input_paths}
    resolved_outputs = [path.resolve(strict=False) for path in output_paths]
    if len(resolved_outputs) != len(set(resolved_outputs)):
        raise RoomExclusionError("Every output path must be a different file.")
    collisions = [
        path
        for path, resolved in zip(output_paths, resolved_outputs)
        if resolved in resolved_inputs
    ]
    if collisions:
        raise RoomExclusionError(
            "Output paths must not replace an input CSV: "
            + ", ".join(str(path) for path in collisions)
        )
    for path in output_paths:
        if path.parent.exists() and not path.parent.is_dir():
            raise RoomExclusionError(f"Output parent is not a directory: {path.parent}")
        if path.exists() and not path.is_file():
            raise RoomExclusionError(f"Output target must be a regular file: {path}")
    if not overwrite:
        existing = [path for path in output_paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Room-exclusion output already exists: "
                + ", ".join(str(path) for path in existing)
                + ". Re-run with --overwrite to replace every output."
            )


def stage_csv(
    target: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, str]]
) -> Path:
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_name = output_file.name
            writer = csv.DictWriter(
                output_file,
                fieldnames=list(fieldnames),
                extrasaction="raise",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
            output_file.flush()
            os.fsync(output_file.fileno())
        return Path(temporary_name)
    except Exception:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
        raise


def commit_outputs(
    outputs: Sequence[tuple[Path, Sequence[str], Sequence[dict[str, str]]]]
) -> None:
    targets = tuple(output[0] for output in outputs)
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    backups: dict[Path, Path] = {}
    replaced: list[Path] = []
    try:
        for target, fields, rows in outputs:
            staged.append(stage_csv(target, fields, rows))
        for target in targets:
            if not target.exists():
                continue
            with tempfile.NamedTemporaryFile(
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".backup",
                delete=False,
            ) as backup_file:
                backup = Path(backup_file.name)
            try:
                shutil.copy2(target, backup)
            except Exception:
                backup.unlink(missing_ok=True)
                raise
            backups[target] = backup
        for staged_path, target in zip(staged, targets):
            os.replace(staged_path, target)
            replaced.append(target)
    except Exception as commit_error:
        rollback_errors: list[str] = []
        for target in reversed(replaced):
            backup = backups.get(target)
            try:
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
            except Exception as rollback_error:  # pragma: no cover
                rollback_errors.append(f"{target}: {rollback_error}")
        if rollback_errors:
            raise RoomExclusionError(
                "Room-exclusion commit failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from commit_error
        raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        for path in backups.values():
            path.unlink(missing_ok=True)


def build_room_removal_row(
    source_row: dict[str, str], source_line: int
) -> dict[str, str]:
    rendered = dict(source_row)
    rendered[REMOVAL_STAGE_FIELD] = ROOM_STAGE
    rendered["room_exclusion_source_csv_line"] = str(source_line)
    rendered["room_exclusion_room_id"] = source_row[ROOM_FIELD]
    rendered["room_exclusion_reason"] = ROOM_EXCLUSION_REASON
    return rendered


def build_combined_rows(
    original: CsvDocument,
    source: CsvDocument,
    priors: Sequence[PriorRemoval],
    room_removed_rows: Sequence[dict[str, str]],
    key_fields: Sequence[str],
) -> tuple[tuple[str, ...], list[dict[str, str]], int]:
    source_fields = original.fieldnames
    original_by_key = index_rows(original, key_fields, "Original transcript")
    source_by_key = index_rows(source, key_fields, "Source transcript")

    if source.fieldnames != source_fields:
        raise RoomExclusionError(
            "Source transcript schema/order does not exactly match the original transcript."
        )
    previous_position = -1
    for key, (line_number, position, row) in source_by_key.items():
        original_entry = original_by_key.get(key)
        if original_entry is None:
            raise RoomExclusionError(
                f"Source transcript line {line_number} has no original row: "
                f"{format_key(key_fields, key)}"
            )
        validate_snapshot(row, original_entry[2], source_fields, "Source transcript", line_number)
        if original_entry[1] <= previous_position:
            raise RoomExclusionError(
                "Source transcript rows are not in original transcript order at line "
                f"{line_number}: {format_key(key_fields, key)}"
            )
        previous_position = original_entry[1]

    metadata_fields: list[str] = [REMOVAL_STAGE_FIELD]
    prior_by_key: dict[tuple[str, ...], dict[str, str]] = {}
    for prior in priors:
        document = prior.document
        if document.fieldnames[: len(source_fields)] != source_fields:
            raise RoomExclusionError(
                f"Prior removal {document.path} must begin with the exact original "
                "transcript columns in their original order."
            )
        for field in document.fieldnames[len(source_fields) :]:
            if field not in metadata_fields:
                metadata_fields.append(field)
        for line_number, row in enumerate(document.rows, start=2):
            key = stable_key(row, key_fields, "Prior removal", line_number)
            if key in source_by_key:
                raise RoomExclusionError(
                    f"Prior removal {document.path} line {line_number} overlaps the "
                    f"source transcript: {format_key(key_fields, key)}"
                )
            if key in prior_by_key:
                raise RoomExclusionError(
                    f"Prior removal ledgers overlap at {document.path} line "
                    f"{line_number}: {format_key(key_fields, key)}"
                )
            original_entry = original_by_key.get(key)
            if original_entry is None:
                raise RoomExclusionError(
                    f"Prior removal {document.path} line {line_number} has no "
                    f"original row: {format_key(key_fields, key)}"
                )
            validate_snapshot(
                row, original_entry[2], source_fields, "Prior removal", line_number
            )
            stage = row.get(REMOVAL_STAGE_FIELD, "") or prior.fallback_stage
            if not STAGE_NAME.fullmatch(stage):
                raise RoomExclusionError(
                    f"Prior removal {document.path} line {line_number} has invalid "
                    f"removal stage {stage!r}."
                )
            rendered = dict(row)
            rendered[REMOVAL_STAGE_FIELD] = stage
            prior_by_key[key] = rendered

    missing = set(original_by_key) - set(source_by_key) - set(prior_by_key)
    extra_count = len(source_by_key) + len(prior_by_key) - len(original_by_key)
    if missing or extra_count:
        preview = ""
        if missing:
            key = min(missing, key=lambda item: original_by_key[item][1])
            preview = f" First missing row: {format_key(key_fields, key)}."
        raise RoomExclusionError(
            "Pre-room pipeline is not an exact original partition: "
            f"original={len(original_by_key)}, source={len(source_by_key)}, "
            f"prior_removed={len(prior_by_key)}.{preview}"
        )

    for field in ROOM_AUDIT_FIELDS:
        if field not in metadata_fields:
            metadata_fields.append(field)
    room_by_key: dict[tuple[str, ...], dict[str, str]] = {}
    for line_number, row in enumerate(room_removed_rows, start=2):
        key = stable_key(row, key_fields, "Room removed", line_number)
        room_by_key[key] = row

    final_removed_by_key = {**prior_by_key, **room_by_key}
    combined_fields = (*source_fields, *metadata_fields)
    combined_rows: list[dict[str, str]] = []
    for original_row in original.rows:
        key = tuple(original_row[field] for field in key_fields)
        removal = final_removed_by_key.get(key)
        if removal is None:
            continue
        combined_rows.append(
            {field: removal.get(field, "") for field in combined_fields}
        )
    return combined_fields, combined_rows, len(prior_by_key)


def exclude_transcript_rooms(
    source_transcript_csv: Path,
    cleaned_transcript_csv: Path,
    room_removed_csv: Path,
    room_ids: Sequence[str],
    *,
    original_transcript_csv: Path | None = None,
    prior_removals: Sequence[tuple[str, Path]] = (),
    combined_removed_csv: Path | None = None,
    overwrite: bool = False,
) -> RoomExclusionSummary:
    normalized_rooms = normalize_room_ids(room_ids)
    provenance_requested = bool(
        original_transcript_csv is not None
        or prior_removals
        or combined_removed_csv is not None
    )
    if provenance_requested and (
        original_transcript_csv is None or combined_removed_csv is None
    ):
        raise RoomExclusionError(
            "Provenance mode requires both --original-transcript and "
            "--combined-removed."
        )

    input_paths = [source_transcript_csv]
    if original_transcript_csv is not None:
        input_paths.append(original_transcript_csv)
    input_paths.extend(path for _, path in prior_removals)
    output_paths = [cleaned_transcript_csv, room_removed_csv]
    if combined_removed_csv is not None:
        output_paths.append(combined_removed_csv)
    validate_output_paths(input_paths, output_paths, overwrite)

    source = read_csv_document(source_transcript_csv, "Source transcript")
    validate_source_schema(source, "Source transcript")
    key_fields = choose_key_fields(source.fieldnames)
    index_rows(source, key_fields, "Source transcript")

    requested = set(normalized_rooms)
    available_counts = {room_id: 0 for room_id in normalized_rooms}
    cleaned_rows: list[dict[str, str]] = []
    room_removed_rows: list[dict[str, str]] = []
    for source_line, row in enumerate(source.rows, start=2):
        room_id = row[ROOM_FIELD]
        if room_id in requested:
            available_counts[room_id] += 1
            room_removed_rows.append(build_room_removal_row(row, source_line))
        else:
            cleaned_rows.append(row)
    missing_rooms = [room for room in normalized_rooms if available_counts[room] == 0]
    if missing_rooms:
        raise RoomExclusionError(
            "Requested room ID(s) have no rows in the source transcript: "
            + ", ".join(repr(room) for room in missing_rooms)
        )

    room_removed_fields = (
        *source.fieldnames,
        REMOVAL_STAGE_FIELD,
        *ROOM_AUDIT_FIELDS,
    )
    outputs: list[tuple[Path, Sequence[str], Sequence[dict[str, str]]]] = [
        (cleaned_transcript_csv, source.fieldnames, cleaned_rows),
        (room_removed_csv, room_removed_fields, room_removed_rows),
    ]
    combined_count: int | None = None
    prior_count = 0
    if provenance_requested:
        assert original_transcript_csv is not None
        assert combined_removed_csv is not None
        original = read_csv_document(original_transcript_csv, "Original transcript")
        validate_source_schema(original, "Original transcript")
        if choose_key_fields(original.fieldnames) != key_fields:
            raise RoomExclusionError(
                "Source and original transcripts do not select the same stable key fields."
            )
        prior_documents = [
            PriorRemoval(stage, read_csv_document(path, f"Prior removal {stage!r}"))
            for stage, path in prior_removals
        ]
        combined_fields, combined_rows, prior_count = build_combined_rows(
            original,
            source,
            prior_documents,
            room_removed_rows,
            key_fields,
        )
        combined_count = len(combined_rows)
        if len(cleaned_rows) + combined_count != len(original.rows):
            raise RoomExclusionError(
                "Final pipeline is not an exact original partition: "
                f"original={len(original.rows)}, cleaned={len(cleaned_rows)}, "
                f"combined_removed={combined_count}."
            )
        outputs.append((combined_removed_csv, combined_fields, combined_rows))

    commit_outputs(outputs)
    return RoomExclusionSummary(
        input_count=len(source.rows),
        excluded_count=len(room_removed_rows),
        cleaned_count=len(cleaned_rows),
        excluded_room_counts=tuple(
            (room, available_counts[room]) for room in normalized_rooms
        ),
        prior_removed_count=prior_count,
        combined_removed_count=combined_count,
        cleaned_output=cleaned_transcript_csv,
        room_removed_output=room_removed_csv,
        combined_removed_output=combined_removed_csv,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    prior_removals = [parse_prior_spec(value) for value in args.prior_removal]
    summary = exclude_transcript_rooms(
        source_transcript_csv=args.source_transcript_csv,
        cleaned_transcript_csv=args.cleaned_transcript_csv,
        room_removed_csv=args.room_removed_csv,
        room_ids=args.room_ids,
        original_transcript_csv=args.original_transcript,
        prior_removals=prior_removals,
        combined_removed_csv=args.combined_removed,
        overwrite=args.overwrite,
    )
    room_counts = ", ".join(
        f"{room_id}={count}" for room_id, count in summary.excluded_room_counts
    )
    print(
        "Room exclusion summary: "
        f"input={summary.input_count}, excluded={summary.excluded_count}, "
        f"cleaned={summary.cleaned_count}, rooms=[{room_counts}]"
    )
    if summary.combined_removed_count is not None:
        print(
            "Validated source partition: "
            f"prior_removed={summary.prior_removed_count}, "
            f"combined_removed={summary.combined_removed_count}"
        )
    print(f"Wrote: {summary.cleaned_output}")
    print(f"Wrote: {summary.room_removed_output}")
    if summary.combined_removed_output is not None:
        print(f"Wrote: {summary.combined_removed_output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RoomExclusionError, FileExistsError, OSError) as fatal_error:
        eprint(f"ERROR: {fatal_error}")
        raise SystemExit(2) from fatal_error
