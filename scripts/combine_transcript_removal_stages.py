#!/usr/bin/env python3
"""Combine any number of transcript removal stages into one audited ledger.

Every removal input must begin with the original transcript columns in their
exact order.  The command proves that the final cleaned transcript and all
removal ledgers form a disjoint, row-preserving partition of the original
transcript before atomically writing the combined log.

Usage::

    python scripts/combine_transcript_removal_stages.py \
      ORIGINAL_TRANSCRIPT.csv FINAL_CLEANED.csv COMBINED_REMOVED.csv \
      --removal primary_quality_review=PRIMARY_REMOVED.csv \
      --removal off_task_review=OFF_TASK_REMOVED.csv \
      [--removal sparse_speaker_review=SPARSE_REMOVED.csv ...] \
      [--overwrite]

If an input row already has a nonblank ``removal_stage``, that value is
preserved.  Otherwise, the stage supplied in ``STAGE=CSV`` is used.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import tempfile
from collections import Counter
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
REMOVAL_STAGE_FIELD = "removal_stage"
STAGE_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")


class RemovalStageCombinationError(ValueError):
    """An inconsistency that makes the combined ledger unsafe to write."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class RemovalInput:
    fallback_stage: str
    document: CsvDocument


@dataclass(frozen=True)
class IndexedRow:
    csv_line: int
    original_position: int
    row: dict[str, str]


@dataclass(frozen=True)
class CombinationSummary:
    original_count: int
    final_cleaned_count: int
    combined_removed_count: int
    stage_counts: tuple[tuple[str, int], ...]
    combined_output: Path


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate an exact cleaned/removed transcript partition and combine "
            "any number of audited removal ledgers."
        )
    )
    parser.add_argument("original_transcript_csv", type=Path)
    parser.add_argument("final_cleaned_csv", type=Path)
    parser.add_argument("combined_removed_csv", type=Path)
    parser.add_argument(
        "--removal",
        action="append",
        required=True,
        metavar="STAGE=CSV",
        help=(
            "Removal ledger and fallback removal_stage; repeat once per stage. "
            "Existing nonblank removal_stage values are preserved."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace the combined removal CSV if it exists",
    )
    return parser.parse_args(argv)


def parse_removal_spec(value: str) -> tuple[str, Path]:
    stage, separator, path_text = value.partition("=")
    if not separator or not stage or not path_text:
        raise RemovalStageCombinationError(
            f"Invalid --removal {value!r}; expected STAGE=CSV."
        )
    if not STAGE_NAME.fullmatch(stage):
        raise RemovalStageCombinationError(
            f"Invalid removal stage {stage!r}; use lowercase letters, digits, "
            "and underscores, starting with a letter."
        )
    return stage, Path(path_text)


def read_csv_document(path: Path, label: str) -> CsvDocument:
    if not path.is_file():
        raise RemovalStageCombinationError(f"{label} CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                fields = tuple(next(reader))
            except StopIteration as error:
                raise RemovalStageCombinationError(
                    f"{label} CSV is empty: {path}"
                ) from error
            if not fields or any(not field for field in fields):
                raise RemovalStageCombinationError(
                    f"{label} CSV has an empty column name: {path}"
                )
            duplicates = sorted(
                {field for field in fields if fields.count(field) > 1}
            )
            if duplicates:
                raise RemovalStageCombinationError(
                    f"{label} CSV has duplicate columns: " + ", ".join(duplicates)
                )

            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(fields):
                    raise RemovalStageCombinationError(
                        f"{label} CSV line {line_number} has {len(values)} values; "
                        f"expected {len(fields)}."
                    )
                rows.append(dict(zip(fields, values)))
    except UnicodeError as error:
        raise RemovalStageCombinationError(
            f"{label} CSV is not valid UTF-8: {path}: {error}"
        ) from error
    except csv.Error as error:
        raise RemovalStageCombinationError(
            f"Could not parse {label} CSV {path}: {error}"
        ) from error
    except OSError as error:
        raise RemovalStageCombinationError(
            f"Could not read {label} CSV {path}: {error}"
        ) from error
    return CsvDocument(path, fields, tuple(rows))


def validate_output_path(
    input_paths: Sequence[Path], output_path: Path, overwrite: bool
) -> None:
    resolved_output = output_path.resolve(strict=False)
    if resolved_output in {path.resolve(strict=False) for path in input_paths}:
        raise RemovalStageCombinationError(
            f"Combined output must not replace an input CSV: {output_path}"
        )
    if output_path.parent.exists() and not output_path.parent.is_dir():
        raise RemovalStageCombinationError(
            f"Output parent is not a directory: {output_path.parent}"
        )
    if output_path.exists() and not output_path.is_file():
        raise RemovalStageCombinationError(
            f"Output target must be a regular file: {output_path}"
        )
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Combined removal output already exists: {output_path}. "
            "Re-run with --overwrite to replace it."
        )


def choose_key_fields(source_fields: Sequence[str]) -> tuple[str, ...]:
    available = set(source_fields)
    for candidate in KEY_CANDIDATES:
        if set(candidate) <= available:
            return candidate
    raise RemovalStageCombinationError(
        "Original transcript lacks a supported stable row key. Expected "
        "transcript_relative_path (or media_relative_path) plus segment_index, "
        "preferably with study_id."
    )


def stable_key(
    row: dict[str, str],
    key_fields: Sequence[str],
    label: str,
    csv_line: int,
) -> tuple[str, ...]:
    values = tuple(row[field] for field in key_fields)
    blank_fields = [
        field for field, value in zip(key_fields, values) if not value
    ]
    if blank_fields:
        raise RemovalStageCombinationError(
            f"{label} CSV line {csv_line} has blank stable-key field(s): "
            + ", ".join(blank_fields)
        )
    return values


def format_key(fields: Sequence[str], key: Sequence[str]) -> str:
    return ", ".join(
        f"{field}={value!r}" for field, value in zip(fields, key)
    )


def index_original(
    original: CsvDocument, key_fields: Sequence[str]
) -> dict[tuple[str, ...], IndexedRow]:
    indexed: dict[tuple[str, ...], IndexedRow] = {}
    for position, row in enumerate(original.rows):
        csv_line = position + 2
        key = stable_key(row, key_fields, "Original transcript", csv_line)
        if key in indexed:
            raise RemovalStageCombinationError(
                "Original transcript CSV has duplicate stable row key at lines "
                f"{indexed[key].csv_line} and {csv_line}: "
                f"{format_key(key_fields, key)}"
            )
        indexed[key] = IndexedRow(csv_line, position, row)
    return indexed


def require_cleaned_schema(
    cleaned: CsvDocument, source_fields: Sequence[str]
) -> None:
    if cleaned.fieldnames != tuple(source_fields):
        raise RemovalStageCombinationError(
            "Final cleaned CSV schema/order must exactly match the original "
            "transcript."
        )


def removal_metadata_fields(
    removal: CsvDocument, source_fields: Sequence[str], label: str
) -> tuple[str, ...]:
    source_prefix = tuple(source_fields)
    if removal.fieldnames[: len(source_prefix)] != source_prefix:
        raise RemovalStageCombinationError(
            f"{label} CSV must begin with the original transcript columns in "
            "their exact order."
        )
    return removal.fieldnames[len(source_prefix) :]


def validate_rows_against_original(
    document: CsvDocument,
    label: str,
    source_fields: Sequence[str],
    key_fields: Sequence[str],
    original_by_key: dict[tuple[str, ...], IndexedRow],
) -> dict[tuple[str, ...], IndexedRow]:
    indexed: dict[tuple[str, ...], IndexedRow] = {}
    previous_position = -1
    for csv_line, row in enumerate(document.rows, start=2):
        key = stable_key(row, key_fields, label, csv_line)
        if key in indexed:
            raise RemovalStageCombinationError(
                f"{label} CSV has duplicate stable row key at lines "
                f"{indexed[key].csv_line} and {csv_line}: "
                f"{format_key(key_fields, key)}"
            )
        original = original_by_key.get(key)
        if original is None:
            raise RemovalStageCombinationError(
                f"{label} CSV line {csv_line} has no matching original row: "
                f"{format_key(key_fields, key)}"
            )
        for field in source_fields:
            value = row[field]
            expected = original.row[field]
            if value != expected:
                raise RemovalStageCombinationError(
                    f"{label} CSV line {csv_line} has a stale source snapshot: "
                    f"{field}={value!r}, expected original line "
                    f"{original.csv_line} value {expected!r}."
                )
        if original.original_position <= previous_position:
            raise RemovalStageCombinationError(
                f"{label} CSV rows are not in original transcript order at "
                f"line {csv_line}: {format_key(key_fields, key)}"
            )
        previous_position = original.original_position
        indexed[key] = IndexedRow(csv_line, original.original_position, row)
    return indexed


def effective_stage(row: dict[str, str], fallback: str, context: str) -> str:
    existing = row.get(REMOVAL_STAGE_FIELD, "")
    stage = existing if existing else fallback
    if not STAGE_NAME.fullmatch(stage):
        raise RemovalStageCombinationError(
            f"{context} has invalid removal_stage {stage!r}; use lowercase "
            "letters, digits, and underscores, starting with a letter."
        )
    return stage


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


def combine_removal_stages(
    original_transcript_csv: Path,
    final_cleaned_csv: Path,
    combined_removed_csv: Path,
    removals: Sequence[tuple[str, Path]],
    overwrite: bool = False,
) -> CombinationSummary:
    if not removals:
        raise RemovalStageCombinationError(
            "At least one removal ledger is required."
        )
    for stage, _path in removals:
        if not STAGE_NAME.fullmatch(stage):
            raise RemovalStageCombinationError(
                f"Invalid removal stage {stage!r}; use lowercase letters, "
                "digits, and underscores, starting with a letter."
            )

    removal_paths = tuple(path for _stage, path in removals)
    input_paths = (original_transcript_csv, final_cleaned_csv, *removal_paths)
    validate_output_path(input_paths, combined_removed_csv, overwrite)

    original = read_csv_document(original_transcript_csv, "Original transcript")
    final_cleaned = read_csv_document(final_cleaned_csv, "Final cleaned")
    removal_inputs = tuple(
        RemovalInput(
            stage,
            read_csv_document(path, f"Removal[{stage}]"),
        )
        for stage, path in removals
    )

    source_fields = original.fieldnames
    if REMOVAL_STAGE_FIELD in source_fields:
        raise RemovalStageCombinationError(
            f"Original transcript already contains reserved output column "
            f"{REMOVAL_STAGE_FIELD!r}."
        )
    require_cleaned_schema(final_cleaned, source_fields)
    key_fields = choose_key_fields(source_fields)
    original_by_key = index_original(original, key_fields)
    cleaned_by_key = validate_rows_against_original(
        final_cleaned,
        "Final cleaned",
        source_fields,
        key_fields,
        original_by_key,
    )

    union_metadata: list[str] = []
    removed_by_key: dict[tuple[str, ...], tuple[dict[str, str], str]] = {}
    removal_origin: dict[tuple[str, ...], tuple[str, int]] = {}
    for removal_input in removal_inputs:
        label = f"Removal[{removal_input.fallback_stage}]"
        metadata = removal_metadata_fields(
            removal_input.document, source_fields, label
        )
        for field in metadata:
            if field != REMOVAL_STAGE_FIELD and field not in union_metadata:
                union_metadata.append(field)

        indexed = validate_rows_against_original(
            removal_input.document,
            label,
            source_fields,
            key_fields,
            original_by_key,
        )
        for key, indexed_row in indexed.items():
            if key in cleaned_by_key:
                raise RemovalStageCombinationError(
                    f"{label} CSV line {indexed_row.csv_line} overlaps the final "
                    f"cleaned transcript: {format_key(key_fields, key)}"
                )
            if key in removed_by_key:
                prior_label, prior_line = removal_origin[key]
                raise RemovalStageCombinationError(
                    f"Removal ledgers overlap: {prior_label} CSV line "
                    f"{prior_line} and {label} CSV line {indexed_row.csv_line}: "
                    f"{format_key(key_fields, key)}"
                )
            stage = effective_stage(
                indexed_row.row,
                removal_input.fallback_stage,
                f"{label} CSV line {indexed_row.csv_line}",
            )
            removed_by_key[key] = (indexed_row.row, stage)
            removal_origin[key] = (label, indexed_row.csv_line)

    partition_keys = set(cleaned_by_key) | set(removed_by_key)
    missing = set(original_by_key) - partition_keys
    if missing:
        first = min(
            missing, key=lambda key: original_by_key[key].original_position
        )
        raise RemovalStageCombinationError(
            "Final cleaned transcript and removal ledgers do not form a "
            f"complete original partition; {len(missing)} row(s) are missing, "
            f"beginning with {format_key(key_fields, first)}."
        )
    if len(cleaned_by_key) + len(removed_by_key) != len(original_by_key):
        raise RemovalStageCombinationError(
            "Final transcript partition count mismatch: "
            f"original={len(original_by_key)}, "
            f"final_cleaned={len(cleaned_by_key)}, "
            f"removed={len(removed_by_key)}."
        )

    output_fields = (
        *source_fields,
        REMOVAL_STAGE_FIELD,
        *union_metadata,
    )
    combined_rows: list[dict[str, str]] = []
    stage_counts: Counter[str] = Counter()
    for original_row in original.rows:
        key = tuple(original_row[field] for field in key_fields)
        selected = removed_by_key.get(key)
        if selected is None:
            continue
        removal_row, stage = selected
        rendered = {field: "" for field in output_fields}
        rendered.update(original_row)
        rendered[REMOVAL_STAGE_FIELD] = stage
        for field in union_metadata:
            rendered[field] = removal_row.get(field, "")
        combined_rows.append(rendered)
        stage_counts[stage] += 1

    if len(combined_rows) != len(removed_by_key):  # Defensive invariant.
        raise RemovalStageCombinationError(
            "Combined removal rendering count does not match validated removals."
        )

    combined_removed_csv.parent.mkdir(parents=True, exist_ok=True)
    staged = stage_csv(combined_removed_csv, output_fields, combined_rows)
    try:
        os.replace(staged, combined_removed_csv)
    finally:
        staged.unlink(missing_ok=True)

    return CombinationSummary(
        original_count=len(original.rows),
        final_cleaned_count=len(final_cleaned.rows),
        combined_removed_count=len(combined_rows),
        stage_counts=tuple(stage_counts.items()),
        combined_output=combined_removed_csv,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    removals = tuple(parse_removal_spec(value) for value in args.removal)
    summary = combine_removal_stages(
        original_transcript_csv=args.original_transcript_csv,
        final_cleaned_csv=args.final_cleaned_csv,
        combined_removed_csv=args.combined_removed_csv,
        removals=removals,
        overwrite=args.overwrite,
    )
    stage_counts = ", ".join(
        f"{stage}={count}" for stage, count in summary.stage_counts
    )
    print(
        "Transcript removal-stage summary: "
        f"original={summary.original_count}, "
        f"final_cleaned={summary.final_cleaned_count}, "
        f"combined_removed={summary.combined_removed_count}, "
        f"stages=[{stage_counts}]"
    )
    print(f"Wrote: {summary.combined_output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RemovalStageCombinationError, FileExistsError, OSError) as fatal_error:
        eprint(f"ERROR: {fatal_error}")
        raise SystemExit(2) from fatal_error
