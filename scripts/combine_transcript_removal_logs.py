#!/usr/bin/env python3
"""Combine the two transcript-review removal logs into one audited ledger.

The command treats the primary row-review output and the later off-task group
review output as a two-stage filtering pipeline.  It validates that both
stages are exact, ordered partitions of their inputs before writing a combined
removal log in the original transcript's row order.

Usage::

    python scripts/combine_transcript_removal_logs.py \
      ORIGINAL_TRANSCRIPT_CSV PRIMARY_CLEANED_CSV PRIMARY_REMOVED_CSV \
      FINAL_CLEANED_CSV OFF_TASK_REMOVED_CSV COMBINED_REMOVED_CSV \
      [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import os
import re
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

PRIMARY_AUDIT_FIELDS = (
    "source_row_number",
    "review_id",
    "review_rank",
    "review_priority",
    "recommended_action",
    "recommendation_reason",
    "confidence_group_id",
    "blocking_issue_types",
    "advisory_issue_types",
    "decision",
    "decision_reason",
    "decided_by",
    "decided_at_utc",
)

OFF_TASK_AUDIT_FIELDS = (
    "application_source_csv_line",
    "review_source_csv_line",
    "off_task_group_id",
    "off_task_category",
    "off_task_confidence",
    "off_task_recommendation",
    "off_task_selector_expression",
    "off_task_selected_segment_count",
    "off_task_selected_index_sha256",
    "off_task_rationale",
    "group_decision",
    "group_decision_reason",
    "group_decided_by",
    "group_decided_at_utc",
    "applied_decision_scope",
    "segment_override_decision",
    "segment_override_decision_reason",
    "segment_override_decided_by",
    "segment_override_decided_at_utc",
)

SEGMENT_OVERRIDE_AUDIT_FIELDS = (
    "segment_override_decision",
    "segment_override_decision_reason",
    "segment_override_decided_by",
    "segment_override_decided_at_utc",
)

REMOVAL_STAGE_FIELD = "removal_stage"
PRIMARY_STAGE = "primary_quality_review"
OFF_TASK_STAGE = "off_task_review"
POSITIVE_INTEGER = re.compile(r"[1-9][0-9]*\Z")


class RemovalLogCombinationError(ValueError):
    """An inconsistency that makes the combined removal ledger unsafe."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class IndexedRow:
    csv_line: int
    source_position: int
    row: dict[str, str]


@dataclass(frozen=True)
class CombinationSummary:
    original_count: int
    primary_removed_count: int
    primary_cleaned_count: int
    off_task_removed_count: int
    final_cleaned_count: int
    combined_removed_count: int
    combined_output: Path


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a two-stage transcript filtering pipeline and combine "
            "its primary and off-task removal logs."
        )
    )
    parser.add_argument("original_transcript_csv", type=Path)
    parser.add_argument("primary_cleaned_csv", type=Path)
    parser.add_argument("primary_removed_csv", type=Path)
    parser.add_argument("final_cleaned_csv", type=Path)
    parser.add_argument("off_task_removed_csv", type=Path)
    parser.add_argument("combined_removed_csv", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace the combined removal CSV if it exists",
    )
    return parser.parse_args(argv)


def read_csv_document(path: Path, label: str) -> CsvDocument:
    if not path.is_file():
        raise RemovalLogCombinationError(f"{label} CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                header = tuple(next(reader))
            except StopIteration as error:
                raise RemovalLogCombinationError(
                    f"{label} CSV is empty: {path}"
                ) from error
            if not header or any(not field for field in header):
                raise RemovalLogCombinationError(
                    f"{label} CSV has an empty column name: {path}"
                )
            duplicates = sorted(
                {field for field in header if header.count(field) > 1}
            )
            if duplicates:
                raise RemovalLogCombinationError(
                    f"{label} CSV has duplicate columns: " + ", ".join(duplicates)
                )

            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(header):
                    raise RemovalLogCombinationError(
                        f"{label} CSV line {line_number} has {len(values)} "
                        f"values; expected {len(header)}."
                    )
                rows.append(dict(zip(header, values)))
    except UnicodeError as error:
        raise RemovalLogCombinationError(
            f"{label} CSV is not valid UTF-8: {path}: {error}"
        ) from error
    except csv.Error as error:
        raise RemovalLogCombinationError(
            f"Could not parse {label} CSV {path}: {error}"
        ) from error
    except OSError as error:
        raise RemovalLogCombinationError(
            f"Could not read {label} CSV {path}: {error}"
        ) from error
    return CsvDocument(path, header, tuple(rows))


def validate_output_path(
    input_paths: Sequence[Path], output_path: Path, overwrite: bool
) -> None:
    resolved_output = output_path.resolve(strict=False)
    if resolved_output in {path.resolve(strict=False) for path in input_paths}:
        raise RemovalLogCombinationError(
            f"Combined output must not replace an input CSV: {output_path}"
        )
    if output_path.parent.exists() and not output_path.parent.is_dir():
        raise RemovalLogCombinationError(
            f"Output parent is not a directory: {output_path.parent}"
        )
    if output_path.exists() and not output_path.is_file():
        raise RemovalLogCombinationError(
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
    raise RemovalLogCombinationError(
        "Original transcript lacks a supported stable row key. Expected "
        "transcript_relative_path (or media_relative_path) and segment_index, "
        "preferably with study_id."
    )


def stable_key(
    row: dict[str, str],
    key_fields: Sequence[str],
    label: str,
    csv_line: int,
) -> tuple[str, ...]:
    values = tuple(row[field] for field in key_fields)
    blanks = [field for field, value in zip(key_fields, values) if not value]
    if blanks:
        raise RemovalLogCombinationError(
            f"{label} CSV line {csv_line} has blank stable-key field(s): "
            + ", ".join(blanks)
        )
    return values


def format_key(fields: Sequence[str], key: Sequence[str]) -> str:
    return ", ".join(
        f"{field}={value!r}" for field, value in zip(fields, key)
    )


def index_original(
    source: CsvDocument, key_fields: Sequence[str]
) -> dict[tuple[str, ...], IndexedRow]:
    indexed: dict[tuple[str, ...], IndexedRow] = {}
    for position, row in enumerate(source.rows):
        csv_line = position + 2
        key = stable_key(row, key_fields, "Original transcript", csv_line)
        if key in indexed:
            raise RemovalLogCombinationError(
                "Original transcript CSV has duplicate stable row key at lines "
                f"{indexed[key].csv_line} and {csv_line}: "
                f"{format_key(key_fields, key)}"
            )
        indexed[key] = IndexedRow(csv_line, position, row)
    return indexed


def require_exact_source_schema(
    document: CsvDocument, source_fields: Sequence[str], label: str
) -> None:
    if document.fieldnames != tuple(source_fields):
        raise RemovalLogCombinationError(
            f"{label} CSV source schema/order differs from the original transcript."
        )


def removal_metadata_fields(
    document: CsvDocument,
    source_fields: Sequence[str],
    required_fields: Sequence[str],
    label: str,
) -> tuple[str, ...]:
    source_prefix = tuple(source_fields)
    if document.fieldnames[: len(source_prefix)] != source_prefix:
        raise RemovalLogCombinationError(
            f"{label} CSV must begin with the original transcript columns in "
            "their exact order."
        )
    metadata = document.fieldnames[len(source_prefix) :]
    missing = [field for field in required_fields if field not in metadata]
    if missing:
        raise RemovalLogCombinationError(
            f"{label} CSV is missing required audit columns: " + ", ".join(missing)
        )
    if REMOVAL_STAGE_FIELD in metadata:
        raise RemovalLogCombinationError(
            f"{label} CSV audit columns unexpectedly contain reserved field "
            f"{REMOVAL_STAGE_FIELD!r}."
        )
    return metadata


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
            raise RemovalLogCombinationError(
                f"{label} CSV has duplicate stable row key at lines "
                f"{indexed[key].csv_line} and {csv_line}: "
                f"{format_key(key_fields, key)}"
            )
        original = original_by_key.get(key)
        if original is None:
            raise RemovalLogCombinationError(
                f"{label} CSV line {csv_line} has no matching original row: "
                f"{format_key(key_fields, key)}"
            )
        for field in source_fields:
            value = row[field]
            expected = original.row[field]
            if value != expected:
                raise RemovalLogCombinationError(
                    f"{label} CSV line {csv_line} has a stale source snapshot: "
                    f"{field}={value!r}, expected original line "
                    f"{original.csv_line} value {expected!r}."
                )
        if original.source_position <= previous_position:
            raise RemovalLogCombinationError(
                f"{label} CSV rows are not in original transcript order at "
                f"line {csv_line}: {format_key(key_fields, key)}"
            )
        previous_position = original.source_position
        indexed[key] = IndexedRow(csv_line, original.source_position, row)
    return indexed


def validate_partition(
    parent: dict[tuple[str, ...], IndexedRow],
    kept: dict[tuple[str, ...], IndexedRow],
    removed: dict[tuple[str, ...], IndexedRow],
    label: str,
    key_fields: Sequence[str],
) -> None:
    parent_keys = set(parent)
    kept_keys = set(kept)
    removed_keys = set(removed)
    overlap = kept_keys & removed_keys
    if overlap:
        key = min(overlap, key=lambda item: parent[item].source_position)
        raise RemovalLogCombinationError(
            f"{label} kept and removed rows overlap: "
            f"{format_key(key_fields, key)}"
        )
    union = kept_keys | removed_keys
    missing = parent_keys - union
    extras = union - parent_keys
    if missing:
        key = min(missing, key=lambda item: parent[item].source_position)
        raise RemovalLogCombinationError(
            f"{label} outputs omit {len(missing)} input row(s), beginning with "
            f"{format_key(key_fields, key)}."
        )
    if extras:  # Normally caught while validating against the original source.
        key = sorted(extras)[0]
        raise RemovalLogCombinationError(
            f"{label} outputs contain {len(extras)} unexpected row(s), including "
            f"{format_key(key_fields, key)}."
        )
    if len(kept) + len(removed) != len(parent):  # Defensive count invariant.
        raise RemovalLogCombinationError(
            f"{label} count mismatch: input={len(parent)}, kept={len(kept)}, "
            f"removed={len(removed)}."
        )


def parse_csv_line(value: str, context: str) -> int:
    if not POSITIVE_INTEGER.fullmatch(value):
        raise RemovalLogCombinationError(
            f"{context} must be a canonical positive integer; got {value!r}."
        )
    return int(value)


def validate_removal_metadata(
    primary_removed: dict[tuple[str, ...], IndexedRow],
    off_task_removed: dict[tuple[str, ...], IndexedRow],
    original_by_key: dict[tuple[str, ...], IndexedRow],
    primary_cleaned: dict[tuple[str, ...], IndexedRow],
    key_fields: Sequence[str],
) -> None:
    for key, indexed in primary_removed.items():
        logged_line = parse_csv_line(
            indexed.row["source_row_number"],
            f"Primary removed CSV line {indexed.csv_line} source_row_number",
        )
        expected_line = original_by_key[key].csv_line
        if logged_line != expected_line:
            raise RemovalLogCombinationError(
                f"Primary removed CSV line {indexed.csv_line} has stale "
                f"source_row_number {logged_line}; expected {expected_line}."
            )
        if indexed.row["decision"].strip().casefold() != "remove":
            raise RemovalLogCombinationError(
                f"Primary removed CSV line {indexed.csv_line} does not record "
                "decision='remove'."
            )

    for key, indexed in off_task_removed.items():
        application_line = parse_csv_line(
            indexed.row["application_source_csv_line"],
            f"Off-task removed CSV line {indexed.csv_line} "
            "application_source_csv_line",
        )
        expected_application_line = primary_cleaned[key].csv_line
        if application_line != expected_application_line:
            raise RemovalLogCombinationError(
                f"Off-task removed CSV line {indexed.csv_line} has stale "
                f"application_source_csv_line {application_line}; expected "
                f"{expected_application_line}."
            )
        review_line = parse_csv_line(
            indexed.row["review_source_csv_line"],
            f"Off-task removed CSV line {indexed.csv_line} review_source_csv_line",
        )
        expected_review_line = original_by_key[key].csv_line
        if review_line != expected_review_line:
            raise RemovalLogCombinationError(
                f"Off-task removed CSV line {indexed.csv_line} has stale "
                f"review_source_csv_line {review_line}; expected "
                f"{expected_review_line}."
            )
        validate_off_task_removal_decision(indexed.row, indexed.csv_line)

    overlap = set(primary_removed) & set(off_task_removed)
    if overlap:
        key = min(overlap, key=lambda item: original_by_key[item].source_position)
        raise RemovalLogCombinationError(
            "Primary and off-task removal logs overlap at source row "
            f"{original_by_key[key].csv_line}: {format_key(key_fields, key)}"
        )


def validate_off_task_removal_decision(
    row: dict[str, str], csv_line: int
) -> None:
    """Require one internally consistent effective remove decision.

    Rows can be removed either by a whole-group ``remove`` decision or from a
    mixed, deferred group by a per-segment ``remove`` override.  Keeping the
    two cases disjoint prevents a stale or hand-edited log from obscuring which
    human decision actually removed a transcript row.
    """

    group_decision = row["group_decision"].strip().casefold()
    decision_scope = row["applied_decision_scope"].strip().casefold()
    override_decision = row["segment_override_decision"].strip().casefold()
    override_metadata_present = any(
        row[field].strip() for field in SEGMENT_OVERRIDE_AUDIT_FIELDS
    )

    if decision_scope == "group":
        if group_decision != "remove":
            raise RemovalLogCombinationError(
                f"Off-task removed CSV line {csv_line} has inconsistent group "
                f"decision metadata: applied_decision_scope='group' requires "
                "group_decision='remove'."
            )
        if override_metadata_present:
            populated = [
                field
                for field in SEGMENT_OVERRIDE_AUDIT_FIELDS
                if row[field].strip()
            ]
            raise RemovalLogCombinationError(
                f"Off-task removed CSV line {csv_line} has inconsistent group "
                "decision metadata: whole-group removal requires blank segment "
                "override fields; populated " + ", ".join(populated) + "."
            )
        return

    if decision_scope == "segment_override":
        if group_decision != "defer" or override_decision != "remove":
            raise RemovalLogCombinationError(
                f"Off-task removed CSV line {csv_line} has inconsistent segment "
                "override metadata: applied_decision_scope='segment_override' "
                "requires group_decision='defer' and "
                "segment_override_decision='remove'."
            )
        return

    raise RemovalLogCombinationError(
        f"Off-task removed CSV line {csv_line} has invalid "
        f"applied_decision_scope {row['applied_decision_scope']!r}; expected "
        "exactly 'group' or 'segment_override'."
    )


def render_combined_rows(
    original: CsvDocument,
    key_fields: Sequence[str],
    primary_removed: dict[tuple[str, ...], IndexedRow],
    off_task_removed: dict[tuple[str, ...], IndexedRow],
    primary_metadata: Sequence[str],
    off_task_metadata: Sequence[str],
) -> list[dict[str, str]]:
    blank_primary = {field: "" for field in primary_metadata}
    blank_off_task = {field: "" for field in off_task_metadata}
    rendered: list[dict[str, str]] = []
    for csv_line, source_row in enumerate(original.rows, start=2):
        key = stable_key(source_row, key_fields, "Original transcript", csv_line)
        primary = primary_removed.get(key)
        off_task = off_task_removed.get(key)
        if primary is None and off_task is None:
            continue
        row = dict(source_row)
        row[REMOVAL_STAGE_FIELD] = (
            PRIMARY_STAGE if primary is not None else OFF_TASK_STAGE
        )
        row.update(blank_primary)
        row.update(blank_off_task)
        selected = primary if primary is not None else off_task
        assert selected is not None
        metadata_fields = (
            primary_metadata if primary is not None else off_task_metadata
        )
        for field in metadata_fields:
            row[field] = selected.row[field]
        rendered.append(row)
    return rendered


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


def combine_removal_logs(
    original_transcript_csv: Path,
    primary_cleaned_csv: Path,
    primary_removed_csv: Path,
    final_cleaned_csv: Path,
    off_task_removed_csv: Path,
    combined_removed_csv: Path,
    overwrite: bool = False,
) -> CombinationSummary:
    input_paths = (
        original_transcript_csv,
        primary_cleaned_csv,
        primary_removed_csv,
        final_cleaned_csv,
        off_task_removed_csv,
    )
    validate_output_path(input_paths, combined_removed_csv, overwrite)

    original = read_csv_document(original_transcript_csv, "Original transcript")
    primary_cleaned_doc = read_csv_document(
        primary_cleaned_csv, "Primary cleaned transcript"
    )
    primary_removed_doc = read_csv_document(
        primary_removed_csv, "Primary removed"
    )
    final_cleaned_doc = read_csv_document(final_cleaned_csv, "Final cleaned transcript")
    off_task_removed_doc = read_csv_document(
        off_task_removed_csv, "Off-task removed"
    )

    source_fields = original.fieldnames
    if REMOVAL_STAGE_FIELD in source_fields:
        raise RemovalLogCombinationError(
            f"Original transcript already contains reserved output column "
            f"{REMOVAL_STAGE_FIELD!r}."
        )
    require_exact_source_schema(
        primary_cleaned_doc, source_fields, "Primary cleaned transcript"
    )
    require_exact_source_schema(
        final_cleaned_doc, source_fields, "Final cleaned transcript"
    )
    primary_metadata = removal_metadata_fields(
        primary_removed_doc,
        source_fields,
        PRIMARY_AUDIT_FIELDS,
        "Primary removed",
    )
    off_task_metadata = removal_metadata_fields(
        off_task_removed_doc,
        source_fields,
        OFF_TASK_AUDIT_FIELDS,
        "Off-task removed",
    )
    metadata_overlap = set(primary_metadata) & set(off_task_metadata)
    if metadata_overlap:
        raise RemovalLogCombinationError(
            "Primary and off-task removal logs have ambiguous overlapping audit "
            "columns: " + ", ".join(sorted(metadata_overlap))
        )

    key_fields = choose_key_fields(source_fields)
    original_by_key = index_original(original, key_fields)
    primary_cleaned = validate_rows_against_original(
        primary_cleaned_doc,
        "Primary cleaned transcript",
        source_fields,
        key_fields,
        original_by_key,
    )
    primary_removed = validate_rows_against_original(
        primary_removed_doc,
        "Primary removed",
        source_fields,
        key_fields,
        original_by_key,
    )
    final_cleaned = validate_rows_against_original(
        final_cleaned_doc,
        "Final cleaned transcript",
        source_fields,
        key_fields,
        original_by_key,
    )
    off_task_removed = validate_rows_against_original(
        off_task_removed_doc,
        "Off-task removed",
        source_fields,
        key_fields,
        original_by_key,
    )

    # Check the cross-log overlap explicitly so a mislabeled row produces the
    # most useful error rather than only a downstream partition error.
    overlap = set(primary_removed) & set(off_task_removed)
    if overlap:
        key = min(overlap, key=lambda item: original_by_key[item].source_position)
        raise RemovalLogCombinationError(
            "Primary and off-task removal logs overlap at source row "
            f"{original_by_key[key].csv_line}: {format_key(key_fields, key)}"
        )

    validate_partition(
        original_by_key,
        primary_cleaned,
        primary_removed,
        "Primary review stage",
        key_fields,
    )
    validate_partition(
        primary_cleaned,
        final_cleaned,
        off_task_removed,
        "Off-task review stage",
        key_fields,
    )
    validate_removal_metadata(
        primary_removed,
        off_task_removed,
        original_by_key,
        primary_cleaned,
        key_fields,
    )

    combined_rows = render_combined_rows(
        original,
        key_fields,
        primary_removed,
        off_task_removed,
        primary_metadata,
        off_task_metadata,
    )
    expected_combined_count = len(primary_removed) + len(off_task_removed)
    if len(combined_rows) != expected_combined_count:
        raise RemovalLogCombinationError(
            "Combined removal count mismatch: expected "
            f"{expected_combined_count}, rendered {len(combined_rows)}."
        )
    if len(final_cleaned) + len(combined_rows) != len(original.rows):
        raise RemovalLogCombinationError(
            "Final pipeline count mismatch: "
            f"original={len(original.rows)}, final_cleaned={len(final_cleaned)}, "
            f"combined_removed={len(combined_rows)}."
        )

    output_fields = (
        *source_fields,
        REMOVAL_STAGE_FIELD,
        *primary_metadata,
        *off_task_metadata,
    )
    combined_removed_csv.parent.mkdir(parents=True, exist_ok=True)
    staged = stage_csv(combined_removed_csv, output_fields, combined_rows)
    try:
        os.replace(staged, combined_removed_csv)
    finally:
        staged.unlink(missing_ok=True)

    return CombinationSummary(
        original_count=len(original.rows),
        primary_removed_count=len(primary_removed),
        primary_cleaned_count=len(primary_cleaned),
        off_task_removed_count=len(off_task_removed),
        final_cleaned_count=len(final_cleaned),
        combined_removed_count=len(combined_rows),
        combined_output=combined_removed_csv,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = combine_removal_logs(
        original_transcript_csv=args.original_transcript_csv,
        primary_cleaned_csv=args.primary_cleaned_csv,
        primary_removed_csv=args.primary_removed_csv,
        final_cleaned_csv=args.final_cleaned_csv,
        off_task_removed_csv=args.off_task_removed_csv,
        combined_removed_csv=args.combined_removed_csv,
        overwrite=args.overwrite,
    )
    print(
        "Transcript removal-log summary: "
        f"original={summary.original_count}, "
        f"primary_removed={summary.primary_removed_count}, "
        f"primary_cleaned={summary.primary_cleaned_count}, "
        f"off_task_removed={summary.off_task_removed_count}, "
        f"final_cleaned={summary.final_cleaned_count}, "
        f"combined_removed={summary.combined_removed_count}"
    )
    print(f"Wrote: {summary.combined_output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RemovalLogCombinationError, FileExistsError, OSError) as fatal_error:
        eprint(f"ERROR: {fatal_error}")
        raise SystemExit(2) from fatal_error
