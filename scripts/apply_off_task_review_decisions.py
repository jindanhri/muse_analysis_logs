#!/usr/bin/env python3
"""Apply completed off-task group decisions to a transcript CSV.

The source transcript is expected to be the row-preserving output produced
after the first, per-segment review pass.  The off-task group and segment CSVs
are treated as immutable review snapshots: every candidate row and every
recomputable group summary must still agree before any output is replaced.

Usage::

    python scripts/apply_off_task_review_decisions.py \
      SOURCE_TRANSCRIPT_CSV OFF_TASK_GROUPS_CSV OFF_TASK_SEGMENTS_CSV \
      GROUP_DECISIONS_CSV CLEANED_TRANSCRIPT_CSV REMOVED_ROWS_CSV \
      [--segment-overrides SEGMENT_OVERRIDES_CSV] \
      [--overwrite]

By default, every group decision must be ``keep`` or ``remove``.  The optional
segment-override ledger supports a deliberately deferred mixed group: every
candidate in that group must receive exactly one auditable ``keep`` or
``remove`` override before the application is allowed to proceed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Sequence


KEY_FIELDS = ("study_id", "transcript_relative_path", "segment_index")
SEGMENT_PREFIX_FIELDS = ("group_id", "source_csv_line")
REQUIRED_SOURCE_SNAPSHOT_FIELDS = {
    *KEY_FIELDS,
    "study_room_id",
    "participant_id",
    "participant_session_id",
    "publisher_identity",
    "media_relative_path",
    "text",
    "recording_start_sec",
    "recording_end_sec",
    "absolute_start_ns",
    "absolute_end_ns",
    "absolute_start_utc",
    "absolute_end_utc",
    "task_grid",
    "task_asset",
}

REQUIRED_GROUP_FIELDS = {
    "group_id",
    "category",
    "confidence",
    "recommendation",
    "study_ids",
    "study_room_id",
    "participant_ids",
    "participant_session_ids",
    "publisher_identity",
    "media_relative_paths",
    "transcript_relative_path",
    "selector_expression",
    "expected_path_row_count",
    "selector_matched_row_count",
    "primary_removed_count",
    "selected_segment_count",
    "selected_index_sha256",
    "selected_segment_index_ranges",
    "source_csv_line_ranges",
    "recording_start_sec_min",
    "recording_end_sec_max",
    "absolute_start_ns_min",
    "absolute_end_ns_max",
    "absolute_start_utc_min",
    "absolute_end_utc_max",
    "task_grids",
    "task_assets",
    "rationale",
    "representative_texts",
}
REQUIRED_DECISION_FIELDS = {"group_id", "decision"}
DECISION_AUDIT_FIELDS = (
    "decision_reason",
    "decided_by",
    "decided_at_utc",
)

# This exact, deliberately compact schema lets a human decision be joined to
# one immutable review candidate without depending on a basename or a shifted
# application-time CSV line.  The original review line and text are retained
# as stale-ledger checks; KEY_FIELDS remain the actual stable row key.
SEGMENT_OVERRIDE_FIELDS = (
    "group_id",
    "review_source_csv_line",
    "study_id",
    "transcript_relative_path",
    "segment_index",
    "text",
    "decision",
    "decision_reason",
    "decided_by",
    "decided_at_utc",
)

REMOVAL_REVIEW_FIELDS = (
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

NONNEGATIVE_INTEGER = re.compile(r"(?:0|[1-9][0-9]*)\Z")
POSITIVE_INTEGER = re.compile(r"[1-9][0-9]*\Z")


class OffTaskApplicationError(ValueError):
    """A validation error that makes group decisions unsafe to apply."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class CandidateRecord:
    segment_csv_line: int
    review_source_csv_line: int
    segment_index: int
    key: tuple[str, str, str]
    group_id: str
    snapshot: dict[str, str]
    source_csv_line: int
    source_row: dict[str, str]


@dataclass(frozen=True)
class OffTaskApplicationSummary:
    input_count: int
    group_count: int
    reviewed_segment_count: int
    kept_group_count: int
    kept_reviewed_segment_count: int
    removed_group_count: int
    mixed_group_count: int
    segment_override_count: int
    segment_override_kept_count: int
    segment_override_removed_count: int
    removed_count: int
    cleaned_count: int
    cleaned_output: Path
    removed_output: Path


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply complete keep/remove off-task group decisions while "
            "validating the reviewed group and segment snapshots."
        )
    )
    parser.add_argument("source_transcript_csv", type=Path)
    parser.add_argument("off_task_groups_csv", type=Path)
    parser.add_argument("off_task_segments_csv", type=Path)
    parser.add_argument("group_decisions_csv", type=Path)
    parser.add_argument("cleaned_transcript_csv", type=Path)
    parser.add_argument("removed_rows_csv", type=Path)
    parser.add_argument(
        "--segment-overrides",
        type=Path,
        metavar="SEGMENT_OVERRIDES_CSV",
        help=(
            "Apply complete per-segment keep/remove overrides to groups whose "
            "group decision is defer"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace both output CSVs if they already exist",
    )
    return parser.parse_args(argv)


def read_csv_document(path: Path, label: str) -> CsvDocument:
    if not path.is_file():
        raise OffTaskApplicationError(f"{label} CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                raw_header = next(reader)
            except StopIteration as error:
                raise OffTaskApplicationError(
                    f"{label} CSV is empty: {path}"
                ) from error

            fieldnames = tuple(raw_header)
            if not fieldnames or any(not field for field in fieldnames):
                raise OffTaskApplicationError(
                    f"{label} CSV has an empty column name: {path}"
                )
            duplicates = sorted(
                {field for field in fieldnames if fieldnames.count(field) > 1}
            )
            if duplicates:
                raise OffTaskApplicationError(
                    f"{label} CSV has duplicate columns: " + ", ".join(duplicates)
                )

            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(fieldnames):
                    raise OffTaskApplicationError(
                        f"{label} CSV line {line_number} has {len(values)} "
                        f"values; expected {len(fieldnames)}."
                    )
                rows.append(dict(zip(fieldnames, values)))
    except UnicodeError as error:
        raise OffTaskApplicationError(
            f"{label} CSV is not valid UTF-8: {path}: {error}"
        ) from error
    except csv.Error as error:
        raise OffTaskApplicationError(
            f"Could not parse {label} CSV {path}: {error}"
        ) from error
    except OSError as error:
        raise OffTaskApplicationError(
            f"Could not read {label} CSV {path}: {error}"
        ) from error
    return CsvDocument(path, fieldnames, tuple(rows))


def require_fields(document: CsvDocument, required: set[str], label: str) -> None:
    missing = sorted(required - set(document.fieldnames))
    if missing:
        raise OffTaskApplicationError(
            f"{label} CSV is missing required columns: " + ", ".join(missing)
        )


def parse_nonnegative_integer(value: str, context: str) -> int:
    if not NONNEGATIVE_INTEGER.fullmatch(value):
        raise OffTaskApplicationError(
            f"{context} must be a canonical non-negative integer; got {value!r}."
        )
    return int(value)


def parse_positive_integer(value: str, context: str) -> int:
    if not POSITIVE_INTEGER.fullmatch(value):
        raise OffTaskApplicationError(
            f"{context} must be a canonical positive integer; got {value!r}."
        )
    return int(value)


def parse_finite_decimal(value: str, context: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as error:
        raise OffTaskApplicationError(
            f"{context} must be a finite decimal; got {value!r}."
        ) from error
    if not parsed.is_finite():
        raise OffTaskApplicationError(
            f"{context} must be a finite decimal; got {value!r}."
        )
    return parsed


def stable_key(row: dict[str, str], label: str, line_number: int) -> tuple[str, str, str]:
    values = tuple(row[field] for field in KEY_FIELDS)
    empty = [field for field, value in zip(KEY_FIELDS, values) if not value]
    if empty:
        raise OffTaskApplicationError(
            f"{label} CSV line {line_number} has blank stable-key field(s): "
            + ", ".join(empty)
        )
    parse_nonnegative_integer(
        row["segment_index"], f"{label} CSV line {line_number} segment_index"
    )
    return values  # type: ignore[return-value]


def format_key(key: Sequence[str]) -> str:
    return ", ".join(
        f"{field}={value!r}" for field, value in zip(KEY_FIELDS, key)
    )


def index_source(
    source: CsvDocument,
) -> dict[tuple[str, str, str], tuple[int, dict[str, str]]]:
    require_fields(source, REQUIRED_SOURCE_SNAPSHOT_FIELDS, "Source transcript")
    collisions = sorted(set(source.fieldnames) & set(REMOVAL_REVIEW_FIELDS))
    if collisions:
        raise OffTaskApplicationError(
            "Source transcript CSV uses reserved removal-log columns: "
            + ", ".join(collisions)
        )
    indexed: dict[tuple[str, str, str], tuple[int, dict[str, str]]] = {}
    for line_number, row in enumerate(source.rows, start=2):
        key = stable_key(row, "Source transcript", line_number)
        if key in indexed:
            raise OffTaskApplicationError(
                "Source transcript CSV has duplicate stable row key at lines "
                f"{indexed[key][0]} and {line_number}: {format_key(key)}"
            )
        indexed[key] = (line_number, row)
    return indexed


def index_groups(
    groups: CsvDocument,
) -> dict[str, tuple[int, dict[str, str]]]:
    require_fields(groups, REQUIRED_GROUP_FIELDS, "Off-task groups")
    indexed: dict[str, tuple[int, dict[str, str]]] = {}
    for line_number, row in enumerate(groups.rows, start=2):
        group_id = row["group_id"]
        if not group_id:
            raise OffTaskApplicationError(
                f"Off-task groups CSV line {line_number} has a blank group_id."
            )
        if group_id != group_id.strip():
            raise OffTaskApplicationError(
                f"Off-task groups CSV line {line_number} has surrounding "
                f"whitespace in group_id {group_id!r}."
            )
        if group_id in indexed:
            raise OffTaskApplicationError(
                f"Off-task groups CSV has duplicate group_id {group_id!r} at "
                f"lines {indexed[group_id][0]} and {line_number}."
            )
        indexed[group_id] = (line_number, row)
    return indexed


def load_and_validate_candidates(
    source: CsvDocument,
    source_by_key: dict[tuple[str, str, str], tuple[int, dict[str, str]]],
    segments: CsvDocument,
    groups_by_id: dict[str, tuple[int, dict[str, str]]],
) -> tuple[
    dict[str, list[CandidateRecord]],
    dict[tuple[str, str, str], CandidateRecord],
]:
    expected_header = (*SEGMENT_PREFIX_FIELDS, *source.fieldnames)
    if segments.fieldnames != expected_header:
        raise OffTaskApplicationError(
            "Off-task segments CSV schema is stale: expected exactly "
            f"{list(expected_header)!r}, found {list(segments.fieldnames)!r}."
        )

    by_group: dict[str, list[CandidateRecord]] = {
        group_id: [] for group_id in groups_by_id
    }
    by_key: dict[tuple[str, str, str], CandidateRecord] = {}
    original_lines: dict[int, int] = {}
    for segment_csv_line, row in enumerate(segments.rows, start=2):
        group_id = row["group_id"]
        if not group_id:
            raise OffTaskApplicationError(
                f"Off-task segments CSV line {segment_csv_line} has a blank group_id."
            )
        if group_id not in groups_by_id:
            raise OffTaskApplicationError(
                f"Off-task segments CSV line {segment_csv_line} references "
                f"unknown group_id {group_id!r}."
            )
        review_source_line = parse_positive_integer(
            row["source_csv_line"],
            f"Off-task segments CSV line {segment_csv_line} source_csv_line",
        )
        if review_source_line < 2:
            raise OffTaskApplicationError(
                f"Off-task segments CSV line {segment_csv_line} has invalid "
                f"source_csv_line {review_source_line}; data rows begin at line 2."
            )
        previous_segment_line = original_lines.get(review_source_line)
        if previous_segment_line is not None:
            raise OffTaskApplicationError(
                "Off-task segments CSV has duplicate source_csv_line "
                f"{review_source_line} at lines {previous_segment_line} and "
                f"{segment_csv_line}."
            )
        original_lines[review_source_line] = segment_csv_line

        snapshot = {field: row[field] for field in source.fieldnames}
        key = stable_key(snapshot, "Off-task segments", segment_csv_line)
        previous = by_key.get(key)
        if previous is not None:
            raise OffTaskApplicationError(
                "Off-task segment groups overlap (or duplicate a candidate) at "
                f"lines {previous.segment_csv_line} and {segment_csv_line}: "
                f"{format_key(key)}"
            )
        source_entry = source_by_key.get(key)
        if source_entry is None:
            raise OffTaskApplicationError(
                f"Off-task segments CSV line {segment_csv_line} has no matching "
                f"source transcript row: {format_key(key)}"
            )
        source_csv_line, source_row = source_entry
        stale_fields = [
            field
            for field in source.fieldnames
            if snapshot[field] != source_row[field]
        ]
        if stale_fields:
            field = stale_fields[0]
            raise OffTaskApplicationError(
                f"Off-task segments CSV line {segment_csv_line} is stale: "
                f"{field}={snapshot[field]!r} does not match source line "
                f"{source_csv_line} value {source_row[field]!r}."
            )

        candidate = CandidateRecord(
            segment_csv_line=segment_csv_line,
            review_source_csv_line=review_source_line,
            segment_index=parse_nonnegative_integer(
                snapshot["segment_index"],
                f"Off-task segments CSV line {segment_csv_line} segment_index",
            ),
            key=key,
            group_id=group_id,
            snapshot=snapshot,
            source_csv_line=source_csv_line,
            source_row=source_row,
        )
        by_key[key] = candidate
        by_group[group_id].append(candidate)
    return by_group, by_key


def index_fingerprint(indices: Iterable[int]) -> str:
    rendered = ",".join(str(index) for index in sorted(indices))
    return hashlib.sha256(rendered.encode("ascii")).hexdigest()


def compressed_ranges(values: Iterable[int]) -> str:
    ordered = sorted(set(values))
    if not ordered:
        return ""
    rendered: list[str] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        rendered.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    rendered.append(str(start) if start == previous else f"{start}-{previous}")
    return ";".join(rendered)


def joined_values(records: Sequence[CandidateRecord], field: str) -> str:
    return ";".join(
        sorted({record.snapshot[field] for record in records if record.snapshot[field]})
    )


def value_sort_key(value: str) -> tuple[int, int | str]:
    if re.fullmatch(r"-?[0-9]+", value.strip()):
        return (0, int(value.strip()))
    return (1, value)


def validate_representative_texts(
    group_id: str,
    group_line: int,
    rendered: str,
    records: Sequence[CandidateRecord],
) -> None:
    try:
        parsed = json.loads(rendered)
    except (json.JSONDecodeError, TypeError) as error:
        raise OffTaskApplicationError(
            f"Off-task groups CSV line {group_line} group {group_id!r} has "
            f"invalid representative_texts JSON: {error}."
        ) from error
    if not isinstance(parsed, list) or not parsed:
        raise OffTaskApplicationError(
            f"Off-task groups CSV line {group_line} group {group_id!r} must "
            "contain a non-empty representative_texts JSON list."
        )
    by_index: dict[int, list[CandidateRecord]] = {}
    for record in records:
        by_index.setdefault(record.segment_index, []).append(record)
    seen: set[int] = set()
    for position, item in enumerate(parsed, start=1):
        if not isinstance(item, dict):
            raise OffTaskApplicationError(
                f"Group {group_id!r} representative {position} must be an object."
            )
        if set(item) != {"segment_index", "text"}:
            raise OffTaskApplicationError(
                f"Group {group_id!r} representative {position} must contain "
                "exactly segment_index and text."
            )
        index_value = item["segment_index"]
        if isinstance(index_value, bool) or not isinstance(index_value, int) or index_value < 0:
            raise OffTaskApplicationError(
                f"Group {group_id!r} representative {position} has invalid "
                f"segment_index {index_value!r}."
            )
        if not isinstance(item["text"], str):
            raise OffTaskApplicationError(
                f"Group {group_id!r} representative {position} text must be a string."
            )
        if index_value in seen:
            raise OffTaskApplicationError(
                f"Group {group_id!r} repeats representative segment_index "
                f"{index_value}."
            )
        seen.add(index_value)
        matches = by_index.get(index_value, [])
        if len(matches) != 1 or matches[0].snapshot["text"] != item["text"]:
            raise OffTaskApplicationError(
                f"Off-task groups CSV line {group_line} is stale: group "
                f"{group_id!r} representative segment {index_value} does not "
                "match its selected-segment snapshot."
            )


def validate_group_snapshots(
    groups_by_id: dict[str, tuple[int, dict[str, str]]],
    candidates_by_group: dict[str, list[CandidateRecord]],
) -> None:
    for group_id, (group_line, group_row) in groups_by_id.items():
        records = candidates_by_group[group_id]
        if not records:
            raise OffTaskApplicationError(
                f"Off-task group {group_id!r} has no selected segment rows."
            )

        count = len(records)
        first_recording = min(
            records,
            key=lambda record: (
                parse_finite_decimal(
                    record.snapshot["recording_start_sec"],
                    f"Group {group_id!r} recording_start_sec",
                ),
                record.review_source_csv_line,
            ),
        )
        last_recording = max(
            records,
            key=lambda record: (
                parse_finite_decimal(
                    record.snapshot["recording_end_sec"],
                    f"Group {group_id!r} recording_end_sec",
                ),
                -record.review_source_csv_line,
            ),
        )
        first_absolute = min(
            records,
            key=lambda record: parse_nonnegative_integer(
                record.snapshot["absolute_start_ns"],
                f"Group {group_id!r} absolute_start_ns",
            ),
        )
        last_absolute = max(
            records,
            key=lambda record: parse_nonnegative_integer(
                record.snapshot["absolute_end_ns"],
                f"Group {group_id!r} absolute_end_ns",
            ),
        )
        expected = {
            "study_ids": joined_values(records, "study_id"),
            "study_room_id": joined_values(records, "study_room_id"),
            "participant_ids": joined_values(records, "participant_id"),
            "participant_session_ids": joined_values(records, "participant_session_id"),
            "publisher_identity": joined_values(records, "publisher_identity"),
            "media_relative_paths": joined_values(records, "media_relative_path"),
            "transcript_relative_path": joined_values(records, "transcript_relative_path"),
            "selected_segment_count": str(count),
            "selected_index_sha256": index_fingerprint(
                record.segment_index for record in records
            ),
            "selected_segment_index_ranges": compressed_ranges(
                record.segment_index for record in records
            ),
            "source_csv_line_ranges": compressed_ranges(
                record.review_source_csv_line for record in records
            ),
            "recording_start_sec_min": first_recording.snapshot["recording_start_sec"],
            "recording_end_sec_max": last_recording.snapshot["recording_end_sec"],
            "absolute_start_ns_min": first_absolute.snapshot["absolute_start_ns"],
            "absolute_end_ns_max": last_absolute.snapshot["absolute_end_ns"],
            "absolute_start_utc_min": first_absolute.snapshot["absolute_start_utc"],
            "absolute_end_utc_max": last_absolute.snapshot["absolute_end_utc"],
            "task_grids": ";".join(
                sorted(
                    {record.snapshot["task_grid"] for record in records},
                    key=value_sort_key,
                )
            ),
            "task_assets": ";".join(
                sorted(
                    {
                        record.snapshot["task_asset"]
                        for record in records
                        if record.snapshot["task_asset"]
                    }
                )
            ),
        }
        for field, expected_value in expected.items():
            if group_row[field] != expected_value:
                raise OffTaskApplicationError(
                    f"Off-task groups CSV line {group_line} is stale: group "
                    f"{group_id!r} {field}={group_row[field]!r}, expected "
                    f"{expected_value!r} from the segment snapshot."
                )

        expected_path_count = parse_nonnegative_integer(
            group_row["expected_path_row_count"],
            f"Off-task groups CSV line {group_line} expected_path_row_count",
        )
        selector_count = parse_nonnegative_integer(
            group_row["selector_matched_row_count"],
            f"Off-task groups CSV line {group_line} selector_matched_row_count",
        )
        primary_removed = parse_nonnegative_integer(
            group_row["primary_removed_count"],
            f"Off-task groups CSV line {group_line} primary_removed_count",
        )
        if selector_count - primary_removed != count:
            raise OffTaskApplicationError(
                f"Off-task groups CSV line {group_line} is stale: selector "
                f"count {selector_count} minus primary removed {primary_removed} "
                f"does not equal {count} selected segments."
            )
        if selector_count > expected_path_count:
            raise OffTaskApplicationError(
                f"Off-task groups CSV line {group_line} is invalid: selector "
                f"count {selector_count} exceeds path-row count {expected_path_count}."
            )
        validate_representative_texts(
            group_id,
            group_line,
            group_row["representative_texts"],
            records,
        )


def index_completed_decisions(
    decisions: CsvDocument,
    groups_by_id: dict[str, tuple[int, dict[str, str]]],
    *,
    allow_defer: bool = False,
) -> dict[str, dict[str, str]]:
    require_fields(decisions, REQUIRED_DECISION_FIELDS, "Group decisions")
    indexed: dict[str, dict[str, str]] = {}
    for line_number, row in enumerate(decisions.rows, start=2):
        group_id = row["group_id"]
        if not group_id:
            raise OffTaskApplicationError(
                f"Group decisions CSV line {line_number} has a blank group_id."
            )
        if group_id in indexed:
            raise OffTaskApplicationError(
                f"Group decisions CSV has more than one decision for group_id "
                f"{group_id!r}."
            )
        if group_id not in groups_by_id:
            raise OffTaskApplicationError(
                f"Group decisions CSV line {line_number} references unknown "
                f"group_id {group_id!r}."
            )
        decision = row["decision"].strip().casefold()
        allowed = {"keep", "remove", "defer"} if allow_defer else {"keep", "remove"}
        if decision not in allowed:
            expected = "keep, remove, or defer" if allow_defer else "keep or remove"
            raise OffTaskApplicationError(
                f"Group decisions CSV line {line_number} has unresolved/invalid "
                f"decision {row['decision']!r}; expected exactly {expected}."
            )
        normalized = dict(row)
        normalized["decision"] = decision
        indexed[group_id] = normalized

    missing = sorted(set(groups_by_id) - set(indexed))
    if missing:
        preview = ", ".join(repr(group_id) for group_id in missing[:5])
        suffix = "" if len(missing) <= 5 else f" (and {len(missing) - 5} more)"
        raise OffTaskApplicationError(
            "Every off-task group requires exactly one decision; missing "
            f"{preview}{suffix}."
        )
    return indexed


def index_segment_overrides(
    overrides: CsvDocument,
    candidates_by_group: dict[str, list[CandidateRecord]],
    candidates_by_key: dict[tuple[str, str, str], CandidateRecord],
    decisions_by_id: dict[str, dict[str, str]],
) -> dict[tuple[str, str, str], dict[str, str]]:
    """Validate and index complete overrides for every deferred group.

    A supplied ledger is not a general exception mechanism.  It may contain
    rows only for groups explicitly left at ``defer``, and it must cover each
    candidate in every such group exactly once.  The redundant review line
    and text snapshot make an accidentally reused or hand-edited ledger fail
    closed before any output is staged.
    """

    if overrides.fieldnames != SEGMENT_OVERRIDE_FIELDS:
        raise OffTaskApplicationError(
            "Segment overrides CSV schema is stale: expected exactly "
            f"{list(SEGMENT_OVERRIDE_FIELDS)!r}, found "
            f"{list(overrides.fieldnames)!r}."
        )

    indexed: dict[tuple[str, str, str], dict[str, str]] = {}
    line_by_key: dict[tuple[str, str, str], int] = {}
    for line_number, row in enumerate(overrides.rows, start=2):
        group_id = row["group_id"]
        if not group_id:
            raise OffTaskApplicationError(
                f"Segment overrides CSV line {line_number} has a blank group_id."
            )
        if group_id not in decisions_by_id:
            raise OffTaskApplicationError(
                f"Segment overrides CSV line {line_number} references unknown "
                f"group_id {group_id!r}."
            )
        if decisions_by_id[group_id]["decision"] != "defer":
            raise OffTaskApplicationError(
                f"Segment overrides CSV line {line_number} targets resolved "
                f"group {group_id!r}; overrides are allowed only for groups "
                "whose decision is defer."
            )

        key = stable_key(row, "Segment overrides", line_number)
        if key in indexed:
            raise OffTaskApplicationError(
                "Segment overrides CSV has more than one override for candidate "
                f"key {format_key(key)} at lines {line_by_key[key]} and "
                f"{line_number}."
            )
        candidate = candidates_by_key.get(key)
        if candidate is None:
            raise OffTaskApplicationError(
                f"Segment overrides CSV line {line_number} has an unknown or "
                f"stale candidate key: {format_key(key)}"
            )
        if candidate.group_id != group_id:
            raise OffTaskApplicationError(
                f"Segment overrides CSV line {line_number} has stale group_id "
                f"{group_id!r} for {format_key(key)}; the reviewed candidate "
                f"belongs to {candidate.group_id!r}."
            )

        review_source_line = parse_positive_integer(
            row["review_source_csv_line"],
            f"Segment overrides CSV line {line_number} review_source_csv_line",
        )
        if review_source_line != candidate.review_source_csv_line:
            raise OffTaskApplicationError(
                f"Segment overrides CSV line {line_number} is stale: "
                f"review_source_csv_line={review_source_line}, expected "
                f"{candidate.review_source_csv_line}."
            )
        if row["text"] != candidate.snapshot["text"]:
            raise OffTaskApplicationError(
                f"Segment overrides CSV line {line_number} is stale: text "
                "does not match the reviewed candidate snapshot."
            )

        decision = row["decision"].strip().casefold()
        if decision not in {"keep", "remove"}:
            raise OffTaskApplicationError(
                f"Segment overrides CSV line {line_number} has unresolved/invalid "
                f"decision {row['decision']!r}; expected exactly keep or remove."
            )
        normalized = dict(row)
        normalized["decision"] = decision
        indexed[key] = normalized
        line_by_key[key] = line_number

    deferred_groups = {
        group_id
        for group_id, decision_row in decisions_by_id.items()
        if decision_row["decision"] == "defer"
    }
    for group_id in sorted(deferred_groups):
        missing = [
            candidate
            for candidate in candidates_by_group[group_id]
            if candidate.key not in indexed
        ]
        if missing:
            preview = "; ".join(format_key(candidate.key) for candidate in missing[:3])
            suffix = "" if len(missing) <= 3 else f" (and {len(missing) - 3} more)"
            raise OffTaskApplicationError(
                f"Deferred group {group_id!r} requires exactly one segment "
                f"override for every candidate; missing {preview}{suffix}."
            )

    return indexed


def validate_output_paths(
    input_paths: Sequence[Path],
    output_paths: Sequence[Path],
    overwrite: bool,
) -> None:
    resolved_inputs = {path.resolve(strict=False) for path in input_paths}
    resolved_outputs = [path.resolve(strict=False) for path in output_paths]
    if len(set(resolved_outputs)) != len(resolved_outputs):
        raise OffTaskApplicationError(
            "Cleaned and removed-row outputs must be different files."
        )
    collisions = [
        path
        for path, resolved in zip(output_paths, resolved_outputs)
        if resolved in resolved_inputs
    ]
    if collisions:
        raise OffTaskApplicationError(
            "Output paths must not replace an input CSV: "
            + ", ".join(str(path) for path in collisions)
        )
    for path in output_paths:
        if path.parent.exists() and not path.parent.is_dir():
            raise OffTaskApplicationError(
                f"Output parent is not a directory: {path.parent}"
            )
        if path.exists() and not path.is_file():
            raise OffTaskApplicationError(
                f"Output target must be a regular file: {path}"
            )
    if not overwrite:
        existing = [path for path in output_paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Off-task review output already exists: "
                + ", ".join(str(path) for path in existing)
                + ". Re-run with --overwrite to replace both files."
            )


def audit_value(row: dict[str, str], field: str) -> str:
    return row.get(field, "")


def render_removal_row(
    source_row: dict[str, str],
    source_csv_line: int,
    candidate: CandidateRecord,
    group_row: dict[str, str],
    decision_row: dict[str, str],
    segment_override_row: dict[str, str] | None = None,
) -> dict[str, str]:
    rendered = dict(source_row)
    rendered.update(
        {
            "application_source_csv_line": str(source_csv_line),
            "review_source_csv_line": str(candidate.review_source_csv_line),
            "off_task_group_id": candidate.group_id,
            "off_task_category": group_row["category"],
            "off_task_confidence": group_row["confidence"],
            "off_task_recommendation": group_row["recommendation"],
            "off_task_selector_expression": group_row["selector_expression"],
            "off_task_selected_segment_count": group_row["selected_segment_count"],
            "off_task_selected_index_sha256": group_row["selected_index_sha256"],
            "off_task_rationale": group_row["rationale"],
            "group_decision": decision_row["decision"],
            "group_decision_reason": audit_value(decision_row, "decision_reason"),
            "group_decided_by": audit_value(decision_row, "decided_by"),
            "group_decided_at_utc": audit_value(decision_row, "decided_at_utc"),
            "applied_decision_scope": (
                "segment_override" if segment_override_row is not None else "group"
            ),
            "segment_override_decision": (
                segment_override_row["decision"] if segment_override_row else ""
            ),
            "segment_override_decision_reason": (
                audit_value(segment_override_row, "decision_reason")
                if segment_override_row
                else ""
            ),
            "segment_override_decided_by": (
                audit_value(segment_override_row, "decided_by")
                if segment_override_row
                else ""
            ),
            "segment_override_decided_at_utc": (
                audit_value(segment_override_row, "decided_at_utc")
                if segment_override_row
                else ""
            ),
        }
    )
    return rendered


def stage_csv(
    target: Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict[str, str]],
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
    cleaned_output: Path,
    removed_output: Path,
    source_fields: Sequence[str],
    cleaned_rows: Sequence[dict[str, str]],
    removed_rows: Sequence[dict[str, str]],
) -> None:
    targets = (cleaned_output, removed_output)
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
    removed_fields = [*source_fields, *REMOVAL_REVIEW_FIELDS]
    staged: list[Path] = []
    backups: dict[Path, Path] = {}
    replaced: list[Path] = []
    try:
        staged.append(stage_csv(cleaned_output, source_fields, cleaned_rows))
        staged.append(stage_csv(removed_output, removed_fields, removed_rows))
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
            raise OffTaskApplicationError(
                "Off-task review output commit failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from commit_error
        raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        for path in backups.values():
            path.unlink(missing_ok=True)


def apply_off_task_review_decisions(
    source_transcript_csv: Path,
    off_task_groups_csv: Path,
    off_task_segments_csv: Path,
    group_decisions_csv: Path,
    cleaned_transcript_csv: Path,
    removed_rows_csv: Path,
    overwrite: bool = False,
    segment_overrides_csv: Path | None = None,
) -> OffTaskApplicationSummary:
    required_input_paths = (
        source_transcript_csv,
        off_task_groups_csv,
        off_task_segments_csv,
        group_decisions_csv,
    )
    input_paths = (
        *required_input_paths,
        *((segment_overrides_csv,) if segment_overrides_csv is not None else ()),
    )
    output_paths = (cleaned_transcript_csv, removed_rows_csv)
    validate_output_paths(input_paths, output_paths, overwrite)

    source = read_csv_document(source_transcript_csv, "Source transcript")
    groups = read_csv_document(off_task_groups_csv, "Off-task groups")
    segments = read_csv_document(off_task_segments_csv, "Off-task segments")
    decisions = read_csv_document(group_decisions_csv, "Group decisions")
    source_by_key = index_source(source)
    groups_by_id = index_groups(groups)
    candidates_by_group, candidates_by_key = load_and_validate_candidates(
        source, source_by_key, segments, groups_by_id
    )
    validate_group_snapshots(groups_by_id, candidates_by_group)
    decisions_by_id = index_completed_decisions(
        decisions,
        groups_by_id,
        allow_defer=segment_overrides_csv is not None,
    )
    overrides_by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    if segment_overrides_csv is not None:
        overrides = read_csv_document(segment_overrides_csv, "Segment overrides")
        overrides_by_key = index_segment_overrides(
            overrides,
            candidates_by_group,
            candidates_by_key,
            decisions_by_id,
        )

    cleaned_rows: list[dict[str, str]] = []
    removed_rows: list[dict[str, str]] = []
    for source_csv_line, source_row in enumerate(source.rows, start=2):
        key = stable_key(source_row, "Source transcript", source_csv_line)
        candidate = candidates_by_key.get(key)
        if candidate is None:
            cleaned_rows.append(source_row)
            continue
        decision_row = decisions_by_id[candidate.group_id]
        segment_override_row = overrides_by_key.get(key)
        effective_decision = (
            segment_override_row["decision"]
            if decision_row["decision"] == "defer" and segment_override_row is not None
            else decision_row["decision"]
        )
        if effective_decision == "keep":
            cleaned_rows.append(source_row)
            continue
        group_row = groups_by_id[candidate.group_id][1]
        removed_rows.append(
            render_removal_row(
                source_row,
                source_csv_line,
                candidate,
                group_row,
                decision_row,
                segment_override_row,
            )
        )

    commit_outputs(
        cleaned_transcript_csv,
        removed_rows_csv,
        source.fieldnames,
        cleaned_rows,
        removed_rows,
    )
    removed_groups = {
        group_id
        for group_id, decision in decisions_by_id.items()
        if decision["decision"] == "remove"
    }
    mixed_groups = {
        group_id
        for group_id, decision in decisions_by_id.items()
        if decision["decision"] == "defer"
    }
    fully_kept_groups = {
        group_id
        for group_id, decision in decisions_by_id.items()
        if decision["decision"] == "keep"
    }
    override_removed_count = sum(
        1 for row in overrides_by_key.values() if row["decision"] == "remove"
    )
    override_kept_count = len(overrides_by_key) - override_removed_count
    removed_reviewed_count = sum(
        len(candidates_by_group[group_id]) for group_id in removed_groups
    ) + override_removed_count
    kept_reviewed_segments = len(candidates_by_key) - removed_reviewed_count
    return OffTaskApplicationSummary(
        input_count=len(source.rows),
        group_count=len(groups.rows),
        reviewed_segment_count=len(segments.rows),
        kept_group_count=len(fully_kept_groups),
        kept_reviewed_segment_count=kept_reviewed_segments,
        removed_group_count=len(removed_groups),
        mixed_group_count=len(mixed_groups),
        segment_override_count=len(overrides_by_key),
        segment_override_kept_count=override_kept_count,
        segment_override_removed_count=override_removed_count,
        removed_count=len(removed_rows),
        cleaned_count=len(cleaned_rows),
        cleaned_output=cleaned_transcript_csv,
        removed_output=removed_rows_csv,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = apply_off_task_review_decisions(
        source_transcript_csv=args.source_transcript_csv,
        off_task_groups_csv=args.off_task_groups_csv,
        off_task_segments_csv=args.off_task_segments_csv,
        group_decisions_csv=args.group_decisions_csv,
        cleaned_transcript_csv=args.cleaned_transcript_csv,
        removed_rows_csv=args.removed_rows_csv,
        overwrite=args.overwrite,
        segment_overrides_csv=args.segment_overrides,
    )
    print(
        "Off-task review summary: "
        f"input={summary.input_count}, "
        f"groups={summary.group_count}, "
        f"reviewed_segments={summary.reviewed_segment_count}, "
        f"groups_kept={summary.kept_group_count}, "
        f"reviewed_segments_kept={summary.kept_reviewed_segment_count}, "
        f"groups_removed={summary.removed_group_count}, "
        f"groups_mixed={summary.mixed_group_count}, "
        f"segment_overrides={summary.segment_override_count}, "
        f"overrides_kept={summary.segment_override_kept_count}, "
        f"overrides_removed={summary.segment_override_removed_count}, "
        f"removed={summary.removed_count}, "
        f"cleaned={summary.cleaned_count}"
    )
    print(f"Wrote: {summary.cleaned_output}")
    print(f"Wrote: {summary.removed_output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OffTaskApplicationError, FileExistsError, OSError) as fatal_error:
        eprint(f"ERROR: {fatal_error}")
        raise SystemExit(2) from fatal_error
