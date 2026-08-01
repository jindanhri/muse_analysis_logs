#!/usr/bin/env python3
"""Apply completed human review decisions to a transcript CSV.

Only rows explicitly marked ``remove`` are excluded.  Reviewed ``keep`` rows
and source rows that were never placed in the review queue are copied without
modification and in their original order.

Usage::

    python scripts/apply_transcript_review_decisions.py \
      ORIGINAL_TRANSCRIPT_CSV REVIEW_QUEUE_CSV DECISIONS_CSV \
      CLEANED_TRANSCRIPT_CSV REMOVED_ROWS_CSV [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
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

REQUIRED_QUEUE_FIELDS = {"review_id", "transcript_relative_path", "segment_index"}
REQUIRED_DECISION_FIELDS = {"review_id", "decision"}

# These values are copied from the source transcript into the review queue.  If
# a field exists in both files, require it to still describe the same row before
# applying a human decision made from that snapshot.
EXACT_SNAPSHOT_FIELDS = (
    "study_id",
    "study_room_id",
    "participant_id",
    "publisher_identity",
    "media_relative_path",
    "transcript_relative_path",
    "segment_index",
    "text",
    "absolute_start_utc",
    "absolute_end_utc",
    "task_grid",
    "task_asset",
    "crosses_task_boundary",
)

NUMERIC_SNAPSHOT_FIELDS = (
    "recording_start_sec",
    "recording_end_sec",
    "absolute_start_ns",
    "absolute_end_ns",
    "absolute_start_ms",
    "absolute_end_ms",
    "avg_logprob",
    "task_period_index",
    "task_start_ns",
    "task_end_ns",
    "task_start_ms",
    "task_end_ms",
    "task_overlap_ns",
    "task_overlap_sec",
)

DECISION_IDENTITY_FIELDS = (
    "study_id",
    "study_room_id",
    "transcript_relative_path",
    "media_relative_path",
    "segment_index",
)

REMOVAL_REVIEW_FIELDS = (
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


class ReviewApplicationError(ValueError):
    """A validation error that makes review decisions unsafe to apply."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class ReviewApplicationSummary:
    input_count: int
    queued_count: int
    kept_reviewed_count: int
    removed_count: int
    cleaned_count: int
    cleaned_output: Path
    removed_output: Path


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply complete keep/remove review decisions while validating the "
            "reviewed source-row snapshots."
        )
    )
    parser.add_argument("original_transcript_csv", type=Path)
    parser.add_argument("review_queue_csv", type=Path)
    parser.add_argument("decisions_csv", type=Path)
    parser.add_argument("cleaned_transcript_csv", type=Path)
    parser.add_argument("removed_rows_csv", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace both output CSVs if they already exist",
    )
    return parser.parse_args(argv)


def read_csv_document(path: Path, label: str) -> CsvDocument:
    if not path.is_file():
        raise ReviewApplicationError(f"{label} CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                raw_header = next(reader)
            except StopIteration as exc:
                raise ReviewApplicationError(f"{label} CSV is empty: {path}") from exc

            fieldnames = tuple(raw_header)
            if not fieldnames or any(not name for name in fieldnames):
                raise ReviewApplicationError(
                    f"{label} CSV has an empty column name: {path}"
                )
            duplicate_fields = sorted(
                {name for name in fieldnames if fieldnames.count(name) > 1}
            )
            if duplicate_fields:
                raise ReviewApplicationError(
                    f"{label} CSV has duplicate columns: "
                    + ", ".join(duplicate_fields)
                )

            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(fieldnames):
                    raise ReviewApplicationError(
                        f"{label} CSV line {line_number} has {len(values)} values; "
                        f"expected {len(fieldnames)}."
                    )
                rows.append(dict(zip(fieldnames, values)))
    except UnicodeError as exc:
        raise ReviewApplicationError(
            f"{label} CSV is not valid UTF-8: {path}: {exc}"
        ) from exc
    except csv.Error as exc:
        raise ReviewApplicationError(
            f"Could not parse {label} CSV {path}: {exc}"
        ) from exc
    except OSError as exc:
        raise ReviewApplicationError(f"Could not read {label} CSV {path}: {exc}") from exc

    return CsvDocument(path, fieldnames, tuple(rows))


def require_fields(document: CsvDocument, required: set[str], label: str) -> None:
    missing = sorted(required - set(document.fieldnames))
    if missing:
        raise ReviewApplicationError(
            f"{label} CSV is missing required columns: " + ", ".join(missing)
        )


def choose_key_fields(
    source: CsvDocument, queue: CsvDocument
) -> tuple[str, ...]:
    source_fields = set(source.fieldnames)
    queue_fields = set(queue.fieldnames)
    for candidate in KEY_CANDIDATES:
        if set(candidate) <= source_fields and set(candidate) <= queue_fields:
            return candidate
    raise ReviewApplicationError(
        "Source and review queue do not share a supported stable row key. "
        "Expected transcript_relative_path (or media_relative_path) and "
        "segment_index, preferably with study_id."
    )


def row_key(
    row: dict[str, str], fields: Sequence[str], label: str, line_number: int
) -> tuple[str, ...]:
    values = tuple(row[field] for field in fields)
    empty_fields = [field for field, value in zip(fields, values) if not value]
    if empty_fields:
        raise ReviewApplicationError(
            f"{label} CSV line {line_number} has blank stable-key field(s): "
            + ", ".join(empty_fields)
        )
    return values


def format_key(fields: Sequence[str], key: Sequence[str]) -> str:
    return ", ".join(f"{field}={value!r}" for field, value in zip(fields, key))


def index_unique_rows(
    document: CsvDocument, fields: Sequence[str], label: str
) -> dict[tuple[str, ...], tuple[int, dict[str, str]]]:
    indexed: dict[tuple[str, ...], tuple[int, dict[str, str]]] = {}
    for line_number, row in enumerate(document.rows, start=2):
        key = row_key(row, fields, label, line_number)
        if key in indexed:
            previous_line = indexed[key][0]
            raise ReviewApplicationError(
                f"{label} CSV has duplicate stable row key at lines "
                f"{previous_line} and {line_number}: {format_key(fields, key)}"
            )
        indexed[key] = (line_number, row)
    return indexed


def decimal_marker(value: str) -> Decimal | None:
    try:
        parsed = Decimal(value.strip())
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def snapshot_values_match(field: str, source_value: str, queue_value: str) -> bool:
    if field not in NUMERIC_SNAPSHOT_FIELDS:
        return source_value == queue_value
    source_decimal = decimal_marker(source_value)
    queue_decimal = decimal_marker(queue_value)
    if source_decimal is None or queue_decimal is None:
        return source_value == queue_value
    return source_decimal == queue_decimal


def validate_source_snapshot(
    source_row: dict[str, str],
    source_line: int,
    queue_row: dict[str, str],
    queue_line: int,
    source_fields: set[str],
    queue_fields: set[str],
) -> None:
    for field in (*EXACT_SNAPSHOT_FIELDS, *NUMERIC_SNAPSHOT_FIELDS):
        if field not in source_fields or field not in queue_fields:
            continue
        source_value = source_row[field]
        queue_value = queue_row[field]
        if not snapshot_values_match(field, source_value, queue_value):
            raise ReviewApplicationError(
                f"Review queue line {queue_line} is stale: {field}={queue_value!r} "
                f"does not match source line {source_line} value {source_value!r}."
            )

    if "source_row_number" in queue_fields:
        value = queue_row["source_row_number"]
        try:
            queued_line = int(value)
        except ValueError as exc:
            raise ReviewApplicationError(
                f"Review queue line {queue_line} has invalid source_row_number "
                f"{value!r}."
            ) from exc
        if queued_line != source_line:
            raise ReviewApplicationError(
                f"Review queue line {queue_line} is stale: source_row_number "
                f"{queued_line} now resolves to source line {source_line}."
            )


def index_queue_by_review_id(
    queue: CsvDocument,
) -> dict[str, tuple[int, dict[str, str]]]:
    indexed: dict[str, tuple[int, dict[str, str]]] = {}
    for line_number, row in enumerate(queue.rows, start=2):
        review_id = row["review_id"]
        if not review_id:
            raise ReviewApplicationError(
                f"Review queue line {line_number} has a blank review_id."
            )
        if review_id in indexed:
            raise ReviewApplicationError(
                f"Review queue has duplicate review_id {review_id!r} at lines "
                f"{indexed[review_id][0]} and {line_number}."
            )
        indexed[review_id] = (line_number, row)
    return indexed


def validate_decision_identity(
    decision_row: dict[str, str],
    decision_line: int,
    decision_fields: set[str],
    queue_row: dict[str, str],
    queue_line: int,
    queue_fields: set[str],
) -> None:
    for field in DECISION_IDENTITY_FIELDS:
        if field not in decision_fields or field not in queue_fields:
            continue
        decision_value = decision_row[field]
        # A minimal decisions CSV containing only review_id and decision is valid.
        # If an identity snapshot is supplied, however, it must still agree.
        if decision_value and decision_value != queue_row[field]:
            raise ReviewApplicationError(
                f"Decisions CSV line {decision_line} does not match review queue "
                f"line {queue_line}: {field}={decision_value!r}, expected "
                f"{queue_row[field]!r}."
            )


def index_completed_decisions(
    decisions: CsvDocument,
    queue_by_id: dict[str, tuple[int, dict[str, str]]],
    queue_fields: set[str],
) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    decision_fields = set(decisions.fieldnames)
    for line_number, row in enumerate(decisions.rows, start=2):
        review_id = row["review_id"]
        if not review_id:
            raise ReviewApplicationError(
                f"Decisions CSV line {line_number} has a blank review_id."
            )
        if review_id in indexed:
            raise ReviewApplicationError(
                f"Decisions CSV has more than one decision for review_id "
                f"{review_id!r}."
            )
        queue_entry = queue_by_id.get(review_id)
        if queue_entry is None:
            raise ReviewApplicationError(
                f"Decisions CSV line {line_number} references unqueued review_id "
                f"{review_id!r}."
            )
        queue_line, queue_row = queue_entry
        validate_decision_identity(
            row,
            line_number,
            decision_fields,
            queue_row,
            queue_line,
            queue_fields,
        )
        decision = row["decision"].strip().casefold()
        if decision not in {"keep", "remove"}:
            raise ReviewApplicationError(
                f"Decisions CSV line {line_number} has unresolved/invalid decision "
                f"{row['decision']!r}; expected exactly keep or remove."
            )
        normalized = dict(row)
        normalized["decision"] = decision
        indexed[review_id] = normalized

    missing = sorted(set(queue_by_id) - set(indexed))
    if missing:
        preview = ", ".join(repr(value) for value in missing[:5])
        suffix = "" if len(missing) <= 5 else f" (and {len(missing) - 5} more)"
        raise ReviewApplicationError(
            f"Every queued row requires exactly one decision; missing {preview}{suffix}."
        )
    return indexed


def validate_output_paths(
    input_paths: Sequence[Path], output_paths: Sequence[Path], overwrite: bool
) -> None:
    resolved_inputs = {path.resolve(strict=False) for path in input_paths}
    resolved_outputs = [path.resolve(strict=False) for path in output_paths]
    if len(set(resolved_outputs)) != len(resolved_outputs):
        raise ReviewApplicationError("Cleaned and removed-row outputs must be different files.")
    collisions = [
        path for path, resolved in zip(output_paths, resolved_outputs)
        if resolved in resolved_inputs
    ]
    if collisions:
        raise ReviewApplicationError(
            "Output paths must not replace an input CSV: "
            + ", ".join(str(path) for path in collisions)
        )

    for path in output_paths:
        parent = path.parent
        if parent.exists() and not parent.is_dir():
            raise ReviewApplicationError(
                f"Output parent is not a directory: {parent}"
            )
        if path.exists() and not path.is_file():
            raise ReviewApplicationError(
                f"Output target must be a regular file: {path}"
            )
    if not overwrite:
        existing = [path for path in output_paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Review output already exists: "
                + ", ".join(str(path) for path in existing)
                + ". Re-run with --overwrite to replace both files."
            )


def render_removal_row(
    source_row: dict[str, str],
    queue_row: dict[str, str],
    decision_row: dict[str, str],
) -> dict[str, str]:
    metadata_sources = {
        "source_row_number": queue_row,
        "review_id": queue_row,
        "review_rank": queue_row,
        "review_priority": queue_row,
        "recommended_action": queue_row,
        "recommendation_reason": queue_row,
        "confidence_group_id": queue_row,
        "blocking_issue_types": queue_row,
        "advisory_issue_types": queue_row,
        "decision": decision_row,
        "decision_reason": decision_row,
        "decided_by": decision_row,
        "decided_at_utc": decision_row,
    }
    rendered = dict(source_row)
    for field in REMOVAL_REVIEW_FIELDS:
        rendered[field] = metadata_sources[field].get(field, "")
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

    review_fields = [field for field in REMOVAL_REVIEW_FIELDS if field not in source_fields]
    removed_fields = [*source_fields, *review_fields]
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
            except Exception as rollback_error:  # pragma: no cover - catastrophic I/O
                rollback_errors.append(f"{target}: {rollback_error}")
        if rollback_errors:
            raise ReviewApplicationError(
                "Review output commit failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from commit_error
        raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        for path in backups.values():
            path.unlink(missing_ok=True)


def apply_review_decisions(
    original_transcript_csv: Path,
    review_queue_csv: Path,
    decisions_csv: Path,
    cleaned_transcript_csv: Path,
    removed_rows_csv: Path,
    overwrite: bool = False,
) -> ReviewApplicationSummary:
    input_paths = (original_transcript_csv, review_queue_csv, decisions_csv)
    output_paths = (cleaned_transcript_csv, removed_rows_csv)
    validate_output_paths(input_paths, output_paths, overwrite)

    source = read_csv_document(original_transcript_csv, "Source transcript")
    queue = read_csv_document(review_queue_csv, "Review queue")
    decisions = read_csv_document(decisions_csv, "Decisions")
    require_fields(queue, REQUIRED_QUEUE_FIELDS, "Review queue")
    require_fields(decisions, REQUIRED_DECISION_FIELDS, "Decisions")

    key_fields = choose_key_fields(source, queue)
    source_by_key = index_unique_rows(source, key_fields, "Source transcript")
    queue_by_key = index_unique_rows(queue, key_fields, "Review queue")
    queue_by_id = index_queue_by_review_id(queue)

    queue_fields = set(queue.fieldnames)
    source_fields = set(source.fieldnames)
    queue_for_source_key: dict[tuple[str, ...], dict[str, str]] = {}
    for key, (queue_line, queue_row) in queue_by_key.items():
        source_entry = source_by_key.get(key)
        if source_entry is None:
            raise ReviewApplicationError(
                f"Review queue line {queue_line} has no matching source row: "
                f"{format_key(key_fields, key)}"
            )
        source_line, source_row = source_entry
        validate_source_snapshot(
            source_row,
            source_line,
            queue_row,
            queue_line,
            source_fields,
            queue_fields,
        )
        queue_for_source_key[key] = queue_row

    decisions_by_id = index_completed_decisions(
        decisions, queue_by_id, queue_fields
    )

    cleaned_rows: list[dict[str, str]] = []
    removed_rows: list[dict[str, str]] = []
    kept_reviewed_count = 0
    for source_line, source_row in enumerate(source.rows, start=2):
        key = row_key(source_row, key_fields, "Source transcript", source_line)
        queue_row = queue_for_source_key.get(key)
        if queue_row is None:
            cleaned_rows.append(source_row)
            continue
        decision_row = decisions_by_id[queue_row["review_id"]]
        if decision_row["decision"] == "remove":
            removed_rows.append(
                render_removal_row(source_row, queue_row, decision_row)
            )
        else:
            kept_reviewed_count += 1
            cleaned_rows.append(source_row)

    commit_outputs(
        cleaned_transcript_csv,
        removed_rows_csv,
        source.fieldnames,
        cleaned_rows,
        removed_rows,
    )
    return ReviewApplicationSummary(
        input_count=len(source.rows),
        queued_count=len(queue.rows),
        kept_reviewed_count=kept_reviewed_count,
        removed_count=len(removed_rows),
        cleaned_count=len(cleaned_rows),
        cleaned_output=cleaned_transcript_csv,
        removed_output=removed_rows_csv,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = apply_review_decisions(
        original_transcript_csv=args.original_transcript_csv,
        review_queue_csv=args.review_queue_csv,
        decisions_csv=args.decisions_csv,
        cleaned_transcript_csv=args.cleaned_transcript_csv,
        removed_rows_csv=args.removed_rows_csv,
        overwrite=args.overwrite,
    )
    print(
        "Transcript review summary: "
        f"input={summary.input_count}, "
        f"queued={summary.queued_count}, "
        f"reviewed_keep={summary.kept_reviewed_count}, "
        f"removed={summary.removed_count}, "
        f"cleaned={summary.cleaned_count}"
    )
    print(f"Wrote: {summary.cleaned_output}")
    print(f"Wrote: {summary.removed_output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ReviewApplicationError, FileExistsError, OSError) as fatal_error:
        eprint(f"ERROR: {fatal_error}")
        raise SystemExit(2) from fatal_error
