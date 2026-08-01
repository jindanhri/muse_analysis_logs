#!/usr/bin/env python3
"""Resolve one-segment review cards into an off-task override ledger.

The focused dashboard exports decisions keyed by a synthetic review ID.  This
command joins those decisions back to the immutable override template produced
by ``build_off_task_deferred_review.py``.  It refuses unresolved, missing,
duplicate, stale, or extra decisions and archives the submitted dashboard CSV
byte-for-byte.

Usage::

    python scripts/resolve_off_task_deferred_review.py \
      DEFERRED_REVIEW_GROUPS_CSV OVERRIDE_TEMPLATE_CSV \
      SUBMITTED_SEGMENT_DECISIONS_CSV SEGMENT_OVERRIDES_CSV \
      SUBMITTED_DECISIONS_ARCHIVE_CSV [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Sequence


REVIEW_GROUP_FIELDS = (
    "review_group_id",
    "category",
    "confidence",
    "recommendation",
    "study_room_id",
    "publisher_identity",
    "transcript_relative_path",
    "segment_selector",
    "selected_segment_count",
    "first_source_csv_line",
    "last_source_csv_line",
    "first_absolute_start_utc",
    "last_absolute_end_utc",
    "task_grids",
    "review_unit",
    "rationale",
    "representative_source_csv_line",
    "representative_segment_index",
    "representative_text",
    "representative_avg_logprob",
)
DECISION_FIELDS = (
    "review_group_id",
    "decision",
    "decision_reason",
    "decided_by",
    "decided_at_utc",
)
OVERRIDE_FIELDS = (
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
ALLOWED_DECISIONS = frozenset({"keep", "remove"})
POSITIVE_INTEGER = re.compile(r"[1-9][0-9]*\Z")
NONNEGATIVE_INTEGER = re.compile(r"(?:0|[1-9][0-9]*)\Z")


class DeferredResolutionError(ValueError):
    """The focused decisions cannot safely resolve the override template."""


def read_csv(path: Path, label: str) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    if not path.is_file():
        raise DeferredResolutionError(f"{label} does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            try:
                fields = tuple(next(reader))
            except StopIteration as error:
                raise DeferredResolutionError(f"{label} is empty: {path}") from error
            if not fields or any(not field for field in fields):
                raise DeferredResolutionError(
                    f"{label} has an empty column name: {path}"
                )
            duplicates = sorted(
                {field for field in fields if fields.count(field) > 1}
            )
            if duplicates:
                raise DeferredResolutionError(
                    f"{label} has duplicate columns: {', '.join(duplicates)}"
                )
            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(fields):
                    raise DeferredResolutionError(
                        f"{label} line {line_number} has {len(values)} values; "
                        f"expected {len(fields)}"
                    )
                rows.append(dict(zip(fields, values)))
    except (OSError, UnicodeError, csv.Error) as error:
        raise DeferredResolutionError(
            f"Could not read {label} {path}: {error}"
        ) from error
    return fields, rows


def unique_by(
    rows: Iterable[dict[str, str]], field: str, label: str
) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for line_number, row in enumerate(rows, start=2):
        value = row[field].strip()
        if not value:
            raise DeferredResolutionError(
                f"{label} line {line_number} has a blank {field}"
            )
        if value in indexed:
            raise DeferredResolutionError(f"{label} has duplicate {field} {value!r}")
        indexed[value] = row
    return indexed


def template_review_id(row: dict[str, str], line_number: int) -> str:
    """Recreate the builder's synthetic ID from immutable provenance."""

    group_id = row["group_id"].strip()
    source_line = row["review_source_csv_line"].strip()
    segment_index = row["segment_index"].strip()
    required_snapshots = {
        "group_id": group_id,
        "review_source_csv_line": source_line,
        "study_id": row["study_id"],
        "transcript_relative_path": row["transcript_relative_path"],
        "segment_index": segment_index,
        "text": row["text"],
    }
    blank = [field for field, value in required_snapshots.items() if not value]
    if blank:
        raise DeferredResolutionError(
            f"Segment override template line {line_number} has blank provenance/"
            f"snapshot field(s): {', '.join(blank)}"
        )
    if not POSITIVE_INTEGER.fullmatch(source_line):
        raise DeferredResolutionError(
            f"Segment override template line {line_number} has invalid "
            f"review_source_csv_line {row['review_source_csv_line']!r}"
        )
    if not NONNEGATIVE_INTEGER.fullmatch(segment_index):
        raise DeferredResolutionError(
            f"Segment override template line {line_number} has invalid "
            f"segment_index {row['segment_index']!r}"
        )
    return f"{group_id}-L{source_line}-S{segment_index}"


def resolve_rows(
    review_groups_csv: Path,
    override_template_csv: Path,
    submitted_decisions_csv: Path,
) -> list[dict[str, str]]:
    group_fields, groups = read_csv(review_groups_csv, "Deferred review groups CSV")
    template_fields, templates = read_csv(
        override_template_csv, "Segment override template CSV"
    )
    decision_fields, decisions = read_csv(
        submitted_decisions_csv, "Submitted segment decisions CSV"
    )
    if group_fields != REVIEW_GROUP_FIELDS:
        raise DeferredResolutionError(
            "Deferred review groups schema mismatch: expected exactly "
            f"{list(REVIEW_GROUP_FIELDS)!r}, found {list(group_fields)!r}"
        )
    if template_fields != OVERRIDE_FIELDS:
        raise DeferredResolutionError(
            "Segment override template schema mismatch: expected exactly "
            f"{list(OVERRIDE_FIELDS)!r}, found {list(template_fields)!r}"
        )
    if decision_fields != DECISION_FIELDS:
        raise DeferredResolutionError(
            "Submitted segment decisions schema mismatch: expected exactly "
            f"{list(DECISION_FIELDS)!r}, found {list(decision_fields)!r}"
        )
    if not groups:
        raise DeferredResolutionError("Deferred review groups CSV has no rows")

    groups_by_id = unique_by(groups, "review_group_id", "Deferred review groups CSV")
    decisions_by_id = unique_by(
        decisions, "review_group_id", "Submitted segment decisions CSV"
    )
    group_ids = set(groups_by_id)
    decision_ids = set(decisions_by_id)
    if group_ids != decision_ids:
        missing = sorted(group_ids - decision_ids)
        unknown = sorted(decision_ids - group_ids)
        raise DeferredResolutionError(
            "Submitted segment decisions do not exactly cover the review cards; "
            f"missing={missing!r}, unknown={unknown!r}"
        )

    templates_by_id: dict[str, dict[str, str]] = {}
    for line_number, row in enumerate(templates, start=2):
        identifier = template_review_id(row, line_number)
        if identifier in templates_by_id:
            raise DeferredResolutionError(
                "Segment override template has duplicate derived review ID "
                f"{identifier!r}"
            )
        if any(row[field].strip() for field in OVERRIDE_FIELDS[6:]):
            raise DeferredResolutionError(
                f"Segment override template line {line_number} is not blank in "
                "its decision fields"
            )
        templates_by_id[identifier] = row

    template_ids = set(templates_by_id)
    if group_ids != template_ids:
        missing = sorted(group_ids - template_ids)
        unknown = sorted(template_ids - group_ids)
        raise DeferredResolutionError(
            "Deferred review cards do not exactly match override-template "
            f"provenance; missing_templates={missing!r}, "
            f"unknown_templates={unknown!r}"
        )

    resolved: list[dict[str, str]] = []
    for group in groups:
        review_id = group["review_group_id"].strip()
        if group["selected_segment_count"].strip() != "1":
            raise DeferredResolutionError(
                f"Review card {review_id!r} must select exactly one segment"
            )
        if (
            group["first_source_csv_line"]
            != group["representative_source_csv_line"]
            or group["last_source_csv_line"]
            != group["representative_source_csv_line"]
            or group["segment_selector"]
            != group["representative_segment_index"]
        ):
            raise DeferredResolutionError(
                f"Review card {review_id!r} contains inconsistent row snapshots"
            )
        template = templates_by_id[review_id]
        snapshot_pairs = (
            ("first_source_csv_line", "review_source_csv_line"),
            ("transcript_relative_path", "transcript_relative_path"),
            ("segment_selector", "segment_index"),
            ("representative_text", "text"),
        )
        stale_fields = [
            group_field
            for group_field, template_field in snapshot_pairs
            if group[group_field] != template[template_field]
        ]
        if stale_fields:
            raise DeferredResolutionError(
                f"Review card {review_id!r} does not match its override-template "
                "snapshot in field(s): "
                + ", ".join(stale_fields)
            )

        decision_row = decisions_by_id[review_id]
        decision = decision_row["decision"].strip().casefold()
        if decision not in ALLOWED_DECISIONS:
            raise DeferredResolutionError(
                f"Review card {review_id!r} has unresolved/invalid decision "
                f"{decision_row['decision']!r}; expected keep or remove"
            )
        resolved_row = dict(template)
        resolved_row.update(
            {
                "decision": decision,
                "decision_reason": decision_row["decision_reason"],
                "decided_by": decision_row["decided_by"],
                "decided_at_utc": decision_row["decided_at_utc"],
            }
        )
        resolved.append(resolved_row)
    return resolved


def validate_output_paths(
    inputs: Sequence[Path], outputs: Sequence[Path], overwrite: bool
) -> None:
    resolved_inputs = {path.resolve(strict=False) for path in inputs}
    resolved_outputs = [path.resolve(strict=False) for path in outputs]
    if len(set(resolved_outputs)) != len(resolved_outputs):
        raise DeferredResolutionError("Output paths must be different files")
    collisions = [
        path
        for path, resolved in zip(outputs, resolved_outputs)
        if resolved in resolved_inputs
    ]
    if collisions:
        raise DeferredResolutionError(
            "Output paths must not replace inputs: "
            + ", ".join(str(path) for path in collisions)
        )
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise DeferredResolutionError(
            "Refusing to replace existing output(s) without --overwrite: "
            + ", ".join(str(path) for path in existing)
        )


def stage_csv(target: Path, rows: Sequence[dict[str, str]]) -> Path:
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
        ) as output:
            temporary_name = output.name
            writer = csv.DictWriter(
                output,
                fieldnames=list(OVERRIDE_FIELDS),
                extrasaction="raise",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
            output.flush()
            os.fsync(output.fileno())
        return Path(temporary_name)
    except BaseException:
        if temporary_name:
            Path(temporary_name).unlink(missing_ok=True)
        raise


def stage_bytes(content: bytes, target: Path) -> Path:
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_name = output.name
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        return Path(temporary_name)
    except BaseException:
        if temporary_name:
            Path(temporary_name).unlink(missing_ok=True)
        raise


def commit_outputs(
    overrides_output: Path,
    archive_output: Path,
    submitted_decisions_bytes: bytes,
    resolved_rows: Sequence[dict[str, str]],
) -> None:
    targets = (overrides_output, archive_output)
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    backups: dict[Path, Path] = {}
    replaced: list[Path] = []
    try:
        # A staged path is registered immediately so failure while creating
        # the second output cannot leak the first temporary file.
        staged.append(stage_csv(overrides_output, resolved_rows))
        staged.append(stage_bytes(submitted_decisions_bytes, archive_output))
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
            except BaseException:
                backup.unlink(missing_ok=True)
                raise
            backups[target] = backup
        for temporary, target in zip(staged, targets):
            os.replace(temporary, target)
            replaced.append(target)
    except BaseException as commit_error:
        rollback_errors: list[str] = []
        for target in reversed(replaced):
            backup = backups.get(target)
            try:
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
            except BaseException as rollback_error:  # pragma: no cover
                rollback_errors.append(f"{target}: {rollback_error}")
        if rollback_errors:
            raise DeferredResolutionError(
                "Output commit failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from commit_error
        raise
    finally:
        for temporary in staged:
            temporary.unlink(missing_ok=True)
        for backup in backups.values():
            backup.unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deferred_review_groups_csv", type=Path)
    parser.add_argument("override_template_csv", type=Path)
    parser.add_argument("submitted_segment_decisions_csv", type=Path)
    parser.add_argument("segment_overrides_csv", type=Path)
    parser.add_argument("submitted_decisions_archive_csv", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    inputs = (
        args.deferred_review_groups_csv,
        args.override_template_csv,
        args.submitted_segment_decisions_csv,
    )
    outputs = (
        args.segment_overrides_csv,
        args.submitted_decisions_archive_csv,
    )
    try:
        validate_output_paths(inputs, outputs, args.overwrite)
        submitted_bytes_before = args.submitted_segment_decisions_csv.read_bytes()
        resolved = resolve_rows(*inputs)
        submitted_bytes_after = args.submitted_segment_decisions_csv.read_bytes()
        if submitted_bytes_after != submitted_bytes_before:
            raise DeferredResolutionError(
                "Submitted segment decisions changed while they were being "
                "validated; no outputs were written"
            )
        commit_outputs(
            args.segment_overrides_csv,
            args.submitted_decisions_archive_csv,
            submitted_bytes_after,
            resolved,
        )
    except (DeferredResolutionError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    keep_count = sum(row["decision"] == "keep" for row in resolved)
    remove_count = sum(row["decision"] == "remove" for row in resolved)
    print(
        f"segment_overrides={len(resolved)}, keep={keep_count}, "
        f"remove={remove_count}"
    )
    print(f"Wrote {args.segment_overrides_csv}")
    print(f"Archived submitted decisions at {args.submitted_decisions_archive_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
