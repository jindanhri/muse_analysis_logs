#!/usr/bin/env python3
"""Record the two transcript-review resolutions accepted on 2026-07-21.

This command is intentionally narrow.  It records only the user's explicit
acceptance of these previously deferred recommendations:

* remove primary-review row ``TR-6b211e34b20e``; and
* split off-task group ``OT-M`` by removing indices 11--26 and keeping
  indices 27--29.

Every reviewed key and text snapshot is fixed below.  The command refuses to
write anything if an input no longer matches that snapshot.  It archives both
pre-resolution decision ledgers byte-for-byte, updates a copy of the primary
decision ledger, appends field-level normalization records, and writes the
segment overrides consumed by ``apply_off_task_review_decisions.py``.
Reviewer identity and acceptance time are required CLI inputs; they are never
inferred from the machine clock or an existing row.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


PRIMARY_REVIEW_ID = "TR-6b211e34b20e"
PRIMARY_TRANSCRIPT_PATH = (
    "session_20260717-203122_3QkrtpWXj/QcNwox6B6/"
    "QcNwox6B6.mp4.whisperx.json"
)
PRIMARY_SEGMENT_INDEX = "11"
PRIMARY_TEXT = "Oh, yeah."
PRIMARY_DECISION_REASON = (
    "User accepted the recommendation to remove this off-task/background "
    "response; its surrounding conversation concerns breakfast and personal "
    "topics rather than the study task."
)
PRIMARY_NORMALIZATION_RATIONALE = (
    "User explicitly accepted the remove recommendation in chat on "
    "2026-07-21; no decision was inferred."
)

OFF_TASK_GROUP_ID = "OT-M"
OFF_TASK_STUDY_ID = "6a580c244401a9aeb513ef65_mainstudy"
OFF_TASK_TRANSCRIPT_PATH = (
    "session_20260717-185950_GRnOcCOTe/fBqTQrg3R/"
    "fBqTQrg3R.mp4.whisperx.json"
)

# (review source CSV line, segment index, exact reviewed text)
OFF_TASK_EXPECTED_SEGMENTS = (
    (2064, 11, "Well, would you mind some help with it?"),
    (2065, 12, "Hmm."),
    (2066, 13, "I wouldn't mind help, no."),
    (2067, 14, "I just say no more."),
    (2068, 15, "I'm going to get from my bed."),
    (2069, 16, "I'm going to do the right thing."),
    (2070, 17, "Say no more."),
    (2071, 18, "I got you."),
    (2072, 19, "What you going to do?"),
    (2074, 20, "I'm going to show you."),
    (2075, 21, "I'm going to show you."),
    (2076, 22, "You look pretty, too."),
    (2077, 23, "It's good."),
    (2078, 24, "Thank you."),
    (2079, 25, "It's good."),
    (2080, 26, "That ass, too."),
    (2083, 27, "Man, fuck, man."),
    (2084, 28, "This some bullshit, man."),
    (2085, 29, "All right."),
)

REMOVE_OVERRIDE_REASON = (
    "User accepted the recommendation to remove OT-M indices 11-26 as "
    "TV/private off-task conversation."
)
KEEP_OVERRIDE_REASON = (
    "User accepted the recommendation to keep OT-M indices 27-29 as likely "
    "participant gameplay reactions; profanity alone is not a quality issue."
)

NORMALIZATION_FIELDS = (
    "review_id",
    "field",
    "submitted_value",
    "canonical_value",
    "rationale",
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

PRIMARY_QUEUE_REQUIRED = {
    "review_id",
    "transcript_relative_path",
    "segment_index",
    "text",
}
PRIMARY_DECISION_REQUIRED = {
    "review_id",
    "transcript_relative_path",
    "segment_index",
    "decision",
    "decision_reason",
    "decided_by",
    "decided_at_utc",
}
OFF_TASK_SEGMENT_REQUIRED = {
    "group_id",
    "source_csv_line",
    "study_id",
    "transcript_relative_path",
    "segment_index",
    "text",
}
GROUP_DECISION_REQUIRED = {
    "group_id",
    "decision",
}

UTC_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]+)?Z\Z"
)


class AcceptedResolutionError(ValueError):
    """The fixed accepted-resolution snapshot cannot be applied safely."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    raw_bytes: bytes


@dataclass(frozen=True)
class ResolutionSummary:
    primary_review_id: str
    primary_decision: str
    override_count: int
    override_remove_count: int
    override_keep_count: int
    resolved_primary_output: Path
    normalization_output: Path
    segment_overrides_output: Path
    primary_archive: Path
    group_archive: Path


def eprint(*values: Any) -> None:
    print(*values, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record the explicitly accepted primary-row removal and OT-M "
            "segment split after validating fixed review snapshots."
        )
    )
    parser.add_argument("primary_review_queue_csv", type=Path)
    parser.add_argument("primary_decisions_csv", type=Path)
    parser.add_argument("off_task_segments_csv", type=Path)
    parser.add_argument("off_task_group_decisions_csv", type=Path)
    parser.add_argument("resolved_primary_decisions_csv", type=Path)
    parser.add_argument("primary_decisions_archive_csv", type=Path)
    parser.add_argument("group_decisions_archive_csv", type=Path)
    parser.add_argument("primary_normalizations_csv", type=Path)
    parser.add_argument("segment_overrides_csv", type=Path)
    parser.add_argument(
        "--existing-primary-normalizations",
        type=Path,
        help=(
            "Existing normalization audit to copy and append to; omit to "
            "start a new audit CSV"
        ),
    )
    parser.add_argument("--decided-by", required=True)
    parser.add_argument(
        "--decided-at-utc",
        required=True,
        help="Explicit UTC acceptance timestamp, e.g. 2026-07-21T23:59:00Z",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace non-archive outputs atomically. Archive outputs are "
            "immutable and can never be replaced."
        ),
    )
    return parser.parse_args(argv)


def read_csv_document(path: Path, label: str) -> CsvDocument:
    if not path.is_file():
        raise AcceptedResolutionError(f"{label} CSV does not exist: {path}")
    try:
        raw_bytes = path.read_bytes()
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                header = tuple(next(reader))
            except StopIteration as error:
                raise AcceptedResolutionError(
                    f"{label} CSV is empty: {path}"
                ) from error
            if not header or any(not field for field in header):
                raise AcceptedResolutionError(
                    f"{label} CSV has an empty column name: {path}"
                )
            duplicates = sorted(
                {field for field in header if header.count(field) > 1}
            )
            if duplicates:
                raise AcceptedResolutionError(
                    f"{label} CSV has duplicate columns: " + ", ".join(duplicates)
                )
            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(header):
                    raise AcceptedResolutionError(
                        f"{label} CSV line {line_number} has {len(values)} "
                        f"values; expected {len(header)}."
                    )
                rows.append(dict(zip(header, values)))
    except UnicodeError as error:
        raise AcceptedResolutionError(
            f"{label} CSV is not valid UTF-8: {path}: {error}"
        ) from error
    except csv.Error as error:
        raise AcceptedResolutionError(
            f"Could not parse {label} CSV {path}: {error}"
        ) from error
    except OSError as error:
        raise AcceptedResolutionError(
            f"Could not read {label} CSV {path}: {error}"
        ) from error
    return CsvDocument(path, header, tuple(rows), raw_bytes)


def require_fields(document: CsvDocument, required: set[str], label: str) -> None:
    missing = sorted(required - set(document.fieldnames))
    if missing:
        raise AcceptedResolutionError(
            f"{label} CSV is missing required columns: " + ", ".join(missing)
        )


def one_row(
    document: CsvDocument,
    field: str,
    value: str,
    label: str,
) -> tuple[int, dict[str, str]]:
    matches = [
        (line_number, row)
        for line_number, row in enumerate(document.rows, start=2)
        if row[field] == value
    ]
    if len(matches) != 1:
        raise AcceptedResolutionError(
            f"{label} CSV must contain exactly one {field}={value!r}; "
            f"found {len(matches)}."
        )
    return matches[0]


def validate_metadata(decided_by: str, decided_at_utc: str) -> None:
    if not decided_by.strip() or decided_by != decided_by.strip():
        raise AcceptedResolutionError(
            "--decided-by must be non-empty and have no surrounding whitespace."
        )
    if not UTC_TIMESTAMP.fullmatch(decided_at_utc):
        raise AcceptedResolutionError(
            "--decided-at-utc must be an explicit ISO-8601 UTC timestamp ending "
            f"in Z; got {decided_at_utc!r}."
        )
    try:
        parsed = datetime.fromisoformat(decided_at_utc[:-1] + "+00:00")
    except ValueError as error:
        raise AcceptedResolutionError(
            "--decided-at-utc must be a valid calendar timestamp; got "
            f"{decided_at_utc!r}."
        ) from error
    if parsed.tzinfo != timezone.utc:  # Defensive: the syntax above fixes UTC.
        raise AcceptedResolutionError("--decided-at-utc must use UTC.")


def validate_primary_snapshot(
    queue: CsvDocument,
    decisions: CsvDocument,
) -> tuple[int, dict[str, str], int, dict[str, str]]:
    require_fields(queue, PRIMARY_QUEUE_REQUIRED, "Primary review queue")
    require_fields(decisions, PRIMARY_DECISION_REQUIRED, "Primary decisions")
    queue_line, queue_row = one_row(
        queue, "review_id", PRIMARY_REVIEW_ID, "Primary review queue"
    )
    decision_line, decision_row = one_row(
        decisions, "review_id", PRIMARY_REVIEW_ID, "Primary decisions"
    )
    expected = {
        "transcript_relative_path": PRIMARY_TRANSCRIPT_PATH,
        "segment_index": PRIMARY_SEGMENT_INDEX,
    }
    for field, value in expected.items():
        if queue_row[field] != value:
            raise AcceptedResolutionError(
                f"Primary review queue line {queue_line} is stale: "
                f"{field}={queue_row[field]!r}, expected {value!r}."
            )
        if decision_row[field] != value:
            raise AcceptedResolutionError(
                f"Primary decisions line {decision_line} is stale: "
                f"{field}={decision_row[field]!r}, expected {value!r}."
            )
    if queue_row["text"] != PRIMARY_TEXT:
        raise AcceptedResolutionError(
            f"Primary review queue line {queue_line} is stale: "
            f"text={queue_row['text']!r}, expected {PRIMARY_TEXT!r}."
        )
    if decision_row["decision"].strip().casefold() != "defer":
        raise AcceptedResolutionError(
            f"Primary decisions line {decision_line} must still be the explicit "
            f"defer being resolved; got {decision_row['decision']!r}."
        )
    return queue_line, queue_row, decision_line, decision_row


def validate_off_task_snapshot(
    segments: CsvDocument,
    group_decisions: CsvDocument,
) -> list[dict[str, str]]:
    require_fields(segments, OFF_TASK_SEGMENT_REQUIRED, "Off-task segments")
    require_fields(
        group_decisions, GROUP_DECISION_REQUIRED, "Off-task group decisions"
    )
    decision_line, decision_row = one_row(
        group_decisions, "group_id", OFF_TASK_GROUP_ID, "Off-task group decisions"
    )
    if decision_row["decision"].strip().casefold() != "defer":
        raise AcceptedResolutionError(
            f"Off-task group decisions line {decision_line} must preserve "
            f"OT-M as defer for segment overrides; got {decision_row['decision']!r}."
        )

    rows = [row for row in segments.rows if row["group_id"] == OFF_TASK_GROUP_ID]
    expected_by_index = {
        str(index): (str(source_line), text)
        for source_line, index, text in OFF_TASK_EXPECTED_SEGMENTS
    }
    actual_indices = [row["segment_index"] for row in rows]
    expected_indices = list(expected_by_index)
    if len(actual_indices) != len(set(actual_indices)):
        raise AcceptedResolutionError(
            "Off-task segments CSV contains duplicate OT-M segment indices."
        )
    if set(actual_indices) != set(expected_indices):
        raise AcceptedResolutionError(
            "Off-task group OT-M candidate indices are stale: expected exactly "
            "11-29."
        )

    by_index = {row["segment_index"]: row for row in rows}
    ordered: list[dict[str, str]] = []
    for index in expected_indices:
        row = by_index[index]
        expected_source_line, expected_text = expected_by_index[index]
        expected_values = {
            "group_id": OFF_TASK_GROUP_ID,
            "source_csv_line": expected_source_line,
            "study_id": OFF_TASK_STUDY_ID,
            "transcript_relative_path": OFF_TASK_TRANSCRIPT_PATH,
            "text": expected_text,
        }
        stale = [
            field for field, value in expected_values.items() if row[field] != value
        ]
        if stale:
            field = stale[0]
            raise AcceptedResolutionError(
                f"Off-task group OT-M segment {index} is stale: "
                f"{field}={row[field]!r}, expected {expected_values[field]!r}."
            )
        ordered.append(row)
    return ordered


def build_resolved_primary_rows(
    decisions: CsvDocument,
    decision_row: dict[str, str],
    decided_by: str,
    decided_at_utc: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    canonical = {
        "decision": "remove",
        "decision_reason": PRIMARY_DECISION_REASON,
        "decided_by": decided_by,
        "decided_at_utc": decided_at_utc,
    }
    rows: list[dict[str, str]] = []
    for row in decisions.rows:
        rendered = dict(row)
        if row is decision_row:
            rendered.update(canonical)
        rows.append(rendered)

    audit_rows = [
        {
            "review_id": PRIMARY_REVIEW_ID,
            "field": field,
            "submitted_value": decision_row[field],
            "canonical_value": value,
            "rationale": PRIMARY_NORMALIZATION_RATIONALE,
        }
        for field, value in canonical.items()
        if decision_row[field] != value
    ]
    if not audit_rows or not any(row["field"] == "decision" for row in audit_rows):
        raise AcceptedResolutionError(
            "Primary accepted resolution did not produce the required defer-to-remove "
            "normalization."
        )
    return rows, audit_rows


def build_override_rows(
    segments: Sequence[dict[str, str]],
    decided_by: str,
    decided_at_utc: str,
) -> list[dict[str, str]]:
    overrides: list[dict[str, str]] = []
    for row in segments:
        index = int(row["segment_index"])
        decision = "remove" if index <= 26 else "keep"
        reason = REMOVE_OVERRIDE_REASON if decision == "remove" else KEEP_OVERRIDE_REASON
        overrides.append(
            {
                "group_id": OFF_TASK_GROUP_ID,
                "review_source_csv_line": row["source_csv_line"],
                "study_id": row["study_id"],
                "transcript_relative_path": row["transcript_relative_path"],
                "segment_index": row["segment_index"],
                "text": row["text"],
                "decision": decision,
                "decision_reason": reason,
                "decided_by": decided_by,
                "decided_at_utc": decided_at_utc,
            }
        )
    return overrides


def validate_output_paths(
    input_paths: Sequence[Path],
    replaceable_outputs: Sequence[Path],
    archive_outputs: Sequence[Path],
    primary_decisions_input: Path,
    existing_normalizations_input: Path | None,
    overwrite: bool,
) -> None:
    inputs = {path.resolve(strict=False) for path in input_paths}
    outputs = [*replaceable_outputs, *archive_outputs]
    resolved_outputs = [path.resolve(strict=False) for path in outputs]
    if len(set(resolved_outputs)) != len(resolved_outputs):
        raise AcceptedResolutionError("Every output path must be distinct.")

    # A resolved ledger may intentionally replace its primary decisions input,
    # and the normalization audit may intentionally update its audit input.
    allowed_collision_pairs = {
        (
            replaceable_outputs[0].resolve(strict=False),
            primary_decisions_input.resolve(strict=False),
        )
    }
    if existing_normalizations_input is not None:
        allowed_collision_pairs.add(
            (
                replaceable_outputs[1].resolve(strict=False),
                existing_normalizations_input.resolve(strict=False),
            )
        )
    unexpected = [
        path
        for path, resolved in zip(outputs, resolved_outputs)
        if resolved in inputs
        and not any(
            resolved == output_resolved == input_resolved
            for output_resolved, input_resolved in allowed_collision_pairs
        )
    ]
    if unexpected:
        raise AcceptedResolutionError(
            "Outputs must not replace review snapshots or archive inputs: "
            + ", ".join(str(path) for path in unexpected)
        )
    for path in outputs:
        if path.parent.exists() and not path.parent.is_dir():
            raise AcceptedResolutionError(
                f"Output parent is not a directory: {path.parent}"
            )
        if path.exists() and not path.is_file():
            raise AcceptedResolutionError(
                f"Output target must be a regular file: {path}"
            )
    existing_archives = [path for path in archive_outputs if path.exists()]
    if existing_archives:
        raise FileExistsError(
            "Accepted-resolution archives are immutable and already exist: "
            + ", ".join(str(path) for path in existing_archives)
        )
    if not overwrite:
        existing = [path for path in replaceable_outputs if path.exists()]
        if existing:
            raise FileExistsError(
                "Accepted-resolution output already exists: "
                + ", ".join(str(path) for path in existing)
                + ". Re-run with --overwrite to replace non-archive outputs."
            )


def stage_csv(
    target: Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict[str, str]],
) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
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


def stage_bytes(target: Path, content: bytes) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_name = output_file.name
            output_file.write(content)
            output_file.flush()
            os.fsync(output_file.fileno())
        return Path(temporary_name)
    except Exception:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
        raise


def commit_staged(staged: Sequence[Path], targets: Sequence[Path]) -> None:
    backups: dict[Path, Path] = {}
    replaced: list[Path] = []
    try:
        for target in targets:
            if not target.exists():
                continue
            with tempfile.NamedTemporaryFile(
                "wb",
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
            raise AcceptedResolutionError(
                "Accepted-resolution commit failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from commit_error
        raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        for path in backups.values():
            path.unlink(missing_ok=True)


def record_accepted_resolutions(
    primary_review_queue_csv: Path,
    primary_decisions_csv: Path,
    off_task_segments_csv: Path,
    off_task_group_decisions_csv: Path,
    resolved_primary_decisions_csv: Path,
    primary_decisions_archive_csv: Path,
    group_decisions_archive_csv: Path,
    primary_normalizations_csv: Path,
    segment_overrides_csv: Path,
    *,
    decided_by: str,
    decided_at_utc: str,
    existing_primary_normalizations: Path | None = None,
    overwrite: bool = False,
) -> ResolutionSummary:
    validate_metadata(decided_by, decided_at_utc)
    input_paths = [
        primary_review_queue_csv,
        primary_decisions_csv,
        off_task_segments_csv,
        off_task_group_decisions_csv,
    ]
    if existing_primary_normalizations is not None:
        input_paths.append(existing_primary_normalizations)
    replaceable_outputs = (
        resolved_primary_decisions_csv,
        primary_normalizations_csv,
        segment_overrides_csv,
    )
    archive_outputs = (
        primary_decisions_archive_csv,
        group_decisions_archive_csv,
    )
    validate_output_paths(
        input_paths,
        replaceable_outputs,
        archive_outputs,
        primary_decisions_csv,
        existing_primary_normalizations,
        overwrite,
    )

    queue = read_csv_document(primary_review_queue_csv, "Primary review queue")
    decisions = read_csv_document(primary_decisions_csv, "Primary decisions")
    segments = read_csv_document(off_task_segments_csv, "Off-task segments")
    group_decisions = read_csv_document(
        off_task_group_decisions_csv, "Off-task group decisions"
    )
    normalizations: CsvDocument | None = None
    if existing_primary_normalizations is not None:
        normalizations = read_csv_document(
            existing_primary_normalizations, "Existing primary normalizations"
        )
        if normalizations.fieldnames != NORMALIZATION_FIELDS:
            raise AcceptedResolutionError(
                "Existing primary normalizations CSV schema must be exactly "
                f"{list(NORMALIZATION_FIELDS)!r}; found "
                f"{list(normalizations.fieldnames)!r}."
            )

    _queue_line, _queue_row, _decision_line, decision_row = (
        validate_primary_snapshot(queue, decisions)
    )
    ot_m_segments = validate_off_task_snapshot(segments, group_decisions)
    resolved_rows, new_audit_rows = build_resolved_primary_rows(
        decisions, decision_row, decided_by, decided_at_utc
    )
    existing_audit_rows = list(normalizations.rows) if normalizations else []
    existing_audit_keys = {
        (row["review_id"], row["field"]) for row in existing_audit_rows
    }
    collisions = sorted(
        {
            (row["review_id"], row["field"])
            for row in new_audit_rows
            if (row["review_id"], row["field"]) in existing_audit_keys
        }
    )
    if collisions:
        raise AcceptedResolutionError(
            "Primary normalization audit already records accepted-resolution "
            "field(s): "
            + ", ".join(f"{review_id}/{field}" for review_id, field in collisions)
        )
    audit_rows = [*existing_audit_rows, *new_audit_rows]
    overrides = build_override_rows(ot_m_segments, decided_by, decided_at_utc)

    targets = (
        resolved_primary_decisions_csv,
        primary_normalizations_csv,
        segment_overrides_csv,
        primary_decisions_archive_csv,
        group_decisions_archive_csv,
    )
    staged: list[Path] = []
    try:
        staged.append(
            stage_csv(
                resolved_primary_decisions_csv,
                decisions.fieldnames,
                resolved_rows,
            )
        )
        staged.append(
            stage_csv(primary_normalizations_csv, NORMALIZATION_FIELDS, audit_rows)
        )
        staged.append(stage_csv(segment_overrides_csv, OVERRIDE_FIELDS, overrides))
        staged.append(
            stage_bytes(primary_decisions_archive_csv, decisions.raw_bytes)
        )
        staged.append(
            stage_bytes(group_decisions_archive_csv, group_decisions.raw_bytes)
        )
        commit_staged(staged, targets)
    except Exception:
        for path in staged:
            path.unlink(missing_ok=True)
        raise

    remove_count = sum(row["decision"] == "remove" for row in overrides)
    keep_count = len(overrides) - remove_count
    return ResolutionSummary(
        primary_review_id=PRIMARY_REVIEW_ID,
        primary_decision="remove",
        override_count=len(overrides),
        override_remove_count=remove_count,
        override_keep_count=keep_count,
        resolved_primary_output=resolved_primary_decisions_csv,
        normalization_output=primary_normalizations_csv,
        segment_overrides_output=segment_overrides_csv,
        primary_archive=primary_decisions_archive_csv,
        group_archive=group_decisions_archive_csv,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = record_accepted_resolutions(
        primary_review_queue_csv=args.primary_review_queue_csv,
        primary_decisions_csv=args.primary_decisions_csv,
        off_task_segments_csv=args.off_task_segments_csv,
        off_task_group_decisions_csv=args.off_task_group_decisions_csv,
        resolved_primary_decisions_csv=args.resolved_primary_decisions_csv,
        primary_decisions_archive_csv=args.primary_decisions_archive_csv,
        group_decisions_archive_csv=args.group_decisions_archive_csv,
        primary_normalizations_csv=args.primary_normalizations_csv,
        segment_overrides_csv=args.segment_overrides_csv,
        decided_by=args.decided_by,
        decided_at_utc=args.decided_at_utc,
        existing_primary_normalizations=args.existing_primary_normalizations,
        overwrite=args.overwrite,
    )
    print(
        "Accepted-resolution summary: "
        f"primary={summary.primary_review_id}:{summary.primary_decision}, "
        f"segment_overrides={summary.override_count}, "
        f"override_remove={summary.override_remove_count}, "
        f"override_keep={summary.override_keep_count}"
    )
    for path in (
        summary.resolved_primary_output,
        summary.normalization_output,
        summary.segment_overrides_output,
        summary.primary_archive,
        summary.group_archive,
    ):
        print(f"Wrote: {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AcceptedResolutionError, FileExistsError, OSError) as fatal_error:
        eprint(f"ERROR: {fatal_error}")
        raise SystemExit(2) from fatal_error
