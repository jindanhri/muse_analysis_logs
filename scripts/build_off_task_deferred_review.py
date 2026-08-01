#!/usr/bin/env python3
"""Build a one-segment-per-card review package for deferred off-task groups.

The returned group ledger may use ``defer`` when a group mixes genuine speech
with silence, hallucination, or unrelated audio.  This command turns every
candidate in those groups into an independent dashboard card and audio clip.
It does not apply or infer any transcript-removal decision.

Usage::

    python scripts/build_off_task_deferred_review.py \
      OFF_TASK_GROUPS_CSV OFF_TASK_SEGMENTS_CSV SUBMITTED_DECISIONS_CSV \
      AUDIO_ROOT OUTPUT_DIR [--overwrite] [--padding-sec 4]
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable, Sequence


PLANNED_GROUP_FIELDS = (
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
PLANNED_DECISION_FIELDS = (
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
AUDIO_FIELDS = (
    "source_audio",
    "segment_id",
    "start",
    "end",
    "review_group_id",
    "clip_label",
    "source_csv_line",
    "representative_segment_index",
    "representative_text",
    "representative_avg_logprob",
)
GROUP_DECISION_FIELDS = (
    "group_id",
    "decision",
    "decision_reason",
    "decided_by",
    "decided_at_utc",
)
GROUP_REQUIRED_FIELDS = {
    "group_id",
    "category",
    "confidence",
    "selected_segment_count",
}
SEGMENT_REQUIRED_FIELDS = {
    "group_id",
    "source_csv_line",
    "study_id",
    "study_room_id",
    "publisher_identity",
    "media_relative_path",
    "transcript_relative_path",
    "segment_index",
    "text",
    "recording_start_sec",
    "recording_end_sec",
    "absolute_start_utc",
    "absolute_end_utc",
    "avg_logprob",
    "task_grid",
}
OUTPUT_NAMES = (
    "deferred_segment_review_groups.csv",
    "deferred_segment_review_decisions.csv",
    "deferred_segment_override_template.csv",
    "deferred_segment_audio_manifest.csv",
    "submitted_off_task_review_group_decisions.csv",
)
ALLOWED_GROUP_DECISIONS = frozenset({"keep", "remove", "defer"})


class DeferredReviewError(ValueError):
    """The submitted review cannot safely produce a deferred-row package."""


def parse_decimal(value: str, label: str) -> Decimal:
    try:
        parsed = Decimal(value.strip())
    except (InvalidOperation, AttributeError) as error:
        raise DeferredReviewError(f"{label} is not a valid number: {value!r}") from error
    if not parsed.is_finite() or parsed < 0:
        raise DeferredReviewError(
            f"{label} must be a finite, non-negative number: {value!r}"
        )
    return parsed


def decimal_text(value: Decimal) -> str:
    rendered = format(value, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered or "0"


def read_csv(path: Path, label: str) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    if not path.is_file():
        raise DeferredReviewError(f"{label} does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            try:
                fields = tuple(next(reader))
            except StopIteration as error:
                raise DeferredReviewError(f"{label} is empty: {path}") from error
            if not fields or any(not field for field in fields):
                raise DeferredReviewError(f"{label} has an empty column name: {path}")
            duplicates = sorted(
                {field for field in fields if fields.count(field) > 1}
            )
            if duplicates:
                raise DeferredReviewError(
                    f"{label} has duplicate columns: {', '.join(duplicates)}"
                )
            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(fields):
                    raise DeferredReviewError(
                        f"{label} line {line_number} has {len(values)} values; "
                        f"expected {len(fields)}"
                    )
                rows.append(dict(zip(fields, values)))
    except (OSError, UnicodeError, csv.Error) as error:
        raise DeferredReviewError(f"Could not read {label} {path}: {error}") from error
    return fields, rows


def require_fields(
    fields: Iterable[str], required: set[str], label: str
) -> None:
    missing = sorted(required - set(fields))
    if missing:
        raise DeferredReviewError(
            f"{label} is missing required columns: {', '.join(missing)}"
        )


def unique_by(
    rows: Iterable[dict[str, str]], field: str, label: str
) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for line_number, row in enumerate(rows, start=2):
        value = row[field].strip()
        if not value:
            raise DeferredReviewError(
                f"{label} line {line_number} has a blank {field}"
            )
        if value in indexed:
            raise DeferredReviewError(f"{label} has duplicate {field} {value!r}")
        indexed[value] = row
    return indexed


def review_id(row: dict[str, str]) -> str:
    group_id = row["group_id"].strip()
    source_line = row["source_csv_line"].strip()
    segment_index = row["segment_index"].strip().replace("-", "neg")
    return f"{group_id}-L{source_line}-S{segment_index}"


def validate_media_path(audio_root: Path, relative_text: str) -> Path:
    relative = Path(relative_text)
    if relative.is_absolute() or ".." in relative.parts:
        raise DeferredReviewError(
            f"media_relative_path is not a safe relative path: {relative_text!r}"
        )
    source = audio_root / relative
    if not source.is_file():
        raise DeferredReviewError(f"Source recording does not exist: {source}")
    return source


def build_rows(
    groups_csv: Path,
    segments_csv: Path,
    decisions_csv: Path,
    audio_root: Path,
    padding: Decimal,
) -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
]:
    group_fields, groups = read_csv(groups_csv, "Off-task groups CSV")
    segment_fields, segments = read_csv(segments_csv, "Off-task segments CSV")
    decision_fields, decisions = read_csv(
        decisions_csv, "Submitted group decisions CSV"
    )
    require_fields(group_fields, GROUP_REQUIRED_FIELDS, "Off-task groups CSV")
    require_fields(segment_fields, SEGMENT_REQUIRED_FIELDS, "Off-task segments CSV")
    if decision_fields != GROUP_DECISION_FIELDS:
        raise DeferredReviewError(
            "Submitted group decisions schema mismatch: expected exactly "
            f"{list(GROUP_DECISION_FIELDS)!r}, found {list(decision_fields)!r}"
        )

    groups_by_id = unique_by(groups, "group_id", "Off-task groups CSV")
    decisions_by_id = unique_by(
        decisions, "group_id", "Submitted group decisions CSV"
    )
    if set(groups_by_id) != set(decisions_by_id):
        missing = sorted(set(groups_by_id) - set(decisions_by_id))
        unknown = sorted(set(decisions_by_id) - set(groups_by_id))
        raise DeferredReviewError(
            "Submitted group decisions do not exactly cover review groups; "
            f"missing={missing!r}, unknown={unknown!r}"
        )

    for group_id, row in decisions_by_id.items():
        decision = row["decision"].strip().casefold()
        if decision not in ALLOWED_GROUP_DECISIONS:
            raise DeferredReviewError(
                f"Group {group_id!r} has unresolved/invalid decision "
                f"{row['decision']!r}; expected keep, remove, or defer"
            )
        row["decision"] = decision

    deferred_ids = {
        group_id
        for group_id, row in decisions_by_id.items()
        if row["decision"] == "defer"
    }
    if not deferred_ids:
        raise DeferredReviewError("Submitted decisions contain no deferred groups")

    segments_by_group: dict[str, list[dict[str, str]]] = {
        group_id: [] for group_id in groups_by_id
    }
    seen_keys: set[tuple[str, str, str]] = set()
    for line_number, row in enumerate(segments, start=2):
        group_id = row["group_id"].strip()
        if group_id not in groups_by_id:
            raise DeferredReviewError(
                f"Off-task segments CSV line {line_number} references unknown "
                f"group {group_id!r}"
            )
        key = (
            row["study_id"],
            row["transcript_relative_path"],
            row["segment_index"],
        )
        if any(not value for value in key):
            raise DeferredReviewError(
                f"Off-task segments CSV line {line_number} has a blank stable key"
            )
        if key in seen_keys:
            raise DeferredReviewError(
                f"Off-task segments CSV has duplicate stable key {key!r}"
            )
        seen_keys.add(key)
        segments_by_group[group_id].append(row)

    for group_id, group in groups_by_id.items():
        expected_text = group["selected_segment_count"].strip()
        try:
            expected = int(expected_text)
        except ValueError as error:
            raise DeferredReviewError(
                f"Group {group_id!r} has invalid selected_segment_count "
                f"{expected_text!r}"
            ) from error
        actual = len(segments_by_group[group_id])
        if expected != actual:
            raise DeferredReviewError(
                f"Group {group_id!r} selected_segment_count={expected}, "
                f"but segment evidence contains {actual} rows"
            )

    deferred_segments = [
        row for row in segments if row["group_id"].strip() in deferred_ids
    ]
    deferred_segments.sort(key=lambda row: int(row["source_csv_line"]))
    review_ids: set[str] = set()
    group_rows: list[dict[str, str]] = []
    decision_rows: list[dict[str, str]] = []
    override_rows: list[dict[str, str]] = []
    audio_rows: list[dict[str, str]] = []

    for row in deferred_segments:
        group_id = row["group_id"].strip()
        group = groups_by_id[group_id]
        group_decision = decisions_by_id[group_id]
        identifier = review_id(row)
        if identifier in review_ids:
            raise DeferredReviewError(f"Generated duplicate review ID {identifier!r}")
        review_ids.add(identifier)

        source_audio = validate_media_path(audio_root, row["media_relative_path"])
        start = parse_decimal(
            row["recording_start_sec"], f"{identifier} recording_start_sec"
        )
        end = parse_decimal(
            row["recording_end_sec"], f"{identifier} recording_end_sec"
        )
        if end < start:
            raise DeferredReviewError(
                f"{identifier} recording_end_sec is earlier than recording_start_sec"
            )
        clip_start = max(Decimal(0), start - padding)
        clip_end = end + padding
        note = group_decision["decision_reason"].strip()
        rationale = (
            f"Original deferred-group note: {note}"
            if note
            else "The reviewer deferred this mixed group without a note."
        )
        group_rows.append(
            {
                "review_group_id": identifier,
                "category": group["category"],
                "confidence": group["confidence"],
                "recommendation": "review",
                "study_room_id": row["study_room_id"],
                "publisher_identity": row["publisher_identity"],
                "transcript_relative_path": row["transcript_relative_path"],
                "segment_selector": row["segment_index"],
                "selected_segment_count": "1",
                "first_source_csv_line": row["source_csv_line"],
                "last_source_csv_line": row["source_csv_line"],
                "first_absolute_start_utc": row["absolute_start_utc"],
                "last_absolute_end_utc": row["absolute_end_utc"],
                "task_grids": row["task_grid"],
                "review_unit": f"Exact segment from deferred group {group_id}",
                "rationale": rationale,
                "representative_source_csv_line": row["source_csv_line"],
                "representative_segment_index": row["segment_index"],
                "representative_text": row["text"],
                "representative_avg_logprob": row["avg_logprob"],
            }
        )
        decision_rows.append(
            {
                "review_group_id": identifier,
                "decision": "",
                "decision_reason": "",
                "decided_by": "",
                "decided_at_utc": "",
            }
        )
        override_rows.append(
            {
                "group_id": group_id,
                "review_source_csv_line": row["source_csv_line"],
                "study_id": row["study_id"],
                "transcript_relative_path": row["transcript_relative_path"],
                "segment_index": row["segment_index"],
                "text": row["text"],
                "decision": "",
                "decision_reason": "",
                "decided_by": "",
                "decided_at_utc": "",
            }
        )
        audio_rows.append(
            {
                "source_audio": str(source_audio),
                "segment_id": identifier,
                "start": decimal_text(clip_start),
                "end": decimal_text(clip_end),
                "review_group_id": identifier,
                "clip_label": (
                    f"{group_id} segment {row['segment_index']} "
                    f"(source line {row['source_csv_line']})"
                ),
                "source_csv_line": row["source_csv_line"],
                "representative_segment_index": row["segment_index"],
                "representative_text": row["text"],
                "representative_avg_logprob": row["avg_logprob"],
            }
        )
    return group_rows, decision_rows, override_rows, audio_rows


def stage_csv(
    destination: Path, fields: Sequence[str], rows: Sequence[dict[str, str]]
) -> Path:
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def stage_copy(source: Path, destination: Path) -> Path:
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        shutil.copyfile(source, temporary)
        with temporary.open("rb") as copied:
            os.fsync(copied.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def write_outputs(
    output_dir: Path,
    submitted_decisions: Path,
    group_rows: Sequence[dict[str, str]],
    decision_rows: Sequence[dict[str, str]],
    override_rows: Sequence[dict[str, str]],
    audio_rows: Sequence[dict[str, str]],
    overwrite: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / name for name in OUTPUT_NAMES]
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise DeferredReviewError(
            "Refusing to replace existing output(s) without --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    staged: list[tuple[Path, Path]] = []
    try:
        staged.append(
            (
                stage_csv(outputs[0], PLANNED_GROUP_FIELDS, group_rows),
                outputs[0],
            )
        )
        staged.append(
            (
                stage_csv(outputs[1], PLANNED_DECISION_FIELDS, decision_rows),
                outputs[1],
            )
        )
        staged.append(
            (
                stage_csv(outputs[2], OVERRIDE_FIELDS, override_rows),
                outputs[2],
            )
        )
        staged.append((stage_csv(outputs[3], AUDIO_FIELDS, audio_rows), outputs[3]))
        staged.append((stage_copy(submitted_decisions, outputs[4]), outputs[4]))
        for temporary, destination in staged:
            os.replace(temporary, destination)
    finally:
        for temporary, _destination in staged:
            temporary.unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off_task_groups_csv", type=Path)
    parser.add_argument("off_task_segments_csv", type=Path)
    parser.add_argument("submitted_decisions_csv", type=Path)
    parser.add_argument("audio_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--padding-sec",
        default=Decimal("4"),
        type=Decimal,
        help="Audio context on each side of a segment (default: 4 seconds)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace all five package outputs if any already exist",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if (
            not args.padding_sec.is_finite()
            or args.padding_sec < 0
        ):
            raise DeferredReviewError("--padding-sec must be finite and non-negative")
        if not args.audio_root.is_dir():
            raise DeferredReviewError(
                f"AUDIO_ROOT is not a directory: {args.audio_root}"
            )
        group_rows, decision_rows, override_rows, audio_rows = build_rows(
            args.off_task_groups_csv,
            args.off_task_segments_csv,
            args.submitted_decisions_csv,
            args.audio_root,
            args.padding_sec,
        )
        write_outputs(
            args.output_dir,
            args.submitted_decisions_csv,
            group_rows,
            decision_rows,
            override_rows,
            audio_rows,
            args.overwrite,
        )
    except (DeferredReviewError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    deferred_group_count = len({row["group_id"] for row in override_rows})
    print(
        f"deferred_groups={deferred_group_count}, "
        f"deferred_segments={len(group_rows)}, audio_clips={len(audio_rows)}"
    )
    print(f"Wrote deferred segment review package: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
