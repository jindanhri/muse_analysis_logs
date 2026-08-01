#!/usr/bin/env python3
"""Align VibeVoice transcript CSV rows to absolute study timestamps.

The cleaned study exports contain LiveKit egress metadata.  The canonical
``result.file.startedAt`` value is the Unix-nanosecond timestamp of the first
instant in the recorded media, while VibeVoice segment timestamps are decimal
seconds relative to that media.

Each ``--study-export`` argument maps a date found in a transcription room
folder (for example ``session_20260717-...``) to the corresponding cleaned
study export:

    python scripts/align_vibevoice_transcripts.py \
      /path/to/vibevoice_transcriptions \
      /path/to/aligned_output \
      --study-export 20260717=/path/to/0717_cleanedup.json \
      --study-export 20260723=/path/to/0723_cleanedup.json

The transcription tree is opened read-only.  All three output CSVs are staged
and committed together so a failed run cannot leave a partially updated
bundle.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence

try:
    from scripts.align_whisperx_transcripts import (
        NANOSECONDS_PER_MILLISECOND,
        NANOSECONDS_PER_SECOND,
        AlignmentFatalError,
        InvalidRecordError,
        InvalidRecordingInfo,
        PlayerJoin,
        Recording,
        format_decimal_seconds,
        invalid_recording_info,
        iter_cleaned_records,
        loose_recording_issue_fields,
        merge_player_joins,
        ns_to_utc_iso,
        parse_player_join,
        parse_recording,
        parse_relative_seconds,
        relative_seconds_to_ns,
    )
except ModuleNotFoundError:  # Direct ``python scripts/...`` execution.
    from align_whisperx_transcripts import (  # type: ignore[no-redef]
        NANOSECONDS_PER_MILLISECOND,
        NANOSECONDS_PER_SECOND,
        AlignmentFatalError,
        InvalidRecordError,
        InvalidRecordingInfo,
        PlayerJoin,
        Recording,
        format_decimal_seconds,
        invalid_recording_info,
        iter_cleaned_records,
        loose_recording_issue_fields,
        merge_player_joins,
        ns_to_utc_iso,
        parse_player_join,
        parse_recording,
        parse_relative_seconds,
        relative_seconds_to_ns,
    )


RECORDING_INFO_FILENAME = "recording_info.csv"
ALIGNED_SEGMENTS_FILENAME = "aligned_transcript_segments.csv"
ALIGNMENT_ISSUES_FILENAME = "transcript_alignment_issues.csv"

TRANSCRIPT_CSV_SUFFIX = "_transcription.csv"
TRANSCRIPT_JSON_SUFFIX = "_transcription.json"
ROOM_PATTERN = re.compile(r"^session_(?P<study_date>\d{8})-.+$")
EVENT_PATTERN = re.compile(r"^\[([^\]\r\n]+)\]$")

SOURCE_CSV_FIELDS = (
    "file_index",
    "file",
    "relative_file",
    "room",
    "player",
    "segment_index",
    "generation_time",
    "start_time",
    "end_time",
    "speaker_id",
    "text",
)

RECORDING_FIELDS = [
    "study_date",
    "study_id",
    "study_room_id",
    "livekit_room_sid",
    "room_name",
    "recording_session_id",
    "participant_id",
    "participant_session_id",
    "publisher_identity",
    "preset_id",
    "participant_join_time_ms",
    "egress_id",
    "egress_status",
    "manifest_location",
    "media_location",
    "media_relative_path",
    "media_size_bytes",
    "file_started_at_unix_s",
    "file_ended_at_unix_s",
    "file_started_at_ns",
    "file_ended_at_ns",
    "file_started_at_ms",
    "file_ended_at_ms",
    "file_started_at_utc",
    "file_ended_at_utc",
    "duration_ns",
    "duration_sec",
    "egress_started_at_ns",
    "egress_ended_at_ns",
    "transcript_csv_relative_path",
    "transcript_json_relative_path",
    "transcript_status",
    "segment_count",
]

SEGMENT_FIELDS = [
    "study_date",
    "study_id",
    "study_room_id",
    "livekit_room_sid",
    "room_name",
    "recording_session_id",
    "participant_id",
    "participant_session_id",
    "publisher_identity",
    "preset_id",
    "egress_id",
    "manifest_location",
    "media_relative_path",
    "transcript_csv_relative_path",
    "transcript_json_relative_path",
    "source_file_index",
    "source_file",
    "source_relative_file",
    "segment_index",
    "generation_time_sec",
    "speaker_id",
    "text",
    "segment_kind",
    "event_label",
    "recording_start_sec",
    "recording_end_sec",
    "recording_duration_sec",
    "absolute_start_unix_s",
    "absolute_end_unix_s",
    "absolute_start_ns",
    "absolute_end_ns",
    "absolute_start_ms",
    "absolute_end_ms",
    "absolute_start_utc",
    "absolute_end_utc",
    "interval_status",
    "bounds_status",
]

ISSUE_FIELDS = [
    "severity",
    "issue_type",
    "study_date",
    "study_id",
    "study_room_id",
    "room_name",
    "recording_session_id",
    "participant_id",
    "publisher_identity",
    "media_relative_path",
    "transcript_csv_relative_path",
    "transcript_json_relative_path",
    "segment_index",
    "message",
]


@dataclass
class IndexedRecording:
    study_date: str
    recording: Recording
    transcript_csv_relative_path: str = ""
    transcript_json_relative_path: str = ""


@dataclass
class IndexedInvalidRecording:
    study_date: str
    invalid: InvalidRecordingInfo
    transcript_csv_relative_path: str = ""
    transcript_json_relative_path: str = ""


@dataclass
class TranscriptCandidate:
    study_date: str
    room: str
    player: str
    source_relative_path: str
    csv_path: Path
    csv_relative_path: str
    json_path: Path
    json_relative_path: str
    rows: list[dict[str, str]] = field(default_factory=list)
    error_message: str = ""


@dataclass
class AlignmentSummary:
    recording_count: int
    matched_recordings: int
    empty_recordings: int
    missing_recordings: int
    partial_recordings: int
    invalid_recordings: int
    ambiguous_recordings: int
    extra_transcripts: int
    segment_count: int
    issue_count: int
    error_count: int
    output_paths: tuple[Path, ...] = field(default_factory=tuple)

    @property
    def exit_code(self) -> int:
        return 1 if self.error_count else 0


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "transcript_root",
        type=Path,
        help="Read-only root containing *_transcription.csv/json pairs",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory for the three combined alignment CSVs",
    )
    parser.add_argument(
        "--study-export",
        action="append",
        required=True,
        metavar="YYYYMMDD=PATH",
        help=(
            "Map a transcription folder date to its cleaned study JSON export; "
            "repeat once per date"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace the three output CSVs if they already exist",
    )
    return parser.parse_args(argv)


def parse_study_exports(values: Sequence[str]) -> dict[str, Path]:
    exports: dict[str, Path] = {}
    for value in values:
        study_date, separator, raw_path = value.partition("=")
        if not separator or not raw_path:
            raise AlignmentFatalError(
                f"Invalid --study-export {value!r}; expected YYYYMMDD=PATH"
            )
        try:
            datetime.strptime(study_date, "%Y%m%d")
        except ValueError as exc:
            raise AlignmentFatalError(
                f"Invalid --study-export date {study_date!r}; expected YYYYMMDD"
            ) from exc
        if study_date in exports:
            raise AlignmentFatalError(
                f"Duplicate --study-export date: {study_date}"
            )
        export_path = Path(raw_path)
        if not export_path.is_file():
            raise AlignmentFatalError(
                f"Cleaned study export does not exist: {export_path}"
            )
        exports[study_date] = export_path
    return exports


def unix_ns_to_seconds(timestamp_ns: int) -> str:
    whole_seconds, nanoseconds = divmod(timestamp_ns, NANOSECONDS_PER_SECOND)
    return f"{whole_seconds}.{nanoseconds:09d}"


def issue_values(
    *,
    severity: str,
    issue_type: str,
    message: str,
    indexed: IndexedRecording | None = None,
    invalid: IndexedInvalidRecording | None = None,
    study_date: str = "",
    loose_fields: dict[str, Any] | None = None,
    transcript_csv_relative_path: str = "",
    transcript_json_relative_path: str = "",
    segment_index: int | str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {field_name: "" for field_name in ISSUE_FIELDS}
    row.update(
        {
            "severity": severity,
            "issue_type": issue_type,
            "study_date": study_date,
            "transcript_csv_relative_path": transcript_csv_relative_path,
            "transcript_json_relative_path": transcript_json_relative_path,
            "segment_index": "" if segment_index is None else segment_index,
            "message": message,
        }
    )
    if indexed is not None:
        recording = indexed.recording
        row.update(
            {
                "study_date": indexed.study_date,
                "study_id": recording.study_id,
                "study_room_id": recording.study_room_id,
                "room_name": recording.room_name,
                "recording_session_id": recording.recording_session_id,
                "participant_id": recording.participant_id,
                "publisher_identity": recording.publisher_identity,
                "media_relative_path": recording.media_relative_path,
                "transcript_csv_relative_path": (
                    transcript_csv_relative_path
                    or indexed.transcript_csv_relative_path
                ),
                "transcript_json_relative_path": (
                    transcript_json_relative_path
                    or indexed.transcript_json_relative_path
                ),
            }
        )
    elif invalid is not None:
        source = invalid.invalid.row
        row.update(
            {
                "study_date": invalid.study_date,
                "study_id": source.get("study_id", ""),
                "study_room_id": source.get("study_room_id", ""),
                "room_name": source.get("room_name", ""),
                "recording_session_id": source.get("recording_session_id", ""),
                "participant_id": source.get("participant_id", ""),
                "publisher_identity": source.get("publisher_identity", ""),
                "media_relative_path": source.get("media_relative_path", ""),
                "transcript_csv_relative_path": (
                    transcript_csv_relative_path
                    or invalid.transcript_csv_relative_path
                ),
                "transcript_json_relative_path": (
                    transcript_json_relative_path
                    or invalid.transcript_json_relative_path
                ),
            }
        )
    elif loose_fields:
        for field_name in (
            "study_id",
            "study_room_id",
            "room_name",
            "recording_session_id",
            "participant_id",
            "publisher_identity",
            "media_relative_path",
        ):
            if field_name in loose_fields:
                row[field_name] = loose_fields[field_name]
    return row


def extract_recordings_for_study(
    study_date: str,
    cleaned_json: Path,
    issues: list[dict[str, Any]],
) -> tuple[
    dict[str, IndexedRecording],
    dict[str, IndexedInvalidRecording],
    int,
]:
    recordings: dict[str, IndexedRecording] = {}
    invalid_recordings: dict[str, IndexedInvalidRecording] = {}
    player_joins: dict[tuple[str, str, str], PlayerJoin] = {}
    invalid_items: list[IndexedInvalidRecording] = []
    error_count = 0

    for record_order, value in iter_cleaned_records(cleaned_json):
        if not isinstance(value, dict):
            issues.append(
                issue_values(
                    severity="error",
                    issue_type="invalid_cleaned_record",
                    study_date=study_date,
                    message=(
                        f"Cleaned JSON item {record_order} is not an object; "
                        "skipped."
                    ),
                )
            )
            error_count += 1
            continue

        parsed_join = parse_player_join(value, record_order)
        if parsed_join is not None:
            join_key, player_join = parsed_join
            existing_join = player_joins.get(join_key)
            if existing_join is None:
                player_joins[join_key] = player_join
            else:
                player_joins[join_key] = merge_player_joins(
                    join_key, existing_join, player_join
                )

        result = value.get("result")
        if not isinstance(result, dict) or not result.get("manifestLocation"):
            continue
        try:
            recording = parse_recording(value, record_order)
            # Make UTC representability part of canonical metadata validation.
            ns_to_utc_iso(recording.file_started_at_ns)
            ns_to_utc_iso(recording.file_ended_at_ns)
        except (InvalidRecordError, OSError, OverflowError, ValueError) as exc:
            invalid_item = IndexedInvalidRecording(
                study_date=study_date,
                invalid=invalid_recording_info(value, record_order),
            )
            invalid_items.append(invalid_item)
            issues.append(
                issue_values(
                    severity="error",
                    issue_type="invalid_recording_metadata",
                    study_date=study_date,
                    loose_fields=loose_recording_issue_fields(value),
                    message=f"Cleaned JSON item {record_order}: {exc}",
                )
            )
            error_count += 1
            continue

        indexed = IndexedRecording(study_date=study_date, recording=recording)
        existing = recordings.get(recording.media_relative_path)
        if existing is None:
            recordings[recording.media_relative_path] = indexed
        elif existing.recording.identity_signature() == recording.identity_signature():
            issues.append(
                issue_values(
                    severity="warning",
                    issue_type="duplicate_recording_metadata",
                    indexed=existing,
                    message="An identical recording metadata item was deduplicated.",
                )
            )
        else:
            raise AlignmentFatalError(
                "Conflicting recording metadata uses the same media path in "
                f"study date {study_date}: {recording.media_relative_path}"
            )

    for invalid_item in invalid_items:
        source = invalid_item.invalid.media_relative_path
        if source:
            if source in recordings or source in invalid_recordings:
                raise AlignmentFatalError(
                    "Conflicting recording metadata uses the same media path in "
                    f"study date {study_date}: {source}"
                )
            invalid_recordings[source] = invalid_item
        player_join = player_joins.get(invalid_item.invalid.join_key)
        if player_join is not None:
            invalid_item.invalid.enrich(player_join)

    for indexed in recordings.values():
        recording = indexed.recording
        player_join = player_joins.get(recording.join_key)
        if player_join is None:
            issues.append(
                issue_values(
                    severity="warning",
                    issue_type="missing_participant_join",
                    indexed=indexed,
                    message=(
                        "No matching player_join record was found for this "
                        "recording."
                    ),
                )
            )
        else:
            recording.participant_id = player_join.participant_id
            recording.participant_session_id = (
                player_join.participant_session_id
            )
            recording.preset_id = player_join.preset_id
            recording.participant_join_time_ms = player_join.join_time_ms
            if not recording.participant_id:
                issues.append(
                    issue_values(
                        severity="warning",
                        issue_type="incomplete_participant_join",
                        indexed=indexed,
                        message=(
                            "The matching player_join record has no participantId."
                        ),
                    )
                )
        if recording.duration_ns != recording.bounds_duration_ns:
            issues.append(
                issue_values(
                    severity="warning",
                    issue_type="recording_duration_mismatch",
                    indexed=indexed,
                    message=(
                        "result.file.duration differs from endedAt - startedAt; "
                        "the declared duration is retained for bounds checks."
                    ),
                )
            )

    # Invalid metadata without a safe media path must still appear in the
    # recording-info output.
    for invalid_item in invalid_items:
        if invalid_item.invalid.media_relative_path:
            continue
        synthetic_key = f"__invalid__/{study_date}/{invalid_item.invalid.record_order}"
        invalid_recordings[synthetic_key] = invalid_item

    return recordings, invalid_recordings, error_count


def safe_posix_source(room: str, relative_file: str) -> str:
    room_path = PurePosixPath(room)
    relative_path = PurePosixPath(relative_file)
    for value, path in ((room, room_path), (relative_file, relative_path)):
        if (
            not value
            or path.is_absolute()
            or any(part in {"", ".", ".."} for part in path.parts)
        ):
            raise ValueError(f"Unsafe transcription source path: {value!r}")
    if len(room_path.parts) != 1:
        raise ValueError(f"Transcription room must be one path component: {room!r}")
    return (room_path / relative_path).as_posix()


def scalar_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, Decimal):
        return format_decimal_seconds(value)
    return str(value)


def decimal_equivalent(csv_value: str, json_value: Any) -> bool:
    try:
        left = Decimal(csv_value)
        right = Decimal(str(json_value))
    except (InvalidOperation, ValueError):
        return csv_value == scalar_text(json_value)
    if not left.is_finite() or not right.is_finite():
        return csv_value == scalar_text(json_value)
    return left == right


def speaker_equivalent(csv_value: str, json_value: Any) -> bool:
    return csv_value == ("" if json_value is None else str(json_value))


def read_json_payload(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as input_file:
        return json.load(input_file, parse_float=Decimal)


def read_transcript_candidate(
    csv_path: Path,
    transcript_root: Path,
    configured_dates: set[str],
) -> TranscriptCandidate:
    csv_relative_path = csv_path.relative_to(transcript_root).as_posix()
    relative_parts = csv_path.relative_to(transcript_root).parts
    if len(relative_parts) != 2:
        raise ValueError(
            "Transcript CSV must be directly inside one room folder: "
            f"{csv_relative_path}"
        )
    room = relative_parts[0]
    room_match = ROOM_PATTERN.fullmatch(room)
    if room_match is None:
        raise ValueError(
            f"Transcript room does not match session_YYYYMMDD-*: {room!r}"
        )
    study_date = room_match.group("study_date")
    if study_date not in configured_dates:
        raise ValueError(
            f"No --study-export was configured for transcript date {study_date}"
        )

    if not csv_path.name.endswith(TRANSCRIPT_CSV_SUFFIX):
        raise ValueError(f"Unexpected transcript CSV name: {csv_path.name}")
    player = csv_path.name[: -len(TRANSCRIPT_CSV_SUFFIX)]
    if not player:
        raise ValueError(f"Transcript CSV has no player identifier: {csv_path.name}")
    relative_file = (PurePosixPath(player) / f"{player}.mp4").as_posix()
    source_relative_path = safe_posix_source(room, relative_file)
    json_path = csv_path.with_name(f"{player}{TRANSCRIPT_JSON_SUFFIX}")
    json_relative_path = json_path.relative_to(transcript_root).as_posix()
    candidate = TranscriptCandidate(
        study_date=study_date,
        room=room,
        player=player,
        source_relative_path=source_relative_path,
        csv_path=csv_path,
        csv_relative_path=csv_relative_path,
        json_path=json_path,
        json_relative_path=json_relative_path,
    )

    with csv_path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        headers = tuple(reader.fieldnames or ())
        missing_headers = [
            field_name for field_name in SOURCE_CSV_FIELDS if field_name not in headers
        ]
        if missing_headers:
            raise ValueError(
                "Transcript CSV is missing required columns: "
                + ", ".join(missing_headers)
            )
        candidate.rows = list(reader)

    if not json_path.is_file():
        raise ValueError(f"Paired transcript JSON is missing: {json_relative_path}")
    payload = read_json_payload(json_path)
    if (
        not isinstance(payload, list)
        or len(payload) != 1
        or not isinstance(payload[0], dict)
    ):
        raise ValueError(
            "Paired transcript JSON must be a one-item array containing an object"
        )
    item = payload[0]
    expected_recording_values = {
        "room": room,
        "player": player,
        "relative_file": relative_file,
    }
    for field_name, expected_value in expected_recording_values.items():
        if str(item.get(field_name, "")) != expected_value:
            raise ValueError(
                f"Paired JSON {field_name} disagrees with its path: "
                f"{item.get(field_name)!r} != {expected_value!r}"
            )

    raw_segments = item.get("segments")
    if not isinstance(raw_segments, list):
        raise ValueError("Paired transcript JSON field 'segments' must be a list")
    if len(candidate.rows) != len(raw_segments):
        raise ValueError(
            "Transcript CSV/JSON segment counts disagree: "
            f"{len(candidate.rows)} != {len(raw_segments)}"
        )

    for segment_index, (row, segment) in enumerate(
        zip(candidate.rows, raw_segments)
    ):
        if not isinstance(segment, dict):
            raise ValueError(
                f"Paired transcript JSON segment {segment_index} is not an object"
            )
        stable_values = {
            "file_index": "0",
            "file": str(item.get("file", "")),
            "relative_file": relative_file,
            "room": room,
            "player": player,
            "segment_index": str(segment_index),
            "text": str(segment.get("text", "")),
        }
        for field_name, expected_value in stable_values.items():
            if row.get(field_name, "") != expected_value:
                raise ValueError(
                    f"Transcript CSV/JSON mismatch at segment {segment_index}, "
                    f"field {field_name}: {row.get(field_name)!r} != "
                    f"{expected_value!r}"
                )
        for field_name, json_field_name in (
            ("generation_time", "generation_time"),
            ("start_time", "start_time"),
            ("end_time", "end_time"),
        ):
            json_value = (
                item.get(json_field_name)
                if field_name == "generation_time"
                else segment.get(json_field_name)
            )
            if not decimal_equivalent(row.get(field_name, ""), json_value):
                raise ValueError(
                    f"Transcript CSV/JSON mismatch at segment {segment_index}, "
                    f"field {field_name}: {row.get(field_name)!r} != "
                    f"{json_value!r}"
                )
        if not speaker_equivalent(
            row.get("speaker_id", ""), segment.get("speaker_id")
        ):
            raise ValueError(
                f"Transcript CSV/JSON mismatch at segment {segment_index}, "
                "field speaker_id"
            )

    return candidate


def discover_transcript_candidates(
    transcript_root: Path,
    configured_dates: set[str],
    issues: list[dict[str, Any]],
) -> tuple[list[TranscriptCandidate], int]:
    if not transcript_root.is_dir():
        raise AlignmentFatalError(
            f"VibeVoice transcript root does not exist: {transcript_root}"
        )
    csv_paths = sorted(transcript_root.rglob(f"*{TRANSCRIPT_CSV_SUFFIX}"))
    candidates: list[TranscriptCandidate] = []
    error_count = 0
    for csv_path in csv_paths:
        try:
            candidate = read_transcript_candidate(
                csv_path, transcript_root, configured_dates
            )
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            relative_path = csv_path.relative_to(transcript_root).as_posix()
            relative_parts = csv_path.relative_to(transcript_root).parts
            room = relative_parts[-2] if len(relative_parts) >= 2 else ""
            player = (
                csv_path.name[: -len(TRANSCRIPT_CSV_SUFFIX)]
                if csv_path.name.endswith(TRANSCRIPT_CSV_SUFFIX)
                else csv_path.stem
            )
            match = ROOM_PATTERN.fullmatch(room)
            study_date = match.group("study_date") if match else ""
            source = ""
            try:
                relative_file = (
                    PurePosixPath(player) / f"{player}.mp4"
                ).as_posix()
                source = safe_posix_source(room, relative_file)
            except ValueError:
                pass
            candidate = TranscriptCandidate(
                study_date=study_date,
                room=room,
                player=player,
                source_relative_path=source,
                csv_path=csv_path,
                csv_relative_path=relative_path,
                json_path=csv_path.with_name(f"{player}{TRANSCRIPT_JSON_SUFFIX}"),
                json_relative_path=(
                    PurePosixPath(room) / f"{player}{TRANSCRIPT_JSON_SUFFIX}"
                ).as_posix(),
                error_message=str(exc),
            )
            issues.append(
                issue_values(
                    severity="error",
                    issue_type="invalid_vibevoice_transcript",
                    study_date=study_date,
                    loose_fields={"media_relative_path": source},
                    transcript_csv_relative_path=relative_path,
                    transcript_json_relative_path=candidate.json_relative_path,
                    message=str(exc),
                )
            )
            error_count += 1
        candidates.append(candidate)
    return candidates, error_count


def common_segment_fields(indexed: IndexedRecording) -> dict[str, Any]:
    recording = indexed.recording
    return {
        "study_date": indexed.study_date,
        "study_id": recording.study_id,
        "study_room_id": recording.study_room_id,
        "livekit_room_sid": recording.livekit_room_sid,
        "room_name": recording.room_name,
        "recording_session_id": recording.recording_session_id,
        "participant_id": recording.participant_id,
        "participant_session_id": recording.participant_session_id,
        "publisher_identity": recording.publisher_identity,
        "preset_id": recording.preset_id,
        "egress_id": recording.egress_id,
        "manifest_location": recording.manifest_location,
        "media_relative_path": recording.media_relative_path,
        "transcript_csv_relative_path": indexed.transcript_csv_relative_path,
        "transcript_json_relative_path": indexed.transcript_json_relative_path,
    }


def process_candidate_segments(
    indexed: IndexedRecording,
    candidate: TranscriptCandidate,
    issues: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    recording = indexed.recording
    rows: list[dict[str, Any]] = []
    error_count = 0

    if not candidate.rows:
        recording.transcript_status = "empty"
        recording.segment_count = 0
        issues.append(
            issue_values(
                severity="warning",
                issue_type="empty_transcript",
                indexed=indexed,
                message="The matched VibeVoice transcript contains no segments.",
            )
        )
        return rows, error_count

    recording_duration_sec = format_decimal_seconds(
        Decimal(recording.duration_ns) / Decimal(NANOSECONDS_PER_SECOND)
    )
    for source_row_number, source in enumerate(candidate.rows, start=2):
        raw_segment_index = source.get("segment_index", "")
        try:
            segment_index = int(raw_segment_index)
        except ValueError:
            segment_index = raw_segment_index
        try:
            recording_start = parse_relative_seconds(
                source.get("start_time"), "start_time"
            )
            recording_end = parse_relative_seconds(
                source.get("end_time"), "end_time"
            )
            if recording_end < recording_start:
                raise ValueError("end_time is earlier than start_time")
        except ValueError as exc:
            issues.append(
                issue_values(
                    severity="error",
                    issue_type="invalid_transcript_segment",
                    indexed=indexed,
                    segment_index=segment_index,
                    message=(
                        f"CSV row {source_row_number}: {exc}; segment skipped."
                    ),
                )
            )
            error_count += 1
            continue

        relative_start_ns = relative_seconds_to_ns(recording_start)
        relative_end_ns = relative_seconds_to_ns(recording_end)
        absolute_start_ns = recording.file_started_at_ns + relative_start_ns
        absolute_end_ns = recording.file_started_at_ns + relative_end_ns
        interval_status = (
            "zero_duration"
            if relative_end_ns == relative_start_ns
            else "valid"
        )
        if relative_start_ns > recording.duration_ns:
            bounds_status = "starts_after_recording"
        elif relative_end_ns > recording.duration_ns:
            bounds_status = "ends_after_recording"
        else:
            bounds_status = "within_recording"

        if interval_status == "zero_duration":
            issues.append(
                issue_values(
                    severity="warning",
                    issue_type="zero_duration_segment",
                    indexed=indexed,
                    segment_index=segment_index,
                    message=(
                        "Segment start and end are equal; it was retained "
                        "without modification."
                    ),
                )
            )
        if bounds_status != "within_recording":
            overrun_ns = relative_end_ns - recording.duration_ns
            issues.append(
                issue_values(
                    severity="warning",
                    issue_type="segment_outside_recording_bounds",
                    indexed=indexed,
                    segment_index=segment_index,
                    message=(
                        "Segment extends beyond the declared recording duration "
                        f"by {overrun_ns} ns; it was retained without clamping."
                    ),
                )
            )

        text = source.get("text", "")
        event_match = EVENT_PATTERN.fullmatch(text.strip())
        event_label = event_match.group(1).strip() if event_match else ""
        generation_time = source.get("generation_time", "")
        try:
            generation_time = format_decimal_seconds(Decimal(generation_time))
        except InvalidOperation:
            pass
        rows.append(
            {
                **common_segment_fields(indexed),
                "source_file_index": source.get("file_index", ""),
                "source_file": source.get("file", ""),
                "source_relative_file": source.get("relative_file", ""),
                "segment_index": segment_index,
                "generation_time_sec": generation_time,
                "speaker_id": source.get("speaker_id", ""),
                "text": text,
                "segment_kind": (
                    "acoustic_event" if event_match else "speech"
                ),
                "event_label": event_label,
                "recording_start_sec": format_decimal_seconds(recording_start),
                "recording_end_sec": format_decimal_seconds(recording_end),
                "recording_duration_sec": recording_duration_sec,
                "absolute_start_unix_s": unix_ns_to_seconds(absolute_start_ns),
                "absolute_end_unix_s": unix_ns_to_seconds(absolute_end_ns),
                "absolute_start_ns": str(absolute_start_ns),
                "absolute_end_ns": str(absolute_end_ns),
                "absolute_start_ms": (
                    absolute_start_ns // NANOSECONDS_PER_MILLISECOND
                ),
                "absolute_end_ms": (
                    absolute_end_ns // NANOSECONDS_PER_MILLISECOND
                ),
                "absolute_start_utc": ns_to_utc_iso(absolute_start_ns),
                "absolute_end_utc": ns_to_utc_iso(absolute_end_ns),
                "interval_status": interval_status,
                "bounds_status": bounds_status,
            }
        )

    recording.segment_count = len(rows)
    recording.transcript_status = "partial" if error_count else "matched"
    return rows, error_count


def associate_transcripts(
    recordings: dict[str, IndexedRecording],
    invalid_recordings: dict[str, IndexedInvalidRecording],
    candidates: Iterable[TranscriptCandidate],
    issues: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    grouped: dict[str, list[TranscriptCandidate]] = defaultdict(list)
    source_less_candidates: list[TranscriptCandidate] = []
    for candidate in candidates:
        if candidate.source_relative_path:
            grouped[candidate.source_relative_path].append(candidate)
        else:
            source_less_candidates.append(candidate)

    segment_rows: list[dict[str, Any]] = []
    error_count = 0
    extra_transcripts = len(source_less_candidates)

    for source, source_candidates in sorted(grouped.items()):
        indexed = recordings.get(source)
        invalid = invalid_recordings.get(source)
        if len(source_candidates) > 1:
            if indexed is not None:
                indexed.recording.transcript_status = "ambiguous"
            for candidate in source_candidates:
                issues.append(
                    issue_values(
                        severity="error",
                        issue_type="ambiguous_transcript_mapping",
                        indexed=indexed,
                        invalid=invalid,
                        study_date=candidate.study_date,
                        loose_fields={"media_relative_path": source},
                        transcript_csv_relative_path=candidate.csv_relative_path,
                        transcript_json_relative_path=candidate.json_relative_path,
                        message=(
                            f"{len(source_candidates)} transcript CSVs map to "
                            "the same recording; none were aligned."
                        ),
                    )
                )
                error_count += 1
            continue

        candidate = source_candidates[0]
        if indexed is None and invalid is None:
            extra_transcripts += 1
            issues.append(
                issue_values(
                    severity="warning",
                    issue_type="transcript_without_metadata",
                    study_date=candidate.study_date,
                    loose_fields={"media_relative_path": source},
                    transcript_csv_relative_path=candidate.csv_relative_path,
                    transcript_json_relative_path=candidate.json_relative_path,
                    message=(
                        "No recording metadata exactly matched this VibeVoice "
                        "transcript."
                    ),
                )
            )
            continue

        if invalid is not None:
            invalid.transcript_csv_relative_path = candidate.csv_relative_path
            invalid.transcript_json_relative_path = candidate.json_relative_path
            invalid.invalid.row["transcript_status"] = "invalid"
            issues.append(
                issue_values(
                    severity="warning",
                    issue_type="transcript_for_invalid_recording_metadata",
                    invalid=invalid,
                    message=(
                        "The transcript matched recording metadata that could "
                        "not be validated, so it was not time-aligned."
                    ),
                )
            )
            continue

        assert indexed is not None
        indexed.transcript_csv_relative_path = candidate.csv_relative_path
        indexed.transcript_json_relative_path = candidate.json_relative_path
        if candidate.study_date != indexed.study_date:
            indexed.recording.transcript_status = "invalid"
            issues.append(
                issue_values(
                    severity="error",
                    issue_type="study_date_mismatch",
                    indexed=indexed,
                    message=(
                        f"Transcript date {candidate.study_date} does not match "
                        f"metadata date {indexed.study_date}; not aligned."
                    ),
                )
            )
            error_count += 1
            continue
        if candidate.error_message:
            indexed.recording.transcript_status = "invalid"
            indexed.recording.segment_count = 0
            continue

        rows, candidate_errors = process_candidate_segments(
            indexed, candidate, issues
        )
        segment_rows.extend(rows)
        error_count += candidate_errors

    segment_rows.sort(
        key=lambda row: (
            int(row["absolute_start_ns"]),
            int(row["absolute_end_ns"]),
            str(row["media_relative_path"]),
            int(row["segment_index"]),
        )
    )
    return segment_rows, error_count, extra_transcripts


def recording_row(indexed: IndexedRecording) -> dict[str, Any]:
    recording = indexed.recording
    base = recording.to_csv_row()
    return {
        **base,
        "study_date": indexed.study_date,
        "file_started_at_unix_s": unix_ns_to_seconds(
            recording.file_started_at_ns
        ),
        "file_ended_at_unix_s": unix_ns_to_seconds(
            recording.file_ended_at_ns
        ),
        "transcript_csv_relative_path": (
            indexed.transcript_csv_relative_path
        ),
        "transcript_json_relative_path": (
            indexed.transcript_json_relative_path
        ),
    }


def invalid_recording_row(indexed: IndexedInvalidRecording) -> dict[str, Any]:
    row = dict(indexed.invalid.row)
    row.update(
        {
            "study_date": indexed.study_date,
            "transcript_csv_relative_path": (
                indexed.transcript_csv_relative_path
            ),
            "transcript_json_relative_path": (
                indexed.transcript_json_relative_path
            ),
        }
    )
    raw_started = str(row.get("file_started_at_ns") or "")
    raw_ended = str(row.get("file_ended_at_ns") or "")
    row["file_started_at_unix_s"] = (
        unix_ns_to_seconds(int(raw_started)) if raw_started.isdigit() else ""
    )
    row["file_ended_at_unix_s"] = (
        unix_ns_to_seconds(int(raw_ended)) if raw_ended.isdigit() else ""
    )
    return row


def output_paths(output_dir: Path) -> tuple[Path, Path, Path]:
    return (
        output_dir / RECORDING_INFO_FILENAME,
        output_dir / ALIGNED_SEGMENTS_FILENAME,
        output_dir / ALIGNMENT_ISSUES_FILENAME,
    )


def validate_output_preflight(
    transcript_root: Path,
    output_dir: Path,
    overwrite: bool,
) -> None:
    transcript_resolved = transcript_root.resolve()
    output_resolved = output_dir.resolve()
    if output_resolved == transcript_resolved or output_resolved.is_relative_to(
        transcript_resolved
    ):
        raise AlignmentFatalError(
            "Output directory must not be the transcript root or a directory "
            "inside it."
        )
    existing = [path for path in output_paths(output_dir) if path.exists()]
    if existing and not overwrite:
        raise AlignmentFatalError(
            "Output files already exist; pass --overwrite to replace all three: "
            + ", ".join(str(path) for path in existing)
        )
    for path in existing:
        if not path.is_file():
            raise AlignmentFatalError(f"Output target is not a file: {path}")


def stage_csv(
    output_dir: Path,
    target: Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict[str, Any]],
) -> Path:
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_dir,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_name = output_file.name
            writer = csv.DictWriter(
                output_file,
                fieldnames=list(fieldnames),
                extrasaction="ignore",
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
    output_dir: Path,
    recording_rows: list[dict[str, Any]],
    segment_rows: list[dict[str, Any]],
    issues: list[dict[str, Any]],
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = output_paths(output_dir)
    staged_paths: list[Path] = []
    backup_paths: dict[Path, Path] = {}
    replaced_targets: list[Path] = []
    try:
        staged_paths.append(
            stage_csv(output_dir, targets[0], RECORDING_FIELDS, recording_rows)
        )
        staged_paths.append(
            stage_csv(output_dir, targets[1], SEGMENT_FIELDS, segment_rows)
        )
        staged_paths.append(
            stage_csv(output_dir, targets[2], ISSUE_FIELDS, issues)
        )

        for target in targets:
            if not target.exists():
                continue
            with tempfile.NamedTemporaryFile(
                dir=output_dir,
                prefix=f".{target.name}.",
                suffix=".backup",
                delete=False,
            ) as backup_file:
                backup_path = Path(backup_file.name)
            try:
                shutil.copy2(target, backup_path)
            except Exception:
                backup_path.unlink(missing_ok=True)
                raise
            backup_paths[target] = backup_path

        for staged_path, target in zip(staged_paths, targets):
            os.replace(staged_path, target)
            replaced_targets.append(target)
    except Exception as commit_error:
        rollback_errors: list[str] = []
        for target in reversed(replaced_targets):
            backup_path = backup_paths.get(target)
            try:
                if backup_path is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup_path, target)
            except Exception as rollback_error:  # pragma: no cover
                rollback_errors.append(f"{target}: {rollback_error}")
        if rollback_errors:
            raise AlignmentFatalError(
                "CSV commit failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from commit_error
        raise
    finally:
        for staged_path in staged_paths:
            staged_path.unlink(missing_ok=True)
        for backup_path in backup_paths.values():
            backup_path.unlink(missing_ok=True)
    return targets


def align_vibevoice_transcripts(
    study_exports: dict[str, Path],
    transcript_root: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> AlignmentSummary:
    validate_output_preflight(transcript_root, output_dir, overwrite)
    issues: list[dict[str, Any]] = []
    recordings: dict[str, IndexedRecording] = {}
    invalid_recordings: dict[str, IndexedInvalidRecording] = {}
    metadata_errors = 0

    for study_date, cleaned_json in sorted(study_exports.items()):
        try:
            date_recordings, date_invalid, date_errors = (
                extract_recordings_for_study(study_date, cleaned_json, issues)
            )
        except UnicodeError as exc:
            raise AlignmentFatalError(
                f"Cleaned JSON is not valid UTF-8: {cleaned_json}: {exc}"
            ) from exc
        for source, indexed in date_recordings.items():
            if source in recordings or source in invalid_recordings:
                raise AlignmentFatalError(
                    "The same media path occurs in multiple study exports: "
                    f"{source}"
                )
            recordings[source] = indexed
        for source, invalid in date_invalid.items():
            if source in recordings or source in invalid_recordings:
                raise AlignmentFatalError(
                    "The same media path occurs in multiple study exports: "
                    f"{source}"
                )
            invalid_recordings[source] = invalid
        metadata_errors += date_errors

    candidates, discovery_errors = discover_transcript_candidates(
        transcript_root, set(study_exports), issues
    )
    segment_rows, segment_errors, extra_transcripts = associate_transcripts(
        recordings, invalid_recordings, candidates, issues
    )

    recording_rows = [
        recording_row(indexed) for indexed in recordings.values()
    ]
    recording_rows.extend(
        invalid_recording_row(indexed)
        for indexed in invalid_recordings.values()
    )
    recording_rows.sort(
        key=lambda row: (
            (
                0,
                int(str(row.get("file_started_at_ns") or "")),
            )
            if str(row.get("file_started_at_ns") or "").isdigit()
            else (1, 0),
            str(row.get("study_date") or ""),
            str(row.get("media_relative_path") or ""),
        )
    )
    severity_order = {"error": 0, "warning": 1}
    issues.sort(
        key=lambda row: (
            severity_order.get(str(row.get("severity")), 2),
            str(row.get("issue_type")),
            str(row.get("study_date")),
            str(row.get("media_relative_path")),
            str(row.get("transcript_csv_relative_path")),
            str(row.get("segment_index")),
        )
    )
    targets = commit_outputs(
        output_dir, recording_rows, segment_rows, issues
    )

    statuses = [
        indexed.recording.transcript_status for indexed in recordings.values()
    ]
    error_count = metadata_errors + discovery_errors + segment_errors
    return AlignmentSummary(
        recording_count=len(recording_rows),
        matched_recordings=statuses.count("matched"),
        empty_recordings=statuses.count("empty"),
        missing_recordings=statuses.count("missing"),
        partial_recordings=statuses.count("partial"),
        invalid_recordings=(
            statuses.count("invalid") + len(invalid_recordings)
        ),
        ambiguous_recordings=statuses.count("ambiguous"),
        extra_transcripts=extra_transcripts,
        segment_count=len(segment_rows),
        issue_count=len(issues),
        error_count=error_count,
        output_paths=targets,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        study_exports = parse_study_exports(args.study_export)
        summary = align_vibevoice_transcripts(
            study_exports=study_exports,
            transcript_root=args.transcript_root,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        )
    except (AlignmentFatalError, OSError) as exc:
        eprint(f"error: {exc}")
        return 2
    print(
        "VibeVoice alignment summary: "
        f"recordings={summary.recording_count}, "
        f"matched={summary.matched_recordings}, "
        f"empty={summary.empty_recordings}, "
        f"missing={summary.missing_recordings}, "
        f"partial={summary.partial_recordings}, "
        f"invalid={summary.invalid_recordings}, "
        f"ambiguous={summary.ambiguous_recordings}, "
        f"extra_transcripts={summary.extra_transcripts}, "
        f"segments={summary.segment_count}, "
        f"issues={summary.issue_count}, "
        f"errors={summary.error_count}"
    )
    for output_path in summary.output_paths:
        print(output_path)
    return summary.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
