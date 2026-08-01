#!/usr/bin/env python3
"""Align WhisperX timestamps and select segments from study task periods.

The cleaned study export contains LiveKit egress metadata whose
``result.file.startedAt`` value is the Unix-nanosecond timestamp of the first
instant in the recorded MP4.  WhisperX segment timestamps are seconds relative
to that MP4, so the two sources can be joined without re-reading the media.

Usage::

    python scripts/align_whisperx_transcripts.py \
      CLEANED_JSON WHISPERX_ROOT OUTPUT_DIR [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, localcontext
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Sequence, TextIO

NANOSECONDS_PER_SECOND = 1_000_000_000
NANOSECONDS_PER_MILLISECOND = 1_000_000
JSON_CHUNK_SIZE = 1024 * 1024
WHISPERX_JSON_SUFFIX = ".whisperx.json"

RECORDING_INFO_FILENAME = "recording_info.csv"
ALIGNED_SEGMENTS_FILENAME = "aligned_transcript_segments.csv"
ALIGNMENT_ISSUES_FILENAME = "transcript_alignment_issues.csv"
TASK_PERIOD_SEGMENTS_FILENAME = "task_period_transcript_segments.csv"

TARGET_TASK_ASSETS = {
    4: "grid_task_3",
    5: "grid_task_4",
    6: "grid_task_5",
}

RECORDING_FIELDS = [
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
    "transcript_relative_path",
    "transcript_status",
    "segment_count",
]

SEGMENT_FIELDS = [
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
    "media_relative_path",
    "transcript_relative_path",
    "segment_index",
    "text",
    "recording_start_sec",
    "recording_end_sec",
    "absolute_start_ns",
    "absolute_end_ns",
    "absolute_start_ms",
    "absolute_end_ms",
    "absolute_start_utc",
    "absolute_end_utc",
    "avg_logprob",
    "language",
    "model",
    "whisperx_version",
    "aligned",
]

TASK_SEGMENT_FIELDS = SEGMENT_FIELDS + [
    "task_grid",
    "task_asset",
    "task_period_index",
    "task_start_ns",
    "task_end_ns",
    "task_start_ms",
    "task_end_ms",
    "task_start_utc",
    "task_end_utc",
    "task_overlap_ns",
    "task_overlap_sec",
    "crosses_task_boundary",
]

ISSUE_FIELDS = [
    "severity",
    "issue_type",
    "study_id",
    "study_room_id",
    "room_name",
    "recording_session_id",
    "participant_id",
    "publisher_identity",
    "egress_id",
    "media_relative_path",
    "transcript_relative_path",
    "segment_index",
    "message",
]


class AlignmentFatalError(ValueError):
    """A run-wide error that prevents all output files from being committed."""


class InvalidRecordError(ValueError):
    """A malformed individual recording record that can be reported and skipped."""


class InvalidTaskEventError(ValueError):
    """A malformed selected task event that can be reported and skipped."""


class TaskAssetMismatchError(InvalidTaskEventError):
    """A selected task start whose asset conflicts with its numeric grid."""


@dataclass
class PlayerJoin:
    participant_id: str = ""
    participant_session_id: str = ""
    preset_id: str = ""
    join_time_ms: str = ""
    record_order: int = 0


@dataclass(frozen=True)
class TaskEvent:
    record_order: int
    study_id: str
    study_room_id: str
    grid: int
    action: str
    time_ms: int
    asset: str = ""

    @property
    def grouping_key(self) -> tuple[str, str, int]:
        return (self.study_id, self.study_room_id, self.grid)

    @property
    def identity_signature(self) -> tuple[Any, ...]:
        return (
            self.study_id,
            self.study_room_id,
            self.grid,
            self.action,
            self.time_ms,
            self.asset,
        )


@dataclass(frozen=True)
class TaskWindow:
    study_id: str
    study_room_id: str
    grid: int
    asset: str
    period_index: int
    start_ms: int
    end_ms: int

    @property
    def room_key(self) -> tuple[str, str]:
        return (self.study_id, self.study_room_id)

    @property
    def start_ns(self) -> int:
        return self.start_ms * NANOSECONDS_PER_MILLISECOND

    @property
    def end_ns(self) -> int:
        return self.end_ms * NANOSECONDS_PER_MILLISECOND


@dataclass
class Recording:
    record_order: int
    study_id: str
    study_room_id: str
    livekit_room_sid: str
    room_name: str
    recording_session_id: str
    publisher_identity: str
    egress_id: str
    egress_status: str
    manifest_location: str
    media_location: str
    media_relative_path: str
    media_size_bytes: str
    file_started_at_ns: int
    file_ended_at_ns: int
    duration_ns: int
    egress_started_at_ns: str
    egress_ended_at_ns: str
    participant_id: str = ""
    participant_session_id: str = ""
    preset_id: str = ""
    participant_join_time_ms: str = ""
    transcript_relative_path: str = ""
    transcript_status: str = "missing"
    segment_count: int = 0

    @property
    def bounds_duration_ns(self) -> int:
        return self.file_ended_at_ns - self.file_started_at_ns

    @property
    def join_key(self) -> tuple[str, str, str]:
        return (self.study_id, self.study_room_id, self.recording_session_id)

    def identity_signature(self) -> tuple[Any, ...]:
        return (
            self.study_id,
            self.study_room_id,
            self.livekit_room_sid,
            self.room_name,
            self.recording_session_id,
            self.publisher_identity,
            self.egress_id,
            self.manifest_location,
            self.media_location,
            self.media_size_bytes,
            self.file_started_at_ns,
            self.file_ended_at_ns,
            self.duration_ns,
            self.egress_started_at_ns,
            self.egress_ended_at_ns,
        )

    def to_csv_row(self) -> dict[str, Any]:
        return {
            "study_id": self.study_id,
            "study_room_id": self.study_room_id,
            "livekit_room_sid": self.livekit_room_sid,
            "room_name": self.room_name,
            "recording_session_id": self.recording_session_id,
            "participant_id": self.participant_id,
            "participant_session_id": self.participant_session_id,
            "publisher_identity": self.publisher_identity,
            "preset_id": self.preset_id,
            "participant_join_time_ms": self.participant_join_time_ms,
            "egress_id": self.egress_id,
            "egress_status": self.egress_status,
            "manifest_location": self.manifest_location,
            "media_location": self.media_location,
            "media_relative_path": self.media_relative_path,
            "media_size_bytes": self.media_size_bytes,
            "file_started_at_ns": str(self.file_started_at_ns),
            "file_ended_at_ns": str(self.file_ended_at_ns),
            "file_started_at_ms": self.file_started_at_ns
            // NANOSECONDS_PER_MILLISECOND,
            "file_ended_at_ms": self.file_ended_at_ns
            // NANOSECONDS_PER_MILLISECOND,
            "file_started_at_utc": ns_to_utc_iso(self.file_started_at_ns),
            "file_ended_at_utc": ns_to_utc_iso(self.file_ended_at_ns),
            "duration_ns": str(self.duration_ns),
            "duration_sec": format_decimal_seconds(
                Decimal(self.duration_ns) / Decimal(NANOSECONDS_PER_SECOND)
            ),
            "egress_started_at_ns": self.egress_started_at_ns,
            "egress_ended_at_ns": self.egress_ended_at_ns,
            "transcript_relative_path": self.transcript_relative_path,
            "transcript_status": self.transcript_status,
            "segment_count": self.segment_count,
        }


@dataclass
class InvalidRecordingInfo:
    """Best-effort CSV provenance for a selected but malformed recording."""

    record_order: int
    row: dict[str, Any]

    @property
    def media_relative_path(self) -> str:
        return str(self.row.get("media_relative_path") or "")

    @property
    def join_key(self) -> tuple[str, str, str]:
        return (
            str(self.row.get("study_id") or ""),
            str(self.row.get("study_room_id") or ""),
            str(self.row.get("recording_session_id") or ""),
        )

    def enrich(self, player_join: PlayerJoin) -> None:
        self.row["participant_id"] = player_join.participant_id
        self.row["participant_session_id"] = player_join.participant_session_id
        self.row["preset_id"] = player_join.preset_id
        self.row["participant_join_time_ms"] = player_join.join_time_ms


@dataclass
class TranscriptCandidate:
    path: Path
    relative_path: str
    derived_source: str
    source_relative_path: str
    source_from_payload: bool = False
    payload: dict[str, Any] | None = None
    error_message: str = ""

    @property
    def association_keys(self) -> tuple[str, ...]:
        if self.source_from_payload:
            return (self.source_relative_path,)
        return (self.derived_source,)


@dataclass
class AlignmentSummary:
    recording_count: int
    matched_recordings: int
    empty_recordings: int
    missing_recordings: int
    invalid_recordings: int
    extra_transcripts: int
    segment_count: int
    task_period_count: int
    task_segment_count: int
    issue_count: int
    error_count: int
    output_paths: tuple[Path, ...] = field(default_factory=tuple)

    @property
    def paired_recordings(self) -> int:
        return self.matched_recordings + self.empty_recordings

    @property
    def exit_code(self) -> int:
        return 1 if self.error_count else 0


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Align WhisperX transcript segments to Unix timestamps from a "
            "cleaned study JSON export."
        )
    )
    parser.add_argument(
        "cleaned_json",
        type=Path,
        help="Cleaned study JSON containing recording and player_join records",
    )
    parser.add_argument(
        "whisperx_root",
        type=Path,
        help="Root containing recursively mirrored *.whisperx.json outputs",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory for recording, raw/filtered segment, and issue CSV files",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace all four output CSV files if they already exist",
    )
    return parser.parse_args(argv)


def first_non_whitespace_character(input_file: TextIO) -> str:
    while True:
        character = input_file.read(1)
        if character == "":
            raise AlignmentFatalError("Cleaned JSON is empty.")
        if not character.isspace():
            return character


def skip_whitespace(buffer: str, position: int) -> int:
    while position < len(buffer) and buffer[position].isspace():
        position += 1
    return position


def refill_buffer(
    input_file: TextIO,
    buffer: str,
    position: int,
) -> tuple[str, int, bool]:
    while position >= len(buffer):
        chunk = input_file.read(JSON_CHUNK_SIZE)
        if chunk == "":
            return buffer, position, True
        buffer = buffer[position:] + chunk
        position = 0
    return buffer, position, False


def ensure_trailing_whitespace_only(
    input_file: TextIO,
    buffer: str,
    position: int,
) -> None:
    while True:
        position = skip_whitespace(buffer, position)
        if position < len(buffer):
            raise AlignmentFatalError(
                "Unexpected data after the cleaned JSON top-level array."
            )
        chunk = input_file.read(JSON_CHUNK_SIZE)
        if chunk == "":
            return
        buffer = chunk
        position = 0


def iter_top_level_array_items(input_file: TextIO) -> Iterator[Any]:
    """Yield a JSON array one item at a time with bounded read buffers."""
    decoder = json.JSONDecoder(parse_float=Decimal)
    buffer = ""
    position = 0

    buffer, position, eof = refill_buffer(input_file, buffer, position)
    if eof:
        raise AlignmentFatalError("Cleaned JSON is empty.")
    position = skip_whitespace(buffer, position)
    while position >= len(buffer):
        buffer, position, eof = refill_buffer(input_file, buffer, position)
        if eof:
            raise AlignmentFatalError("Cleaned JSON is empty.")
        position = skip_whitespace(buffer, position)

    if buffer[position] != "[":
        raise AlignmentFatalError("Expected a top-level JSON array.")
    position += 1
    first_item = True

    while True:
        position = skip_whitespace(buffer, position)
        while position >= len(buffer):
            buffer, position, eof = refill_buffer(input_file, buffer, position)
            if eof:
                raise AlignmentFatalError(
                    "Unexpected end of file while reading cleaned JSON."
                )
            position = skip_whitespace(buffer, position)

        if first_item and buffer[position] == "]":
            ensure_trailing_whitespace_only(input_file, buffer, position + 1)
            return

        if not first_item:
            if buffer[position] == "]":
                ensure_trailing_whitespace_only(input_file, buffer, position + 1)
                return
            if buffer[position] != ",":
                raise AlignmentFatalError(
                    "Expected ',' or ']' after a cleaned JSON array item."
                )
            position += 1
            position = skip_whitespace(buffer, position)
            while position >= len(buffer):
                buffer, position, eof = refill_buffer(input_file, buffer, position)
                if eof:
                    raise AlignmentFatalError(
                        "Unexpected end of file after a JSON array separator."
                    )
                position = skip_whitespace(buffer, position)

        while True:
            try:
                item, end_position = decoder.raw_decode(buffer, position)
                break
            except json.JSONDecodeError as exc:
                chunk = input_file.read(JSON_CHUNK_SIZE)
                if chunk == "":
                    raise AlignmentFatalError(
                        "Invalid cleaned JSON array item near character "
                        f"{position}: {exc}"
                    ) from exc
                buffer += chunk

        yield item
        buffer = buffer[end_position:]
        position = 0
        first_item = False


def iter_cleaned_records(input_path: Path) -> Iterator[tuple[int, Any]]:
    if not input_path.is_file():
        raise AlignmentFatalError(f"Cleaned JSON does not exist: {input_path}")

    with input_path.open("r", encoding="utf-8") as input_file:
        first_character = first_non_whitespace_character(input_file)
        input_file.seek(0)

        if first_character == "[":
            for index, record in enumerate(iter_top_level_array_items(input_file)):
                yield index, record
            return

        if first_character == "{":
            try:
                value = json.load(input_file, parse_float=Decimal)
            except json.JSONDecodeError as exc:
                raise AlignmentFatalError(f"Invalid cleaned JSON: {exc}") from exc
            if not isinstance(value, dict) or not isinstance(value.get("Items"), list):
                raise AlignmentFatalError(
                    "A top-level JSON object must contain an 'Items' array."
                )
            for index, record in enumerate(value["Items"]):
                yield index, record
            return

        raise AlignmentFatalError(
            "Cleaned JSON must be a top-level array or an object with an 'Items' array."
        )


def as_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def text_or_blank(value: Any) -> str:
    return "" if value is None else str(value)


def required_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidRecordError(f"{field_name} is missing or empty")
    return value.strip()


def parse_epoch_ns(value: Any, field_name: str, required: bool = True) -> str:
    if value is None and not required:
        return ""
    if isinstance(value, bool) or isinstance(value, (float, Decimal)):
        raise InvalidRecordError(
            f"{field_name} must be an exact non-negative integer nanosecond value"
        )
    if isinstance(value, int):
        if value < 0:
            raise InvalidRecordError(f"{field_name} must not be negative")
        return str(value)
    if isinstance(value, str) and value.isdigit():
        return value
    raise InvalidRecordError(
        f"{field_name} must be an exact non-negative integer nanosecond value"
    )


def parse_optional_nonnegative_integer(value: Any, field_name: str) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, bool) or isinstance(value, (float, Decimal)):
        raise InvalidRecordError(f"{field_name} must be a non-negative integer")
    if isinstance(value, int):
        if value < 0:
            raise InvalidRecordError(f"{field_name} must not be negative")
        return str(value)
    if isinstance(value, str) and value.isdigit():
        return value
    raise InvalidRecordError(f"{field_name} must be a non-negative integer")


def normalize_media_relative_path(filename: str) -> str:
    relative_path = filename[len("recordings/") :] if filename.startswith(
        "recordings/"
    ) else filename
    if not relative_path:
        raise InvalidRecordError("result.file.filename does not identify a media file")
    posix_path = PurePosixPath(relative_path)
    if posix_path.is_absolute() or any(
        part in {"", ".", ".."} for part in posix_path.parts
    ):
        raise InvalidRecordError(
            "result.file.filename must be a safe relative POSIX media path"
        )
    return relative_path


def validate_file_results(
    result: dict[str, Any], canonical_file: dict[str, Any]
) -> None:
    file_results = result.get("fileResults")
    if file_results in (None, []):
        return
    if not isinstance(file_results, list) or not isinstance(file_results[0], dict):
        raise InvalidRecordError("result.fileResults must contain file objects")
    duplicate_file = file_results[0]
    compared_fields = (
        "filename",
        "location",
        "startedAt",
        "endedAt",
        "duration",
        "size",
    )
    differences = [
        name
        for name in compared_fields
        if duplicate_file.get(name) != canonical_file.get(name)
    ]
    if differences:
        raise InvalidRecordError(
            "result.fileResults[0] disagrees with result.file for: "
            + ", ".join(differences)
        )


def parse_recording(record: dict[str, Any], record_order: int) -> Recording:
    result = as_mapping(record.get("result"))
    canonical_file = result.get("file")
    if not isinstance(canonical_file, dict):
        raise InvalidRecordError("result.file is missing or is not an object")
    validate_file_results(result, canonical_file)

    filename = required_text(canonical_file.get("filename"), "result.file.filename")
    media_relative_path = normalize_media_relative_path(filename)
    started_at_ns = int(
        parse_epoch_ns(canonical_file.get("startedAt"), "result.file.startedAt")
    )
    ended_at_ns = int(
        parse_epoch_ns(canonical_file.get("endedAt"), "result.file.endedAt")
    )
    if ended_at_ns < started_at_ns:
        raise InvalidRecordError("result.file.endedAt is earlier than startedAt")

    duration_value = canonical_file.get("duration")
    if duration_value in (None, ""):
        duration_ns = ended_at_ns - started_at_ns
    else:
        duration_ns = int(
            parse_epoch_ns(duration_value, "result.file.duration")
        )

    participant = as_mapping(result.get("participant"))
    publisher_identity = required_text(
        participant.get("identity"), "result.participant.identity"
    )
    recording_session_id = required_text(record.get("sessionId"), "record sessionId")

    result_egress_id = required_text(result.get("egressId"), "result.egressId")
    outer_egress_id = text_or_blank(record.get("egressId"))
    if outer_egress_id and outer_egress_id != result_egress_id:
        raise InvalidRecordError("record egressId disagrees with result.egressId")

    return Recording(
        record_order=record_order,
        study_id=text_or_blank(record.get("studyId")),
        study_room_id=required_text(record.get("roomId"), "record roomId"),
        livekit_room_sid=text_or_blank(result.get("roomId")),
        room_name=required_text(result.get("roomName"), "result.roomName"),
        recording_session_id=recording_session_id,
        publisher_identity=publisher_identity,
        egress_id=result_egress_id,
        egress_status=text_or_blank(result.get("status")),
        manifest_location=required_text(
            result.get("manifestLocation"), "result.manifestLocation"
        ),
        media_location=text_or_blank(canonical_file.get("location")),
        media_relative_path=media_relative_path,
        media_size_bytes=parse_optional_nonnegative_integer(
            canonical_file.get("size"), "result.file.size"
        ),
        file_started_at_ns=started_at_ns,
        file_ended_at_ns=ended_at_ns,
        duration_ns=duration_ns,
        egress_started_at_ns=parse_epoch_ns(
            result.get("startedAt"), "result.startedAt", required=False
        ),
        egress_ended_at_ns=parse_epoch_ns(
            result.get("endedAt"), "result.endedAt", required=False
        ),
    )


def parse_join_time(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, bool) or isinstance(value, (float, Decimal)):
        return ""
    if isinstance(value, int):
        return str(value) if value >= 0 else ""
    if isinstance(value, str) and value.isdigit():
        return value
    return ""


def parse_player_join(record: dict[str, Any], record_order: int) -> tuple[
    tuple[str, str, str], PlayerJoin
] | None:
    if record.get("action") != "player_join":
        return None
    data = as_mapping(record.get("data"))
    room_id = text_or_blank(record.get("roomId"))
    publisher_identity = text_or_blank(data.get("sessionId"))
    if not room_id or not publisher_identity:
        return None
    url_params = as_mapping(data.get("urlParams"))
    study_id = text_or_blank(url_params.get("studyId") or record.get("studyId"))
    join_time_ms = parse_join_time(data.get("joinTime")) or parse_join_time(
        record.get("time")
    )
    key = (study_id, room_id, publisher_identity)
    return key, PlayerJoin(
        participant_id=text_or_blank(url_params.get("participantId")),
        participant_session_id=text_or_blank(url_params.get("sessionId")),
        preset_id=text_or_blank(data.get("presetId")),
        join_time_ms=join_time_ms,
        record_order=record_order,
    )


def choose_earlier_join_time(first: str, second: str) -> str:
    if first and second:
        return str(min(int(first), int(second)))
    return first or second


def merge_player_joins(
    key: tuple[str, str, str],
    existing: PlayerJoin,
    new: PlayerJoin,
) -> PlayerJoin:
    merged_values: dict[str, str] = {}
    for field_name in (
        "participant_id",
        "participant_session_id",
        "preset_id",
    ):
        first_value = getattr(existing, field_name)
        second_value = getattr(new, field_name)
        if first_value and second_value and first_value != second_value:
            raise AlignmentFatalError(
                "Ambiguous player_join mapping for "
                f"study={key[0]!r}, room={key[1]!r}, identity={key[2]!r}: "
                f"conflicting {field_name} values"
            )
        merged_values[field_name] = first_value or second_value

    return PlayerJoin(
        **merged_values,
        join_time_ms=choose_earlier_join_time(
            existing.join_time_ms, new.join_time_ms
        ),
        record_order=min(existing.record_order, new.record_order),
    )


def parse_exact_task_integer(value: Any, field_name: str) -> int:
    """Parse task metadata that must be represented as an exact integer."""
    if isinstance(value, bool) or isinstance(value, (float, Decimal)):
        raise InvalidTaskEventError(f"{field_name} must be an exact integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.isdigit():
        parsed = int(value)
    else:
        raise InvalidTaskEventError(f"{field_name} must be an exact integer")
    if parsed < 0:
        raise InvalidTaskEventError(f"{field_name} must not be negative")
    return parsed


def parse_task_event(
    record: dict[str, Any], record_order: int
) -> TaskEvent | None:
    action = record.get("action")
    if action not in {"task_start", "task_end"}:
        return None

    data = record.get("data")
    if not isinstance(data, dict):
        raise InvalidTaskEventError("data must be an object")
    grid = parse_exact_task_integer(data.get("grid"), "data.grid")
    if grid not in TARGET_TASK_ASSETS:
        return None

    study_id = record.get("studyId")
    room_id = record.get("roomId")
    if not isinstance(study_id, str) or not study_id.strip():
        raise InvalidTaskEventError("studyId is missing or empty")
    if not isinstance(room_id, str) or not room_id.strip():
        raise InvalidTaskEventError("roomId is missing or empty")
    time_ms = parse_exact_task_integer(record.get("time"), "time")
    try:
        ns_to_utc_iso(time_ms * NANOSECONDS_PER_MILLISECOND)
    except (OSError, OverflowError, ValueError) as exc:
        raise InvalidTaskEventError("time is outside the supported UTC range") from exc

    asset = ""
    if action == "task_start":
        raw_asset = data.get("asset")
        asset = raw_asset.strip() if isinstance(raw_asset, str) else ""
        expected_asset = TARGET_TASK_ASSETS[grid]
        if asset != expected_asset:
            found = repr(raw_asset) if raw_asset is not None else "missing"
            raise TaskAssetMismatchError(
                f"grid {grid} requires asset {expected_asset!r}; found {found}"
            )

    return TaskEvent(
        record_order=record_order,
        study_id=study_id.strip(),
        study_room_id=room_id.strip(),
        grid=grid,
        action=action,
        time_ms=time_ms,
        asset=asset,
    )


def loose_recording_issue_fields(record: Any) -> dict[str, str]:
    if not isinstance(record, dict):
        return {}
    result = as_mapping(record.get("result"))
    canonical_file = as_mapping(result.get("file"))
    participant = as_mapping(result.get("participant"))
    filename = text_or_blank(canonical_file.get("filename"))
    media_relative_path = ""
    if filename:
        try:
            media_relative_path = normalize_media_relative_path(filename)
        except InvalidRecordError:
            media_relative_path = filename
    return {
        "study_id": text_or_blank(record.get("studyId")),
        "study_room_id": text_or_blank(record.get("roomId")),
        "room_name": text_or_blank(result.get("roomName")),
        "recording_session_id": text_or_blank(record.get("sessionId")),
        "publisher_identity": text_or_blank(participant.get("identity")),
        "egress_id": text_or_blank(result.get("egressId") or record.get("egressId")),
        "media_relative_path": media_relative_path,
    }


def invalid_recording_info(
    record: dict[str, Any], record_order: int
) -> InvalidRecordingInfo:
    """Retain safe provenance even when canonical recording validation fails."""
    result = as_mapping(record.get("result"))
    canonical_file = as_mapping(result.get("file"))
    participant = as_mapping(result.get("participant"))
    row: dict[str, Any] = {field_name: "" for field_name in RECORDING_FIELDS}
    row.update(
        {
            "study_id": text_or_blank(record.get("studyId")),
            "study_room_id": text_or_blank(record.get("roomId")),
            "livekit_room_sid": text_or_blank(result.get("roomId")),
            "room_name": text_or_blank(result.get("roomName")),
            "recording_session_id": text_or_blank(record.get("sessionId")),
            "publisher_identity": text_or_blank(participant.get("identity")),
            "egress_id": text_or_blank(
                result.get("egressId") or record.get("egressId")
            ),
            "egress_status": text_or_blank(result.get("status")),
            "manifest_location": text_or_blank(result.get("manifestLocation")),
            "media_location": text_or_blank(canonical_file.get("location")),
            "media_size_bytes": text_or_blank(canonical_file.get("size")),
            "transcript_status": "invalid",
            "segment_count": 0,
        }
    )

    filename = canonical_file.get("filename")
    if isinstance(filename, str) and filename:
        try:
            row["media_relative_path"] = normalize_media_relative_path(filename)
        except InvalidRecordError:
            row["media_relative_path"] = filename

    parsed_times: dict[str, int] = {}
    for source_field, output_field in (
        ("startedAt", "file_started_at_ns"),
        ("endedAt", "file_ended_at_ns"),
    ):
        raw_value = canonical_file.get(source_field)
        row[output_field] = text_or_blank(raw_value)
        try:
            parsed_times[source_field] = int(
                parse_epoch_ns(raw_value, f"result.file.{source_field}")
            )
        except InvalidRecordError:
            continue
        timestamp_ns = parsed_times[source_field]
        row[output_field] = str(timestamp_ns)
        prefix = "file_started_at" if source_field == "startedAt" else "file_ended_at"
        row[f"{prefix}_ms"] = timestamp_ns // NANOSECONDS_PER_MILLISECOND
        try:
            row[f"{prefix}_utc"] = ns_to_utc_iso(timestamp_ns)
        except (OSError, OverflowError, ValueError):
            pass

    raw_duration = canonical_file.get("duration")
    duration_ns: int | None = None
    try:
        duration_ns = int(parse_epoch_ns(raw_duration, "result.file.duration"))
    except InvalidRecordError:
        if {"startedAt", "endedAt"}.issubset(parsed_times):
            difference = parsed_times["endedAt"] - parsed_times["startedAt"]
            if difference >= 0:
                duration_ns = difference
    if duration_ns is not None:
        row["duration_ns"] = str(duration_ns)
        row["duration_sec"] = format_decimal_seconds(
            Decimal(duration_ns) / Decimal(NANOSECONDS_PER_SECOND)
        )
    else:
        row["duration_ns"] = text_or_blank(raw_duration)

    for source_field, output_field in (
        ("startedAt", "egress_started_at_ns"),
        ("endedAt", "egress_ended_at_ns"),
    ):
        raw_value = result.get(source_field)
        row[output_field] = text_or_blank(raw_value)

    return InvalidRecordingInfo(record_order=record_order, row=row)


def issue_row(
    severity: str,
    issue_type: str,
    message: str,
    recording: Recording | None = None,
    transcript_relative_path: str = "",
    segment_index: int | str = "",
    loose_fields: dict[str, str] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {field_name: "" for field_name in ISSUE_FIELDS}
    row.update(
        {
            "severity": severity,
            "issue_type": issue_type,
            "transcript_relative_path": transcript_relative_path,
            "segment_index": segment_index,
            "message": message,
        }
    )
    if loose_fields:
        row.update(
            {key: value for key, value in loose_fields.items() if key in row}
        )
    if recording is not None:
        row.update(
            {
                "study_id": recording.study_id,
                "study_room_id": recording.study_room_id,
                "room_name": recording.room_name,
                "recording_session_id": recording.recording_session_id,
                "participant_id": recording.participant_id,
                "publisher_identity": recording.publisher_identity,
                "egress_id": recording.egress_id,
                "media_relative_path": recording.media_relative_path,
            }
        )
    return row


def task_issue_fields(study_id: str, study_room_id: str) -> dict[str, str]:
    return {
        "study_id": study_id,
        "study_room_id": study_room_id,
    }


def build_task_windows(
    task_events: Iterable[TaskEvent],
    issues: list[dict[str, Any]],
) -> tuple[list[TaskWindow], int]:
    """Pair selected task events and report recoverable metadata errors."""
    grouped_events: dict[tuple[str, str, int], list[TaskEvent]] = {}
    for event in task_events:
        grouped_events.setdefault(event.grouping_key, []).append(event)

    task_windows: list[TaskWindow] = []
    error_count = 0
    for key in sorted(grouped_events):
        study_id, study_room_id, grid = key
        events = sorted(
            grouped_events[key],
            key=lambda event: (
                event.time_ms,
                0 if event.action == "task_start" else 1,
                event.record_order,
            ),
        )
        open_starts: list[TaskEvent] = []
        orphan_ends: list[TaskEvent] = []
        valid_pairs: list[tuple[TaskEvent, TaskEvent]] = []

        for event in events:
            if event.action == "task_start":
                open_starts.append(event)
                continue
            if not open_starts:
                orphan_ends.append(event)
                continue
            start_event = open_starts.pop(0)
            if event.time_ms <= start_event.time_ms:
                issues.append(
                    issue_row(
                        "error",
                        "reversed_task_period",
                        f"Grid {grid} task_end at {event.time_ms} ms is not "
                        f"later than task_start at {start_event.time_ms} ms; "
                        "the period was skipped.",
                        loose_fields=task_issue_fields(study_id, study_room_id),
                    )
                )
                error_count += 1
                continue
            valid_pairs.append((start_event, event))

        # When an end precedes a start chronologically, pair the remaining
        # orphan markers only for a single, actionable reversed-period issue.
        reversed_count = min(len(orphan_ends), len(open_starts))
        for end_event, start_event in zip(
            orphan_ends[:reversed_count], open_starts[:reversed_count]
        ):
            issues.append(
                issue_row(
                    "error",
                    "reversed_task_period",
                    f"Grid {grid} task_end at {end_event.time_ms} ms precedes "
                    f"task_start at {start_event.time_ms} ms; the period was "
                    "skipped.",
                    loose_fields=task_issue_fields(study_id, study_room_id),
                )
            )
            error_count += 1

        for event in orphan_ends[reversed_count:]:
            issues.append(
                issue_row(
                    "error",
                    "unmatched_task_end",
                    f"Grid {grid} task_end at {event.time_ms} ms has no "
                    "matching task_start; skipped.",
                    loose_fields=task_issue_fields(study_id, study_room_id),
                )
            )
            error_count += 1
        for event in open_starts[reversed_count:]:
            issues.append(
                issue_row(
                    "error",
                    "unmatched_task_start",
                    f"Grid {grid} task_start at {event.time_ms} ms has no "
                    "matching task_end; skipped.",
                    loose_fields=task_issue_fields(study_id, study_room_id),
                )
            )
            error_count += 1

        valid_pairs.sort(
            key=lambda pair: (
                pair[0].time_ms,
                pair[1].time_ms,
                pair[0].record_order,
                pair[1].record_order,
            )
        )
        for period_index, (start_event, end_event) in enumerate(
            valid_pairs, start=1
        ):
            task_windows.append(
                TaskWindow(
                    study_id=study_id,
                    study_room_id=study_room_id,
                    grid=grid,
                    asset=TARGET_TASK_ASSETS[grid],
                    period_index=period_index,
                    start_ms=start_event.time_ms,
                    end_ms=end_event.time_ms,
                )
            )

    # Target grids are sequential in the study design. Keep conflicting
    # windows for deterministic greatest-overlap assignment, but make the
    # questionable metadata visible and make the process exit nonzero.
    windows_by_room: dict[tuple[str, str], list[TaskWindow]] = {}
    for window in task_windows:
        windows_by_room.setdefault(window.room_key, []).append(window)
    for room_key, room_windows in sorted(windows_by_room.items()):
        active_windows: list[TaskWindow] = []
        for window in sorted(
            room_windows,
            key=lambda value: (
                value.start_ns,
                value.end_ns,
                value.grid,
                value.period_index,
            ),
        ):
            active_windows = [
                value for value in active_windows if value.end_ns > window.start_ns
            ]
            for previous in active_windows:
                issues.append(
                    issue_row(
                        "error",
                        "overlapping_task_periods",
                        f"Grid {previous.grid} period {previous.period_index} "
                        f"[{previous.start_ms}, {previous.end_ms}) ms overlaps "
                        f"grid {window.grid} period {window.period_index} "
                        f"[{window.start_ms}, {window.end_ms}) ms; filtered "
                        "segments use deterministic greatest-overlap assignment.",
                        loose_fields=task_issue_fields(*room_key),
                    )
                )
                error_count += 1
            active_windows.append(window)

    task_windows.sort(
        key=lambda value: (
            value.study_id,
            value.study_room_id,
            value.start_ns,
            value.end_ns,
            value.grid,
            value.period_index,
        )
    )
    return task_windows, error_count


def extract_study_indexes(
    cleaned_json: Path,
) -> tuple[
    dict[str, Recording],
    list[InvalidRecordingInfo],
    list[TaskWindow],
    list[dict[str, Any]],
    int,
]:
    recordings: dict[str, Recording] = {}
    invalid_recordings: list[InvalidRecordingInfo] = []
    player_joins: dict[tuple[str, str, str], PlayerJoin] = {}
    task_events: list[TaskEvent] = []
    seen_task_events: set[tuple[Any, ...]] = set()
    issues: list[dict[str, Any]] = []
    error_count = 0

    for record_order, value in iter_cleaned_records(cleaned_json):
        if not isinstance(value, dict):
            issues.append(
                issue_row(
                    "error",
                    "invalid_cleaned_record",
                    f"Cleaned JSON item {record_order} is not an object; skipped.",
                )
            )
            error_count += 1
            continue

        task_loose_fields = task_issue_fields(
            text_or_blank(value.get("studyId")),
            text_or_blank(value.get("roomId")),
        )
        try:
            task_event = parse_task_event(value, record_order)
        except TaskAssetMismatchError as exc:
            issues.append(
                issue_row(
                    "error",
                    "task_asset_mismatch",
                    f"Cleaned JSON item {record_order}: {exc}; skipped.",
                    loose_fields=task_loose_fields,
                )
            )
            error_count += 1
        except InvalidTaskEventError as exc:
            issues.append(
                issue_row(
                    "error",
                    "invalid_task_event",
                    f"Cleaned JSON item {record_order}: {exc}; skipped.",
                    loose_fields=task_loose_fields,
                )
            )
            error_count += 1
        else:
            if task_event is not None:
                signature = task_event.identity_signature
                if signature in seen_task_events:
                    issues.append(
                        issue_row(
                            "warning",
                            "duplicate_task_event",
                            f"Cleaned JSON item {record_order} duplicates "
                            f"grid {task_event.grid} {task_event.action} at "
                            f"{task_event.time_ms} ms; deduplicated.",
                            loose_fields=task_issue_fields(
                                task_event.study_id,
                                task_event.study_room_id,
                            ),
                        )
                    )
                else:
                    seen_task_events.add(signature)
                    task_events.append(task_event)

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
        except InvalidRecordError as exc:
            invalid_info = invalid_recording_info(value, record_order)
            invalid_recordings.append(invalid_info)
            issues.append(
                issue_row(
                    "error",
                    "invalid_recording_metadata",
                    f"Cleaned JSON item {record_order}: {exc}",
                    loose_fields=loose_recording_issue_fields(value),
                )
            )
            error_count += 1
            continue

        existing_recording = recordings.get(recording.media_relative_path)
        if existing_recording is None:
            recordings[recording.media_relative_path] = recording
        elif existing_recording.identity_signature() == recording.identity_signature():
            issues.append(
                issue_row(
                    "warning",
                    "duplicate_recording_metadata",
                    "An identical recording metadata item was deduplicated.",
                    existing_recording,
                )
            )
        else:
            raise AlignmentFatalError(
                "Conflicting recording metadata uses the same media path: "
                f"{recording.media_relative_path}"
            )

    invalid_sources: set[str] = set()
    for invalid_info in invalid_recordings:
        source = invalid_info.media_relative_path
        if source:
            if source in recordings or source in invalid_sources:
                raise AlignmentFatalError(
                    "Conflicting recording metadata uses the same media path: "
                    f"{source}"
                )
            invalid_sources.add(source)
        player_join = player_joins.get(invalid_info.join_key)
        if player_join is not None:
            invalid_info.enrich(player_join)

    for recording in recordings.values():
        player_join = player_joins.get(recording.join_key)
        if player_join is None:
            issues.append(
                issue_row(
                    "warning",
                    "missing_participant_join",
                    "No matching player_join record was found for this recording.",
                    recording,
                )
            )
        else:
            recording.participant_id = player_join.participant_id
            recording.participant_session_id = player_join.participant_session_id
            recording.preset_id = player_join.preset_id
            recording.participant_join_time_ms = player_join.join_time_ms
            if not recording.participant_id:
                issues.append(
                    issue_row(
                        "warning",
                        "incomplete_participant_join",
                        "The matching player_join record has no participantId.",
                        recording,
                    )
                )
        if recording.duration_ns != recording.bounds_duration_ns:
            issues.append(
                issue_row(
                    "warning",
                    "recording_duration_mismatch",
                    "result.file.duration differs from endedAt - startedAt; "
                    "the declared duration is retained for QC checks.",
                    recording,
                )
            )

    task_windows, task_error_count = build_task_windows(task_events, issues)
    error_count += task_error_count

    rooms_with_task_windows = {window.room_key for window in task_windows}
    representative_recordings: dict[tuple[str, str], Recording] = {}
    for recording in recordings.values():
        room_key = (recording.study_id, recording.study_room_id)
        existing = representative_recordings.get(room_key)
        if existing is None or recording.record_order < existing.record_order:
            representative_recordings[room_key] = recording
    for room_key, recording in sorted(representative_recordings.items()):
        if room_key in rooms_with_task_windows:
            continue
        issues.append(
            issue_row(
                "warning",
                "room_without_target_task_period",
                "This recorded study room has no valid task periods for "
                "grids 6, 4, or 5; it contributes no filtered segments.",
                recording,
            )
        )

    return recordings, invalid_recordings, task_windows, issues, error_count


def load_transcript_candidate(path: Path, whisperx_root: Path) -> TranscriptCandidate:
    relative_path = path.relative_to(whisperx_root).as_posix()
    derived_source = relative_path[: -len(WHISPERX_JSON_SUFFIX)]
    candidate = TranscriptCandidate(
        path=path,
        relative_path=relative_path,
        derived_source=derived_source,
        source_relative_path=derived_source,
    )
    try:
        with path.open("r", encoding="utf-8") as input_file:
            value = json.load(input_file, parse_float=Decimal)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        candidate.error_message = f"Could not read valid WhisperX JSON: {exc}"
        return candidate

    if not isinstance(value, dict):
        candidate.error_message = "WhisperX JSON must contain an object."
        return candidate

    source_value = value.get("source_relative_path")
    if not isinstance(source_value, str) or not source_value:
        candidate.error_message = (
            "WhisperX field 'source_relative_path' is missing or empty."
        )
        return candidate
    candidate.source_relative_path = source_value
    candidate.source_from_payload = True
    if not isinstance(value.get("segments"), list):
        candidate.error_message = "WhisperX field 'segments' must be a list."
        return candidate

    candidate.payload = value
    return candidate


def discover_transcripts(whisperx_root: Path) -> list[TranscriptCandidate]:
    if not whisperx_root.is_dir():
        raise AlignmentFatalError(
            f"WhisperX root does not exist or is not a directory: {whisperx_root}"
        )
    transcript_paths = sorted(
        path
        for path in whisperx_root.rglob(f"*{WHISPERX_JSON_SUFFIX}")
        if path.is_file()
    )
    candidates = [
        load_transcript_candidate(path, whisperx_root) for path in transcript_paths
    ]

    seen_sources: dict[str, TranscriptCandidate] = {}
    for candidate in candidates:
        source = candidate.source_relative_path
        existing = seen_sources.get(source)
        if existing is not None:
            raise AlignmentFatalError(
                "Multiple WhisperX JSON files identify the same source path "
                f"{source!r}: {existing.relative_path}, {candidate.relative_path}"
            )
        seen_sources[source] = candidate
    return candidates


def parse_relative_seconds(value: Any, field_name: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} must be a finite non-negative number")
    try:
        if isinstance(value, Decimal):
            parsed = value
        elif isinstance(value, (int, str)):
            parsed = Decimal(str(value))
        elif isinstance(value, float):
            parsed = Decimal(str(value))
        else:
            raise ValueError
    except (InvalidOperation, ValueError):
        raise ValueError(
            f"{field_name} must be a finite non-negative number"
        ) from None
    if not parsed.is_finite() or parsed < 0:
        raise ValueError(f"{field_name} must be a finite non-negative number")
    return parsed


def relative_seconds_to_ns(seconds: Decimal) -> int:
    with localcontext() as context:
        context.prec = max(50, len(seconds.as_tuple().digits) + 20)
        scaled = seconds * Decimal(NANOSECONDS_PER_SECOND)
        return int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))


def format_decimal_seconds(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def ns_to_utc_iso(timestamp_ns: int) -> str:
    whole_seconds, nanoseconds = divmod(timestamp_ns, NANOSECONDS_PER_SECOND)
    timestamp = datetime.fromtimestamp(whole_seconds, tz=timezone.utc)
    return f"{timestamp:%Y-%m-%dT%H:%M:%S}.{nanoseconds:09d}Z"


def csv_scalar(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, Decimal):
        return format_decimal_seconds(value)
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def common_segment_fields(recording: Recording) -> dict[str, Any]:
    return {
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
        "media_relative_path": recording.media_relative_path,
        "transcript_relative_path": recording.transcript_relative_path,
    }


def process_matched_transcript(
    recording: Recording,
    candidate: TranscriptCandidate,
    issues: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    assert candidate.payload is not None
    payload = candidate.payload
    raw_segments = payload["segments"]
    recording.transcript_relative_path = candidate.relative_path

    if not raw_segments:
        recording.transcript_status = "empty"
        recording.segment_count = 0
        issues.append(
            issue_row(
                "warning",
                "empty_transcript",
                "The matched WhisperX transcript contains no segments.",
                recording,
                candidate.relative_path,
            )
        )
        return [], 0

    rows: list[dict[str, Any]] = []
    error_count = 0
    max_overrun_ns = 0
    max_overrun_segment_index: int | None = None
    for segment_index, segment in enumerate(raw_segments):
        if not isinstance(segment, dict):
            issues.append(
                issue_row(
                    "error",
                    "invalid_transcript_segment",
                    "WhisperX segment must be an object; skipped.",
                    recording,
                    candidate.relative_path,
                    segment_index,
                )
            )
            error_count += 1
            continue
        try:
            recording_start = parse_relative_seconds(
                segment.get("start"), "segment.start"
            )
            recording_end = parse_relative_seconds(
                segment.get("end"), "segment.end"
            )
            if recording_end < recording_start:
                raise ValueError("segment.end is earlier than segment.start")
            text_value = segment.get("text", "")
            if text_value is None:
                text = ""
            elif isinstance(text_value, str):
                text = text_value.strip()
            else:
                raise ValueError("segment.text must be a string or null")
        except ValueError as exc:
            issues.append(
                issue_row(
                    "error",
                    "invalid_transcript_segment",
                    f"{exc}; skipped.",
                    recording,
                    candidate.relative_path,
                    segment_index,
                )
            )
            error_count += 1
            continue

        relative_start_ns = relative_seconds_to_ns(recording_start)
        relative_end_ns = relative_seconds_to_ns(recording_end)
        absolute_start_ns = recording.file_started_at_ns + relative_start_ns
        absolute_end_ns = recording.file_started_at_ns + relative_end_ns
        if relative_end_ns > recording.duration_ns:
            overrun_ns = relative_end_ns - recording.duration_ns
            if overrun_ns > max_overrun_ns:
                max_overrun_ns = overrun_ns
                max_overrun_segment_index = segment_index

        rows.append(
            {
                **common_segment_fields(recording),
                "segment_index": segment_index,
                "text": text,
                "recording_start_sec": format_decimal_seconds(recording_start),
                "recording_end_sec": format_decimal_seconds(recording_end),
                "absolute_start_ns": str(absolute_start_ns),
                "absolute_end_ns": str(absolute_end_ns),
                "absolute_start_ms": absolute_start_ns
                // NANOSECONDS_PER_MILLISECOND,
                "absolute_end_ms": absolute_end_ns
                // NANOSECONDS_PER_MILLISECOND,
                "absolute_start_utc": ns_to_utc_iso(absolute_start_ns),
                "absolute_end_utc": ns_to_utc_iso(absolute_end_ns),
                "avg_logprob": csv_scalar(segment.get("avg_logprob")),
                "language": csv_scalar(payload.get("language")),
                "model": csv_scalar(payload.get("model")),
                "whisperx_version": csv_scalar(payload.get("whisperx_version")),
                "aligned": csv_scalar(payload.get("aligned")),
            }
        )

    if max_overrun_segment_index is not None:
        issues.append(
            issue_row(
                "warning",
                "segment_outside_recording_bounds",
                "A segment ends beyond the metadata recording duration by "
                f"{max_overrun_ns} ns; it was retained without clamping.",
                recording,
                candidate.relative_path,
                max_overrun_segment_index,
            )
        )

    recording.segment_count = len(rows)
    recording.transcript_status = "invalid" if error_count else "matched"
    return rows, error_count


def segment_csv_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(row["absolute_start_ns"]),
        int(row["absolute_end_ns"]),
        str(row["media_relative_path"]),
        int(row["segment_index"]),
    )


def associate_transcripts(
    recordings: dict[str, Recording],
    invalid_recordings: dict[str, InvalidRecordingInfo],
    candidates: Iterable[TranscriptCandidate],
    issues: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    segment_rows: list[dict[str, Any]] = []
    error_count = 0
    extra_transcripts = 0
    associated_sources: set[str] = set()

    for candidate in candidates:
        recording = None
        invalid_info = None
        for source_key in candidate.association_keys:
            if source_key in recordings:
                recording = recordings[source_key]
                break
            if source_key in invalid_recordings:
                invalid_info = invalid_recordings[source_key]
                break

        if candidate.error_message:
            if recording is not None:
                recording.transcript_relative_path = candidate.relative_path
                recording.transcript_status = "invalid"
                associated_sources.add(recording.media_relative_path)
            elif invalid_info is not None:
                invalid_info.row["transcript_relative_path"] = (
                    candidate.relative_path
                )
            issues.append(
                issue_row(
                    "error",
                    "invalid_whisperx_transcript",
                    candidate.error_message,
                    recording,
                    candidate.relative_path,
                    loose_fields=(
                        invalid_info.row
                        if invalid_info is not None
                        else {
                            "media_relative_path": candidate.source_relative_path
                        }
                    ),
                )
            )
            error_count += 1
            continue

        recording = recordings.get(candidate.source_relative_path)
        if recording is None:
            invalid_info = invalid_recordings.get(candidate.source_relative_path)
            if invalid_info is not None:
                invalid_info.row["transcript_relative_path"] = (
                    candidate.relative_path
                )
                issues.append(
                    issue_row(
                        "warning",
                        "transcript_for_invalid_recording_metadata",
                        "The transcript matched recording metadata that could "
                        "not be validated, so it was not time-aligned.",
                        transcript_relative_path=candidate.relative_path,
                        loose_fields=invalid_info.row,
                    )
                )
                continue
            extra_transcripts += 1
            issues.append(
                issue_row(
                    "warning",
                    "transcript_without_metadata",
                    "No recording metadata matched this WhisperX transcript.",
                    transcript_relative_path=candidate.relative_path,
                    loose_fields={
                        "media_relative_path": candidate.source_relative_path
                    },
                )
            )
            continue

        associated_sources.add(recording.media_relative_path)
        rows, transcript_errors = process_matched_transcript(
            recording, candidate, issues
        )
        segment_rows.extend(rows)
        error_count += transcript_errors

    for source, recording in recordings.items():
        if source in associated_sources:
            continue
        recording.transcript_status = "missing"
        recording.segment_count = 0
        issues.append(
            issue_row(
                "warning",
                "metadata_without_transcript",
                "No WhisperX transcript was found for this recording.",
                recording,
            )
        )

    segment_rows.sort(key=segment_csv_sort_key)
    return segment_rows, error_count, extra_transcripts


def filter_segments_to_task_windows(
    segment_rows: Iterable[dict[str, Any]],
    task_windows: Iterable[TaskWindow],
) -> list[dict[str, Any]]:
    windows_by_room: dict[tuple[str, str], list[TaskWindow]] = {}
    for window in task_windows:
        windows_by_room.setdefault(window.room_key, []).append(window)
    for windows in windows_by_room.values():
        windows.sort(
            key=lambda value: (
                value.start_ns,
                value.end_ns,
                value.grid,
                value.period_index,
            )
        )

    filtered_rows: list[dict[str, Any]] = []
    for segment_row in segment_rows:
        room_key = (
            str(segment_row["study_id"]),
            str(segment_row["study_room_id"]),
        )
        segment_start_ns = int(segment_row["absolute_start_ns"])
        segment_end_ns = int(segment_row["absolute_end_ns"])
        candidates: list[tuple[int, TaskWindow]] = []
        for window in windows_by_room.get(room_key, []):
            overlap_ns = min(segment_end_ns, window.end_ns) - max(
                segment_start_ns, window.start_ns
            )
            if overlap_ns > 0:
                candidates.append((overlap_ns, window))
        if not candidates:
            continue

        overlap_ns, task_window = min(
            candidates,
            key=lambda candidate: (
                -candidate[0],
                candidate[1].start_ns,
                candidate[1].grid,
                candidate[1].period_index,
                candidate[1].end_ns,
            ),
        )
        filtered_rows.append(
            {
                **segment_row,
                "task_grid": task_window.grid,
                "task_asset": task_window.asset,
                "task_period_index": task_window.period_index,
                "task_start_ns": str(task_window.start_ns),
                "task_end_ns": str(task_window.end_ns),
                "task_start_ms": task_window.start_ms,
                "task_end_ms": task_window.end_ms,
                "task_start_utc": ns_to_utc_iso(task_window.start_ns),
                "task_end_utc": ns_to_utc_iso(task_window.end_ns),
                "task_overlap_ns": str(overlap_ns),
                "task_overlap_sec": format_decimal_seconds(
                    Decimal(overlap_ns) / Decimal(NANOSECONDS_PER_SECOND)
                ),
                "crosses_task_boundary": (
                    segment_start_ns < task_window.start_ns
                    or segment_end_ns > task_window.end_ns
                ),
            }
        )

    filtered_rows.sort(key=segment_csv_sort_key)
    return filtered_rows


def output_paths(output_dir: Path) -> tuple[Path, Path, Path, Path]:
    return (
        output_dir / RECORDING_INFO_FILENAME,
        output_dir / ALIGNED_SEGMENTS_FILENAME,
        output_dir / ALIGNMENT_ISSUES_FILENAME,
        output_dir / TASK_PERIOD_SEGMENTS_FILENAME,
    )


def validate_output_preflight(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise AlignmentFatalError(
            f"Output path exists but is not a directory: {output_dir}"
        )
    targets = output_paths(output_dir)
    invalid_targets = [
        path for path in targets if path.exists() and not path.is_file()
    ]
    if invalid_targets:
        raise AlignmentFatalError(
            "Output targets must be regular files: "
            + ", ".join(str(path) for path in invalid_targets)
        )
    if not overwrite:
        existing = [path for path in targets if path.exists()]
        if existing:
            raise FileExistsError(
                "Output already exists: "
                + ", ".join(str(path) for path in existing)
                + ". Re-run with --overwrite to replace all alignment CSVs."
            )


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
            dir=str(output_dir),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_name = output_file.name
            writer = csv.DictWriter(
                output_file,
                fieldnames=list(fieldnames),
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)
            output_file.flush()
            os.fsync(output_file.fileno())
        return Path(temporary_name)
    except Exception:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass
        raise


def commit_csv_outputs(
    output_dir: Path,
    recording_rows: list[dict[str, Any]],
    segment_rows: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    task_segment_rows: list[dict[str, Any]],
) -> tuple[Path, Path, Path, Path]:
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
        staged_paths.append(stage_csv(output_dir, targets[2], ISSUE_FIELDS, issues))
        staged_paths.append(
            stage_csv(
                output_dir,
                targets[3],
                TASK_SEGMENT_FIELDS,
                task_segment_rows,
            )
        )

        for target in targets:
            if not target.exists():
                continue
            with tempfile.NamedTemporaryFile(
                dir=str(output_dir),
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
        rollback_errors = []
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


def recording_csv_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    raw_timestamp = str(row.get("file_started_at_ns") or "")
    timestamp_key = (0, int(raw_timestamp)) if raw_timestamp.isdigit() else (1, 0)
    return (
        timestamp_key,
        str(row.get("media_relative_path") or ""),
        str(row.get("egress_id") or ""),
    )


def align_transcripts(
    cleaned_json: Path,
    whisperx_root: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> AlignmentSummary:
    validate_output_preflight(output_dir, overwrite)
    try:
        (
            recordings,
            invalid_recordings,
            task_windows,
            issues,
            metadata_errors,
        ) = extract_study_indexes(cleaned_json)
    except UnicodeError as exc:
        raise AlignmentFatalError(
            f"Cleaned JSON is not valid UTF-8: {exc}"
        ) from exc
    candidates = discover_transcripts(whisperx_root)
    segment_rows, transcript_errors, extra_transcripts = associate_transcripts(
        recordings,
        {
            value.media_relative_path: value
            for value in invalid_recordings
            if value.media_relative_path
        },
        candidates,
        issues,
    )
    task_segment_rows = filter_segments_to_task_windows(
        segment_rows, task_windows
    )

    recording_rows = [recording.to_csv_row() for recording in recordings.values()]
    recording_rows.extend(value.row for value in invalid_recordings)
    recording_rows.sort(key=recording_csv_sort_key)
    severity_order = {"error": 0, "warning": 1}
    issues.sort(
        key=lambda row: (
            severity_order.get(str(row["severity"]), 2),
            str(row["issue_type"]),
            str(row["media_relative_path"]),
            str(row["transcript_relative_path"]),
            str(row["segment_index"]),
        )
    )
    targets = commit_csv_outputs(
        output_dir,
        recording_rows,
        segment_rows,
        issues,
        task_segment_rows,
    )

    statuses = [recording.transcript_status for recording in recordings.values()]
    error_count = metadata_errors + transcript_errors
    return AlignmentSummary(
        recording_count=len(recordings) + len(invalid_recordings),
        matched_recordings=statuses.count("matched"),
        empty_recordings=statuses.count("empty"),
        missing_recordings=statuses.count("missing"),
        invalid_recordings=statuses.count("invalid") + len(invalid_recordings),
        extra_transcripts=extra_transcripts,
        segment_count=len(segment_rows),
        task_period_count=len(task_windows),
        task_segment_count=len(task_segment_rows),
        issue_count=len(issues),
        error_count=error_count,
        output_paths=targets,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = align_transcripts(
        cleaned_json=args.cleaned_json,
        whisperx_root=args.whisperx_root,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    print(
        "Alignment summary: "
        f"recordings={summary.recording_count}, "
        f"paired={summary.paired_recordings}, "
        f"nonempty={summary.matched_recordings}, "
        f"empty={summary.empty_recordings}, "
        f"missing={summary.missing_recordings}, "
        f"invalid={summary.invalid_recordings}, "
        f"extra_transcripts={summary.extra_transcripts}, "
        f"segments={summary.segment_count}, "
        f"task_periods={summary.task_period_count}, "
        f"task_segments={summary.task_segment_count}, "
        f"issues={summary.issue_count}, "
        f"errors={summary.error_count}"
    )
    for path in summary.output_paths:
        print(f"Wrote: {path}")
    return summary.exit_code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (AlignmentFatalError, FileExistsError, OSError) as fatal_error:
        eprint(f"ERROR: {fatal_error}")
        raise SystemExit(2) from fatal_error
