#!/usr/bin/env python3
"""Audit whether each rostered participant recording covers the study window.

The room-level study window is the first ``task_start`` through the last
``task_end`` in ``task_events.csv``. Participant identities come from
``actual_players_by_room.csv`` and are matched to raw egress metadata using
``(studyId, roomId, playerNSessionId/result.participant.identity)``.

Usage:
    python scripts/check_audio_study_coverage.py \
      TASK_EVENTS_CSV ACTUAL_PLAYERS_CSV CLEANED_JSON OUTPUT_DIR [--overwrite]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Iterator, TextIO


NANOSECONDS_PER_SECOND = 1_000_000_000
NANOSECONDS_PER_MILLISECOND = 1_000_000
MARK_THRESHOLD_NS = 10 * NANOSECONDS_PER_SECOND
JSON_CHUNK_SIZE = 1024 * 1024
EXPECTED_TASK_GRIDS = frozenset({"4", "5", "6", "8", "9"})

COVERAGE_FILENAME = "participant_audio_study_coverage.csv"
WINDOWS_FILENAME = "room_study_windows.csv"
EXCLUDED_EGRESS_FILENAME = "non_roster_egress_recordings.csv"
SUMMARY_FILENAME = "audio_study_coverage_summary.md"

COVERAGE_FIELDS = [
    "study_id",
    "room_id",
    "player_slot",
    "participant_id",
    "publisher_identity",
    "egress_id",
    "egress_status",
    "media_filename",
    "task_count",
    "task_grids",
    "complete_five_task_sequence",
    "study_start_ms",
    "study_start_utc",
    "study_end_ms",
    "study_end_utc",
    "study_duration_sec",
    "recording_start_ns",
    "recording_start_utc",
    "recording_end_ns",
    "recording_end_utc",
    "recording_duration_sec",
    "recording_starts_late_sec",
    "recording_ends_early_sec",
    "covered_study_sec",
    "coverage_percent",
    "coverage_gap_sec",
    "covers_full_study",
    "coverage_gap_gt_10s",
    "coverage_status",
    "recording_shorter_than_study",
    "duration_shortfall_sec",
    "duration_shortfall_gt_10s",
    "length_status",
    "note",
]

WINDOW_FIELDS = [
    "study_id",
    "room_id",
    "task_count",
    "task_event_count",
    "task_grids",
    "complete_five_task_sequence",
    "study_start_ms",
    "study_start_utc",
    "study_end_ms",
    "study_end_utc",
    "study_duration_sec",
    "actual_players_task_start_ms",
    "task_start_matches_actual_players",
]

EXCLUDED_EGRESS_FIELDS = [
    "study_id",
    "room_id",
    "publisher_identity",
    "egress_id",
    "egress_status",
    "media_filename",
    "recording_duration_sec",
    "timing_valid",
    "timing_issue",
    "exclusion_reason",
]


@dataclass(frozen=True)
class TaskInterval:
    room_id: str
    grid: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class StudyWindow:
    room_id: str
    start_ms: int
    end_ms: int
    grids: tuple[str, ...]

    @property
    def duration_ns(self) -> int:
        return (self.end_ms - self.start_ms) * NANOSECONDS_PER_MILLISECOND

    @property
    def task_count(self) -> int:
        return len(self.grids)

    @property
    def complete_five_task_sequence(self) -> bool:
        return self.task_count == 5 and frozenset(self.grids) == EXPECTED_TASK_GRIDS


@dataclass(frozen=True)
class RosterParticipant:
    study_id: str
    room_id: str
    player_slot: int
    participant_id: str
    publisher_identity: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.study_id, self.room_id, self.publisher_identity)


@dataclass(frozen=True)
class RosterRoom:
    study_id: str
    room_id: str
    task_start_ms: int
    player_count: int


@dataclass(frozen=True)
class EgressRecording:
    record_index: int
    study_id: str
    room_id: str
    publisher_identity: str
    egress_id: str
    status: str
    media_filename: str
    file_started_at_ns: int | None
    file_ended_at_ns: int | None
    duration_ns: int | None
    timing_issue: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.study_id, self.room_id, self.publisher_identity)

    @property
    def timing_valid(self) -> bool:
        return not self.timing_issue


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare rostered participant egress intervals with each room's "
            "first-task-start through last-task-end window."
        )
    )
    parser.add_argument("task_events_csv", type=Path)
    parser.add_argument("actual_players_csv", type=Path)
    parser.add_argument("cleaned_json", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the four generated audit files if they already exist.",
    )
    return parser.parse_args(argv)


def require_fields(reader: csv.DictReader, required: set[str], label: str) -> None:
    missing = sorted(required - set(reader.fieldnames or []))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def required_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is missing or empty")
    return value.strip()


def parse_nonnegative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-negative integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.isdigit():
        parsed = int(value)
    else:
        raise ValueError(f"{field_name} must be a non-negative integer")
    if parsed < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return parsed


def optional_nonnegative_int(value: Any, field_name: str) -> tuple[int | None, str]:
    if value in (None, ""):
        return None, f"{field_name} is missing"
    try:
        return parse_nonnegative_int(value, field_name), ""
    except ValueError as error:
        return None, str(error)


def load_task_windows(path: Path) -> dict[str, StudyWindow]:
    if not path.is_file():
        raise FileNotFoundError(f"Task events CSV does not exist: {path}")

    grouped: dict[tuple[str, str], dict[str, tuple[int, int]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        require_fields(reader, {"roomId", "timestamp", "grid", "action"}, str(path))
        for row_number, row in enumerate(reader, start=2):
            action = row.get("action", "").strip()
            if action not in {"task_start", "task_end"}:
                continue
            room_id = required_text(row.get("roomId"), f"CSV row {row_number} roomId")
            grid = required_text(row.get("grid"), f"CSV row {row_number} grid")
            timestamp = parse_nonnegative_int(
                row.get("timestamp"), f"CSV row {row_number} timestamp"
            )
            key = (room_id, grid)
            if action in grouped[key]:
                prior_row = grouped[key][action][1]
                raise ValueError(
                    f"Duplicate {action} for room {room_id}, grid {grid} "
                    f"in rows {prior_row} and {row_number}"
                )
            grouped[key][action] = (timestamp, row_number)

    intervals_by_room: dict[str, list[TaskInterval]] = defaultdict(list)
    for (room_id, grid), actions in grouped.items():
        if set(actions) != {"task_start", "task_end"}:
            missing = ({"task_start", "task_end"} - set(actions)).pop()
            raise ValueError(f"Missing {missing} for room {room_id}, grid {grid}")
        start_ms = actions["task_start"][0]
        end_ms = actions["task_end"][0]
        if end_ms < start_ms:
            raise ValueError(f"task_end precedes task_start for room {room_id}, grid {grid}")
        intervals_by_room[room_id].append(
            TaskInterval(room_id=room_id, grid=grid, start_ms=start_ms, end_ms=end_ms)
        )

    if not intervals_by_room:
        raise ValueError(f"No task_start/task_end pairs found in {path}")

    windows: dict[str, StudyWindow] = {}
    for room_id, intervals in intervals_by_room.items():
        ordered = sorted(intervals, key=lambda item: (item.start_ms, item.end_ms, item.grid))
        windows[room_id] = StudyWindow(
            room_id=room_id,
            start_ms=min(item.start_ms for item in ordered),
            end_ms=max(item.end_ms for item in ordered),
            grids=tuple(item.grid for item in ordered),
        )
    return windows


def load_roster(
    path: Path,
) -> tuple[list[RosterParticipant], dict[tuple[str, str], RosterRoom]]:
    if not path.is_file():
        raise FileNotFoundError(f"Actual-players CSV does not exist: {path}")

    player_fields = {
        field
        for slot in range(1, 5)
        for field in (f"player{slot}ParticipantId", f"player{slot}SessionId")
    }
    required = {"studyId", "roomId", "taskStartTime", "playerCount"} | player_fields
    participants: list[RosterParticipant] = []
    rooms: dict[tuple[str, str], RosterRoom] = {}
    seen_participant_keys: set[tuple[str, str, str]] = set()

    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        require_fields(reader, required, str(path))
        for row_number, row in enumerate(reader, start=2):
            study_id = required_text(row.get("studyId"), f"CSV row {row_number} studyId")
            room_id = required_text(row.get("roomId"), f"CSV row {row_number} roomId")
            task_start_ms = parse_nonnegative_int(
                row.get("taskStartTime"), f"CSV row {row_number} taskStartTime"
            )
            player_count = parse_nonnegative_int(
                row.get("playerCount"), f"CSV row {row_number} playerCount"
            )
            room_key = (study_id, room_id)
            if room_key in rooms:
                raise ValueError(f"Duplicate actual-player room row: {room_key}")
            rooms[room_key] = RosterRoom(
                study_id=study_id,
                room_id=room_id,
                task_start_ms=task_start_ms,
                player_count=player_count,
            )

            populated_slots = 0
            for slot in range(1, 5):
                participant_id = (row.get(f"player{slot}ParticipantId") or "").strip()
                publisher_identity = (row.get(f"player{slot}SessionId") or "").strip()
                if bool(participant_id) != bool(publisher_identity):
                    raise ValueError(
                        f"CSV row {row_number} player {slot} has only one of "
                        "participant ID and session ID"
                    )
                if not participant_id:
                    continue
                populated_slots += 1
                participant = RosterParticipant(
                    study_id=study_id,
                    room_id=room_id,
                    player_slot=slot,
                    participant_id=participant_id,
                    publisher_identity=publisher_identity,
                )
                if participant.key in seen_participant_keys:
                    raise ValueError(f"Duplicate roster mapping key: {participant.key}")
                seen_participant_keys.add(participant.key)
                participants.append(participant)
            if populated_slots != player_count:
                raise ValueError(
                    f"CSV row {row_number} declares {player_count} players but "
                    f"contains {populated_slots} populated player slots"
                )

    return participants, rooms


def first_non_whitespace_character(input_file: TextIO) -> str:
    while True:
        character = input_file.read(1)
        if character == "":
            raise ValueError("Cleaned JSON is empty")
        if not character.isspace():
            return character


def skip_whitespace(buffer: str, position: int) -> int:
    while position < len(buffer) and buffer[position].isspace():
        position += 1
    return position


def refill_buffer(
    input_file: TextIO, buffer: str, position: int
) -> tuple[str, int, bool]:
    while position >= len(buffer):
        chunk = input_file.read(JSON_CHUNK_SIZE)
        if chunk == "":
            return buffer, position, True
        buffer = buffer[position:] + chunk
        position = 0
    return buffer, position, False


def ensure_trailing_whitespace_only(
    input_file: TextIO, buffer: str, position: int
) -> None:
    while True:
        position = skip_whitespace(buffer, position)
        if position < len(buffer):
            raise ValueError("Unexpected data after the cleaned JSON array")
        chunk = input_file.read(JSON_CHUNK_SIZE)
        if chunk == "":
            return
        buffer = chunk
        position = 0


def iter_top_level_array_items(input_file: TextIO) -> Iterator[Any]:
    """Yield top-level JSON-array items without loading the full export."""
    decoder = json.JSONDecoder(parse_float=Decimal)
    buffer = ""
    position = 0
    buffer, position, eof = refill_buffer(input_file, buffer, position)
    if eof:
        raise ValueError("Cleaned JSON is empty")
    position = skip_whitespace(buffer, position)
    if position >= len(buffer) or buffer[position] != "[":
        raise ValueError("Expected a top-level JSON array")
    position += 1
    first_item = True

    while True:
        position = skip_whitespace(buffer, position)
        while position >= len(buffer):
            buffer, position, eof = refill_buffer(input_file, buffer, position)
            if eof:
                raise ValueError("Unexpected end of cleaned JSON")
            position = skip_whitespace(buffer, position)

        if buffer[position] == "]":
            ensure_trailing_whitespace_only(input_file, buffer, position + 1)
            return

        if not first_item:
            if buffer[position] != ",":
                raise ValueError("Expected ',' or ']' after a cleaned JSON item")
            position += 1
            position = skip_whitespace(buffer, position)
            while position >= len(buffer):
                buffer, position, eof = refill_buffer(input_file, buffer, position)
                if eof:
                    raise ValueError("Unexpected end after a JSON array separator")
                position = skip_whitespace(buffer, position)

        while True:
            try:
                item, end_position = decoder.raw_decode(buffer, position)
                break
            except json.JSONDecodeError as error:
                chunk = input_file.read(JSON_CHUNK_SIZE)
                if chunk == "":
                    raise ValueError(f"Invalid cleaned JSON item: {error}") from error
                buffer += chunk

        yield item
        buffer = buffer[end_position:]
        position = 0
        first_item = False


def iter_cleaned_records(path: Path) -> Iterator[tuple[int, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned JSON does not exist: {path}")
    with path.open("r", encoding="utf-8") as input_file:
        first_character = first_non_whitespace_character(input_file)
        input_file.seek(0)
        if first_character == "[":
            for index, record in enumerate(iter_top_level_array_items(input_file)):
                yield index, record
            return
        if first_character == "{":
            value = json.load(input_file, parse_float=Decimal)
            if not isinstance(value, dict) or not isinstance(value.get("Items"), list):
                raise ValueError("Top-level JSON object must contain an Items array")
            for index, record in enumerate(value["Items"]):
                yield index, record
            return
        raise ValueError("Cleaned JSON must contain an array or an object with Items")


def parse_egress_record(record: Any, record_index: int) -> EgressRecording | None:
    if not isinstance(record, dict):
        return None
    result = record.get("result")
    if not isinstance(result, dict) or not result.get("egressId"):
        return None
    participant = result.get("participant")
    file_info = result.get("file")
    if not isinstance(participant, dict) or not isinstance(file_info, dict):
        return None

    study_id = required_text(record.get("studyId"), f"record {record_index} studyId")
    room_id = required_text(record.get("roomId"), f"record {record_index} roomId")
    identity = required_text(
        participant.get("identity"), f"record {record_index} participant.identity"
    )
    egress_id = required_text(result.get("egressId"), f"record {record_index} egressId")
    outer_egress_id = record.get("egressId")
    if outer_egress_id not in (None, "", egress_id):
        raise ValueError(f"record {record_index} outer/result egressId mismatch")
    outer_session_id = record.get("sessionId")
    if outer_session_id not in (None, "", identity):
        raise ValueError(f"record {record_index} sessionId/identity mismatch")

    started_at_ns, start_issue = optional_nonnegative_int(
        file_info.get("startedAt"), f"record {record_index} file.startedAt"
    )
    ended_at_ns, end_issue = optional_nonnegative_int(
        file_info.get("endedAt"), f"record {record_index} file.endedAt"
    )
    duration_ns, duration_issue = optional_nonnegative_int(
        file_info.get("duration"), f"record {record_index} file.duration"
    )
    issues = [issue for issue in (start_issue, end_issue, duration_issue) if issue]
    if started_at_ns is not None and ended_at_ns is not None:
        if ended_at_ns < started_at_ns:
            issues.append("file.endedAt is earlier than file.startedAt")
        elif duration_ns is not None and ended_at_ns - started_at_ns != duration_ns:
            issues.append("file.duration differs from file.endedAt - file.startedAt")

    return EgressRecording(
        record_index=record_index,
        study_id=study_id,
        room_id=room_id,
        publisher_identity=identity,
        egress_id=egress_id,
        status=str(result.get("status") or ""),
        media_filename=str(file_info.get("filename") or ""),
        file_started_at_ns=started_at_ns,
        file_ended_at_ns=ended_at_ns,
        duration_ns=duration_ns,
        timing_issue="; ".join(issues),
    )


def load_egress_recordings(path: Path) -> list[EgressRecording]:
    recordings: list[EgressRecording] = []
    seen_egress_ids: set[str] = set()
    for record_index, value in iter_cleaned_records(path):
        recording = parse_egress_record(value, record_index)
        if recording is None:
            continue
        if recording.egress_id in seen_egress_ids:
            raise ValueError(f"Duplicate egress ID: {recording.egress_id}")
        seen_egress_ids.add(recording.egress_id)
        recordings.append(recording)
    return recordings


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def seconds_text(nanoseconds: int | None) -> str:
    if nanoseconds is None:
        return ""
    return f"{Decimal(nanoseconds) / Decimal(NANOSECONDS_PER_SECOND):.9f}"


def percent_text(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "100.000000"
    return f"{Decimal(numerator) * Decimal(100) / Decimal(denominator):.6f}"


def epoch_ns_to_utc(nanoseconds: int | None) -> str:
    if nanoseconds is None:
        return ""
    seconds, remainder = divmod(nanoseconds, NANOSECONDS_PER_SECOND)
    base = datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    return f"{base}.{remainder:09d}Z"


def empty_recording_columns() -> dict[str, str]:
    return {
        "egress_id": "",
        "egress_status": "",
        "media_filename": "",
        "recording_start_ns": "",
        "recording_start_utc": "",
        "recording_end_ns": "",
        "recording_end_utc": "",
        "recording_duration_sec": "",
        "recording_starts_late_sec": "",
        "recording_ends_early_sec": "",
        "covered_study_sec": "",
        "coverage_percent": "",
        "coverage_gap_sec": "",
        "covers_full_study": "false",
        "coverage_gap_gt_10s": "",
        "recording_shorter_than_study": "",
        "duration_shortfall_sec": "",
        "duration_shortfall_gt_10s": "",
    }


def build_coverage_rows(
    participants: Iterable[RosterParticipant],
    roster_rooms: dict[tuple[str, str], RosterRoom],
    windows: dict[str, StudyWindow],
    recordings: Iterable[EgressRecording],
) -> list[dict[str, str]]:
    recordings_by_key: dict[tuple[str, str, str], list[EgressRecording]] = defaultdict(list)
    for recording in recordings:
        recordings_by_key[recording.key].append(recording)

    rows: list[dict[str, str]] = []
    for participant in sorted(
        participants, key=lambda item: (item.room_id, item.player_slot, item.publisher_identity)
    ):
        room_key = (participant.study_id, participant.room_id)
        roster_room = roster_rooms[room_key]
        window = windows.get(participant.room_id)
        if window is None:
            raise ValueError(f"No task window for roster room {participant.room_id}")
        if roster_room.task_start_ms != window.start_ms:
            raise ValueError(
                f"Room {participant.room_id} taskStartTime {roster_room.task_start_ms} "
                f"does not match first task_start {window.start_ms}"
            )

        study_start_ns = window.start_ms * NANOSECONDS_PER_MILLISECOND
        study_end_ns = window.end_ms * NANOSECONDS_PER_MILLISECOND
        base = {
            "study_id": participant.study_id,
            "room_id": participant.room_id,
            "player_slot": str(participant.player_slot),
            "participant_id": participant.participant_id,
            "publisher_identity": participant.publisher_identity,
            "task_count": str(window.task_count),
            "task_grids": "|".join(window.grids),
            "complete_five_task_sequence": bool_text(window.complete_five_task_sequence),
            "study_start_ms": str(window.start_ms),
            "study_start_utc": epoch_ns_to_utc(study_start_ns),
            "study_end_ms": str(window.end_ms),
            "study_end_utc": epoch_ns_to_utc(study_end_ns),
            "study_duration_sec": seconds_text(window.duration_ns),
        }
        matches = recordings_by_key.get(participant.key, [])
        if not matches:
            rows.append(
                {
                    **base,
                    **empty_recording_columns(),
                    "coverage_status": "MISSING_EGRESS_RECORDING",
                    "length_status": "MISSING_EGRESS_RECORDING",
                    "note": "No egress recording matched this roster identity.",
                }
            )
            continue
        if len(matches) > 1:
            rows.append(
                {
                    **base,
                    **empty_recording_columns(),
                    "coverage_status": "AMBIGUOUS_MULTIPLE_EGRESS_RECORDINGS",
                    "length_status": "AMBIGUOUS_MULTIPLE_EGRESS_RECORDINGS",
                    "note": f"{len(matches)} egress recordings matched this roster identity.",
                }
            )
            continue

        recording = matches[0]
        if not recording.timing_valid:
            rows.append(
                {
                    **base,
                    **empty_recording_columns(),
                    "egress_id": recording.egress_id,
                    "egress_status": recording.status,
                    "media_filename": recording.media_filename,
                    "coverage_status": "INVALID_EGRESS_TIMING",
                    "length_status": "INVALID_EGRESS_TIMING",
                    "note": recording.timing_issue,
                }
            )
            continue

        assert recording.file_started_at_ns is not None
        assert recording.file_ended_at_ns is not None
        assert recording.duration_ns is not None
        recording_start_ns = recording.file_started_at_ns
        recording_end_ns = recording.file_ended_at_ns
        overlap_ns = max(
            0,
            min(study_end_ns, recording_end_ns)
            - max(study_start_ns, recording_start_ns),
        )
        coverage_gap_ns = window.duration_ns - overlap_ns
        starts_late_ns = max(0, recording_start_ns - study_start_ns)
        ends_early_ns = max(0, study_end_ns - recording_end_ns)
        covers = recording_start_ns <= study_start_ns and recording_end_ns >= study_end_ns
        recording_shorter = recording.duration_ns < window.duration_ns
        duration_shortfall_ns = max(0, window.duration_ns - recording.duration_ns)
        coverage_mark = coverage_gap_ns > MARK_THRESHOLD_NS
        duration_mark = duration_shortfall_ns > MARK_THRESHOLD_NS

        if covers:
            coverage_status = "COVERS_FULL_STUDY"
        elif coverage_mark:
            coverage_status = "MARK_COVERAGE_GAP_GT_10S"
        else:
            coverage_status = "COVERAGE_GAP_LE_10S"

        if not recording_shorter:
            length_status = "AT_LEAST_STUDY_LENGTH"
        elif duration_mark:
            length_status = "MARK_DURATION_SHORTFALL_GT_10S"
        else:
            length_status = "DURATION_SHORTFALL_LE_10S"

        notes: list[str] = []
        if starts_late_ns:
            notes.append(f"Recording starts {seconds_text(starts_late_ns)} s after study start.")
        if ends_early_ns:
            notes.append(f"Recording ends {seconds_text(ends_early_ns)} s before study end.")
        if recording_shorter:
            notes.append(
                f"Recording length is {seconds_text(duration_shortfall_ns)} s shorter "
                "than the study window."
            )
        if coverage_mark:
            notes.append("MARK: more than 10 s of the study window is uncovered.")
        if duration_mark:
            notes.append("MARK: recording length is more than 10 s shorter than study time.")

        rows.append(
            {
                **base,
                "egress_id": recording.egress_id,
                "egress_status": recording.status,
                "media_filename": recording.media_filename,
                "recording_start_ns": str(recording_start_ns),
                "recording_start_utc": epoch_ns_to_utc(recording_start_ns),
                "recording_end_ns": str(recording_end_ns),
                "recording_end_utc": epoch_ns_to_utc(recording_end_ns),
                "recording_duration_sec": seconds_text(recording.duration_ns),
                "recording_starts_late_sec": seconds_text(starts_late_ns),
                "recording_ends_early_sec": seconds_text(ends_early_ns),
                "covered_study_sec": seconds_text(overlap_ns),
                "coverage_percent": percent_text(overlap_ns, window.duration_ns),
                "coverage_gap_sec": seconds_text(coverage_gap_ns),
                "covers_full_study": bool_text(covers),
                "coverage_gap_gt_10s": bool_text(coverage_mark),
                "coverage_status": coverage_status,
                "recording_shorter_than_study": bool_text(recording_shorter),
                "duration_shortfall_sec": seconds_text(duration_shortfall_ns),
                "duration_shortfall_gt_10s": bool_text(duration_mark),
                "length_status": length_status,
                "note": " ".join(notes),
            }
        )
    return rows


def build_window_rows(
    roster_rooms: dict[tuple[str, str], RosterRoom],
    windows: dict[str, StudyWindow],
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for (study_id, room_id), roster_room in sorted(roster_rooms.items()):
        window = windows.get(room_id)
        if window is None:
            raise ValueError(f"No task window for roster room {room_id}")
        start_ns = window.start_ms * NANOSECONDS_PER_MILLISECOND
        end_ns = window.end_ms * NANOSECONDS_PER_MILLISECOND
        rows.append(
            {
                "study_id": study_id,
                "room_id": room_id,
                "task_count": str(window.task_count),
                "task_event_count": str(window.task_count * 2),
                "task_grids": "|".join(window.grids),
                "complete_five_task_sequence": bool_text(
                    window.complete_five_task_sequence
                ),
                "study_start_ms": str(window.start_ms),
                "study_start_utc": epoch_ns_to_utc(start_ns),
                "study_end_ms": str(window.end_ms),
                "study_end_utc": epoch_ns_to_utc(end_ns),
                "study_duration_sec": seconds_text(window.duration_ns),
                "actual_players_task_start_ms": str(roster_room.task_start_ms),
                "task_start_matches_actual_players": bool_text(
                    roster_room.task_start_ms == window.start_ms
                ),
            }
        )
    return rows


def build_excluded_egress_rows(
    participants: Iterable[RosterParticipant],
    roster_rooms: dict[tuple[str, str], RosterRoom],
    recordings: Iterable[EgressRecording],
) -> list[dict[str, str]]:
    roster_keys = {participant.key for participant in participants}
    room_keys = set(roster_rooms)
    rows = []
    for recording in sorted(
        recordings,
        key=lambda item: (item.room_id, item.publisher_identity, item.egress_id),
    ):
        if recording.key in roster_keys:
            continue
        reason = (
            "identity_not_in_actual_room_roster"
            if (recording.study_id, recording.room_id) in room_keys
            else "room_not_in_actual_players"
        )
        rows.append(
            {
                "study_id": recording.study_id,
                "room_id": recording.room_id,
                "publisher_identity": recording.publisher_identity,
                "egress_id": recording.egress_id,
                "egress_status": recording.status,
                "media_filename": recording.media_filename,
                "recording_duration_sec": seconds_text(recording.duration_ns),
                "timing_valid": bool_text(recording.timing_valid),
                "timing_issue": recording.timing_issue,
                "exclusion_reason": reason,
            }
        )
    return rows


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def markdown_escape(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def build_summary(
    coverage_rows: list[dict[str, str]],
    window_rows: list[dict[str, str]],
    excluded_rows: list[dict[str, str]],
    recordings: list[EgressRecording],
    source_paths: tuple[Path, Path, Path],
) -> str:
    total = len(coverage_rows)
    covers = sum(row["covers_full_study"] == "true" for row in coverage_rows)
    starts_late = sum(
        Decimal(row["recording_starts_late_sec"] or "0") > 0 for row in coverage_rows
    )
    ends_early = sum(
        Decimal(row["recording_ends_early_sec"] or "0") > 0 for row in coverage_rows
    )
    both_boundaries = sum(
        Decimal(row["recording_starts_late_sec"] or "0") > 0
        and Decimal(row["recording_ends_early_sec"] or "0") > 0
        for row in coverage_rows
    )
    gap_marks = [row for row in coverage_rows if row["coverage_gap_gt_10s"] == "true"]
    shorter = [
        row for row in coverage_rows if row["recording_shorter_than_study"] == "true"
    ]
    duration_marks = [
        row for row in coverage_rows if row["duration_shortfall_gt_10s"] == "true"
    ]
    shifted = [
        row
        for row in coverage_rows
        if row["covers_full_study"] == "false"
        and row["recording_shorter_than_study"] == "false"
        and row["coverage_status"] not in {
            "MISSING_EGRESS_RECORDING",
            "AMBIGUOUS_MULTIPLE_EGRESS_RECORDINGS",
            "INVALID_EGRESS_TIMING",
        }
    ]
    complete_rooms = sum(row["complete_five_task_sequence"] == "true" for row in window_rows)
    mapped_egress = sum(bool(row["egress_id"]) for row in coverage_rows)
    roster_identity_count = len({row["publisher_identity"] for row in coverage_rows})
    roster_participant_id_count = len({row["participant_id"] for row in coverage_rows})
    mapped_statuses = Counter(
        row["egress_status"] for row in coverage_rows if row["egress_id"]
    )
    statuses = Counter(recording.status for recording in recordings)
    exclusion_reasons = Counter(row["exclusion_reason"] for row in excluded_rows)
    invalid_excluded = sum(row["timing_valid"] == "false" for row in excluded_rows)

    lines = [
        "# Participant audio coverage of main-study task windows",
        "",
        "## Result",
        "",
        f"- **{covers}/{total} recordings fully cover the room study interval.**",
        f"- {total - covers} do not cover at least one boundary; {len(gap_marks)} leave "
        "more than 10 seconds of the observed study window uncovered.",
        f"- {len(shorter)} recordings are shorter than their study window; "
        f"{len(duration_marks)} are shorter by more than 10 seconds.",
        f"- {len(shifted)} recordings are at least as long as the study window but still "
        "fail interval coverage because their timestamps are shifted away from a boundary.",
        f"- Boundary detail: {starts_late} start late, {ends_early} end early, and "
        f"{both_boundaries} do both.",
        "",
        "`coverage_gap_gt_10s` is the primary interval mark. "
        "`duration_shortfall_gt_10s` separately implements the literal recording-length "
        "comparison, so the two interpretations are both explicit.",
        "",
        "## Mapping and data audit",
        "",
        f"- Task windows: {len(window_rows)} roster rooms; {complete_rooms} have all five "
        f"task pairs and {len(window_rows) - complete_rooms} contain a partial observed "
        "task sequence.",
        f"- Participant roster: {total} player slots with {roster_identity_count} unique "
        f"publisher identities and {roster_participant_id_count} unique participant IDs; "
        f"{mapped_egress} matched raw egress records one-to-one.",
        "- Mapped egress statuses: "
        + ", ".join(
            f"{name or '(blank)'}={count}" for name, count in sorted(mapped_statuses.items())
        )
        + ".",
        f"- Raw JSON egress inventory: {len(recordings)} records; {len(excluded_rows)} "
        "non-roster records were excluded by the room-and-identity join.",
        "- Excluded-record breakdown: "
        + ", ".join(
            f"{name}={count}" for name, count in sorted(exclusion_reasons.items())
        )
        + f"; {invalid_excluded} have invalid/unfinished file timing.",
        "- Raw egress statuses: "
        + ", ".join(f"{name or '(blank)'}={count}" for name, count in sorted(statuses.items()))
        + ".",
        f"- Source files: `{source_paths[0]}`, `{source_paths[1]}`, and `{source_paths[2]}`.",
        "",
        "The definitive join is `(studyId, roomId, playerNSessionId)` from the roster to "
        "`(studyId, roomId, result.participant.identity)` in the egress JSON. Participant "
        "ID alone is not used because the same person can appear in multiple room slots.",
        "",
        "## Method",
        "",
        "For each room:",
        "",
        "```text",
        "study_start = min(task_events.timestamp where action == task_start)",
        "study_end   = max(task_events.timestamp where action == task_end)",
        "covers      = file.startedAt <= study_start AND file.endedAt >= study_end",
        "```",
        "",
        "Task timestamps are Unix milliseconds. Egress file timestamps and durations are "
        "nanoseconds and are compared as integers. Coverage uses `result.file.startedAt` "
        "and `result.file.endedAt`, not the broader result-level egress timestamps.",
        "This is a metadata interval audit; it does not decode or byte-probe the MP4 media.",
        "",
        "## Marked participant recordings (>10 s uncovered)",
        "",
    ]

    if gap_marks:
        lines.extend(
            [
                "| Room | Slot | Participant | Identity | Coverage gap (s) | Duration "
                "shortfall (s) | Length >10 s short? |",
                "|---|---:|---|---|---:|---:|:---:|",
            ]
        )
        for row in sorted(
            gap_marks,
            key=lambda item: Decimal(item["coverage_gap_sec"]),
            reverse=True,
        ):
            lines.append(
                "| "
                + " | ".join(
                    markdown_escape(value)
                    for value in (
                        row["room_id"],
                        row["player_slot"],
                        row["participant_id"],
                        row["publisher_identity"],
                        row["coverage_gap_sec"],
                        row["duration_shortfall_sec"],
                        "yes" if row["duration_shortfall_gt_10s"] == "true" else "no",
                    )
                )
                + " |"
            )
    else:
        lines.append("None.")

    lines.extend(
        [
            "",
            "## Output files",
            "",
            f"- `{COVERAGE_FILENAME}`: one row per rostered participant, including both "
            "coverage and length flags plus a plain-language note.",
            f"- `{WINDOWS_FILENAME}`: the 57 derived room study windows and task counts.",
            f"- `{EXCLUDED_EGRESS_FILENAME}`: raw egress records excluded because they are "
            "not in the actual-player roster.",
            "",
        ]
    )
    return "\n".join(lines)


def output_paths(output_dir: Path) -> tuple[Path, Path, Path, Path]:
    return (
        output_dir / COVERAGE_FILENAME,
        output_dir / WINDOWS_FILENAME,
        output_dir / EXCLUDED_EGRESS_FILENAME,
        output_dir / SUMMARY_FILENAME,
    )


def run_audit(
    task_events_csv: Path,
    actual_players_csv: Path,
    cleaned_json: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> tuple[tuple[Path, Path, Path, Path], int]:
    destinations = output_paths(output_dir)
    existing = [path for path in destinations if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output already exists; use --overwrite: "
            + ", ".join(str(path) for path in existing)
        )

    windows = load_task_windows(task_events_csv)
    participants, roster_rooms = load_roster(actual_players_csv)
    extra_task_rooms = set(windows) - {room_id for _, room_id in roster_rooms}
    missing_task_rooms = {room_id for _, room_id in roster_rooms} - set(windows)
    if extra_task_rooms or missing_task_rooms:
        raise ValueError(
            "Task/roster room mismatch: "
            f"extra task rooms={sorted(extra_task_rooms)}, "
            f"missing task rooms={sorted(missing_task_rooms)}"
        )
    recordings = load_egress_recordings(cleaned_json)
    coverage_rows = build_coverage_rows(participants, roster_rooms, windows, recordings)
    window_rows = build_window_rows(roster_rooms, windows)
    excluded_rows = build_excluded_egress_rows(participants, roster_rooms, recordings)
    summary = build_summary(
        coverage_rows,
        window_rows,
        excluded_rows,
        recordings,
        (task_events_csv, actual_players_csv, cleaned_json),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    coverage_path, windows_path, excluded_path, summary_path = destinations
    write_csv(coverage_path, COVERAGE_FIELDS, coverage_rows)
    write_csv(windows_path, WINDOW_FIELDS, window_rows)
    write_csv(excluded_path, EXCLUDED_EGRESS_FIELDS, excluded_rows)
    summary_path.write_text(summary, encoding="utf-8")
    return destinations, len(coverage_rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    destinations, participant_count = run_audit(
        task_events_csv=args.task_events_csv,
        actual_players_csv=args.actual_players_csv,
        cleaned_json=args.cleaned_json,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    print(f"Audited {participant_count} rostered participant recording(s).")
    for path in destinations:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
