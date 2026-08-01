#!/usr/bin/env python3
"""Extract retained-room PLAYER kitchen actions from the 0717/0723 exports.

The two cleaned exports are close to one gigabyte each, so this extractor
streams each top-level JSON array twice instead of loading it into memory.
The first pass learns the canonical room/preset identity mapping from rostered
sessions. The second pass writes the selected events in source order.

Usage:
    python3 scripts/extract_player_actions.py
    python3 scripts/extract_player_actions.py --overwrite
    python3 scripts/extract_player_actions.py --output-dir OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence, TextIO


DEFAULT_OUTPUT_DIR = Path("outputs/player_action_extraction")
EVENTS_FILENAME = "player_actions.csv"
COUNTS_FILENAME = "player_action_counts.csv"
REPORT_FILENAME = "REPORT.md"

JSON_CHUNK_SIZE = 1024 * 1024
MAX_JSON_ITEM_CHARS = 16 * 1024 * 1024
TARGET_ACTIONS = (
    "pickup",
    "drop",
    "cooking_start",
    "cooking_cancel",
    "deliver",
)
TARGET_ACTION_SET = frozenset(TARGET_ACTIONS)
PRIMARY_GRID_IDS = frozenset({"4", "5"})
PRACTICE_GRID_ID = "6"

EVENT_FIELDS = [
    "cohort",
    "studyId",
    "roomId",
    "PK",
    "SK",
    "index",
    "time",
    "createdAt",
    "actionType",
    "action",
    "participantId",
    "playerSlot",
    "attributionMethod",
    "sessionId",
    "presetId",
    "gridId",
    "gridName",
    "isPrimaryTaskGrid",
    "inPrimaryTaskWindow",
    "facing",
    "cellX",
    "cellY",
    "recipeId",
    "itemsJson",
    "sourceJson",
    "destinationJson",
    "stationJson",
    "handBeforeJson",
    "handAfterJson",
    "dataJson",
    "playerJson",
]

COUNT_FIELDS = [
    "cohort",
    "action",
    "gridId",
    "gridName",
    "isPrimaryTaskGrid",
    "inPrimaryTaskWindow",
    "attributionMethod",
    "rowCount",
]

ATTRIBUTION_SESSION = "room_session"
ATTRIBUTION_PRESET = "room_preset_roster_fallback"
ATTRIBUTION_UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class CohortSpec:
    cohort: str
    input_path: Path
    mapping_path: Path
    roster_path: Path
    task_events_path: Path
    expected_mapping_rooms: int
    excluded_rooms: tuple[str, ...] = ()
    validity_rule: str = ""


COHORT_SPECS = (
    CohortSpec(
        cohort="0717",
        input_path=Path(
            "datafiles/participant_exports0717final/"
            "final0717main_cleanedup.json"
        ),
        mapping_path=Path(
            "datafiles/participant_exports0717final/"
            "retained_30_room_proficiency_mapping.csv"
        ),
        roster_path=Path(
            "datafiles/participant_exports0717final/actual_players_by_room.csv"
        ),
        task_events_path=Path(
            "datafiles/participant_exports0717final/task_events.csv"
        ),
        expected_mapping_rooms=30,
        excluded_rooms=("JM7dHcNmL",),
        validity_rule=(
            "retained 30-room proficiency mapping minus canonical room "
            "JM7dHcNmL"
        ),
    ),
    CohortSpec(
        cohort="0723",
        input_path=Path(
            "datafiles/participant_exports0723final/"
            "final0723main_cleanedup.json"
        ),
        mapping_path=Path(
            "outputs/participant_exports0723_validation/"
            "proficiency_mapping/retained_28_room_proficiency_mapping.csv"
        ),
        roster_path=Path(
            "datafiles/participant_exports0723final/actual_players_by_room.csv"
        ),
        task_events_path=Path(
            "datafiles/participant_exports0723final/task_events.csv"
        ),
        expected_mapping_rooms=28,
        validity_rule=(
            "audited retained 28-room mapping (57 exported rooms minus "
            "29 hard-invalid rooms)"
        ),
    ),
)


@dataclass(frozen=True)
class RosterParticipant:
    cohort: str
    study_id: str
    room_id: str
    player_slot: int
    participant_id: str
    session_id: str

    @property
    def session_key(self) -> tuple[str, str]:
        return (self.room_id, self.session_id)


@dataclass(frozen=True)
class TaskWindow:
    room_id: str
    grid_id: str
    start_ms: int
    end_ms: int

    def contains(self, timestamp_ms: int) -> bool:
        return self.start_ms <= timestamp_ms < self.end_ms


@dataclass
class CohortContext:
    spec: CohortSpec
    room_ids: tuple[str, ...]
    study_by_room: dict[str, str]
    roster_by_session: dict[tuple[str, str], RosterParticipant]
    roster_participants: tuple[RosterParticipant, ...]
    task_windows: dict[tuple[str, str], TaskWindow]
    roster_by_preset: dict[tuple[str, str], RosterParticipant]


@dataclass
class ExtractionAudit:
    event_counts: Counter[tuple[str, str]]
    grouped_counts: Counter[tuple[str, str, str, str, str, str, str]]
    attribution_counts: Counter[tuple[str, str]]
    grid_scope_counts: Counter[tuple[str, str]]
    room_event_counts: Counter[tuple[str, str]]
    payload_variant_counts: Counter[tuple[str, str]]
    literal_deliever_counts: Counter[str]
    total_rows: int = 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract pickup/drop/cooking/deliver PLAYER events from the "
            "canonical retained 0717 and 0723 rooms."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the three generated output files if they already exist.",
    )
    return parser.parse_args(argv)


def clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, dict) else {}


def compact_json(value: Any) -> str:
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return compact_json(value)
    return value


def split_coordinate(value: Any) -> tuple[Any, Any]:
    if not isinstance(value, list) or len(value) < 2:
        return "", ""
    return csv_value(value[0]), csv_value(value[1])


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def parse_nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a non-negative integer")
    if isinstance(value, int):
        result = value
    elif isinstance(value, str) and value.strip().isdigit():
        result = int(value.strip())
    else:
        raise ValueError(f"{label} must be a non-negative integer")
    if result < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return result


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV input does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        fields = list(reader.fieldnames or [])
        return fields, list(reader)


def require_fields(
    fields: Sequence[str], required: Sequence[str], path: Path
) -> None:
    missing = sorted(set(required) - set(fields))
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {', '.join(missing)}"
        )


def first_non_whitespace_character(input_file: TextIO) -> str:
    while True:
        character = input_file.read(1)
        if character == "":
            return ""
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
    input_file: TextIO, buffer: str, position: int, path: Path
) -> None:
    while True:
        position = skip_whitespace(buffer, position)
        if position < len(buffer):
            raise ValueError(f"Unexpected data after JSON array in {path}")
        chunk = input_file.read(JSON_CHUNK_SIZE)
        if chunk == "":
            return
        buffer = chunk
        position = 0


def iter_top_level_array_items(
    input_file: TextIO, path: Path
) -> Iterator[Any]:
    """Yield top-level JSON-array items without loading the export."""
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    buffer, position, eof = refill_buffer(input_file, buffer, position)
    if eof:
        raise ValueError(f"Cleaned JSON is empty: {path}")
    position = skip_whitespace(buffer, position)
    if position >= len(buffer) or buffer[position] != "[":
        raise ValueError(f"Expected a top-level JSON array: {path}")
    position += 1
    first_item = True

    while True:
        position = skip_whitespace(buffer, position)
        while position >= len(buffer):
            buffer, position, eof = refill_buffer(
                input_file, buffer, position
            )
            if eof:
                raise ValueError(f"Unexpected end of JSON array: {path}")
            position = skip_whitespace(buffer, position)

        if buffer[position] == "]":
            ensure_trailing_whitespace_only(
                input_file, buffer, position + 1, path
            )
            return

        if not first_item:
            if buffer[position] != ",":
                raise ValueError(
                    f"Expected ',' or ']' after a JSON item in {path}"
                )
            position += 1
            position = skip_whitespace(buffer, position)
            while position >= len(buffer):
                buffer, position, eof = refill_buffer(
                    input_file, buffer, position
                )
                if eof:
                    raise ValueError(
                        f"Unexpected end after a JSON separator: {path}"
                    )
                position = skip_whitespace(buffer, position)

        while True:
            try:
                item, end_position = decoder.raw_decode(buffer, position)
                break
            except json.JSONDecodeError as error:
                if len(buffer) - position >= MAX_JSON_ITEM_CHARS:
                    raise ValueError(
                        f"JSON item in {path} exceeds "
                        f"{MAX_JSON_ITEM_CHARS:,} characters or is malformed"
                    ) from error
                chunk = input_file.read(JSON_CHUNK_SIZE)
                if chunk == "":
                    raise ValueError(
                        f"Invalid JSON array item in {path}: {error}"
                    ) from error
                buffer += chunk

        yield item
        buffer = buffer[end_position:]
        position = 0
        first_item = False


def iter_cleaned_records(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned JSON does not exist: {path}")
    with path.open("r", encoding="utf-8") as input_file:
        first_character = first_non_whitespace_character(input_file)
        input_file.seek(0)
        if first_character != "[":
            raise ValueError(f"Expected a top-level JSON array: {path}")
        for record_index, record in enumerate(
            iter_top_level_array_items(input_file, path)
        ):
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected record {record_index} in {path} to be an object"
                )
            yield record_index, record


def load_mapping_rooms(spec: CohortSpec) -> tuple[
    tuple[str, ...], dict[str, tuple[str, str, str, str]]
]:
    fields, rows = read_csv_rows(spec.mapping_path)
    participant_fields = [
        f"player{slot}ParticipantId" for slot in range(1, 5)
    ]
    require_fields(
        fields,
        ["roomId", *participant_fields],
        spec.mapping_path,
    )
    if len(rows) != spec.expected_mapping_rooms:
        raise ValueError(
            f"{spec.cohort} expected {spec.expected_mapping_rooms} mapping "
            f"rooms in {spec.mapping_path}; found {len(rows)}"
        )

    seen: set[str] = set()
    ordered_rooms: list[str] = []
    participants_by_room: dict[str, tuple[str, str, str, str]] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean(row.get("roomId"))
        if not room_id:
            raise ValueError(
                f"{spec.mapping_path} row {row_number} has an empty roomId"
            )
        if room_id in seen:
            raise ValueError(
                f"{spec.mapping_path} repeats roomId {room_id!r}"
            )
        seen.add(room_id)
        participants = tuple(
            clean(row.get(field)) for field in participant_fields
        )
        if any(not participant for participant in participants):
            raise ValueError(
                f"{spec.mapping_path} room {room_id} has an empty participant"
            )
        if len(set(participants)) != 4:
            raise ValueError(
                f"{spec.mapping_path} room {room_id} repeats participants"
            )
        ordered_rooms.append(room_id)
        participants_by_room[room_id] = participants  # type: ignore[assignment]

    excluded = set(spec.excluded_rooms)
    if not excluded.issubset(seen):
        missing = ", ".join(sorted(excluded - seen))
        raise ValueError(
            f"{spec.mapping_path} lacks requested exclusion(s): {missing}"
        )
    selected_rooms = tuple(
        room_id for room_id in ordered_rooms if room_id not in excluded
    )
    return selected_rooms, participants_by_room


def load_roster(
    spec: CohortSpec,
    room_ids: tuple[str, ...],
    mapping_participants: Mapping[str, tuple[str, str, str, str]],
) -> tuple[
    dict[str, str],
    dict[tuple[str, str], RosterParticipant],
    tuple[RosterParticipant, ...],
]:
    fields, rows = read_csv_rows(spec.roster_path)
    required = ["studyId", "roomId", "playerCount", "extraPlayers"]
    for slot in range(1, 5):
        required.extend(
            [
                f"player{slot}ParticipantId",
                f"player{slot}SessionId",
            ]
        )
    require_fields(fields, required, spec.roster_path)

    selected = set(room_ids)
    roster_rows: dict[str, tuple[int, dict[str, str]]] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean(row.get("roomId"))
        if room_id not in selected:
            continue
        if room_id in roster_rows:
            prior = roster_rows[room_id][0]
            raise ValueError(
                f"{spec.roster_path} repeats room {room_id} in rows "
                f"{prior} and {row_number}"
            )
        roster_rows[room_id] = (row_number, row)

    if set(roster_rows) != selected:
        missing = ", ".join(sorted(selected - set(roster_rows)))
        raise ValueError(
            f"{spec.roster_path} lacks selected room roster(s): {missing}"
        )

    study_by_room: dict[str, str] = {}
    by_session: dict[tuple[str, str], RosterParticipant] = {}
    participants: list[RosterParticipant] = []
    for room_id in room_ids:
        row_number, row = roster_rows[room_id]
        study_id = clean(row.get("studyId"))
        if not study_id:
            raise ValueError(
                f"{spec.roster_path} row {row_number} has an empty studyId"
            )
        player_count = parse_nonnegative_int(
            row.get("playerCount"),
            f"{spec.roster_path} row {row_number} playerCount",
        )
        if player_count != 4:
            raise ValueError(
                f"{spec.roster_path} room {room_id} has playerCount "
                f"{player_count}; expected 4"
            )
        if clean(row.get("extraPlayers")):
            raise ValueError(
                f"{spec.roster_path} room {room_id} has extraPlayers"
            )

        room_participants: list[str] = []
        room_sessions: list[str] = []
        for slot in range(1, 5):
            participant_id = clean(
                row.get(f"player{slot}ParticipantId")
            )
            session_id = clean(row.get(f"player{slot}SessionId"))
            if not participant_id or not session_id:
                raise ValueError(
                    f"{spec.roster_path} room {room_id} slot {slot} "
                    "has an empty participant/session"
                )
            participant = RosterParticipant(
                cohort=spec.cohort,
                study_id=study_id,
                room_id=room_id,
                player_slot=slot,
                participant_id=participant_id,
                session_id=session_id,
            )
            if participant.session_key in by_session:
                raise ValueError(
                    f"{spec.roster_path} repeats session {session_id!r} "
                    f"within room {room_id}"
                )
            by_session[participant.session_key] = participant
            participants.append(participant)
            room_participants.append(participant_id)
            room_sessions.append(session_id)

        if len(set(room_participants)) != 4:
            raise ValueError(
                f"{spec.roster_path} room {room_id} repeats participants"
            )
        if len(set(room_sessions)) != 4:
            raise ValueError(
                f"{spec.roster_path} room {room_id} repeats sessions"
            )
        if tuple(room_participants) != mapping_participants[room_id]:
            raise ValueError(
                f"{spec.cohort}:{room_id} mapping/roster participant "
                "slot mismatch"
            )
        study_by_room[room_id] = study_id

    return study_by_room, by_session, tuple(participants)


def load_task_windows(
    spec: CohortSpec, room_ids: tuple[str, ...]
) -> dict[tuple[str, str], TaskWindow]:
    fields, rows = read_csv_rows(spec.task_events_path)
    require_fields(
        fields,
        ["roomId", "timestamp", "grid", "action"],
        spec.task_events_path,
    )
    selected = set(room_ids)
    endpoints: dict[tuple[str, str], dict[str, tuple[int, int]]] = {}
    for row_number, row in enumerate(rows, start=2):
        room_id = clean(row.get("roomId"))
        grid_id = clean(row.get("grid"))
        if room_id not in selected or grid_id not in PRIMARY_GRID_IDS:
            continue
        action = clean(row.get("action"))
        if action not in {"task_start", "task_end"}:
            continue
        timestamp = parse_nonnegative_int(
            row.get("timestamp"),
            f"{spec.task_events_path} row {row_number} timestamp",
        )
        key = (room_id, grid_id)
        actions = endpoints.setdefault(key, {})
        if action in actions:
            prior_row = actions[action][1]
            raise ValueError(
                f"{spec.task_events_path} repeats {action} for room "
                f"{room_id}, grid {grid_id} in rows {prior_row} and "
                f"{row_number}"
            )
        actions[action] = (timestamp, row_number)

    expected = {
        (room_id, grid_id)
        for room_id in room_ids
        for grid_id in PRIMARY_GRID_IDS
    }
    if set(endpoints) != expected:
        missing = sorted(expected - set(endpoints))
        extra = sorted(set(endpoints) - expected)
        raise ValueError(
            f"{spec.task_events_path} primary task-window coverage "
            f"mismatch; missing={missing}, extra={extra}"
        )

    windows: dict[tuple[str, str], TaskWindow] = {}
    for key, actions in endpoints.items():
        if set(actions) != {"task_start", "task_end"}:
            raise ValueError(
                f"{spec.task_events_path} room {key[0]}, grid {key[1]} "
                "does not have exactly one task_start and task_end"
            )
        start_ms = actions["task_start"][0]
        end_ms = actions["task_end"][0]
        if end_ms <= start_ms:
            raise ValueError(
                f"{spec.task_events_path} room {key[0]}, grid {key[1]} "
                "has a non-positive task window"
            )
        windows[key] = TaskWindow(
            room_id=key[0],
            grid_id=key[1],
            start_ms=start_ms,
            end_ms=end_ms,
        )
    return windows


def load_cohort_context(spec: CohortSpec) -> CohortContext:
    room_ids, mapping_participants = load_mapping_rooms(spec)
    study_by_room, roster_by_session, roster_participants = load_roster(
        spec, room_ids, mapping_participants
    )
    task_windows = load_task_windows(spec, room_ids)
    return CohortContext(
        spec=spec,
        room_ids=room_ids,
        study_by_room=study_by_room,
        roster_by_session=roster_by_session,
        roster_participants=roster_participants,
        task_windows=task_windows,
        roster_by_preset={},
    )


def learn_roster_preset_mapping(context: CohortContext) -> None:
    selected_rooms = set(context.room_ids)
    preset_by_participant: dict[tuple[str, str], str] = {}

    for _, record in iter_cleaned_records(context.spec.input_path):
        if (
            record.get("actionType") != "PLAYER"
            or clean(record.get("roomId")) not in selected_rooms
        ):
            continue
        player = as_mapping(record.get("player"))
        room_id = clean(record.get("roomId"))
        session_id = clean(player.get("sessionId"))
        preset_id = clean(player.get("presetId"))
        if not session_id or not preset_id:
            continue
        participant = context.roster_by_session.get((room_id, session_id))
        if participant is None:
            # Extra/non-roster sessions cannot establish canonical identity.
            continue

        preset_key = (room_id, preset_id)
        prior = context.roster_by_preset.get(preset_key)
        if prior is not None and prior.participant_id != participant.participant_id:
            raise ValueError(
                f"{context.spec.cohort}:{room_id} preset {preset_id} maps "
                f"to multiple canonical participants: "
                f"{prior.participant_id}, {participant.participant_id}"
            )
        participant_key = (room_id, participant.participant_id)
        prior_preset = preset_by_participant.get(participant_key)
        if prior_preset is not None and prior_preset != preset_id:
            raise ValueError(
                f"{context.spec.cohort}:{room_id} participant "
                f"{participant.participant_id} uses presets "
                f"{prior_preset} and {preset_id}"
            )
        context.roster_by_preset[preset_key] = participant
        preset_by_participant[participant_key] = preset_id


def event_payload_variant(action: str, data: Mapping[str, Any]) -> str:
    if action == "pickup":
        if "picked" in data:
            return "picked_from"
        if "item" in data:
            return "item_to"
        return "missing_pickup_payload"
    return action


def selected_items(action: str, data: Mapping[str, Any]) -> Any:
    if action == "pickup":
        if "picked" in data:
            return data.get("picked")
        return data.get("item")
    if action == "drop":
        return data.get("item")
    if action == "deliver":
        return data.get("delivering")
    return None


def attribute_event(
    context: CohortContext,
    room_id: str,
    session_id: str,
    preset_id: str,
) -> tuple[RosterParticipant | None, str]:
    if session_id:
        participant = context.roster_by_session.get((room_id, session_id))
        if participant is None:
            return None, ATTRIBUTION_UNRESOLVED
        return participant, ATTRIBUTION_SESSION
    if preset_id:
        participant = context.roster_by_preset.get((room_id, preset_id))
        if participant is not None:
            return participant, ATTRIBUTION_PRESET
    return None, ATTRIBUTION_UNRESOLVED


def classify_grid_window(
    context: CohortContext,
    room_id: str,
    grid_id: str,
    timestamp_value: Any,
    record_index: int,
) -> tuple[str, str]:
    if grid_id in PRIMARY_GRID_IDS:
        timestamp = parse_nonnegative_int(
            timestamp_value,
            (
                f"{context.spec.input_path} record {record_index} time "
                f"for primary grid {grid_id}"
            ),
        )
        window = context.task_windows[(room_id, grid_id)]
        return "true", bool_text(window.contains(timestamp))
    if grid_id == PRACTICE_GRID_ID:
        return "false", ""
    return "", ""


def build_event_row(
    context: CohortContext,
    record: Mapping[str, Any],
    record_index: int,
) -> tuple[dict[str, Any], str]:
    room_id = clean(record.get("roomId"))
    action = clean(record.get("action"))
    data = as_mapping(record.get("data"))
    player = as_mapping(record.get("player"))
    gamegrid = as_mapping(player.get("gamegrid"))
    hand = as_mapping(data.get("hand"))

    study_id = clean(record.get("studyId"))
    expected_study_id = context.study_by_room[room_id]
    if study_id and study_id != expected_study_id:
        raise ValueError(
            f"{context.spec.input_path} record {record_index} room "
            f"{room_id} has studyId {study_id!r}; expected "
            f"{expected_study_id!r}"
        )

    session_id = clean(player.get("sessionId"))
    preset_id = clean(player.get("presetId"))
    participant, attribution_method = attribute_event(
        context, room_id, session_id, preset_id
    )
    grid_id = clean(gamegrid.get("id"))
    is_primary, in_window = classify_grid_window(
        context,
        room_id,
        grid_id,
        record.get("time"),
        record_index,
    )
    cell_x, cell_y = split_coordinate(player.get("cellPosition"))

    row = {
        "cohort": context.spec.cohort,
        "studyId": csv_value(record.get("studyId")),
        "roomId": room_id,
        "PK": csv_value(record.get("PK")),
        "SK": csv_value(record.get("SK")),
        "index": csv_value(record.get("index")),
        "time": csv_value(record.get("time")),
        "createdAt": csv_value(record.get("createdAt")),
        "actionType": record.get("actionType", ""),
        "action": action,
        "participantId": (
            participant.participant_id if participant is not None else ""
        ),
        "playerSlot": (
            participant.player_slot if participant is not None else ""
        ),
        "attributionMethod": attribution_method,
        "sessionId": csv_value(player.get("sessionId")),
        "presetId": csv_value(player.get("presetId")),
        "gridId": csv_value(gamegrid.get("id")),
        "gridName": csv_value(gamegrid.get("name")),
        "isPrimaryTaskGrid": is_primary,
        "inPrimaryTaskWindow": in_window,
        "facing": csv_value(player.get("facing")),
        "cellX": cell_x,
        "cellY": cell_y,
        "recipeId": csv_value(data.get("recipe")),
        "itemsJson": compact_json(selected_items(action, data)),
        "sourceJson": compact_json(data.get("from")),
        "destinationJson": compact_json(data.get("to")),
        "stationJson": compact_json(data.get("station")),
        "handBeforeJson": compact_json(hand.get("before")),
        "handAfterJson": compact_json(hand.get("after")),
        "dataJson": compact_json(record.get("data")),
        "playerJson": compact_json(record.get("player")),
    }
    return row, event_payload_variant(action, data)


def record_audit_row(
    audit: ExtractionAudit,
    row: Mapping[str, Any],
    payload_variant: str,
) -> None:
    cohort = clean(row.get("cohort"))
    action = clean(row.get("action"))
    grid_id = clean(row.get("gridId"))
    grid_name = clean(row.get("gridName"))
    is_primary = clean(row.get("isPrimaryTaskGrid"))
    in_window = clean(row.get("inPrimaryTaskWindow"))
    attribution = clean(row.get("attributionMethod"))
    room_id = clean(row.get("roomId"))

    audit.total_rows += 1
    audit.event_counts[(cohort, action)] += 1
    audit.grouped_counts[
        (
            cohort,
            action,
            grid_id,
            grid_name,
            is_primary,
            in_window,
            attribution,
        )
    ] += 1
    audit.attribution_counts[(cohort, attribution)] += 1
    audit.room_event_counts[(cohort, room_id)] += 1
    audit.payload_variant_counts[(cohort, payload_variant)] += 1
    if is_primary == "true" and in_window == "true":
        scope = "primary_inside_window"
    elif is_primary == "true" and in_window == "false":
        scope = "primary_outside_window"
    elif is_primary == "false":
        scope = "practice"
    else:
        scope = "unknown_grid"
    audit.grid_scope_counts[(cohort, scope)] += 1


def output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "events": output_dir / EVENTS_FILENAME,
        "counts": output_dir / COUNTS_FILENAME,
        "report": output_dir / REPORT_FILENAME,
    }


def ensure_outputs_available(paths: Mapping[str, Path], overwrite: bool) -> None:
    existing = [path for path in paths.values() if path.exists()]
    if existing and not overwrite:
        rendered = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Output file(s) already exist: {rendered}. "
            "Re-run with --overwrite to replace them."
        )


def create_staged_path(output_dir: Path, suffix: str) -> Path:
    descriptor, raw_path = tempfile.mkstemp(
        prefix=".extract_player_actions_",
        suffix=suffix,
        dir=output_dir,
    )
    os.close(descriptor)
    return Path(raw_path)


def write_count_rows(
    path: Path,
    grouped_counts: Counter[
        tuple[str, str, str, str, str, str, str]
    ],
    cohort_order: Mapping[str, int],
) -> None:
    action_order = {action: index for index, action in enumerate(TARGET_ACTIONS)}

    def sort_key(
        item: tuple[
            tuple[str, str, str, str, str, str, str],
            int,
        ]
    ) -> tuple[Any, ...]:
        key, _ = item
        cohort, action, grid_id, _, is_primary, in_window, attribution = key
        try:
            grid_sort: tuple[int, Any] = (0, int(grid_id))
        except ValueError:
            grid_sort = (1, grid_id)
        return (
            cohort_order.get(cohort, 10**6),
            action_order.get(action, 10**6),
            grid_sort,
            is_primary,
            in_window,
            attribution,
        )

    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COUNT_FIELDS)
        writer.writeheader()
        for key, count in sorted(grouped_counts.items(), key=sort_key):
            (
                cohort,
                action,
                grid_id,
                grid_name,
                is_primary,
                in_window,
                attribution,
            ) = key
            writer.writerow(
                {
                    "cohort": cohort,
                    "action": action,
                    "gridId": grid_id,
                    "gridName": grid_name,
                    "isPrimaryTaskGrid": is_primary,
                    "inPrimaryTaskWindow": in_window,
                    "attributionMethod": attribution,
                    "rowCount": count,
                }
            )


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def write_report(
    path: Path,
    contexts: Sequence[CohortContext],
    audit: ExtractionAudit,
) -> None:
    cohort_rows: list[list[Any]] = []
    action_rows: list[list[Any]] = []
    scope_rows: list[list[Any]] = []
    attribution_rows: list[list[Any]] = []
    payload_rows: list[list[Any]] = []
    source_lines: list[str] = []

    for context in contexts:
        cohort = context.spec.cohort
        cohort_total = sum(
            audit.event_counts[(cohort, action)]
            for action in TARGET_ACTIONS
        )
        cohort_rows.append(
            [
                cohort,
                len(context.room_ids),
                len(context.roster_participants),
                cohort_total,
            ]
        )
        for action in TARGET_ACTIONS:
            action_rows.append(
                [cohort, f"`{action}`", audit.event_counts[(cohort, action)]]
            )
        scope_rows.append(
            [
                cohort,
                audit.grid_scope_counts[(cohort, "primary_inside_window")],
                audit.grid_scope_counts[(cohort, "primary_outside_window")],
                audit.grid_scope_counts[(cohort, "practice")],
                audit.grid_scope_counts[(cohort, "unknown_grid")],
            ]
        )
        attribution_rows.append(
            [
                cohort,
                audit.attribution_counts[(cohort, ATTRIBUTION_SESSION)],
                audit.attribution_counts[(cohort, ATTRIBUTION_PRESET)],
                audit.attribution_counts[(cohort, ATTRIBUTION_UNRESOLVED)],
            ]
        )
        payload_rows.extend(
            [
                [
                    cohort,
                    "`pickup` with `picked`/`from`/`hand`",
                    audit.payload_variant_counts[(cohort, "picked_from")],
                ],
                [
                    cohort,
                    "`pickup` with `item`/`to`/`hand`",
                    audit.payload_variant_counts[(cohort, "item_to")],
                ],
            ]
        )
        validity_rule = (
            context.spec.validity_rule
            or f"{len(context.room_ids)} selected mapping rooms"
        )
        source_lines.extend(
            [
                f"- **{cohort} JSON:** `{context.spec.input_path}`",
                f"- **{cohort} validity rule:** {validity_rule}.",
                f"- **{cohort} mapping:** `{context.spec.mapping_path}`",
                f"- **{cohort} roster:** `{context.spec.roster_path}`",
                f"- **{cohort} task windows:** "
                f"`{context.spec.task_events_path}`",
            ]
        )

    primary_inside = sum(
        audit.grid_scope_counts[(context.spec.cohort, "primary_inside_window")]
        for context in contexts
    )
    primary_outside = sum(
        audit.grid_scope_counts[(context.spec.cohort, "primary_outside_window")]
        for context in contexts
    )
    practice = sum(
        audit.grid_scope_counts[(context.spec.cohort, "practice")]
        for context in contexts
    )
    fallback = sum(
        audit.attribution_counts[(context.spec.cohort, ATTRIBUTION_PRESET)]
        for context in contexts
    )
    unresolved = sum(
        audit.attribution_counts[(context.spec.cohort, ATTRIBUTION_UNRESOLVED)]
        for context in contexts
    )
    literal_deliever = sum(
        audit.literal_deliever_counts[context.spec.cohort]
        for context in contexts
    )

    report = f"""# Retained-Room PLAYER Action Extraction

## Summary

- Extracted **{audit.total_rows:,}** exact `actionType == "PLAYER"` events.
- Included actions: {", ".join(f"`{action}`" for action in TARGET_ACTIONS)}.
- The requested spelling `deliever` has **{literal_deliever:,}** matching
  retained-room PLAYER records; the stored action `deliver` is used without
  renaming it.
- Primary grids 4/5 contribute **{primary_inside + primary_outside:,}** rows:
  **{primary_inside:,}** inside `[task_start, task_end)` and
  **{primary_outside:,}** at or after the task boundary.
- Practice grid 6 contributes **{practice:,}** rows.
- **{fallback:,}** blank-session events use the roster-constrained
  room/preset fallback; **{unresolved:,}** events remain unresolved.

{markdown_table(
    ["Cohort", "Valid rooms", "Roster participants", "Events"],
    cohort_rows,
)}

## Counts by Action

{markdown_table(["Cohort", "Action", "Rows"], action_rows)}

## Grid and Task-Window Scope

{markdown_table(
    [
        "Cohort",
        "Primary inside",
        "Primary outside",
        "Practice",
        "Unknown grid",
    ],
    scope_rows,
)}

Primary task membership uses the half-open interval
`task_start <= time < task_end`. Boundary/post-end records remain in
`player_actions.csv` and are marked `inPrimaryTaskWindow=false`.

## Participant Attribution

{markdown_table(
    ["Cohort", "Room/session", "Roster room/preset fallback", "Unresolved"],
    attribution_rows,
)}

Nonempty sessions are joined to `actual_players_by_room.csv` using
`(roomId, sessionId)`. Blank sessions use `(roomId, presetId)` only after the
preset has been linked through a canonical roster session. Non-roster sessions
cannot establish or override that mapping.

## Payload Shape

{markdown_table(["Cohort", "Pickup payload variant", "Rows"], payload_rows)}

- `pickup` contains either `picked`/`from`/`hand` or
  `item`/`to`/`hand`.
- `drop` contains `item`/`to`/`hand`.
- `cooking_start` and `cooking_cancel` contain `station`/`recipe`.
- `deliver` contains `delivering`/`to`.
- Common player/grid values are scalar columns. Nested values are compact JSON,
  and `dataJson` plus `playerJson` retain the complete nested source payloads.
- `TASK/order_deliver` records and their order outcome/score fields are
  intentionally excluded.

## Sources and Validity Rules

{os.linesep.join(source_lines)}
"""
    path.write_text(report, encoding="utf-8")


def validate_contexts(contexts: Sequence[CohortContext]) -> None:
    cohort_names = [context.spec.cohort for context in contexts]
    if len(set(cohort_names)) != len(cohort_names):
        raise ValueError("Cohort specifications repeat a cohort label")
    combined_rooms = [
        room_id for context in contexts for room_id in context.room_ids
    ]
    if len(set(combined_rooms)) != len(combined_rooms):
        raise ValueError("Selected room IDs overlap across cohorts")


def commit_staged_outputs(
    staged: Mapping[str, Path],
    paths: Mapping[str, Path],
    labels: Sequence[str],
) -> None:
    """Publish a set of outputs, restoring the prior set on any failure."""
    backups: dict[str, Path] = {}
    committed: list[str] = []
    for label in labels:
        target = paths[label]
        if target.exists() and not target.is_file():
            raise FileExistsError(
                f"Cannot replace non-file output target: {target}"
            )
    try:
        for label in labels:
            target = paths[label]
            if not target.exists():
                continue
            backup = create_staged_path(
                target.parent, f".{target.name}.backup"
            )
            backup.unlink()
            os.replace(target, backup)
            backups[label] = backup

        for label in labels:
            os.replace(staged[label], paths[label])
            committed.append(label)
    except BaseException:
        for label in reversed(committed):
            target = paths[label]
            if target.is_file() or target.is_symlink():
                target.unlink()
        for label, backup in backups.items():
            if backup.exists():
                os.replace(backup, paths[label])
        raise
    else:
        for backup in backups.values():
            if backup.exists():
                backup.unlink()


def run_extraction(
    specs: Sequence[CohortSpec],
    output_dir: Path,
    overwrite: bool = False,
) -> tuple[dict[str, Path], int]:
    if not specs:
        raise ValueError("At least one cohort specification is required")

    paths = output_paths(output_dir)
    ensure_outputs_available(paths, overwrite)

    contexts = [load_cohort_context(spec) for spec in specs]
    validate_contexts(contexts)
    for context in contexts:
        learn_roster_preset_mapping(context)

    output_dir.mkdir(parents=True, exist_ok=True)
    staged = {
        "events": create_staged_path(output_dir, ".csv"),
        "counts": create_staged_path(output_dir, ".csv"),
        "report": create_staged_path(output_dir, ".md"),
    }
    audit = ExtractionAudit(
        event_counts=Counter(),
        grouped_counts=Counter(),
        attribution_counts=Counter(),
        grid_scope_counts=Counter(),
        room_event_counts=Counter(),
        payload_variant_counts=Counter(),
        literal_deliever_counts=Counter(),
    )

    try:
        with staged["events"].open(
            "w", encoding="utf-8", newline=""
        ) as output_file:
            writer = csv.DictWriter(output_file, fieldnames=EVENT_FIELDS)
            writer.writeheader()
            for context in contexts:
                selected_rooms = set(context.room_ids)
                for record_index, record in iter_cleaned_records(
                    context.spec.input_path
                ):
                    if record.get("actionType") != "PLAYER":
                        continue
                    if clean(record.get("roomId")) not in selected_rooms:
                        continue
                    if record.get("action") == "deliever":
                        audit.literal_deliever_counts[
                            context.spec.cohort
                        ] += 1
                    if record.get("action") not in TARGET_ACTION_SET:
                        continue
                    row, payload_variant = build_event_row(
                        context, record, record_index
                    )
                    writer.writerow(row)
                    record_audit_row(audit, row, payload_variant)

        cohort_order = {
            context.spec.cohort: index
            for index, context in enumerate(contexts)
        }
        write_count_rows(
            staged["counts"], audit.grouped_counts, cohort_order
        )
        write_report(staged["report"], contexts, audit)

        commit_staged_outputs(
            staged,
            paths,
            ("events", "counts", "report"),
        )
    finally:
        for staged_path in staged.values():
            if staged_path.exists():
                staged_path.unlink()

    return paths, audit.total_rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths, row_count = run_extraction(
        COHORT_SPECS,
        args.output_dir,
        overwrite=args.overwrite,
    )
    print(f"Wrote {row_count:,} PLAYER action rows: {paths['events']}")
    print(f"Wrote grouped counts: {paths['counts']}")
    print(f"Wrote extraction report: {paths['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
