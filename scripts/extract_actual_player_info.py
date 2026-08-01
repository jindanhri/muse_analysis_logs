"""Extract actual room players at grid_task_5 start from cleaned MUSE JSON.

Usage:
    python3 scripts/extract_actual_player_info.py INPUT_JSON OUTPUT_DIR
    python3 scripts/extract_actual_player_info.py INPUT_JSON OUTPUT_DIR --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

ACTUAL_PLAYERS_FILENAME = "actual_players_by_room.csv"
TARGET_TASK_ASSET = "grid_task_5"

ACTUAL_PLAYER_FIELDS = [
    "studyId",
    "roomId",
    "taskStartTime",
    "playerCount",
    "player1ParticipantId",
    "player1SessionId",
    "player2ParticipantId",
    "player2SessionId",
    "player3ParticipantId",
    "player3SessionId",
    "player4ParticipantId",
    "player4SessionId",
    "extraPlayers",
]


@dataclass(frozen=True)
class RoomStart:
    study_id: Any
    room_id: str
    time: Any
    numeric_time: float
    event_order: int


@dataclass(frozen=True)
class PlayerSession:
    participant_id: str
    session_id: str
    join_time: Any
    numeric_join_time: float
    join_order: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract actual room players present when grid_task_5 starts "
            "from cleaned MUSE JSON."
        )
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a cleaned normal JSON export containing MUSE records.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory where actual_players_by_room.csv should be written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite actual_players_by_room.csv if it already exists.",
    )
    return parser.parse_args(argv)


def as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}


def blank_if_none(value: Any) -> Any:
    if value is None:
        return ""
    return value


def numeric_time(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            return float(value)
        except ValueError:
            return None
    return None


def load_records(input_path: Path) -> list[dict[str, Any]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    with input_path.open("r", encoding="utf-8") as input_file:
        data = json.load(input_file)

    if isinstance(data, dict) and isinstance(data.get("Items"), list):
        data = data["Items"]

    if not isinstance(data, list):
        raise ValueError("Expected input JSON to be a top-level array of records.")

    records = []
    for index, record in enumerate(data):
        if not isinstance(record, dict):
            raise ValueError(f"Expected record {index} to be an object.")
        records.append(record)
    return records


def first_task_starts_by_room(records: Iterable[dict[str, Any]]) -> dict[str, RoomStart]:
    starts: dict[str, RoomStart] = {}
    for event_order, record in enumerate(records):
        if record.get("action") != "task_start":
            continue

        data = as_mapping(record.get("data"))
        if data.get("asset") != TARGET_TASK_ASSET:
            continue

        room_id = record.get("roomId")
        start_numeric_time = numeric_time(record.get("time"))
        if room_id is None or start_numeric_time is None:
            continue

        room_id = str(room_id)
        start = RoomStart(
            study_id=record.get("studyId"),
            room_id=room_id,
            time=record.get("time"),
            numeric_time=start_numeric_time,
            event_order=event_order,
        )
        current = starts.get(room_id)
        if current is None or (start.numeric_time, start.event_order) < (
            current.numeric_time,
            current.event_order,
        ):
            starts[room_id] = start
    return starts


def room_lobby_events(
    records: Iterable[dict[str, Any]],
) -> dict[str, list[tuple[float, int, dict[str, Any]]]]:
    events: dict[str, list[tuple[float, int, dict[str, Any]]]] = {}
    for event_order, record in enumerate(records):
        if record.get("action") not in {"player_join", "player_leave"}:
            continue

        room_id = record.get("roomId")
        event_numeric_time = numeric_time(record.get("time"))
        if room_id is None or event_numeric_time is None:
            continue

        events.setdefault(str(room_id), []).append(
            (event_numeric_time, event_order, record)
        )
    return events


def active_sessions_at_start(
    start: RoomStart,
    events: Iterable[tuple[float, int, dict[str, Any]]],
) -> list[PlayerSession]:
    active_by_session: dict[str, PlayerSession] = {}
    for event_numeric_time, event_order, record in sorted(events):
        action = record.get("action")
        data = as_mapping(record.get("data"))
        session_id = data.get("sessionId")
        if session_id is None:
            continue

        session_id = str(session_id)
        if action == "player_join":
            if event_numeric_time > start.numeric_time:
                continue

            url_params = as_mapping(data.get("urlParams"))
            active_by_session[session_id] = PlayerSession(
                participant_id=str(url_params.get("participantId") or ""),
                session_id=session_id,
                join_time=record.get("time"),
                numeric_join_time=event_numeric_time,
                join_order=event_order,
            )
        elif action == "player_leave" and event_numeric_time < start.numeric_time:
            active_by_session.pop(session_id, None)

    latest_by_participant: dict[str, PlayerSession] = {}
    for player in active_by_session.values():
        participant_key = player.participant_id or f"session:{player.session_id}"
        current = latest_by_participant.get(participant_key)
        if current is None or (player.numeric_join_time, player.join_order) > (
            current.numeric_join_time,
            current.join_order,
        ):
            latest_by_participant[participant_key] = player

    return sorted(
        latest_by_participant.values(),
        key=lambda player: (player.numeric_join_time, player.join_order),
    )


def extra_player_value(player: PlayerSession) -> str:
    return f"{player.participant_id}:{player.session_id}"


def room_row(start: RoomStart, players: list[PlayerSession]) -> dict[str, Any]:
    row = {
        "studyId": blank_if_none(start.study_id),
        "roomId": start.room_id,
        "taskStartTime": blank_if_none(start.time),
        "playerCount": len(players),
        "extraPlayers": ";".join(extra_player_value(player) for player in players[4:]),
    }

    for slot in range(4):
        player_number = slot + 1
        if slot < len(players):
            player = players[slot]
            row[f"player{player_number}ParticipantId"] = player.participant_id
            row[f"player{player_number}SessionId"] = player.session_id
        else:
            row[f"player{player_number}ParticipantId"] = ""
            row[f"player{player_number}SessionId"] = ""

    return row


def extract_actual_player_rows(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    records = list(records)
    starts_by_room = first_task_starts_by_room(records)
    events_by_room = room_lobby_events(records)
    rows = []

    for start in sorted(
        starts_by_room.values(),
        key=lambda item: (item.numeric_time, item.event_order, item.room_id),
    ):
        players = active_sessions_at_start(
            start=start,
            events=events_by_room.get(start.room_id, []),
        )
        rows.append(room_row(start, players))
    return rows


def ensure_output_can_be_written(output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Re-run with --overwrite to replace it."
        )


def write_csv(
    output_path: Path,
    fieldnames: list[str],
    rows: Iterable[dict[str, Any]],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def extract_file(
    input_path: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> tuple[Path, int]:
    records = load_records(input_path)
    rows = extract_actual_player_rows(records)

    output_path = output_dir / ACTUAL_PLAYERS_FILENAME
    ensure_output_can_be_written(output_path, overwrite=overwrite)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_path, ACTUAL_PLAYER_FIELDS, rows)

    return output_path, len(rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path, room_count = extract_file(
        input_path=args.input_path,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )

    print(f"Wrote {room_count} actual room player row(s): {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
