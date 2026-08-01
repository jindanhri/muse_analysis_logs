"""Extract player_join records from MUSE JSON exports into CSV files.

Usage:
    python3 scripts/extract_player_join_csvs.py INPUT_JSON OUTPUT_DIR
    python3 scripts/extract_player_join_csvs.py INPUT_JSON OUTPUT_DIR --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

PARTICIPANTS_INFO_FILENAME = "participants_info.csv"
ROOM_PARTICIPANTS_FILENAME = "room_participants.csv"

PARTICIPANTS_INFO_FIELDS = [
    "participantId",
    "studyId",
    "sessionId_url",
    "sessionId_non_url",
    "settingId",
    "roomId",
    "time",
]

ROOM_PARTICIPANT_FIELDS = [
    "roomId",
    "player1id",
    "player2id",
    "player3id",
    "player4id",
    "extraPlayerIds",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract player_join participant and room CSVs from MUSE JSON."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a normal JSON export containing MUSE records.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory where participants_info.csv and room_participants.csv go.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output CSV files if they already exist.",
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


def extract_participant_rows(
    records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        if record.get("action") != "player_join":
            continue

        data = as_mapping(record.get("data"))
        url_params = as_mapping(data.get("urlParams"))
        rows.append(
            {
                "participantId": blank_if_none(url_params.get("participantId")),
                "studyId": blank_if_none(
                    url_params.get("studyId") or record.get("studyId")
                ),
                "sessionId_url": blank_if_none(url_params.get("sessionId")),
                "sessionId_non_url": blank_if_none(data.get("sessionId")),
                "settingId": blank_if_none(url_params.get("settingId")),
                "roomId": blank_if_none(record.get("roomId")),
                "time": blank_if_none(record.get("time")),
            }
        )
    return rows


def sort_time_value(value: Any) -> tuple[int, float | str]:
    if isinstance(value, (int, float)):
        return (0, float(value))

    if isinstance(value, str) and value.strip():
        try:
            return (0, float(value))
        except ValueError:
            return (1, value)

    return (2, "")


def build_room_rows(
    participant_rows: Iterable[dict[str, Any]],
) -> list[dict[str, str]]:
    room_events: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for event_index, row in enumerate(participant_rows):
        room_id = str(row.get("roomId") or "")
        participant_id = str(row.get("participantId") or "")
        if not room_id or not participant_id:
            continue
        room_events.setdefault(room_id, []).append((event_index, row))

    room_order = sorted(
        room_events,
        key=lambda room_id: min(
            (sort_time_value(row.get("time")), event_index)
            for event_index, row in room_events[room_id]
        ),
    )

    room_rows = []
    for room_id in room_order:
        ordered_events = sorted(
            room_events[room_id],
            key=lambda event: (sort_time_value(event[1].get("time")), event[0]),
        )
        player_ids = []
        seen_player_ids = set()
        for _, row in ordered_events:
            participant_id = str(row.get("participantId") or "")
            if participant_id in seen_player_ids:
                continue
            seen_player_ids.add(participant_id)
            player_ids.append(participant_id)

        first_four = player_ids[:4]
        room_rows.append(
            {
                "roomId": room_id,
                "player1id": first_four[0] if len(first_four) > 0 else "",
                "player2id": first_four[1] if len(first_four) > 1 else "",
                "player3id": first_four[2] if len(first_four) > 2 else "",
                "player4id": first_four[3] if len(first_four) > 3 else "",
                "extraPlayerIds": ";".join(player_ids[4:]),
            }
        )
    return room_rows


def ensure_outputs_can_be_written(output_paths: Iterable[Path], overwrite: bool) -> None:
    if overwrite:
        return

    existing_paths = [path for path in output_paths if path.exists()]
    if existing_paths:
        existing_list = ", ".join(str(path) for path in existing_paths)
        raise FileExistsError(
            f"Output already exists: {existing_list}. "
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


def extract_files(
    input_path: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> tuple[Path, Path, int, int]:
    records = load_records(input_path)
    participant_rows = extract_participant_rows(records)
    room_rows = build_room_rows(participant_rows)

    participants_info_path = output_dir / PARTICIPANTS_INFO_FILENAME
    room_participants_path = output_dir / ROOM_PARTICIPANTS_FILENAME
    ensure_outputs_can_be_written(
        [participants_info_path, room_participants_path],
        overwrite=overwrite,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(participants_info_path, PARTICIPANTS_INFO_FIELDS, participant_rows)
    write_csv(room_participants_path, ROOM_PARTICIPANT_FIELDS, room_rows)

    return (
        participants_info_path,
        room_participants_path,
        len(participant_rows),
        len(room_rows),
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    participants_info_path, room_participants_path, participant_count, room_count = (
        extract_files(
            input_path=args.input_path,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
        )
    )

    print(f"Wrote {participant_count} player_join row(s): {participants_info_path}")
    print(f"Wrote {room_count} room row(s): {room_participants_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
