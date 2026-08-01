"""Extract player move records from cleaned MUSE JSON exports into CSV.

Usage:
    python3 scripts/extract_player_move_csv.py INPUT_JSON OUTPUT_DIR
    python3 scripts/extract_player_move_csv.py INPUT_JSON OUTPUT_DIR --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

PLAYER_MOVEMENTS_FILENAME = "player_movements.csv"

PLAYER_MOVEMENT_FIELDS = [
    "participantId",
    "studyId",
    "roomId",
    "index",
    "time",
    "sessionId",
    "presetId",
    "gridId",
    "gridName",
    "facing",
    "fromX",
    "fromY",
    "toX",
    "toY",
    "cellX",
    "cellY",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract player move records from cleaned MUSE JSON into CSV."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a cleaned normal JSON export containing MUSE records.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory where player_movements.csv should be written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite player_movements.csv if it already exists.",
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


def split_coordinate(value: Any) -> tuple[Any, Any]:
    if not isinstance(value, list) or len(value) < 2:
        return "", ""
    return blank_if_none(value[0]), blank_if_none(value[1])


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


def build_participant_lookup(
    records: Iterable[dict[str, Any]],
) -> dict[tuple[str, str], str]:
    lookup = {}
    for record in records:
        if record.get("action") != "player_join":
            continue

        data = as_mapping(record.get("data"))
        url_params = as_mapping(data.get("urlParams"))
        room_id = record.get("roomId")
        session_id = data.get("sessionId")
        participant_id = url_params.get("participantId")

        if room_id is None or session_id is None or participant_id is None:
            continue

        lookup.setdefault((str(room_id), str(session_id)), str(participant_id))
    return lookup


def extract_movement_rows(
    records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    records = list(records)
    participant_lookup = build_participant_lookup(records)
    rows = []

    for record in records:
        if record.get("actionType") != "PLAYER" or record.get("action") != "move":
            continue

        data = as_mapping(record.get("data"))
        player = as_mapping(record.get("player"))
        gamegrid = as_mapping(player.get("gamegrid"))

        room_id = blank_if_none(record.get("roomId"))
        session_id = blank_if_none(player.get("sessionId"))
        from_x, from_y = split_coordinate(data.get("from"))
        to_x, to_y = split_coordinate(data.get("to"))
        cell_x, cell_y = split_coordinate(player.get("cellPosition"))

        rows.append(
            {
                "participantId": participant_lookup.get(
                    (str(room_id), str(session_id)),
                    "",
                ),
                "studyId": blank_if_none(record.get("studyId")),
                "roomId": room_id,
                "index": blank_if_none(record.get("index")),
                "time": blank_if_none(record.get("time")),
                "sessionId": session_id,
                "presetId": blank_if_none(player.get("presetId")),
                "gridId": blank_if_none(gamegrid.get("id")),
                "gridName": blank_if_none(gamegrid.get("name")),
                "facing": blank_if_none(player.get("facing")),
                "fromX": from_x,
                "fromY": from_y,
                "toX": to_x,
                "toY": to_y,
                "cellX": cell_x,
                "cellY": cell_y,
            }
        )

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
    movement_rows = extract_movement_rows(records)

    output_path = output_dir / PLAYER_MOVEMENTS_FILENAME
    ensure_output_can_be_written(output_path, overwrite=overwrite)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_path, PLAYER_MOVEMENT_FIELDS, movement_rows)

    return output_path, len(movement_rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path, movement_count = extract_file(
        input_path=args.input_path,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )

    print(f"Wrote {movement_count} player move row(s): {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
