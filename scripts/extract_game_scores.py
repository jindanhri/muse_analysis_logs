"""Extract task_end game scores from cleaned MUSE JSON exports into CSV.

Usage:
    python3 scripts/extract_game_scores.py INPUT_JSON OUTPUT_DIR
    python3 scripts/extract_game_scores.py INPUT_JSON OUTPUT_DIR --individual
    python3 scripts/extract_game_scores.py INPUT_JSON OUTPUT_DIR --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

GAME_SCORES_FILENAME = "game_scores.csv"
GAME_SCORE_FIELDS = ["roomId", "grid", "timestamp", "duration", "score"]
INDIVIDUAL_GAME_SCORE_FIELDS = [
    "roomId",
    "participantId",
    "grid",
    "timestamp",
    "duration",
    "score",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract task_end game scores from cleaned MUSE JSON into CSV."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a cleaned normal JSON export containing MUSE records.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory where game_scores.csv should be written.",
    )
    parser.add_argument(
        "--individual",
        action="store_true",
        help=(
            "Treat scores as individual and include the room's participantId. "
            "Each scoring room must have exactly one participant."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite game_scores.csv if it already exists.",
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


def build_room_participant_lookup(
    records: Iterable[dict[str, Any]],
) -> dict[str, list[str]]:
    lookup: dict[str, list[str]] = {}
    for record in records:
        if record.get("action") != "player_join":
            continue

        data = as_mapping(record.get("data"))
        url_params = as_mapping(data.get("urlParams"))
        room_id = record.get("roomId")
        participant_id = url_params.get("participantId")
        if room_id is None or participant_id is None:
            continue

        room_key = str(room_id)
        participant_key = str(participant_id)
        participant_ids = lookup.setdefault(room_key, [])
        if participant_key not in participant_ids:
            participant_ids.append(participant_key)
    return lookup


def get_individual_participant_id(
    room_id: Any,
    participant_lookup: dict[str, list[str]],
) -> str:
    room_key = str(room_id or "")
    participant_ids = participant_lookup.get(room_key, [])
    if len(participant_ids) != 1:
        raise ValueError(
            "Individual score mode requires exactly one participant for room "
            f"{room_key or '<missing>'}; found {len(participant_ids)}."
        )
    return participant_ids[0]


def extract_score_rows(
    records: Iterable[dict[str, Any]],
    individual: bool = False,
) -> list[dict[str, Any]]:
    records = list(records)
    participant_lookup = (
        build_room_participant_lookup(records) if individual else {}
    )
    rows = []
    for record in records:
        if record.get("action") != "task_end":
            continue

        data = as_mapping(record.get("data"))
        row = {
            "roomId": blank_if_none(record.get("roomId")),
            "grid": blank_if_none(data.get("grid")),
            "timestamp": blank_if_none(record.get("time")),
            "duration": blank_if_none(data.get("duration")),
            "score": blank_if_none(data.get("score")),
        }
        if individual:
            row["participantId"] = get_individual_participant_id(
                record.get("roomId"),
                participant_lookup,
            )
        rows.append(row)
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
    individual: bool = False,
    overwrite: bool = False,
) -> tuple[Path, int]:
    records = load_records(input_path)
    score_rows = extract_score_rows(records, individual=individual)

    output_path = output_dir / GAME_SCORES_FILENAME
    ensure_output_can_be_written(output_path, overwrite=overwrite)

    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = INDIVIDUAL_GAME_SCORE_FIELDS if individual else GAME_SCORE_FIELDS
    write_csv(output_path, fieldnames, score_rows)

    return output_path, len(score_rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path, score_count = extract_file(
        input_path=args.input_path,
        output_dir=args.output_dir,
        individual=args.individual,
        overwrite=args.overwrite,
    )

    print(f"Wrote {score_count} task_end score row(s): {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
