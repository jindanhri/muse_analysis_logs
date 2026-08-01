"""Extract task_start and task_end events from cleaned MUSE JSON into CSV.

Usage:
    python3 scripts/extract_task_events.py INPUT_JSON OUTPUT_DIR
    python3 scripts/extract_task_events.py INPUT_JSON OUTPUT_DIR --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

TASK_EVENTS_FILENAME = "task_events.csv"
TASK_EVENT_FIELDS = ["roomId", "timestamp", "grid", "action"]
TASK_ACTIONS = {"task_start", "task_end"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract task_start and task_end events from cleaned MUSE JSON."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a cleaned normal JSON export containing MUSE records.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory where task_events.csv should be written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite task_events.csv if it already exists.",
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


def extract_task_event_rows(
    records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        action = record.get("action")
        if action not in TASK_ACTIONS:
            continue

        data = as_mapping(record.get("data"))
        rows.append(
            {
                "roomId": blank_if_none(record.get("roomId")),
                "timestamp": blank_if_none(record.get("time")),
                "grid": blank_if_none(data.get("grid")),
                "action": action,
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
    rows: Iterable[dict[str, Any]],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=TASK_EVENT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def extract_file(
    input_path: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> tuple[Path, int]:
    records = load_records(input_path)
    event_rows = extract_task_event_rows(records)

    output_path = output_dir / TASK_EVENTS_FILENAME
    ensure_output_can_be_written(output_path, overwrite=overwrite)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_path, event_rows)

    return output_path, len(event_rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path, event_count = extract_file(
        input_path=args.input_path,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )

    print(f"Wrote {event_count} task event row(s): {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
