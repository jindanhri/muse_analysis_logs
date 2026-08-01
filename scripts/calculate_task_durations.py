"""Calculate task durations from a task_events.csv export.

Usage:
    python3 scripts/calculate_task_durations.py INPUT_CSV OUTPUT_DIR
    python3 scripts/calculate_task_durations.py INPUT_CSV OUTPUT_DIR --overwrite
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable

TASK_DURATIONS_FILENAME = "task_durations.csv"
TASK_DURATION_FIELDS = [
    "roomId",
    "grid",
    "taskStartTimestamp",
    "taskEndTimestamp",
    "durationMilliseconds",
    "durationSeconds",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate task durations from task_start and task_end events."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to task_events.csv.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory where task_durations.csv should be written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite task_durations.csv if it already exists.",
    )
    return parser.parse_args(argv)


def load_event_rows(input_path: Path) -> list[dict[str, str]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    with input_path.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        required_fields = {"roomId", "timestamp", "grid", "action"}
        if not required_fields.issubset(reader.fieldnames or []):
            raise ValueError(
                "Expected CSV columns: roomId, timestamp, grid, action."
            )
        return list(reader)


def parse_timestamp(value: str, row_number: int) -> int:
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(
            f"Expected an integer timestamp in CSV row {row_number}."
        ) from error


def calculate_duration_rows(
    event_rows: Iterable[dict[str, str]],
) -> list[dict[str, str | int]]:
    starts: dict[tuple[str, str], deque[int]] = defaultdict(deque)
    duration_rows = []

    for row_number, row in enumerate(event_rows, start=2):
        action = row.get("action", "")
        if action not in {"task_start", "task_end"}:
            continue

        room_id = row.get("roomId", "")
        grid = row.get("grid", "")
        key = (room_id, grid)
        timestamp = parse_timestamp(row.get("timestamp", ""), row_number)

        if action == "task_start":
            starts[key].append(timestamp)
            continue

        if not starts[key]:
            raise ValueError(
                f"Found task_end without task_start for room {room_id}, grid {grid}."
            )

        start_timestamp = starts[key].popleft()
        duration_milliseconds = timestamp - start_timestamp
        if duration_milliseconds < 0:
            raise ValueError(
                f"task_end precedes task_start for room {room_id}, grid {grid}."
            )

        duration_rows.append(
            {
                "roomId": room_id,
                "grid": grid,
                "taskStartTimestamp": start_timestamp,
                "taskEndTimestamp": timestamp,
                "durationMilliseconds": duration_milliseconds,
                "durationSeconds": f"{duration_milliseconds / 1000:.3f}",
            }
        )

    unmatched_starts = [
        (room_id, grid)
        for (room_id, grid), timestamps in starts.items()
        if timestamps
    ]
    if unmatched_starts:
        room_id, grid = unmatched_starts[0]
        raise ValueError(
            f"Found task_start without task_end for room {room_id}, grid {grid}."
        )

    return duration_rows


def ensure_output_can_be_written(output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Re-run with --overwrite to replace it."
        )


def write_csv(
    output_path: Path,
    rows: Iterable[dict[str, str | int]],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=TASK_DURATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def calculate_file(
    input_path: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> tuple[Path, int]:
    event_rows = load_event_rows(input_path)
    duration_rows = calculate_duration_rows(event_rows)

    output_path = output_dir / TASK_DURATIONS_FILENAME
    ensure_output_can_be_written(output_path, overwrite=overwrite)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_path, duration_rows)

    return output_path, len(duration_rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path, duration_count = calculate_file(
        input_path=args.input_path,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )

    print(f"Wrote {duration_count} task duration row(s): {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
