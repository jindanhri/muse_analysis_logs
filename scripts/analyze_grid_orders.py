#!/usr/bin/env python3
"""Summarize each room's chronological grid order from game_scores.csv.

Grid order 1 is 6,9,5,8,4 and grid order 2 is 6,9,4,8,5. Any room
that does not exactly match either complete sequence is labeled incomplete.

Usage:
    python3 scripts/analyze_grid_orders.py
    python3 scripts/analyze_grid_orders.py INPUT_CSV
    python3 scripts/analyze_grid_orders.py INPUT_CSV OUTPUT_CSV
    python3 scripts/analyze_grid_orders.py INPUT_CSV OUTPUT_CSV --overwrite
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, NamedTuple

GRID_ORDER_1 = ("6", "9", "5", "8", "4")
GRID_ORDER_2 = ("6", "9", "4", "8", "5")
GRID_ORDER_1_LABEL = "grid order 1"
GRID_ORDER_2_LABEL = "grid order 2"
INCOMPLETE_ORDER_LABEL = "incomplete order"

REQUIRED_FIELDS = ["roomId", "grid", "timestamp"]
SUMMARY_FIELDS = ["roomId", "gridCount", "gridSequence", "gridOrder"]
SUMMARY_FILENAME = "grid_order_summary.csv"
DEFAULT_INPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "datafiles"
    / "participant_exports0717final"
    / "game_scores.csv"
)


class GridEvent(NamedTuple):
    """One completed grid, with source order for deterministic timestamp ties."""

    timestamp: int
    row_order: int
    grid: str


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize the chronological grid sequence for every room and "
            "classify complete sequences as grid order 1 or grid order 2."
        )
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=(
            "Path to game_scores.csv (defaults to "
            "datafiles/participant_exports0717final/game_scores.csv)."
        ),
    )
    parser.add_argument(
        "output_path",
        nargs="?",
        type=Path,
        help=(
            "Destination CSV (defaults to grid_order_summary.csv next to the "
            "input CSV)."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the output CSV if it already exists.",
    )
    return parser.parse_args(argv)


def clean_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def load_score_rows(input_path: Path) -> list[dict[str, str]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Game scores CSV not found: {input_path}")

    with input_path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError(f"Game scores CSV has no header: {input_path}")

        fieldnames = [clean_cell(field) for field in reader.fieldnames]
        if any(not field for field in fieldnames):
            raise ValueError(
                f"Game scores CSV contains a blank header: {input_path}"
            )
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(
                f"Game scores CSV contains duplicate headers: {input_path}"
            )
        missing_fields = [
            field for field in REQUIRED_FIELDS if field not in fieldnames
        ]
        if missing_fields:
            raise ValueError(
                "Game scores CSV is missing required column(s): "
                + ", ".join(missing_fields)
            )

        reader.fieldnames = fieldnames
        return list(reader)


def parse_timestamp(value: object, row_number: int) -> int:
    raw_value = clean_cell(value)
    try:
        return int(raw_value)
    except ValueError as error:
        raise ValueError(
            "Game scores CSV row "
            f"{row_number} has a non-integer timestamp: {raw_value!r}."
        ) from error


def parse_grid(value: object, row_number: int) -> str:
    raw_value = clean_cell(value)
    if not raw_value:
        raise ValueError(f"Game scores CSV row {row_number} has a blank grid.")
    try:
        return str(int(raw_value))
    except ValueError as error:
        raise ValueError(
            "Game scores CSV row "
            f"{row_number} has a non-integer grid: {raw_value!r}."
        ) from error


def classify_grid_order(grid_sequence: Iterable[str]) -> str:
    sequence = tuple(grid_sequence)
    if sequence == GRID_ORDER_1:
        return GRID_ORDER_1_LABEL
    if sequence == GRID_ORDER_2:
        return GRID_ORDER_2_LABEL
    return INCOMPLETE_ORDER_LABEL


def summarize_rooms(
    score_rows: Iterable[dict[str, str]],
) -> list[dict[str, str | int]]:
    events_by_room: dict[str, list[GridEvent]] = defaultdict(list)

    for row_order, row in enumerate(score_rows):
        row_number = row_order + 2
        room_id = clean_cell(row.get("roomId"))
        if not room_id:
            raise ValueError(
                f"Game scores CSV row {row_number} has a blank roomId."
            )

        events_by_room[room_id].append(
            GridEvent(
                timestamp=parse_timestamp(row.get("timestamp"), row_number),
                row_order=row_order,
                grid=parse_grid(row.get("grid"), row_number),
            )
        )

    summaries = []
    for room_id in sorted(events_by_room):
        events = sorted(
            events_by_room[room_id],
            key=lambda event: (event.timestamp, event.row_order),
        )
        grid_sequence = tuple(event.grid for event in events)
        summaries.append(
            {
                "roomId": room_id,
                "gridCount": len(grid_sequence),
                "gridSequence": ",".join(grid_sequence),
                "gridOrder": classify_grid_order(grid_sequence),
            }
        )
    return summaries


def ensure_output_can_be_written(
    input_path: Path,
    output_path: Path,
    overwrite: bool,
) -> None:
    if output_path.resolve() == input_path.resolve():
        raise ValueError("Output path must be different from the input CSV.")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Re-run with --overwrite to replace it."
        )


def write_summary(
    output_path: Path,
    summaries: Iterable[dict[str, str | int]],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)


def analyze_file(
    input_path: Path,
    output_path: Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, list[dict[str, str | int]]]:
    score_rows = load_score_rows(input_path)
    summaries = summarize_rooms(score_rows)
    destination = output_path or input_path.with_name(SUMMARY_FILENAME)

    ensure_output_can_be_written(input_path, destination, overwrite)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_summary(destination, summaries)
    return destination, summaries


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path, summaries = analyze_file(
        input_path=args.input_path,
        output_path=args.output_path,
        overwrite=args.overwrite,
    )

    order_counts = Counter(str(row["gridOrder"]) for row in summaries)
    print(f"Wrote {len(summaries)} room summary row(s): {output_path}")
    print(
        f"{GRID_ORDER_1_LABEL}: {order_counts[GRID_ORDER_1_LABEL]}; "
        f"{GRID_ORDER_2_LABEL}: {order_counts[GRID_ORDER_2_LABEL]}; "
        f"{INCOMPLETE_ORDER_LABEL}: {order_counts[INCOMPLETE_ORDER_LABEL]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
