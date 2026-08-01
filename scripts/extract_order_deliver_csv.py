"""Extract order_deliver actions from cleaned MUSE JSON into one-row-per-order CSV.

Usage:
    python3 scripts/extract_order_deliver_csv.py INPUT_JSON
    python3 scripts/extract_order_deliver_csv.py INPUT_JSON OUTPUT_CSV
    python3 scripts/extract_order_deliver_csv.py INPUT_JSON OUTPUT_CSV --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable


DEFAULT_OUTPUT_FILENAME = "order_deliver.csv"
ORDER_DELIVER_FIELDS = [
    "roomId",
    "point",
    "recipeId",
    "orderId",
    "success",
    "playerInfo",
    "timestamp",
    "grid",
]
GRID_NAME_PATTERN = re.compile(r"^grid_task_(\d+)$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract order_deliver actions from cleaned MUSE JSON into a CSV "
            "with one delivery per row."
        )
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to the cleaned JSON file to extract.",
    )
    parser.add_argument(
        "output_path",
        type=Path,
        nargs="?",
        help=(
            "CSV file to create (default: order_deliver.csv beside the input file)."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output CSV if it already exists.",
    )
    return parser.parse_args(argv)


def as_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def first_present(mapping: dict[str, Any], *keys: str) -> Any:
    """Return the first present key, retaining explicit null values."""
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def csv_value(value: Any) -> Any:
    """Convert nested values to compact JSON so they occupy one CSV cell."""
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def grid_number(value: Any) -> Any:
    """Convert grid_task_x (or a grid object containing that name) to x + 1."""
    grid_name = value.get("name") if isinstance(value, dict) else value
    if isinstance(grid_name, str):
        match = GRID_NAME_PATTERN.fullmatch(grid_name)
        if match:
            return int(match.group(1)) + 1
    return csv_value(value)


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


def extract_order_deliver_rows(
    records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        if record.get("action") != "order_deliver":
            continue

        data = as_mapping(record.get("data"))
        rows.append(
            {
                "roomId": csv_value(first_present(record, "roomId", "roomid")),
                "point": csv_value(data.get("point")),
                "recipeId": csv_value(data.get("recipeId")),
                "orderId": csv_value(data.get("orderId")),
                "success": csv_value(data.get("success")),
                "playerInfo": csv_value(
                    first_present(data, "playerInfo", "playerinfo", "player")
                ),
                "timestamp": csv_value(first_present(record, "time", "timestamp")),
                "grid": grid_number(first_present(record, "grid", "gird")),
            }
        )
    return rows


def ensure_output_can_be_written(output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Re-run with --overwrite to replace it."
        )


def write_csv(output_path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=ORDER_DELIVER_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def extract_file(
    input_path: Path,
    output_path: Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, int]:
    if output_path is None:
        output_path = input_path.parent / DEFAULT_OUTPUT_FILENAME

    records = load_records(input_path)
    rows = extract_order_deliver_rows(records)

    ensure_output_can_be_written(output_path, overwrite=overwrite)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output_path, rows)

    return output_path, len(rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path, row_count = extract_file(
        input_path=args.input_path,
        output_path=args.output_path,
        overwrite=args.overwrite,
    )
    print(f"Wrote {row_count} order_deliver row(s): {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
