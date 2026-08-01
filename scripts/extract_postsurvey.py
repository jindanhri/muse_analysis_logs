#!/usr/bin/env python3
"""
Extract survey responses where surveyId == postsurvey from a cleaned MUSE JSON export.

Example:
    python scripts/extract_postsurvey.py \
        datafiles/demotest0710pilotmain_cleanup.json \
        postsurvey_items.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract postsurvey responses and list participant IDs plus survey items."
    )
    parser.add_argument(
        "input_json",
        type=Path,
        help="Path to the cleaned JSON file",
    )
    parser.add_argument(
        "output_csv",
        type=Path,
        nargs="?",
        default=None,
        help="Optional output CSV path. If omitted, results are printed to stdout.",
    )
    parser.add_argument(
        "--survey-id",
        default="postsurvey",
        help="Survey ID to filter on (default: postsurvey)",
    )
    return parser.parse_args()


def load_records(input_path: Path) -> list[dict[str, Any]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with input_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if isinstance(data, dict) and isinstance(data.get("Items"), list):
        data = data["Items"]

    if not isinstance(data, list):
        raise ValueError("Expected a top-level list of records or an object with an Items list.")

    records: list[dict[str, Any]] = []
    for item in data:
        if isinstance(item, dict):
            records.append(item)
    return records


def get_survey_id(record: dict[str, Any]) -> str:
    survey = record.get("survey")
    if isinstance(survey, dict):
        survey_id = survey.get("surveyId")
        if survey_id:
            return str(survey_id)

    name = record.get("name")
    if name:
        return str(name)

    return ""


def get_responses(record: dict[str, Any]) -> dict[str, Any]:
    survey = record.get("survey")
    if isinstance(survey, dict):
        responses = survey.get("responses")
        if isinstance(responses, dict):
            return responses

    response = record.get("response")
    if isinstance(response, dict):
        return response

    return {}


def flatten_value(value: Any) -> str:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return "" if value is None else str(value)
    return json.dumps(value, ensure_ascii=False)


def extract_rows(records: list[dict[str, Any]], target_survey_id: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    for record in records:
        participant_id = str(record.get("participantId", ""))
        if not participant_id:
            continue

        survey_id = get_survey_id(record)
        if str(survey_id).lower() != target_survey_id.lower():
            continue

        responses = get_responses(record)
        for item_name, item_value in responses.items():
            rows.append(
                {
                    "participantId": participant_id,
                    "surveyId": survey_id,
                    "item": str(item_name),
                    "value": flatten_value(item_value),
                }
            )

    return rows


def write_csv(output_path: Path, rows: list[dict[str, str]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["participantId", "surveyId", "item", "value"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    records = load_records(args.input_json)
    rows = extract_rows(records, args.survey_id)

    if args.output_csv is not None:
        write_csv(args.output_csv, rows)
        print(f"Wrote {len(rows)} row(s) to {args.output_csv}")
    else:
        for row in rows:
            print(f"{row['participantId']}\t{row['item']}\t{row['value']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())