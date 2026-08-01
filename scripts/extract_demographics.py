#!/usr/bin/env python3
"""Extract one cleaned demographic-survey row per participant.

Usage:
    python3 scripts/extract_demographics.py INPUT_JSON OUTPUT_CSV
    python3 scripts/extract_demographics.py INPUT_JSON OUTPUT_CSV --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

TARGET_SURVEY_ID = "demographics"
PERSONALITY_CONTAINER = "personalityRatings"
PERSONALITY_FIELDS = [
    "personality_reserved",
    "personality_openness",
    "personality_calm",
    "personality_sympathetic",
    "personality_dependable",
    "personality_disorganized",
    "personality_critical",
    "personality_anxious",
    "personality_conventional",
    "personality_extraverted",
]
DEMOGRAPHIC_FIELDS = [
    "race_ethnicity",
    "comm_pref",
    "age_numeric",
    "gender_identity",
    "coop_game_experience",
    "technical_experience",
    "pc_games_freq",
]
STANDARD_RESPONSE_FIELDS = [*PERSONALITY_FIELDS, *DEMOGRAPHIC_FIELDS]
STANDARD_OUTPUT_FIELDS = ["participantId", *STANDARD_RESPONSE_FIELDS]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract demographics from cleaned MUSE JSON into one CSV row "
            "per participant."
        )
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a cleaned JSON export.",
    )
    parser.add_argument(
        "output_path",
        type=Path,
        help="CSV file to create.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output CSV if it already exists.",
    )
    return parser.parse_args(argv)


def load_records(input_path: Path) -> list[dict[str, Any]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    with input_path.open("r", encoding="utf-8") as input_file:
        data = json.load(input_file)

    if isinstance(data, dict) and "Items" in data:
        data = data["Items"]

    if not isinstance(data, list):
        raise ValueError(
            "Expected input JSON to be a top-level array or an object "
            "containing an Items array."
        )

    records: list[dict[str, Any]] = []
    for index, record in enumerate(data):
        if not isinstance(record, dict):
            raise ValueError(f"Expected record {index} to be an object.")
        records.append(record)
    return records


def get_survey_id(record: dict[str, Any]) -> str:
    survey = record.get("survey")
    if isinstance(survey, dict):
        survey_id = survey.get("surveyId")
        if survey_id is not None and str(survey_id).strip():
            return str(survey_id).strip()

    name = record.get("name")
    if name is None:
        return ""
    return str(name).strip()


def is_demographics_record(record: dict[str, Any]) -> bool:
    return get_survey_id(record).casefold() == TARGET_SURVEY_ID


def response_values_equal(left: Any, right: Any) -> bool:
    """Compare JSON-like values without treating booleans as numbers."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            response_values_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            response_values_equal(left_item, right_item)
            for left_item, right_item in zip(left, right)
        )
    return left == right


def get_responses(
    record: dict[str, Any],
    *,
    record_index: int,
) -> dict[str, Any]:
    """Return the response mapping, rejecting malformed or conflicting copies."""
    survey = record.get("survey")
    nested_present = isinstance(survey, dict) and "responses" in survey
    top_present = "response" in record

    nested_responses: Any = survey.get("responses") if nested_present else None
    top_responses: Any = record.get("response") if top_present else None

    if nested_present and not isinstance(nested_responses, dict):
        raise ValueError(
            f"Demographics record {record_index} has a non-object "
            "survey.responses value."
        )
    if top_present and not isinstance(top_responses, dict):
        raise ValueError(
            f"Demographics record {record_index} has a non-object response value."
        )

    if (
        nested_present
        and top_present
        and not response_values_equal(nested_responses, top_responses)
    ):
        raise ValueError(
            f"Demographics record {record_index} has conflicting "
            "survey.responses and response values."
        )
    if nested_present:
        return nested_responses
    if top_present:
        return top_responses

    raise ValueError(f"Demographics record {record_index} has no response object.")


def clean_participant_id(value: Any, record_index: int) -> str:
    if value is None:
        raise ValueError(
            f"Demographics record {record_index} has a blank participantId."
        )

    participant_id = str(value).strip()
    if not participant_id:
        raise ValueError(
            f"Demographics record {record_index} has a blank participantId."
        )
    return participant_id


def numeric_created_at(value: Any, participant_id: str) -> Decimal:
    if value is None or isinstance(value, bool):
        raise ValueError(
            f"Repeated participant {participant_id!r} has an invalid createdAt "
            f"value: {value!r}."
        )

    try:
        timestamp = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        raise ValueError(
            f"Repeated participant {participant_id!r} has an invalid createdAt "
            f"value: {value!r}."
        ) from None

    if not timestamp.is_finite():
        raise ValueError(
            f"Repeated participant {participant_id!r} has an invalid createdAt "
            f"value: {value!r}."
        )
    return timestamp


def select_latest_submissions(
    records: Iterable[dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    submissions: dict[
        str,
        list[tuple[int, dict[str, Any], dict[str, Any]]],
    ] = {}

    for record_index, record in enumerate(records):
        if not is_demographics_record(record):
            continue

        participant_id = clean_participant_id(record.get("participantId"), record_index)
        responses = get_responses(record, record_index=record_index)
        submissions.setdefault(participant_id, []).append(
            (record_index, record, responses)
        )

    selected: list[tuple[str, dict[str, Any]]] = []
    for participant_id, participant_submissions in submissions.items():
        if len(participant_submissions) == 1:
            selected.append((participant_id, participant_submissions[0][2]))
            continue

        timestamped = [
            (
                numeric_created_at(record.get("createdAt"), participant_id),
                record_index,
                responses,
            )
            for record_index, record, responses in participant_submissions
        ]
        latest_timestamp = max(item[0] for item in timestamped)
        latest = [item for item in timestamped if item[0] == latest_timestamp]
        if len(latest) != 1:
            raise ValueError(
                f"Repeated participant {participant_id!r} has multiple "
                f"submissions at the latest createdAt value {latest_timestamp}."
            )
        selected.append((participant_id, latest[0][2]))

    return sorted(selected, key=lambda item: item[0])


def scalar_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value)


def list_text(value: list[Any], source_path: str) -> str:
    normalized: list[str] = []
    for item in value:
        if isinstance(item, (dict, list)):
            raise ValueError(
                f"Demographic response {source_path!r} contains a "
                "non-scalar list item."
            )
        normalized.append(scalar_text(item))
    return ";".join(sorted(normalized))


def flatten_responses(
    responses: dict[str, Any],
    column_sources: dict[str, str] | None = None,
) -> dict[str, str]:
    flattened: dict[str, str] = {}
    source_by_column: dict[str, str] = {}

    def store(column: str, value: Any, source_path: str) -> None:
        if not column.strip():
            raise ValueError(
                f"Demographic response {source_path!r} produces a blank column."
            )
        if column == "participantId":
            raise ValueError(
                "Demographic responses cannot define the reserved "
                "participantId column."
            )
        if column in source_by_column:
            previous_source = source_by_column[column]
            raise ValueError(
                f"Demographic responses {previous_source!r} and "
                f"{source_path!r} both flatten to column {column!r}."
            )
        if column_sources is not None:
            previous_source = column_sources.get(column)
            if previous_source is not None and previous_source != source_path:
                raise ValueError(
                    f"Demographic responses {previous_source!r} and "
                    f"{source_path!r} both flatten to column {column!r} "
                    "across participants."
                )
            column_sources[column] = source_path

        source_by_column[column] = source_path
        if isinstance(value, list):
            flattened[column] = list_text(value, source_path)
        else:
            flattened[column] = scalar_text(value)

    def flatten_value(column: str, value: Any, source_path: str) -> None:
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                nested_column = f"{column}__{nested_key}"
                nested_source = f"{source_path}.{nested_key}"
                flatten_value(nested_column, nested_value, nested_source)
            return
        store(column, value, source_path)

    for response_key, response_value in responses.items():
        if response_key == PERSONALITY_CONTAINER:
            if not isinstance(response_value, dict):
                raise ValueError(
                    f"{PERSONALITY_CONTAINER} must be an object when present."
                )
            for personality_key, personality_value in response_value.items():
                flatten_value(
                    personality_key,
                    personality_value,
                    f"{PERSONALITY_CONTAINER}.{personality_key}",
                )
            continue

        flatten_value(response_key, response_value, response_key)

    return flattened


def extract_demographic_rows(
    records: Iterable[dict[str, Any]],
) -> tuple[list[str], list[dict[str, str]]]:
    flattened_by_participant: list[tuple[str, dict[str, str]]] = []
    extra_fields: set[str] = set()
    column_sources: dict[str, str] = {}

    for participant_id, responses in select_latest_submissions(records):
        flattened = flatten_responses(
            responses,
            column_sources=column_sources,
        )
        flattened_by_participant.append((participant_id, flattened))
        extra_fields.update(
            field for field in flattened if field not in STANDARD_RESPONSE_FIELDS
        )

    fieldnames = [*STANDARD_OUTPUT_FIELDS, *sorted(extra_fields)]
    rows: list[dict[str, str]] = []
    for participant_id, flattened in flattened_by_participant:
        row = {field: "" for field in fieldnames}
        row["participantId"] = participant_id
        row.update(flattened)
        rows.append(row)

    return fieldnames, rows


def ensure_output_can_be_written(output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Re-run with --overwrite to replace it."
        )


def write_csv(
    output_path: Path,
    fieldnames: list[str],
    rows: Iterable[dict[str, str]],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def extract_file(
    input_path: Path,
    output_path: Path,
    overwrite: bool = False,
) -> tuple[Path, int]:
    records = load_records(input_path)
    fieldnames, rows = extract_demographic_rows(records)

    ensure_output_can_be_written(output_path, overwrite=overwrite)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output_path, fieldnames, rows)

    return output_path, len(rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path, row_count = extract_file(
        input_path=args.input_path,
        output_path=args.output_path,
        overwrite=args.overwrite,
    )
    print(f"Wrote {row_count} demographic participant row(s): {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
