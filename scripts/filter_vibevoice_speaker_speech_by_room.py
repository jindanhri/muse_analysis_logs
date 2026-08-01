#!/usr/bin/env python3
"""Keep only VibeVoice speech rows with a non-empty speaker ID, by room."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

try:
    from scripts.split_vibevoice_transcripts_by_room import (
        RoomExportError,
        commit_room_csvs,
        segment_sort_key,
    )
except ModuleNotFoundError:  # Direct ``python scripts/...`` execution.
    from split_vibevoice_transcripts_by_room import (  # type: ignore[no-redef]
        RoomExportError,
        commit_room_csvs,
        segment_sort_key,
    )


ROOM_FILENAME_PATTERN = re.compile(
    r"^(?P<room_name>session_(?P<study_date>\d{8})-.+)\.csv$"
)
REQUIRED_FIELDS = {
    "room_name",
    "speaker_id",
    "segment_kind",
    "absolute_start_ns",
    "absolute_end_ns",
    "media_relative_path",
    "segment_index",
}


class SpeakerSpeechFilterError(RoomExportError):
    """Invalid input or an unsafe room-filtering condition."""


@dataclass(frozen=True)
class SpeakerSpeechFilterSummary:
    room_count: int
    input_segment_count: int
    retained_segment_count: int
    removed_segment_count: int
    removed_missing_speaker_count: int
    removed_acoustic_event_with_speaker_count: int
    header_only_room_count: int
    output_dir: Path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_room_dir",
        type=Path,
        help="Directory containing task-filtered room CSVs",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Managed directory for speech-only room CSVs",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace existing expected room CSVs",
    )
    return parser.parse_args(argv)


def read_room_csv(
    path: Path,
    expected_fields: list[str] | None,
) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.DictReader(input_file)
            fields = list(reader.fieldnames or [])
            missing = sorted(REQUIRED_FIELDS.difference(fields))
            if missing:
                raise SpeakerSpeechFilterError(
                    f"{path} is missing required columns: {', '.join(missing)}"
                )
            if expected_fields is not None and fields != expected_fields:
                raise SpeakerSpeechFilterError(
                    f"{path} has a different column schema from the other room "
                    "CSVs"
                )
            return fields, list(reader)
    except UnicodeError as exc:
        raise SpeakerSpeechFilterError(
            f"{path} is not valid UTF-8: {exc}"
        ) from exc


def filter_speaker_speech_by_room(
    input_room_dir: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> SpeakerSpeechFilterSummary:
    if not input_room_dir.is_dir():
        raise SpeakerSpeechFilterError(
            f"Input room directory does not exist: {input_room_dir}"
        )
    input_resolved = input_room_dir.resolve()
    output_resolved = output_dir.resolve()
    if output_resolved == input_resolved or output_resolved.is_relative_to(
        input_resolved
    ):
        raise SpeakerSpeechFilterError(
            "Output directory must not be the input room directory or a "
            "directory inside it"
        )

    room_paths = sorted(input_room_dir.glob("*.csv"))
    if not room_paths:
        raise SpeakerSpeechFilterError(
            f"Input room directory contains no CSV files: {input_room_dir}"
        )

    fields: list[str] | None = None
    room_rows: dict[tuple[str, str], list[dict[str, str]]] = {}
    input_count = 0
    retained_count = 0
    removed_missing_speaker = 0
    removed_event_with_speaker = 0
    for path in room_paths:
        match = ROOM_FILENAME_PATTERN.fullmatch(path.name)
        if match is None:
            raise SpeakerSpeechFilterError(
                f"Room CSV name does not match session_YYYYMMDD-*.csv: "
                f"{path.name}"
            )
        study_date = match.group("study_date")
        room_name = match.group("room_name")
        current_fields, rows = read_room_csv(path, fields)
        if fields is None:
            fields = current_fields
        kept_rows: list[dict[str, str]] = []
        for source_row, row in enumerate(rows, start=2):
            if row.get("room_name", "").strip() != room_name:
                raise SpeakerSpeechFilterError(
                    f"{path} row {source_row} room_name disagrees with its "
                    "filename"
                )
            input_count += 1
            speaker_present = bool(row.get("speaker_id", "").strip())
            is_speech = row.get("segment_kind", "").strip() == "speech"
            if speaker_present and is_speech:
                kept_rows.append(row)
                retained_count += 1
            elif not speaker_present:
                removed_missing_speaker += 1
            else:
                removed_event_with_speaker += 1
        kept_rows.sort(key=segment_sort_key)
        room_rows[(study_date, room_name)] = kept_rows

    assert fields is not None
    commit_room_csvs(output_dir, fields, room_rows, overwrite)
    return SpeakerSpeechFilterSummary(
        room_count=len(room_rows),
        input_segment_count=input_count,
        retained_segment_count=retained_count,
        removed_segment_count=input_count - retained_count,
        removed_missing_speaker_count=removed_missing_speaker,
        removed_acoustic_event_with_speaker_count=(
            removed_event_with_speaker
        ),
        header_only_room_count=sum(not rows for rows in room_rows.values()),
        output_dir=output_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = filter_speaker_speech_by_room(
            args.input_room_dir,
            args.output_dir,
            overwrite=args.overwrite,
        )
    except (OSError, SpeakerSpeechFilterError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        "Speaker-speech room export summary: "
        f"rooms={summary.room_count}, "
        f"input_segments={summary.input_segment_count}, "
        f"retained_segments={summary.retained_segment_count}, "
        f"removed_segments={summary.removed_segment_count}, "
        f"removed_missing_speaker={summary.removed_missing_speaker_count}, "
        "removed_acoustic_event_with_speaker="
        f"{summary.removed_acoustic_event_with_speaker_count}, "
        f"header_only_rooms={summary.header_only_room_count}"
    )
    print(summary.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
