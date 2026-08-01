#!/usr/bin/env python3
"""Keep the reviewed main speaker and remove Chinese transcript rows by room."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

try:
    from scripts.filter_vibevoice_speaker_speech_by_room import (
        ROOM_FILENAME_PATTERN,
        SpeakerSpeechFilterError,
        read_room_csv,
    )
    from scripts.split_vibevoice_transcripts_by_room import (
        commit_room_csvs,
        segment_sort_key,
    )
except ModuleNotFoundError:  # Direct ``python scripts/...`` execution.
    from filter_vibevoice_speaker_speech_by_room import (  # type: ignore[no-redef]
        ROOM_FILENAME_PATTERN,
        SpeakerSpeechFilterError,
        read_room_csv,
    )
    from split_vibevoice_transcripts_by_room import (  # type: ignore[no-redef]
        commit_room_csvs,
        segment_sort_key,
    )


OVERRIDE_FIELDS = {
    "study_date",
    "study_room_id",
    "recording_session_id",
    "main_speaker_id",
}
ROW_ID_FIELDS = {
    "study_date",
    "study_room_id",
    "recording_session_id",
    "speaker_id",
    "text",
}


class MainSpeakerFilterError(SpeakerSpeechFilterError):
    """Invalid main-speaker decisions or source room data."""


@dataclass(frozen=True)
class MainSpeakerFilterSummary:
    room_count: int
    input_segment_count: int
    retained_segment_count: int
    removed_segment_count: int
    removed_non_main_speaker_count: int
    removed_chinese_text_count: int
    multi_speaker_recording_count: int
    header_only_room_count: int
    output_dir: Path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_room_dir",
        type=Path,
        help="Room CSVs containing task-filtered speech with speaker IDs",
    )
    parser.add_argument(
        "main_speaker_overrides_csv",
        type=Path,
        help="Manual main-speaker decisions for every multi-speaker recording",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Managed directory for cleaned main-speaker room CSVs",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace existing expected room CSVs",
    )
    return parser.parse_args(argv)


def contains_han_characters(text: str) -> bool:
    """Return whether text contains a CJK unified/compatibility ideograph."""
    for character in text:
        codepoint = ord(character)
        if (
            0x3400 <= codepoint <= 0x4DBF
            or 0x4E00 <= codepoint <= 0x9FFF
            or 0xF900 <= codepoint <= 0xFAFF
            or 0x20000 <= codepoint <= 0x2FA1F
        ):
            return True
    return False


def read_main_speaker_overrides(
    path: Path,
) -> dict[tuple[str, str, str], str]:
    if not path.is_file():
        raise MainSpeakerFilterError(
            f"Main-speaker override CSV does not exist: {path}"
        )
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.DictReader(input_file)
            fields = set(reader.fieldnames or [])
            missing = sorted(OVERRIDE_FIELDS.difference(fields))
            if missing:
                raise MainSpeakerFilterError(
                    f"{path} is missing required columns: {', '.join(missing)}"
                )
            overrides: dict[tuple[str, str, str], str] = {}
            for source_row, row in enumerate(reader, start=2):
                key = (
                    row.get("study_date", "").strip(),
                    row.get("study_room_id", "").strip(),
                    row.get("recording_session_id", "").strip(),
                )
                main_speaker_id = row.get("main_speaker_id", "").strip()
                if not all(key) or not main_speaker_id:
                    raise MainSpeakerFilterError(
                        f"{path} row {source_row} has an empty decision field"
                    )
                if key in overrides:
                    raise MainSpeakerFilterError(
                        f"{path} contains a duplicate main-speaker decision for "
                        f"study_date={key[0]!r}, room={key[1]!r}, "
                        f"recording={key[2]!r}"
                    )
                overrides[key] = main_speaker_id
    except UnicodeError as exc:
        raise MainSpeakerFilterError(
            f"{path} is not valid UTF-8: {exc}"
        ) from exc
    return overrides


def recording_key(row: dict[str, str]) -> tuple[str, str, str]:
    key = (
        row.get("study_date", "").strip(),
        row.get("study_room_id", "").strip(),
        row.get("recording_session_id", "").strip(),
    )
    if not all(key):
        raise MainSpeakerFilterError(
            "A source transcript row has an empty study date, room ID, or "
            "recording session ID"
        )
    return key


def validate_overrides(
    rows: list[dict[str, str]],
    overrides: dict[tuple[str, str, str], str],
) -> dict[tuple[str, str, str], set[str]]:
    speakers_by_recording: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        key = recording_key(row)
        speaker_id = row.get("speaker_id", "").strip()
        if not speaker_id:
            raise MainSpeakerFilterError(
                "Source transcript contains an empty speaker_id; run the "
                "speaker-speech filter first"
            )
        speakers_by_recording[key].add(speaker_id)

    multi_speaker_recordings = {
        key: speakers
        for key, speakers in speakers_by_recording.items()
        if len(speakers) > 1
    }
    missing = sorted(set(multi_speaker_recordings).difference(overrides))
    if missing:
        rendered = "; ".join(
            f"{date}/{room}/{recording}" for date, room, recording in missing
        )
        raise MainSpeakerFilterError(
            "Missing main-speaker decisions for multi-speaker recordings: "
            + rendered
        )
    extra = sorted(set(overrides).difference(multi_speaker_recordings))
    if extra:
        rendered = "; ".join(
            f"{date}/{room}/{recording}" for date, room, recording in extra
        )
        raise MainSpeakerFilterError(
            "Main-speaker decisions do not correspond to multi-speaker "
            "recordings in the source data: " + rendered
        )
    invalid = sorted(
        (key, selected, multi_speaker_recordings[key])
        for key, selected in overrides.items()
        if selected not in multi_speaker_recordings[key]
    )
    if invalid:
        key, selected, available = invalid[0]
        raise MainSpeakerFilterError(
            f"Selected speaker {selected!r} is not present for "
            f"{key[0]}/{key[1]}/{key[2]}; available IDs are "
            + ", ".join(sorted(available))
        )
    return multi_speaker_recordings


def filter_main_speaker_no_chinese_by_room(
    input_room_dir: Path,
    main_speaker_overrides_csv: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> MainSpeakerFilterSummary:
    if not input_room_dir.is_dir():
        raise MainSpeakerFilterError(
            f"Input room directory does not exist: {input_room_dir}"
        )
    input_resolved = input_room_dir.resolve()
    output_resolved = output_dir.resolve()
    if output_resolved == input_resolved or output_resolved.is_relative_to(
        input_resolved
    ):
        raise MainSpeakerFilterError(
            "Output directory must not be the input room directory or a "
            "directory inside it"
        )
    room_paths = sorted(input_room_dir.glob("*.csv"))
    if not room_paths:
        raise MainSpeakerFilterError(
            f"Input room directory contains no CSV files: {input_room_dir}"
        )

    fields: list[str] | None = None
    room_source_rows: dict[tuple[str, str], list[dict[str, str]]] = {}
    all_rows: list[dict[str, str]] = []
    for path in room_paths:
        match = ROOM_FILENAME_PATTERN.fullmatch(path.name)
        if match is None:
            raise MainSpeakerFilterError(
                f"Room CSV name does not match session_YYYYMMDD-*.csv: "
                f"{path.name}"
            )
        study_date = match.group("study_date")
        room_name = match.group("room_name")
        current_fields, rows = read_room_csv(path, fields)
        if fields is None:
            missing = sorted(ROW_ID_FIELDS.difference(current_fields))
            if missing:
                raise MainSpeakerFilterError(
                    f"{path} is missing required columns: {', '.join(missing)}"
                )
            fields = current_fields
        for source_row, row in enumerate(rows, start=2):
            if row.get("room_name", "").strip() != room_name:
                raise MainSpeakerFilterError(
                    f"{path} row {source_row} room_name disagrees with its "
                    "filename"
                )
            if row.get("study_date", "").strip() != study_date:
                raise MainSpeakerFilterError(
                    f"{path} row {source_row} study_date disagrees with its "
                    "filename"
                )
        room_source_rows[(study_date, room_name)] = rows
        all_rows.extend(rows)

    overrides = read_main_speaker_overrides(main_speaker_overrides_csv)
    multi_speaker_recordings = validate_overrides(all_rows, overrides)
    output_rows: dict[tuple[str, str], list[dict[str, str]]] = {}
    removed_non_main = 0
    removed_chinese = 0
    retained_count = 0
    for room, rows in room_source_rows.items():
        kept: list[dict[str, str]] = []
        for row in rows:
            key = recording_key(row)
            selected = overrides.get(key)
            if selected is not None and row["speaker_id"].strip() != selected:
                removed_non_main += 1
                continue
            if contains_han_characters(row.get("text", "")):
                removed_chinese += 1
                continue
            kept.append(row)
            retained_count += 1
        kept.sort(key=segment_sort_key)
        output_rows[room] = kept

    assert fields is not None
    commit_room_csvs(output_dir, fields, output_rows, overwrite)
    return MainSpeakerFilterSummary(
        room_count=len(output_rows),
        input_segment_count=len(all_rows),
        retained_segment_count=retained_count,
        removed_segment_count=len(all_rows) - retained_count,
        removed_non_main_speaker_count=removed_non_main,
        removed_chinese_text_count=removed_chinese,
        multi_speaker_recording_count=len(multi_speaker_recordings),
        header_only_room_count=sum(not rows for rows in output_rows.values()),
        output_dir=output_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = filter_main_speaker_no_chinese_by_room(
            args.input_room_dir,
            args.main_speaker_overrides_csv,
            args.output_dir,
            overwrite=args.overwrite,
        )
    except (OSError, MainSpeakerFilterError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        "Main-speaker/no-Chinese room export summary: "
        f"rooms={summary.room_count}, "
        f"input_segments={summary.input_segment_count}, "
        f"retained_segments={summary.retained_segment_count}, "
        f"removed_segments={summary.removed_segment_count}, "
        f"removed_non_main={summary.removed_non_main_speaker_count}, "
        f"removed_chinese={summary.removed_chinese_text_count}, "
        f"multi_speaker_recordings="
        f"{summary.multi_speaker_recording_count}, "
        f"header_only_rooms={summary.header_only_room_count}"
    )
    print(summary.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
