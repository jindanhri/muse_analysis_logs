#!/usr/bin/env python3
"""Split an aligned VibeVoice segment CSV into one CSV per study room."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any, Sequence


REQUIRED_RECORDING_FIELDS = {
    "study_date",
    "room_name",
    "transcript_csv_relative_path",
}
REQUIRED_SEGMENT_FIELDS = {
    "study_date",
    "room_name",
    "media_relative_path",
    "segment_index",
    "absolute_start_ns",
    "absolute_end_ns",
}


class RoomExportError(ValueError):
    """An invalid input or unsafe output condition."""


@dataclass(frozen=True)
class RoomExportSummary:
    room_count: int
    segment_count: int
    header_only_room_count: int
    output_dir: Path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "aligned_segments_csv",
        type=Path,
        help="Combined aligned_transcript_segments.csv",
    )
    parser.add_argument(
        "recording_info_csv",
        type=Path,
        help="Combined recording_info.csv used to retain empty rooms",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Managed directory for one room-name.csv file per room",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace existing expected room CSVs",
    )
    return parser.parse_args(argv)


def read_csv(
    path: Path,
    required_fields: set[str],
) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        raise RoomExportError(f"Input CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.DictReader(input_file)
            fieldnames = list(reader.fieldnames or [])
            missing = sorted(required_fields.difference(fieldnames))
            if missing:
                raise RoomExportError(
                    f"{path} is missing required columns: {', '.join(missing)}"
                )
            return fieldnames, list(reader)
    except UnicodeError as exc:
        raise RoomExportError(f"{path} is not valid UTF-8: {exc}") from exc


def room_key(row: dict[str, str], source_name: str) -> tuple[str, str]:
    study_date = row.get("study_date", "").strip()
    room_name = row.get("room_name", "").strip()
    if not study_date or not room_name:
        raise RoomExportError(
            f"{source_name} contains a row with an empty study_date or room_name"
        )
    if PurePath(room_name).name != room_name or room_name in {".", ".."}:
        raise RoomExportError(f"Unsafe room name for an output file: {room_name!r}")
    return study_date, room_name


def exact_nonnegative_int(value: str, field_name: str) -> int:
    if not value.isdigit():
        raise RoomExportError(
            f"{field_name} must be an exact non-negative integer; found {value!r}"
        )
    return int(value)


def segment_sort_key(row: dict[str, str]) -> tuple[Any, ...]:
    return (
        exact_nonnegative_int(row["absolute_start_ns"], "absolute_start_ns"),
        exact_nonnegative_int(row["absolute_end_ns"], "absolute_end_ns"),
        row["media_relative_path"],
        exact_nonnegative_int(row["segment_index"], "segment_index"),
    )


def stage_room_csv(
    output_dir: Path,
    target: Path,
    fieldnames: Sequence[str],
    rows: list[dict[str, str]],
) -> Path:
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_dir,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_name = output_file.name
            writer = csv.DictWriter(
                output_file,
                fieldnames=list(fieldnames),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
            output_file.flush()
            os.fsync(output_file.fileno())
        return Path(temporary_name)
    except Exception:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
        raise


def commit_room_csvs(
    output_dir: Path,
    fieldnames: Sequence[str],
    room_rows: dict[tuple[str, str], list[dict[str, str]]],
    overwrite: bool,
) -> None:
    targets: dict[tuple[str, str], Path] = {}
    target_names: set[str] = set()
    for key in sorted(room_rows):
        target = output_dir / f"{key[1]}.csv"
        if target.name in target_names:
            raise RoomExportError(
                "Different study rooms would use the same output filename: "
                f"{target.name}"
            )
        target_names.add(target.name)
        targets[key] = target

    if output_dir.exists() and not output_dir.is_dir():
        raise RoomExportError(f"Output path is not a directory: {output_dir}")
    existing_csvs = set(output_dir.glob("*.csv")) if output_dir.exists() else set()
    unexpected = sorted(path for path in existing_csvs if path not in targets.values())
    if unexpected:
        raise RoomExportError(
            "Output directory contains unexpected CSVs that will not be removed: "
            + ", ".join(str(path) for path in unexpected)
        )
    existing_targets = sorted(path for path in targets.values() if path.exists())
    if existing_targets and not overwrite:
        raise RoomExportError(
            "Room CSVs already exist; pass --overwrite to replace them: "
            + ", ".join(str(path) for path in existing_targets[:5])
        )
    for path in existing_targets:
        if not path.is_file():
            raise RoomExportError(f"Room output target is not a file: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    staged_paths: list[Path] = []
    backup_paths: dict[Path, Path] = {}
    replaced_targets: list[Path] = []
    ordered_targets = [(key, targets[key]) for key in sorted(targets)]
    try:
        for key, target in ordered_targets:
            staged_paths.append(
                stage_room_csv(
                    output_dir,
                    target,
                    fieldnames,
                    room_rows[key],
                )
            )
        for _, target in ordered_targets:
            if not target.exists():
                continue
            with tempfile.NamedTemporaryFile(
                dir=output_dir,
                prefix=f".{target.name}.",
                suffix=".backup",
                delete=False,
            ) as backup_file:
                backup_path = Path(backup_file.name)
            try:
                shutil.copy2(target, backup_path)
            except Exception:
                backup_path.unlink(missing_ok=True)
                raise
            backup_paths[target] = backup_path

        for staged, (_, target) in zip(staged_paths, ordered_targets):
            os.replace(staged, target)
            replaced_targets.append(target)
    except Exception as commit_error:
        rollback_errors: list[str] = []
        for target in reversed(replaced_targets):
            backup = backup_paths.get(target)
            try:
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
            except Exception as rollback_error:  # pragma: no cover
                rollback_errors.append(f"{target}: {rollback_error}")
        if rollback_errors:
            raise RoomExportError(
                "Room CSV commit failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from commit_error
        raise
    finally:
        for path in staged_paths:
            path.unlink(missing_ok=True)
        for path in backup_paths.values():
            path.unlink(missing_ok=True)


def split_transcripts_by_room(
    aligned_segments_csv: Path,
    recording_info_csv: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> RoomExportSummary:
    segment_fields, segments = read_csv(
        aligned_segments_csv, REQUIRED_SEGMENT_FIELDS
    )
    _, recordings = read_csv(recording_info_csv, REQUIRED_RECORDING_FIELDS)

    transcribed_rooms: set[tuple[str, str]] = set()
    for row in recordings:
        if row.get("transcript_csv_relative_path", "").strip():
            transcribed_rooms.add(room_key(row, str(recording_info_csv)))

    room_rows: dict[tuple[str, str], list[dict[str, str]]] = {
        key: [] for key in transcribed_rooms
    }
    for row in segments:
        key = room_key(row, str(aligned_segments_csv))
        if key not in room_rows:
            raise RoomExportError(
                "Aligned segment belongs to a room with no matched transcript "
                f"recording: study_date={key[0]!r}, room_name={key[1]!r}"
            )
        room_rows[key].append(row)
    for rows in room_rows.values():
        rows.sort(key=segment_sort_key)

    commit_room_csvs(output_dir, segment_fields, room_rows, overwrite)
    return RoomExportSummary(
        room_count=len(room_rows),
        segment_count=len(segments),
        header_only_room_count=sum(not rows for rows in room_rows.values()),
        output_dir=output_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = split_transcripts_by_room(
            args.aligned_segments_csv,
            args.recording_info_csv,
            args.output_dir,
            overwrite=args.overwrite,
        )
    except (OSError, RoomExportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        "Room transcription export summary: "
        f"rooms={summary.room_count}, "
        f"segments={summary.segment_count}, "
        f"header_only_rooms={summary.header_only_room_count}"
    )
    print(summary.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
