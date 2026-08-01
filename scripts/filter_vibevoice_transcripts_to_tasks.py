#!/usr/bin/env python3
"""Filter aligned VibeVoice segments to task grids 6, 4, and 5 by room."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    from scripts.align_whisperx_transcripts import (
        NANOSECONDS_PER_MILLISECOND,
        NANOSECONDS_PER_SECOND,
        format_decimal_seconds,
        ns_to_utc_iso,
    )
    from scripts.split_vibevoice_transcripts_by_room import (
        RoomExportError,
        commit_room_csvs,
        read_csv,
        room_key,
        segment_sort_key,
    )
except ModuleNotFoundError:  # Direct ``python scripts/...`` execution.
    from align_whisperx_transcripts import (  # type: ignore[no-redef]
        NANOSECONDS_PER_MILLISECOND,
        NANOSECONDS_PER_SECOND,
        format_decimal_seconds,
        ns_to_utc_iso,
    )
    from split_vibevoice_transcripts_by_room import (  # type: ignore[no-redef]
        RoomExportError,
        commit_room_csvs,
        read_csv,
        room_key,
        segment_sort_key,
    )


TARGET_TASK_ASSETS = {
    6: "grid_task_5",
    4: "grid_task_3",
    5: "grid_task_4",
}
TARGET_GRIDS = frozenset(TARGET_TASK_ASSETS)
TASK_EVENT_FIELDS = {"roomId", "timestamp", "grid", "action"}
REQUIRED_RECORDING_FIELDS = {
    "study_date",
    "room_name",
    "transcript_csv_relative_path",
}
REQUIRED_SEGMENT_FIELDS = {
    "study_date",
    "study_room_id",
    "room_name",
    "media_relative_path",
    "segment_index",
    "absolute_start_ns",
    "absolute_end_ns",
}
TASK_OUTPUT_FIELDS = [
    "task_grid",
    "task_asset",
    "task_period_index",
    "task_start_ns",
    "task_end_ns",
    "task_start_ms",
    "task_end_ms",
    "task_start_utc",
    "task_end_utc",
    "task_overlap_ns",
    "task_overlap_sec",
    "crosses_task_boundary",
]


class TaskFilterError(RoomExportError):
    """Invalid task metadata or an unsafe filtering condition."""


@dataclass(frozen=True)
class TaskEvent:
    source_row: int
    study_date: str
    room_id: str
    grid: int
    action: str
    timestamp_ms: int


@dataclass(frozen=True)
class TaskWindow:
    study_date: str
    room_id: str
    grid: int
    period_index: int
    start_ms: int
    end_ms: int

    @property
    def start_ns(self) -> int:
        return self.start_ms * NANOSECONDS_PER_MILLISECOND

    @property
    def end_ns(self) -> int:
        return self.end_ms * NANOSECONDS_PER_MILLISECOND


@dataclass(frozen=True)
class TaskFilterSummary:
    room_count: int
    input_segment_count: int
    retained_segment_count: int
    removed_segment_count: int
    task_window_count: int
    crossing_segment_count: int
    header_only_room_count: int
    retained_by_grid: dict[int, int]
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
        help="Combined recording_info.csv used to retain every transcribed room",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Managed directory for one task-filtered CSV per room",
    )
    parser.add_argument(
        "--task-events",
        action="append",
        required=True,
        metavar="YYYYMMDD=PATH",
        help="Map a study date to task_events.csv; repeat once per date",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace existing expected room CSVs",
    )
    return parser.parse_args(argv)


def parse_date_path_mappings(values: Sequence[str]) -> dict[str, Path]:
    mappings: dict[str, Path] = {}
    for value in values:
        study_date, separator, raw_path = value.partition("=")
        if not separator or not raw_path:
            raise TaskFilterError(
                f"Invalid --task-events {value!r}; expected YYYYMMDD=PATH"
            )
        try:
            datetime.strptime(study_date, "%Y%m%d")
        except ValueError as exc:
            raise TaskFilterError(
                f"Invalid task-event date {study_date!r}; expected YYYYMMDD"
            ) from exc
        if study_date in mappings:
            raise TaskFilterError(
                f"Duplicate --task-events date: {study_date}"
            )
        path = Path(raw_path)
        if not path.is_file():
            raise TaskFilterError(f"Task-event CSV does not exist: {path}")
        mappings[study_date] = path
    return mappings


def parse_exact_nonnegative_int(
    value: str,
    *,
    field_name: str,
    path: Path,
    source_row: int,
) -> int:
    if not value.isdigit():
        raise TaskFilterError(
            f"{path} row {source_row} field {field_name} must be an exact "
            f"non-negative integer; found {value!r}"
        )
    return int(value)


def read_task_events(
    study_date: str,
    path: Path,
) -> tuple[list[TaskEvent], int]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.DictReader(input_file)
            fields = set(reader.fieldnames or [])
            missing = sorted(TASK_EVENT_FIELDS.difference(fields))
            if missing:
                raise TaskFilterError(
                    f"{path} is missing required columns: {', '.join(missing)}"
                )
            events: list[TaskEvent] = []
            seen: set[tuple[str, int, str, int]] = set()
            duplicate_count = 0
            for source_row, row in enumerate(reader, start=2):
                grid = parse_exact_nonnegative_int(
                    row.get("grid", ""),
                    field_name="grid",
                    path=path,
                    source_row=source_row,
                )
                if grid not in TARGET_GRIDS:
                    continue
                room_id = row.get("roomId", "").strip()
                if not room_id:
                    raise TaskFilterError(
                        f"{path} row {source_row} has an empty roomId"
                    )
                action = row.get("action", "").strip()
                if action not in {"task_start", "task_end"}:
                    raise TaskFilterError(
                        f"{path} row {source_row} has invalid action "
                        f"{action!r} for grid {grid}"
                    )
                timestamp_ms = parse_exact_nonnegative_int(
                    row.get("timestamp", ""),
                    field_name="timestamp",
                    path=path,
                    source_row=source_row,
                )
                try:
                    ns_to_utc_iso(
                        timestamp_ms * NANOSECONDS_PER_MILLISECOND
                    )
                except (OSError, OverflowError, ValueError) as exc:
                    raise TaskFilterError(
                        f"{path} row {source_row} timestamp is outside the "
                        "supported UTC range"
                    ) from exc
                signature = (room_id, grid, action, timestamp_ms)
                if signature in seen:
                    duplicate_count += 1
                    continue
                seen.add(signature)
                events.append(
                    TaskEvent(
                        source_row=source_row,
                        study_date=study_date,
                        room_id=room_id,
                        grid=grid,
                        action=action,
                        timestamp_ms=timestamp_ms,
                    )
                )
    except UnicodeError as exc:
        raise TaskFilterError(f"{path} is not valid UTF-8: {exc}") from exc
    return events, duplicate_count


def build_task_windows(events: Iterable[TaskEvent]) -> list[TaskWindow]:
    grouped: dict[tuple[str, str, int], list[TaskEvent]] = defaultdict(list)
    for event in events:
        grouped[(event.study_date, event.room_id, event.grid)].append(event)

    windows: list[TaskWindow] = []
    for key in sorted(grouped):
        study_date, room_id, grid = key
        ordered = sorted(
            grouped[key],
            key=lambda event: (
                event.timestamp_ms,
                0 if event.action == "task_start" else 1,
                event.source_row,
            ),
        )
        open_starts: list[TaskEvent] = []
        pairs: list[tuple[TaskEvent, TaskEvent]] = []
        for event in ordered:
            if event.action == "task_start":
                open_starts.append(event)
                continue
            if not open_starts:
                raise TaskFilterError(
                    f"Grid {grid} task_end at {event.timestamp_ms} ms has no "
                    f"matching task_start for {study_date} room {room_id}"
                )
            start = open_starts.pop(0)
            if event.timestamp_ms <= start.timestamp_ms:
                raise TaskFilterError(
                    f"Grid {grid} task_end at {event.timestamp_ms} ms is not "
                    f"later than task_start at {start.timestamp_ms} ms for "
                    f"{study_date} room {room_id}"
                )
            pairs.append((start, event))
        if open_starts:
            first = open_starts[0]
            raise TaskFilterError(
                f"Grid {grid} task_start at {first.timestamp_ms} ms has no "
                f"matching task_end for {study_date} room {room_id}"
            )
        pairs.sort(
            key=lambda pair: (
                pair[0].timestamp_ms,
                pair[1].timestamp_ms,
                pair[0].source_row,
            )
        )
        for period_index, (start, end) in enumerate(pairs, start=1):
            windows.append(
                TaskWindow(
                    study_date=study_date,
                    room_id=room_id,
                    grid=grid,
                    period_index=period_index,
                    start_ms=start.timestamp_ms,
                    end_ms=end.timestamp_ms,
                )
            )
    windows.sort(
        key=lambda window: (
            window.study_date,
            window.room_id,
            window.start_ns,
            window.end_ns,
            window.grid,
            window.period_index,
        )
    )
    return windows


def select_task_window(
    segment_start_ns: int,
    segment_end_ns: int,
    windows: Iterable[TaskWindow],
) -> tuple[int, TaskWindow] | None:
    candidates: list[tuple[int, TaskWindow]] = []
    for window in windows:
        overlap_ns = min(segment_end_ns, window.end_ns) - max(
            segment_start_ns, window.start_ns
        )
        if overlap_ns > 0:
            candidates.append((overlap_ns, window))
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda candidate: (
            -candidate[0],
            candidate[1].start_ns,
            candidate[1].grid,
            candidate[1].period_index,
            candidate[1].end_ns,
        ),
    )


def filter_segments(
    segments: Iterable[dict[str, str]],
    transcribed_rooms: set[tuple[str, str]],
    windows: Iterable[TaskWindow],
) -> tuple[
    dict[tuple[str, str], list[dict[str, Any]]],
    Counter[int],
    int,
    int,
]:
    windows_by_room: dict[tuple[str, str], list[TaskWindow]] = defaultdict(list)
    for window in windows:
        windows_by_room[(window.study_date, window.room_id)].append(window)
    for room_windows in windows_by_room.values():
        room_windows.sort(
            key=lambda window: (
                window.start_ns,
                window.end_ns,
                window.grid,
                window.period_index,
            )
        )

    room_rows: dict[tuple[str, str], list[dict[str, Any]]] = {
        key: [] for key in transcribed_rooms
    }
    retained_by_grid: Counter[int] = Counter()
    retained_count = 0
    crossing_count = 0
    for row in segments:
        output_room_key = room_key(row, "aligned segment CSV")
        if output_room_key not in room_rows:
            raise TaskFilterError(
                "Aligned segment belongs to a room with no matched transcript "
                f"recording: study_date={output_room_key[0]!r}, "
                f"room_name={output_room_key[1]!r}"
            )
        study_room_id = row.get("study_room_id", "").strip()
        if not study_room_id:
            raise TaskFilterError(
                "Aligned segment contains an empty study_room_id"
            )
        segment_start_ns = parse_exact_nonnegative_int(
            row.get("absolute_start_ns", ""),
            field_name="absolute_start_ns",
            path=Path("aligned segment CSV"),
            source_row=int(row.get("segment_index", "0") or 0),
        )
        segment_end_ns = parse_exact_nonnegative_int(
            row.get("absolute_end_ns", ""),
            field_name="absolute_end_ns",
            path=Path("aligned segment CSV"),
            source_row=int(row.get("segment_index", "0") or 0),
        )
        selected = select_task_window(
            segment_start_ns,
            segment_end_ns,
            windows_by_room.get((row["study_date"], study_room_id), []),
        )
        if selected is None:
            continue
        overlap_ns, window = selected
        crosses_boundary = (
            segment_start_ns < window.start_ns
            or segment_end_ns > window.end_ns
        )
        output_row: dict[str, Any] = {
            **row,
            "task_grid": window.grid,
            "task_asset": TARGET_TASK_ASSETS[window.grid],
            "task_period_index": window.period_index,
            "task_start_ns": str(window.start_ns),
            "task_end_ns": str(window.end_ns),
            "task_start_ms": window.start_ms,
            "task_end_ms": window.end_ms,
            "task_start_utc": ns_to_utc_iso(window.start_ns),
            "task_end_utc": ns_to_utc_iso(window.end_ns),
            "task_overlap_ns": str(overlap_ns),
            "task_overlap_sec": format_decimal_seconds(
                Decimal(overlap_ns) / Decimal(NANOSECONDS_PER_SECOND)
            ),
            "crosses_task_boundary": crosses_boundary,
        }
        room_rows[output_room_key].append(output_row)
        retained_count += 1
        retained_by_grid[window.grid] += 1
        crossing_count += int(crosses_boundary)

    for rows in room_rows.values():
        rows.sort(key=segment_sort_key)
    return room_rows, retained_by_grid, retained_count, crossing_count


def filter_vibevoice_transcripts_to_tasks(
    aligned_segments_csv: Path,
    recording_info_csv: Path,
    task_event_paths: dict[str, Path],
    output_dir: Path,
    overwrite: bool = False,
) -> TaskFilterSummary:
    segment_fields, segments = read_csv(
        aligned_segments_csv, REQUIRED_SEGMENT_FIELDS
    )
    _, recordings = read_csv(recording_info_csv, REQUIRED_RECORDING_FIELDS)
    segment_dates = {row["study_date"].strip() for row in segments}
    missing_dates = sorted(segment_dates.difference(task_event_paths))
    if missing_dates:
        raise TaskFilterError(
            "No task-event CSV was configured for aligned study dates: "
            + ", ".join(missing_dates)
        )

    transcribed_rooms = {
        room_key(row, str(recording_info_csv))
        for row in recordings
        if row.get("transcript_csv_relative_path", "").strip()
    }
    all_events: list[TaskEvent] = []
    for study_date, path in sorted(task_event_paths.items()):
        events, _ = read_task_events(study_date, path)
        all_events.extend(events)
    windows = build_task_windows(all_events)

    room_rows, retained_by_grid, retained_count, crossing_count = (
        filter_segments(segments, transcribed_rooms, windows)
    )
    commit_room_csvs(
        output_dir,
        [*segment_fields, *TASK_OUTPUT_FIELDS],
        room_rows,
        overwrite,
    )
    return TaskFilterSummary(
        room_count=len(room_rows),
        input_segment_count=len(segments),
        retained_segment_count=retained_count,
        removed_segment_count=len(segments) - retained_count,
        task_window_count=len(windows),
        crossing_segment_count=crossing_count,
        header_only_room_count=sum(not rows for rows in room_rows.values()),
        retained_by_grid=dict(sorted(retained_by_grid.items())),
        output_dir=output_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        mappings = parse_date_path_mappings(args.task_events)
        summary = filter_vibevoice_transcripts_to_tasks(
            args.aligned_segments_csv,
            args.recording_info_csv,
            mappings,
            args.output_dir,
            overwrite=args.overwrite,
        )
    except (OSError, TaskFilterError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    grid_counts = ",".join(
        f"{grid}:{count}" for grid, count in summary.retained_by_grid.items()
    )
    print(
        "Task-filtered room export summary: "
        f"rooms={summary.room_count}, "
        f"input_segments={summary.input_segment_count}, "
        f"retained_segments={summary.retained_segment_count}, "
        f"removed_segments={summary.removed_segment_count}, "
        f"task_windows={summary.task_window_count}, "
        f"crossing_segments={summary.crossing_segment_count}, "
        f"header_only_rooms={summary.header_only_room_count}, "
        f"retained_by_grid={grid_counts}"
    )
    print(summary.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
