"""Generate player movement heatmaps from player_movements.csv.

Usage:
    python3 scripts/visualize_player_movements.py \
        datafiles/participant_exports/player_movements.csv
    python3 scripts/visualize_player_movements.py \
        datafiles/participant_exports/player_movements.csv --overwrite
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

DEFAULT_OUTPUT_DIR_NAME = "player_movement_heatmaps"
SUMMARY_FILENAME = "movement_heatmap_summary.csv"
DEFAULT_GRID_WIDTH = 12
DEFAULT_GRID_HEIGHT = 12
DEFAULT_COORDINATE_OFFSET = 1
REQUIRED_COLUMNS = [
    "participantId",
    "roomId",
    "gridId",
    "gridName",
    "time",
    "cellX",
    "cellY",
]
SUMMARY_FIELDS = [
    "roomId",
    "participantId",
    "gridId",
    "gridName",
    "studyId",
    "sessionIds",
    "movementEvents",
    "uniqueCells",
    "mostVisitedCell",
    "mostVisitedCellCount",
    "firstTime",
    "firstTimeUtc",
    "lastTime",
    "lastTimeUtc",
    "durationSeconds",
    "overallHeatmapPath",
    "temporalHeatmapPath",
]


@dataclass(frozen=True)
class MovementEvent:
    """Single post-move player position from the movement CSV."""

    participant_id: str
    room_id: str
    time_ms: int | None
    cell_x: int
    cell_y: int
    study_id: str = ""
    session_id: str = ""
    grid_id: str = ""
    grid_name: str = ""


@dataclass(frozen=True)
class GridBounds:
    """Inclusive grid coordinate bounds."""

    min_x: int
    max_x: int
    min_y: int
    max_y: int

    @property
    def width(self) -> int:
        return self.max_x - self.min_x + 1

    @property
    def height(self) -> int:
        return self.max_y - self.min_y + 1


@dataclass(frozen=True)
class TimeBin:
    """Movement events assigned to one temporal slice."""

    label: str
    events: list[MovementEvent]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create per-room, per-player movement heatmaps from player_movements.csv."
        )
    )
    parser.add_argument(
        "input_csv",
        type=Path,
        help="Path to player_movements.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            f"Directory for generated PNGs and {SUMMARY_FILENAME}. "
            f"Defaults to input CSV parent / {DEFAULT_OUTPUT_DIR_NAME}."
        ),
    )
    parser.add_argument(
        "--x-column",
        default="cellX",
        help="CSV column to use for x coordinates.",
    )
    parser.add_argument(
        "--y-column",
        default="cellY",
        help="CSV column to use for y coordinates.",
    )
    parser.add_argument(
        "--grid-min-x",
        type=int,
        default=1,
        help="Minimum displayed x coordinate to show after offsets.",
    )
    parser.add_argument(
        "--grid-min-y",
        type=int,
        default=1,
        help="Minimum displayed y coordinate to show after offsets.",
    )
    parser.add_argument(
        "--grid-width",
        type=int,
        default=DEFAULT_GRID_WIDTH,
        help=f"Grid width. Defaults to {DEFAULT_GRID_WIDTH}.",
    )
    parser.add_argument(
        "--grid-height",
        type=int,
        default=DEFAULT_GRID_HEIGHT,
        help=f"Grid height. Defaults to {DEFAULT_GRID_HEIGHT}.",
    )
    parser.add_argument(
        "--x-offset",
        type=int,
        default=DEFAULT_COORDINATE_OFFSET,
        help=(
            "Value added to each x coordinate before plotting. "
            f"Defaults to {DEFAULT_COORDINATE_OFFSET} for zero-based CSV data."
        ),
    )
    parser.add_argument(
        "--y-offset",
        type=int,
        default=DEFAULT_COORDINATE_OFFSET,
        help=(
            "Value added to each y coordinate before plotting. "
            f"Defaults to {DEFAULT_COORDINATE_OFFSET} for zero-based CSV data."
        ),
    )
    parser.add_argument(
        "--temporal-bins",
        type=int,
        default=4,
        help=(
            "Number of equal-duration temporal heatmap panels per player. "
            "Use 0 to skip."
        ),
    )
    parser.add_argument(
        "--origin",
        choices=["lower", "upper"],
        default="lower",
        help="Whether the minimum y coordinate appears at the bottom or top.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace generated files if they already exist.",
    )
    return parser.parse_args(argv)


def import_pyplot():
    """Import pyplot with a non-interactive backend and writable cache path."""

    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "matplotlib"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def parse_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def require_columns(fieldnames: list[str] | None, extra_columns: Iterable[str]) -> None:
    if fieldnames is None:
        raise ValueError("Input CSV is missing a header row.")

    required = set(REQUIRED_COLUMNS)
    required.update(extra_columns)
    missing = sorted(column for column in required if column not in fieldnames)
    if missing:
        missing_columns = ", ".join(missing)
        raise ValueError(f"Input CSV is missing required column(s): {missing_columns}")


def read_movement_events(
    input_csv: Path,
    x_column: str = "cellX",
    y_column: str = "cellY",
    x_offset: int = DEFAULT_COORDINATE_OFFSET,
    y_offset: int = DEFAULT_COORDINATE_OFFSET,
) -> list[MovementEvent]:
    """Read movement rows, skipping rows without valid integer coordinates."""

    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_csv}")

    events = []
    with input_csv.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        require_columns(reader.fieldnames, [x_column, y_column])

        for row in reader:
            cell_x = parse_int(row.get(x_column))
            cell_y = parse_int(row.get(y_column))
            if cell_x is None or cell_y is None:
                continue

            events.append(
                MovementEvent(
                    participant_id=row.get("participantId", "") or "unknown_player",
                    room_id=row.get("roomId", "") or "unknown_room",
                    time_ms=parse_int(row.get("time")),
                    cell_x=cell_x + x_offset,
                    cell_y=cell_y + y_offset,
                    study_id=row.get("studyId", ""),
                    session_id=row.get("sessionId", ""),
                    grid_id=row.get("gridId", "") or "unknown_grid",
                    grid_name=row.get("gridName", ""),
                )
            )

    if not events:
        raise ValueError("No movement rows with valid coordinates were found.")
    return events


def infer_grid_bounds(
    events: Iterable[MovementEvent],
    *,
    min_x: int = 1,
    min_y: int = 1,
    width: int | None = None,
    height: int | None = None,
) -> GridBounds:
    events = list(events)
    if not events:
        raise ValueError("Cannot infer grid bounds from an empty event list.")

    max_x = min_x + width - 1 if width else max(event.cell_x for event in events)
    max_y = min_y + height - 1 if height else max(event.cell_y for event in events)
    if max_x < min_x or max_y < min_y:
        raise ValueError("Grid bounds must have positive width and height.")
    return GridBounds(min_x=min_x, max_x=max_x, min_y=min_y, max_y=max_y)


def group_events_by_room_player_grid(
    events: Iterable[MovementEvent],
) -> dict[tuple[str, str, str, str], list[MovementEvent]]:
    grouped: dict[tuple[str, str, str, str], list[MovementEvent]] = {}
    for event in events:
        group_key = (
            event.room_id,
            event.participant_id,
            event.grid_id,
            event.grid_name,
        )
        grouped.setdefault(group_key, []).append(event)

    for group_events in grouped.values():
        group_events.sort(
            key=lambda event: event.time_ms if event.time_ms is not None else -1
        )
    return dict(sorted(grouped.items()))


def build_heatmap(events: Iterable[MovementEvent], bounds: GridBounds) -> np.ndarray:
    heatmap = np.zeros((bounds.height, bounds.width), dtype=int)
    for event in events:
        if not (
            bounds.min_x <= event.cell_x <= bounds.max_x
            and bounds.min_y <= event.cell_y <= bounds.max_y
        ):
            continue
        heatmap[event.cell_y - bounds.min_y, event.cell_x - bounds.min_x] += 1
    return heatmap


def split_events_by_time(
    events: Iterable[MovementEvent],
    bin_count: int,
) -> list[TimeBin]:
    events = sorted(
        list(events),
        key=lambda event: event.time_ms if event.time_ms is not None else -1,
    )
    if bin_count <= 0:
        return []
    if not events:
        return [
            TimeBin(label=f"Bin {index + 1}", events=[])
            for index in range(bin_count)
        ]

    timed_events = [event for event in events if event.time_ms is not None]
    if not timed_events:
        return [TimeBin(label="All untimed events", events=events)]

    start_time = min(
        event.time_ms for event in timed_events if event.time_ms is not None
    )
    end_time = max(event.time_ms for event in timed_events if event.time_ms is not None)
    span = max(0, end_time - start_time)
    bins = [[] for _ in range(bin_count)]

    for event in events:
        if event.time_ms is None or span == 0:
            bin_index = 0
        else:
            fraction = (event.time_ms - start_time) / span
            bin_index = min(int(fraction * bin_count), bin_count - 1)
        bins[bin_index].append(event)

    label_step_seconds = span / 1000 / bin_count if bin_count else 0
    time_bins = []
    for index, bin_events in enumerate(bins):
        if span == 0:
            label = "Single timestamp"
        else:
            start_seconds = index * label_step_seconds
            end_seconds = (index + 1) * label_step_seconds
            label = f"{start_seconds:.1f}-{end_seconds:.1f}s"
        time_bins.append(TimeBin(label=label, events=bin_events))
    return time_bins


def sanitize_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "unknown"


def grid_display_name(grid_id: str, grid_name: str) -> str:
    if grid_name:
        return grid_name
    if grid_id:
        return f"grid {grid_id}"
    return "unknown grid"


def grid_path_name(grid_id: str, grid_name: str) -> str:
    if grid_name:
        return sanitize_filename(grid_name)
    if grid_id:
        return sanitize_filename(f"grid_{grid_id}")
    return "unknown_grid"


def resolve_output_dir(input_csv: Path, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir
    return input_csv.parent / DEFAULT_OUTPUT_DIR_NAME


def display_output_dir(input_csv: Path, output_dir: Path | None) -> Path:
    return resolve_output_dir(input_csv, output_dir)


def ensure_output_can_be_written(paths: Iterable[Path], overwrite: bool) -> None:
    if overwrite:
        return

    existing_paths = [path for path in paths if path.exists()]
    if existing_paths:
        existing_list = ", ".join(str(path) for path in existing_paths[:5])
        extra_count = len(existing_paths) - 5
        if extra_count > 0:
            existing_list = f"{existing_list}, and {extra_count} more"
        raise FileExistsError(
            f"Output already exists: {existing_list}. "
            "Re-run with --overwrite to replace generated files."
        )


def add_grid_axes(axis, bounds: GridBounds, origin: str) -> None:
    axis.set_xticks(np.arange(bounds.width))
    axis.set_xticklabels(range(bounds.min_x, bounds.max_x + 1))
    axis.set_yticks(np.arange(bounds.height))
    axis.set_yticklabels(range(bounds.min_y, bounds.max_y + 1))
    axis.set_xticks(cell_boundary_ticks(bounds.width), minor=True)
    axis.set_yticks(cell_boundary_ticks(bounds.height), minor=True)
    axis.set_xlabel("cellX")
    axis.set_ylabel("cellY")
    axis.set_aspect("equal")
    axis.grid(False, which="major")
    axis.grid(color="white", linewidth=0.7, alpha=0.45, which="minor")
    axis.tick_params(which="minor", bottom=False, left=False)
    axis.set_axisbelow(False)
    if origin == "upper":
        axis.xaxis.tick_top()
        axis.xaxis.set_label_position("top")


def cell_boundary_ticks(cell_count: int) -> np.ndarray:
    return np.arange(-0.5, cell_count, 1)


def plot_heatmap(
    heatmap: np.ndarray,
    bounds: GridBounds,
    output_path: Path,
    *,
    title: str,
    origin: str,
    max_count: int | None = None,
) -> None:
    plt = import_pyplot()
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(
        heatmap,
        cmap="magma",
        interpolation="nearest",
        origin=origin,
        vmin=0,
        vmax=max_count,
    )
    axis.set_title(title)
    add_grid_axes(axis, bounds, origin)
    figure.colorbar(image, ax=axis, label="Move events")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_temporal_heatmaps(
    time_bins: list[TimeBin],
    bounds: GridBounds,
    output_path: Path,
    *,
    title: str,
    origin: str,
) -> None:
    plt = import_pyplot()
    column_count = min(4, max(1, len(time_bins)))
    row_count = math.ceil(len(time_bins) / column_count)
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(4 * column_count, 3.8 * row_count),
        squeeze=False,
    )
    heatmaps = [build_heatmap(time_bin.events, bounds) for time_bin in time_bins]
    max_count = max((int(heatmap.max()) for heatmap in heatmaps), default=0) or 1
    image = None

    for index, axis in enumerate(axes.flat):
        if index >= len(time_bins):
            axis.axis("off")
            continue
        image = axis.imshow(
            heatmaps[index],
            cmap="magma",
            interpolation="nearest",
            origin=origin,
            vmin=0,
            vmax=max_count,
        )
        move_count = len(time_bins[index].events)
        axis.set_title(f"{time_bins[index].label}\n{move_count} moves")
        add_grid_axes(axis, bounds, origin)

    figure.suptitle(title)
    if image is not None:
        figure.colorbar(image, ax=axes.ravel().tolist(), label="Move events")
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_room_overview(
    room_id: str,
    grid_id: str,
    grid_name: str,
    participant_heatmaps: list[tuple[str, np.ndarray]],
    bounds: GridBounds,
    output_path: Path,
    *,
    origin: str,
) -> None:
    plt = import_pyplot()
    column_count = min(4, max(1, len(participant_heatmaps)))
    row_count = math.ceil(len(participant_heatmaps) / column_count)
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(4 * column_count, 3.8 * row_count),
        squeeze=False,
    )
    max_count = (
        max(int(heatmap.max()) for _, heatmap in participant_heatmaps)
        if participant_heatmaps
        else 1
    )
    max_count = max(max_count, 1)
    image = None

    for index, axis in enumerate(axes.flat):
        if index >= len(participant_heatmaps):
            axis.axis("off")
            continue
        participant_id, heatmap = participant_heatmaps[index]
        image = axis.imshow(
            heatmap,
            cmap="magma",
            interpolation="nearest",
            origin=origin,
            vmin=0,
            vmax=max_count,
        )
        axis.set_title(participant_id)
        add_grid_axes(axis, bounds, origin)

    grid_label = grid_display_name(grid_id, grid_name)
    figure.suptitle(f"Room {room_id} | {grid_label}: player movement heatmaps")
    if image is not None:
        figure.colorbar(image, ax=axes.ravel().tolist(), label="Move events")
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def iso_from_epoch_ms(value: int | None) -> str:
    if value is None:
        return ""
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc).isoformat()


def summarize_group(
    events: list[MovementEvent],
    heatmap: np.ndarray,
    bounds: GridBounds,
    overall_path: Path,
    temporal_path: Path | None,
    output_dir: Path,
) -> dict[str, object]:
    timed_events = [event for event in events if event.time_ms is not None]
    first_time = min((event.time_ms for event in timed_events), default=None)
    last_time = max((event.time_ms for event in timed_events), default=None)
    max_count = int(heatmap.max()) if heatmap.size else 0
    most_visited_cell = ""

    if max_count:
        y_indexes, x_indexes = np.where(heatmap == max_count)
        most_visited_cell = ";".join(
            f"({bounds.min_x + int(x_index)},{bounds.min_y + int(y_index)})"
            for y_index, x_index in zip(y_indexes, x_indexes)
        )

    return {
        "roomId": events[0].room_id,
        "participantId": events[0].participant_id,
        "gridId": events[0].grid_id,
        "gridName": events[0].grid_name,
        "studyId": ";".join(
            sorted({event.study_id for event in events if event.study_id})
        ),
        "sessionIds": ";".join(
            sorted({event.session_id for event in events if event.session_id})
        ),
        "movementEvents": len(events),
        "uniqueCells": len({(event.cell_x, event.cell_y) for event in events}),
        "mostVisitedCell": most_visited_cell,
        "mostVisitedCellCount": max_count,
        "firstTime": first_time or "",
        "firstTimeUtc": iso_from_epoch_ms(first_time),
        "lastTime": last_time or "",
        "lastTimeUtc": iso_from_epoch_ms(last_time),
        "durationSeconds": (
            round((last_time - first_time) / 1000, 3)
            if first_time is not None and last_time is not None
            else ""
        ),
        "overallHeatmapPath": overall_path.relative_to(output_dir),
        "temporalHeatmapPath": (
            temporal_path.relative_to(output_dir) if temporal_path is not None else ""
        ),
    }


def write_summary(summary_path: Path, rows: Iterable[dict[str, object]]) -> None:
    with summary_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def planned_output_paths(
    grouped_events: dict[tuple[str, str, str, str], list[MovementEvent]],
    output_dir: Path,
    temporal_bins: int,
) -> list[Path]:
    paths = [output_dir / SUMMARY_FILENAME]
    room_grids = sorted(
        {
            (room_id, grid_id, grid_name)
            for room_id, _, grid_id, grid_name in grouped_events
        }
    )
    for room_id, participant_id, grid_id, grid_name in grouped_events:
        room_dir = output_dir / sanitize_filename(room_id)
        grid_dir = room_dir / grid_path_name(grid_id, grid_name)
        safe_player = sanitize_filename(participant_id)
        paths.append(grid_dir / f"{safe_player}_overall_heatmap.png")
        if temporal_bins > 0:
            paths.append(grid_dir / f"{safe_player}_temporal_heatmap.png")
    for room_id, grid_id, grid_name in room_grids:
        room_dir = output_dir / sanitize_filename(room_id)
        grid_dir = room_dir / grid_path_name(grid_id, grid_name)
        safe_room = sanitize_filename(room_id)
        safe_grid = grid_path_name(grid_id, grid_name)
        paths.append(grid_dir / f"{safe_room}_{safe_grid}_all_players_heatmaps.png")
    return paths


def generate_visualizations(
    input_csv: Path,
    output_dir: Path | None = None,
    *,
    x_column: str = "cellX",
    y_column: str = "cellY",
    grid_min_x: int = 1,
    grid_min_y: int = 1,
    grid_width: int | None = DEFAULT_GRID_WIDTH,
    grid_height: int | None = DEFAULT_GRID_HEIGHT,
    x_offset: int = DEFAULT_COORDINATE_OFFSET,
    y_offset: int = DEFAULT_COORDINATE_OFFSET,
    temporal_bins: int = 4,
    origin: str = "lower",
    overwrite: bool = False,
) -> tuple[Path, list[Path], int]:
    output_dir = resolve_output_dir(input_csv, output_dir)
    events = read_movement_events(
        input_csv,
        x_column=x_column,
        y_column=y_column,
        x_offset=x_offset,
        y_offset=y_offset,
    )
    bounds = infer_grid_bounds(
        events,
        min_x=grid_min_x,
        min_y=grid_min_y,
        width=grid_width,
        height=grid_height,
    )
    grouped_events = group_events_by_room_player_grid(events)
    output_paths = planned_output_paths(grouped_events, output_dir, temporal_bins)
    ensure_output_can_be_written(output_paths, overwrite=overwrite)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    generated_paths = []
    heatmaps_by_room_grid: dict[tuple[str, str, str], list[tuple[str, np.ndarray]]] = {}

    for (
        room_id,
        participant_id,
        grid_id,
        grid_name,
    ), group_events in grouped_events.items():
        room_dir = output_dir / sanitize_filename(room_id)
        grid_dir = room_dir / grid_path_name(grid_id, grid_name)
        grid_dir.mkdir(parents=True, exist_ok=True)
        safe_player = sanitize_filename(participant_id)
        grid_label = grid_display_name(grid_id, grid_name)

        heatmap = build_heatmap(group_events, bounds)
        overall_path = grid_dir / f"{safe_player}_overall_heatmap.png"
        plot_heatmap(
            heatmap,
            bounds,
            overall_path,
            title=f"Room {room_id} | {grid_label} | {participant_id}",
            origin=origin,
        )
        generated_paths.append(overall_path)
        room_grid_key = (room_id, grid_id, grid_name)
        heatmaps_by_room_grid.setdefault(room_grid_key, []).append(
            (participant_id, heatmap)
        )

        temporal_path = None
        if temporal_bins > 0:
            temporal_path = grid_dir / f"{safe_player}_temporal_heatmap.png"
            plot_temporal_heatmaps(
                split_events_by_time(group_events, temporal_bins),
                bounds,
                temporal_path,
                title=(
                    f"Room {room_id} | {grid_label} | "
                    f"{participant_id}: movement over time"
                ),
                origin=origin,
            )
            generated_paths.append(temporal_path)

        summary_rows.append(
            summarize_group(
                group_events,
                heatmap,
                bounds,
                overall_path,
                temporal_path,
                output_dir,
            )
        )

    for (room_id, grid_id, grid_name), participant_heatmaps in sorted(
        heatmaps_by_room_grid.items()
    ):
        room_dir = output_dir / sanitize_filename(room_id)
        grid_dir = room_dir / grid_path_name(grid_id, grid_name)
        safe_room = sanitize_filename(room_id)
        safe_grid = grid_path_name(grid_id, grid_name)
        overview_path = grid_dir / f"{safe_room}_{safe_grid}_all_players_heatmaps.png"
        plot_room_overview(
            room_id,
            grid_id,
            grid_name,
            sorted(participant_heatmaps),
            bounds,
            overview_path,
            origin=origin,
        )
        generated_paths.append(overview_path)

    summary_path = output_dir / SUMMARY_FILENAME
    write_summary(summary_path, summary_rows)
    return summary_path, generated_paths, len(summary_rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary_path, generated_paths, group_count = generate_visualizations(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        x_column=args.x_column,
        y_column=args.y_column,
        grid_min_x=args.grid_min_x,
        grid_min_y=args.grid_min_y,
        grid_width=args.grid_width,
        grid_height=args.grid_height,
        x_offset=args.x_offset,
        y_offset=args.y_offset,
        temporal_bins=args.temporal_bins,
        origin=args.origin,
        overwrite=args.overwrite,
    )

    print(f"Wrote {group_count} player/game/grid summary row(s): {summary_path}")
    print(
        "Wrote "
        f"{len(generated_paths)} heatmap image(s): "
        f"{display_output_dir(args.input_csv, args.output_dir)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
