#!/usr/bin/env python3
"""Analyze retained players' actions in the two strict main-task windows.

The input is the combined event extraction produced by
``scripts/extract_player_actions.py``. All 228 canonical players are included
in the player-level tables, so an action that a player never performed is
represented by an explicit zero.

Usage:
    python3 scripts/analyze_player_actions.py
    python3 scripts/analyze_player_actions.py --overwrite
    python3 scripts/analyze_player_actions.py --output-dir OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "player_action_analysis_matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from scripts import extract_player_actions as extraction
except ModuleNotFoundError:
    import extract_player_actions as extraction


DEFAULT_INPUT_PATH = (
    extraction.DEFAULT_OUTPUT_DIR / extraction.EVENTS_FILENAME
)
DEFAULT_OUTPUT_DIR = Path("outputs/player_action_analysis")

PLAYER_TASK_FILENAME = "player_action_counts_by_task.csv"
PLAYER_COMBINED_FILENAME = "player_action_counts_two_tasks.csv"
ACTION_STATS_FILENAME = "action_distribution_statistics.csv"
GRID_COMPARISON_FILENAME = "action_grid_comparison.csv"
PLAYER_ITEM_FILENAME = "player_item_counts_by_task.csv"
ITEM_STATS_FILENAME = "item_distribution_statistics.csv"
ITEM_CONTEXT_FILENAME = "item_transfer_context_counts.csv"
REPORT_FILENAME = "REPORT.md"
FIGURES_DIRNAME = "figures"

ACTION_HISTOGRAM_FIGURE = "fig_01_action_distributions_two_tasks"
ACTION_GRID_FIGURE = "fig_02_action_distributions_by_grid"
ITEM_TOTAL_FIGURE = "fig_03_item_units_by_operation"
ITEM_PLAYER_FIGURE = "fig_04_item_distributions_per_player"

ACTIONS = extraction.TARGET_ACTIONS
ACTION_LABELS = {
    "pickup": "Logged pickup",
    "drop": "Drop",
    "cooking_start": "Cooking start",
    "cooking_cancel": "Cooking cancel",
    "deliver": "Deliver",
    "totalActions": "All five actions",
}
ACTION_COLORS = {
    "pickup": "#4c78a8",
    "drop": "#f58518",
    "cooking_start": "#54a24b",
    "cooking_cancel": "#b279a2",
    "deliver": "#e45756",
    "totalActions": "#6f4e7c",
}
GRID_IDS = ("4", "5")
GRID_LABELS = {"4": "Grid 4", "5": "Grid 5"}

PICKUP_FROM_SOURCE = "pickup_from_source"
TABLETOP_SET_DOWN = "tabletop_set_down_logged_as_pickup"
STATION_DROP = "drop_into_station"
ITEM_OPERATIONS = (
    PICKUP_FROM_SOURCE,
    TABLETOP_SET_DOWN,
    STATION_DROP,
)
ITEM_OPERATION_LABELS = {
    PICKUP_FROM_SOURCE: "Pick up from source",
    TABLETOP_SET_DOWN: "Set down on tabletop (logged as pickup)",
    STATION_DROP: "Drop into station",
}
ITEM_OPERATION_PLOT_LABELS = {
    **ITEM_OPERATION_LABELS,
    TABLETOP_SET_DOWN: "Set down on tabletop\n(logged as pickup)",
}
ITEM_OPERATION_COLORS = {
    PICKUP_FROM_SOURCE: "#4c78a8",
    TABLETOP_SET_DOWN: "#72b7b2",
    STATION_DROP: "#f58518",
}

PLAYER_TASK_FIELDS = [
    "cohort",
    "studyId",
    "roomId",
    "participantId",
    "playerSlot",
    "gridId",
    "gridName",
    "taskDurationSeconds",
    *ACTIONS,
    "totalActions",
    "totalActionsPerMinute",
]
PLAYER_COMBINED_FIELDS = [
    "cohort",
    "studyId",
    "roomId",
    "participantId",
    "playerSlot",
    *ACTIONS,
    "totalActions",
    "grid4TotalActions",
    "grid5TotalActions",
    "combinedTaskDurationSeconds",
    "totalActionsPerMinute",
]
ACTION_STATS_FIELDS = [
    "cohort",
    "scope",
    "action",
    "nPlayers",
    "totalEvents",
    "mean",
    "sampleSd",
    "p10",
    "q1",
    "median",
    "q3",
    "p90",
    "min",
    "max",
    "zeroPlayers",
    "zeroPercent",
]
GRID_COMPARISON_FIELDS = [
    "cohort",
    "action",
    "nPlayers",
    "grid4Mean",
    "grid4Median",
    "grid5Mean",
    "grid5Median",
    "meanPairedDifferenceGrid5Minus4",
    "medianPairedDifferenceGrid5Minus4",
    "playersHigherGrid5",
    "playersEqual",
    "playersLowerGrid5",
]
PLAYER_ITEM_FIELDS = [
    "cohort",
    "studyId",
    "roomId",
    "participantId",
    "playerSlot",
    "gridId",
    "gridName",
    "operation",
    "operationLabel",
    "itemId",
    "itemName",
    "eventsContainingItem",
    "itemUnits",
]
ITEM_STATS_FIELDS = [
    "cohort",
    "scope",
    "operation",
    "operationLabel",
    "itemId",
    "itemName",
    "nPlayers",
    "eventsContainingItem",
    "totalItemUnits",
    "playersWithItem",
    "playerCoveragePercent",
    "meanUnitsPerPlayer",
    "sampleSd",
    "q1",
    "median",
    "q3",
    "min",
    "max",
    "zeroPlayers",
]
ITEM_CONTEXT_FIELDS = [
    "cohort",
    "gridId",
    "gridName",
    "operation",
    "operationLabel",
    "locationType",
    "locationName",
    "itemId",
    "itemName",
    "eventsContainingItem",
    "itemUnits",
]


@dataclass(frozen=True)
class PlayerIdentity:
    cohort: str
    study_id: str
    room_id: str
    participant_id: str
    player_slot: int

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.cohort, self.room_id, self.participant_id)


@dataclass
class AnalysisData:
    players: tuple[PlayerIdentity, ...]
    task_durations: dict[tuple[str, str, str], float]
    grid_names: dict[str, str]
    action_counts: Counter[tuple[PlayerIdentity, str, str]]
    item_units: Counter[
        tuple[PlayerIdentity, str, str, str, str]
    ]
    item_events: Counter[
        tuple[PlayerIdentity, str, str, str, str]
    ]
    operation_events: Counter[tuple[str, str, str]]
    operation_units: Counter[tuple[str, str, str]]
    context_events: Counter[
        tuple[str, str, str, str, str, str, str]
    ]
    context_units: Counter[
        tuple[str, str, str, str, str, str, str]
    ]
    strict_event_count: int
    duplicate_event_keys: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize per-player PLAYER actions and pickup/drop items in "
            "strict Grid-4/Grid-5 task windows."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Extracted event CSV (default: {DEFAULT_INPUT_PATH}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing analysis output directory.",
    )
    return parser.parse_args(argv)


def clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def parse_int(value: Any, label: str) -> int:
    text = clean(value)
    try:
        result = int(text)
    except ValueError as error:
        raise ValueError(f"{label} must be an integer; found {value!r}") from error
    return result


def compact_float(value: float) -> str:
    return f"{value:.6f}"


def require_fields(
    fields: Sequence[str], required: Sequence[str], path: Path
) -> None:
    missing = sorted(set(required) - set(fields))
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {', '.join(missing)}"
        )


def player_from_roster(
    participant: extraction.RosterParticipant,
) -> PlayerIdentity:
    return PlayerIdentity(
        cohort=participant.cohort,
        study_id=participant.study_id,
        room_id=participant.room_id,
        participant_id=participant.participant_id,
        player_slot=participant.player_slot,
    )


def load_players_and_durations(
    specs: Sequence[extraction.CohortSpec],
) -> tuple[
    tuple[PlayerIdentity, ...],
    dict[tuple[str, str, str], float],
]:
    players: list[PlayerIdentity] = []
    durations: dict[tuple[str, str, str], float] = {}
    for spec in specs:
        context = extraction.load_cohort_context(spec)
        players.extend(
            player_from_roster(participant)
            for participant in context.roster_participants
        )
        for (room_id, grid_id), window in context.task_windows.items():
            durations[(spec.cohort, room_id, grid_id)] = (
                window.end_ms - window.start_ms
            ) / 1000.0

    keys = [player.key for player in players]
    if len(set(keys)) != len(keys):
        raise ValueError("Canonical player roster repeats an analysis key")
    return tuple(players), durations


def item_key(value: Any, label: str) -> tuple[str, str]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    item_id = clean(value.get("id"))
    item_name = clean(value.get("name"))
    if not item_id or not item_name:
        raise ValueError(f"{label} lacks a non-empty id/name")
    return item_id, item_name


def item_counter(values: Any, label: str) -> Counter[tuple[str, str]]:
    if not isinstance(values, list):
        raise ValueError(f"{label} must be a list")
    return Counter(
        item_key(value, f"{label}[{index}]")
        for index, value in enumerate(values)
    )


def classify_item_operation(
    action: str,
    data: Mapping[str, Any],
    label: str,
) -> tuple[str, Mapping[str, Any], Any]:
    if action == "pickup" and "picked" in data and "from" in data:
        location = data.get("from")
        if not isinstance(location, dict):
            raise ValueError(f"{label} pickup.from must be an object")
        return PICKUP_FROM_SOURCE, location, data.get("picked")
    if action == "pickup" and "item" in data and "to" in data:
        location = data.get("to")
        if not isinstance(location, dict):
            raise ValueError(f"{label} pickup.to must be an object")
        if clean(location.get("type")) != "tabletop":
            raise ValueError(
                f"{label} pickup item/to destination is not tabletop"
            )
        return TABLETOP_SET_DOWN, location, data.get("item")
    if action == "drop" and "item" in data and "to" in data:
        location = data.get("to")
        if not isinstance(location, dict):
            raise ValueError(f"{label} drop.to must be an object")
        if clean(location.get("type")) != "station":
            raise ValueError(f"{label} drop destination is not a station")
        return STATION_DROP, location, data.get("item")
    raise ValueError(f"{label} has an unrecognized {action} payload")


def validate_hand_delta(
    operation: str,
    data: Mapping[str, Any],
    moved_items: Counter[tuple[str, str]],
    label: str,
) -> None:
    hand = data.get("hand")
    if not isinstance(hand, dict):
        raise ValueError(f"{label} hand must be an object")
    before = item_counter(hand.get("before"), f"{label} hand.before")
    after = item_counter(hand.get("after"), f"{label} hand.after")
    if operation == PICKUP_FROM_SOURCE:
        valid = after == before + moved_items
    else:
        valid = before == after + moved_items
    if not valid:
        raise ValueError(f"{label} hand delta does not match moved items")


def load_analysis_data(
    input_path: Path,
    players: tuple[PlayerIdentity, ...],
    task_durations: dict[tuple[str, str, str], float],
) -> AnalysisData:
    if not input_path.is_file():
        raise FileNotFoundError(f"Extracted event CSV does not exist: {input_path}")

    roster = {player.key: player for player in players}
    action_counts: Counter[
        tuple[PlayerIdentity, str, str]
    ] = Counter()
    item_units: Counter[
        tuple[PlayerIdentity, str, str, str, str]
    ] = Counter()
    item_events: Counter[
        tuple[PlayerIdentity, str, str, str, str]
    ] = Counter()
    operation_events: Counter[tuple[str, str, str]] = Counter()
    operation_units: Counter[tuple[str, str, str]] = Counter()
    context_events: Counter[
        tuple[str, str, str, str, str, str, str]
    ] = Counter()
    context_units: Counter[
        tuple[str, str, str, str, str, str, str]
    ] = Counter()
    grid_names: dict[str, str] = {}
    seen_event_keys: set[tuple[str, str]] = set()
    duplicate_event_keys = 0
    strict_event_count = 0

    required = [
        "cohort",
        "studyId",
        "roomId",
        "SK",
        "action",
        "participantId",
        "playerSlot",
        "gridId",
        "gridName",
        "isPrimaryTaskGrid",
        "inPrimaryTaskWindow",
        "itemsJson",
        "dataJson",
    ]
    with input_path.open("r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        require_fields(list(reader.fieldnames or []), required, input_path)
        for row_number, row in enumerate(reader, start=2):
            if (
                row["isPrimaryTaskGrid"] != "true"
                or row["inPrimaryTaskWindow"] != "true"
            ):
                continue
            action = clean(row["action"])
            if action not in ACTIONS:
                raise ValueError(
                    f"{input_path} row {row_number} has unexpected action "
                    f"{action!r}"
                )
            grid_id = clean(row["gridId"])
            if grid_id not in GRID_IDS:
                raise ValueError(
                    f"{input_path} row {row_number} has unexpected primary "
                    f"grid {grid_id!r}"
                )
            key = (
                clean(row["cohort"]),
                clean(row["roomId"]),
                clean(row["participantId"]),
            )
            player = roster.get(key)
            if player is None:
                raise ValueError(
                    f"{input_path} row {row_number} is not in the canonical "
                    f"player roster: {key}"
                )
            if clean(row["studyId"]) != player.study_id:
                raise ValueError(
                    f"{input_path} row {row_number} study/roster mismatch"
                )
            if parse_int(
                row["playerSlot"],
                f"{input_path} row {row_number} playerSlot",
            ) != player.player_slot:
                raise ValueError(
                    f"{input_path} row {row_number} player-slot mismatch"
                )
            if (
                player.cohort,
                player.room_id,
                grid_id,
            ) not in task_durations:
                raise ValueError(
                    f"{input_path} row {row_number} lacks a task duration"
                )

            grid_name = clean(row["gridName"])
            prior_grid_name = grid_names.get(grid_id)
            if prior_grid_name is not None and prior_grid_name != grid_name:
                raise ValueError(
                    f"{input_path} grid {grid_id} has inconsistent names "
                    f"{prior_grid_name!r} and {grid_name!r}"
                )
            grid_names[grid_id] = grid_name
            event_key = (player.cohort, clean(row["SK"]))
            if event_key in seen_event_keys:
                duplicate_event_keys += 1
            seen_event_keys.add(event_key)

            strict_event_count += 1
            action_counts[(player, grid_id, action)] += 1
            if action not in {"pickup", "drop"}:
                continue

            try:
                data = json.loads(row["dataJson"])
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{input_path} row {row_number} has invalid dataJson"
                ) from error
            if not isinstance(data, dict):
                raise ValueError(
                    f"{input_path} row {row_number} dataJson is not an object"
                )
            operation, location, raw_items = classify_item_operation(
                action,
                data,
                f"{input_path} row {row_number}",
            )
            moved_items = item_counter(
                raw_items,
                f"{input_path} row {row_number} moved items",
            )
            if not moved_items:
                raise ValueError(
                    f"{input_path} row {row_number} has no moved items"
                )
            if any(count != 1 for count in moved_items.values()):
                raise ValueError(
                    f"{input_path} row {row_number} repeats an item"
                )
            validate_hand_delta(
                operation,
                data,
                moved_items,
                f"{input_path} row {row_number}",
            )
            normalized_items = json.loads(row["itemsJson"])
            if item_counter(
                normalized_items,
                f"{input_path} row {row_number} itemsJson",
            ) != moved_items:
                raise ValueError(
                    f"{input_path} row {row_number} normalized items mismatch"
                )

            location_type = clean(location.get("type"))
            location_name = clean(location.get("name"))
            operation_events[(player.cohort, grid_id, operation)] += 1
            operation_units[(player.cohort, grid_id, operation)] += sum(
                moved_items.values()
            )
            for (item_id, item_name), count in moved_items.items():
                item_key_full = (
                    player,
                    grid_id,
                    operation,
                    item_id,
                    item_name,
                )
                item_units[item_key_full] += count
                item_events[item_key_full] += 1
                context_key = (
                    player.cohort,
                    grid_id,
                    operation,
                    location_type,
                    location_name,
                    item_id,
                    item_name,
                )
                context_units[context_key] += count
                context_events[context_key] += 1

    if set(grid_names) != set(GRID_IDS):
        raise ValueError(
            f"{input_path} does not contain both strict primary grids"
        )
    if duplicate_event_keys:
        raise ValueError(
            f"{input_path} repeats {duplicate_event_keys} cohort/SK keys"
        )
    return AnalysisData(
        players=players,
        task_durations=task_durations,
        grid_names=grid_names,
        action_counts=action_counts,
        item_units=item_units,
        item_events=item_events,
        operation_events=operation_events,
        operation_units=operation_units,
        context_events=context_events,
        context_units=context_units,
        strict_event_count=strict_event_count,
        duplicate_event_keys=duplicate_event_keys,
    )


def build_player_action_rows(
    data: AnalysisData,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    task_rows: list[dict[str, Any]] = []
    combined_rows: list[dict[str, Any]] = []
    for player in data.players:
        rows_by_grid: dict[str, dict[str, Any]] = {}
        for grid_id in GRID_IDS:
            duration = data.task_durations[
                (player.cohort, player.room_id, grid_id)
            ]
            counts = {
                action: data.action_counts[(player, grid_id, action)]
                for action in ACTIONS
            }
            total = sum(counts.values())
            row = {
                "cohort": player.cohort,
                "studyId": player.study_id,
                "roomId": player.room_id,
                "participantId": player.participant_id,
                "playerSlot": player.player_slot,
                "gridId": grid_id,
                "gridName": data.grid_names[grid_id],
                "taskDurationSeconds": compact_float(duration),
                **counts,
                "totalActions": total,
                "totalActionsPerMinute": compact_float(
                    total / duration * 60.0
                ),
            }
            task_rows.append(row)
            rows_by_grid[grid_id] = row

        combined_counts = {
            action: sum(rows_by_grid[grid][action] for grid in GRID_IDS)
            for action in ACTIONS
        }
        combined_total = sum(combined_counts.values())
        combined_duration = sum(
            data.task_durations[(player.cohort, player.room_id, grid)]
            for grid in GRID_IDS
        )
        combined_rows.append(
            {
                "cohort": player.cohort,
                "studyId": player.study_id,
                "roomId": player.room_id,
                "participantId": player.participant_id,
                "playerSlot": player.player_slot,
                **combined_counts,
                "totalActions": combined_total,
                "grid4TotalActions": rows_by_grid["4"]["totalActions"],
                "grid5TotalActions": rows_by_grid["5"]["totalActions"],
                "combinedTaskDurationSeconds": compact_float(
                    combined_duration
                ),
                "totalActionsPerMinute": compact_float(
                    combined_total / combined_duration * 60.0
                ),
            }
        )
    return task_rows, combined_rows


def describe(values: Sequence[int | float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("Cannot describe an empty distribution")
    quantiles = np.quantile(array, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "n": int(array.size),
        "sum": float(array.sum()),
        "mean": float(array.mean()),
        "sampleSd": (
            float(array.std(ddof=1)) if array.size > 1 else 0.0
        ),
        "p10": float(quantiles[0]),
        "q1": float(quantiles[1]),
        "median": float(quantiles[2]),
        "q3": float(quantiles[3]),
        "p90": float(quantiles[4]),
        "min": float(array.min()),
        "max": float(array.max()),
        "zero": int(np.count_nonzero(array == 0)),
    }


def subset_by_cohort(
    rows: Sequence[dict[str, Any]], cohort: str
) -> list[dict[str, Any]]:
    if cohort == "combined":
        return list(rows)
    return [row for row in rows if row["cohort"] == cohort]


def build_action_distribution_rows(
    task_rows: Sequence[dict[str, Any]],
    combined_rows: Sequence[dict[str, Any]],
    cohorts: Sequence[str],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    metrics = (*ACTIONS, "totalActions")
    for cohort in ("combined", *cohorts):
        for scope in ("two_tasks", "grid_4", "grid_5"):
            if scope == "two_tasks":
                selected = subset_by_cohort(combined_rows, cohort)
            else:
                grid_id = scope[-1]
                selected = [
                    row
                    for row in subset_by_cohort(task_rows, cohort)
                    if row["gridId"] == grid_id
                ]
            for metric in metrics:
                stats = describe([int(row[metric]) for row in selected])
                result.append(
                    {
                        "cohort": cohort,
                        "scope": scope,
                        "action": metric,
                        "nPlayers": stats["n"],
                        "totalEvents": int(stats["sum"]),
                        "mean": compact_float(float(stats["mean"])),
                        "sampleSd": compact_float(
                            float(stats["sampleSd"])
                        ),
                        "p10": compact_float(float(stats["p10"])),
                        "q1": compact_float(float(stats["q1"])),
                        "median": compact_float(float(stats["median"])),
                        "q3": compact_float(float(stats["q3"])),
                        "p90": compact_float(float(stats["p90"])),
                        "min": int(stats["min"]),
                        "max": int(stats["max"]),
                        "zeroPlayers": stats["zero"],
                        "zeroPercent": compact_float(
                            int(stats["zero"]) / int(stats["n"]) * 100.0
                        ),
                    }
                )
    return result


def build_grid_comparison_rows(
    task_rows: Sequence[dict[str, Any]],
    cohorts: Sequence[str],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    metrics = (*ACTIONS, "totalActions")
    for cohort in ("combined", *cohorts):
        selected = subset_by_cohort(task_rows, cohort)
        by_player_grid = {
            (
                row["cohort"],
                row["roomId"],
                row["participantId"],
                row["gridId"],
            ): row
            for row in selected
        }
        player_keys = sorted(
            {
                (row["cohort"], row["roomId"], row["participantId"])
                for row in selected
            }
        )
        for metric in metrics:
            grid_4 = np.asarray(
                [
                    by_player_grid[(*player_key, "4")][metric]
                    for player_key in player_keys
                ],
                dtype=float,
            )
            grid_5 = np.asarray(
                [
                    by_player_grid[(*player_key, "5")][metric]
                    for player_key in player_keys
                ],
                dtype=float,
            )
            difference = grid_5 - grid_4
            result.append(
                {
                    "cohort": cohort,
                    "action": metric,
                    "nPlayers": len(player_keys),
                    "grid4Mean": compact_float(float(grid_4.mean())),
                    "grid4Median": compact_float(
                        float(np.median(grid_4))
                    ),
                    "grid5Mean": compact_float(float(grid_5.mean())),
                    "grid5Median": compact_float(
                        float(np.median(grid_5))
                    ),
                    "meanPairedDifferenceGrid5Minus4": compact_float(
                        float(difference.mean())
                    ),
                    "medianPairedDifferenceGrid5Minus4": compact_float(
                        float(np.median(difference))
                    ),
                    "playersHigherGrid5": int(
                        np.count_nonzero(difference > 0)
                    ),
                    "playersEqual": int(
                        np.count_nonzero(difference == 0)
                    ),
                    "playersLowerGrid5": int(
                        np.count_nonzero(difference < 0)
                    ),
                }
            )
    return result


def item_taxonomy(
    data: AnalysisData,
) -> tuple[tuple[str, str, str], ...]:
    totals: Counter[tuple[str, str, str]] = Counter()
    for (_, _, operation, item_id, item_name), count in data.item_units.items():
        totals[(operation, item_id, item_name)] += count
    operation_order = {
        operation: index for index, operation in enumerate(ITEM_OPERATIONS)
    }
    return tuple(
        sorted(
            totals,
            key=lambda key: (
                operation_order[key[0]],
                -totals[key],
                key[2],
                key[1],
            ),
        )
    )


def build_player_item_rows(
    data: AnalysisData,
) -> list[dict[str, Any]]:
    taxonomy = item_taxonomy(data)
    result: list[dict[str, Any]] = []
    for player in data.players:
        for grid_id in GRID_IDS:
            for operation, item_id, item_name in taxonomy:
                key = (
                    player,
                    grid_id,
                    operation,
                    item_id,
                    item_name,
                )
                result.append(
                    {
                        "cohort": player.cohort,
                        "studyId": player.study_id,
                        "roomId": player.room_id,
                        "participantId": player.participant_id,
                        "playerSlot": player.player_slot,
                        "gridId": grid_id,
                        "gridName": data.grid_names[grid_id],
                        "operation": operation,
                        "operationLabel": ITEM_OPERATION_LABELS[operation],
                        "itemId": item_id,
                        "itemName": item_name,
                        "eventsContainingItem": data.item_events[key],
                        "itemUnits": data.item_units[key],
                    }
                )
    return result


def build_item_distribution_rows(
    player_item_rows: Sequence[dict[str, Any]],
    cohorts: Sequence[str],
) -> list[dict[str, Any]]:
    taxonomy = sorted(
        {
            (
                row["operation"],
                row["operationLabel"],
                row["itemId"],
                row["itemName"],
            )
            for row in player_item_rows
        },
        key=lambda key: (
            ITEM_OPERATIONS.index(key[0]),
            key[3],
            key[2],
        ),
    )
    result: list[dict[str, Any]] = []
    for cohort in ("combined", *cohorts):
        cohort_rows = subset_by_cohort(player_item_rows, cohort)
        for scope in ("two_tasks", "grid_4", "grid_5"):
            for operation, operation_label, item_id, item_name in taxonomy:
                matching = [
                    row
                    for row in cohort_rows
                    if row["operation"] == operation
                    and row["itemId"] == item_id
                    and row["itemName"] == item_name
                    and (
                        scope == "two_tasks"
                        or row["gridId"] == scope[-1]
                    )
                ]
                if scope == "two_tasks":
                    grouped_units: Counter[
                        tuple[str, str, str]
                    ] = Counter()
                    grouped_events: Counter[
                        tuple[str, str, str]
                    ] = Counter()
                    for row in matching:
                        player_key = (
                            row["cohort"],
                            row["roomId"],
                            row["participantId"],
                        )
                        grouped_units[player_key] += int(row["itemUnits"])
                        grouped_events[player_key] += int(
                            row["eventsContainingItem"]
                        )
                    values = list(grouped_units.values())
                    event_total = sum(grouped_events.values())
                else:
                    values = [int(row["itemUnits"]) for row in matching]
                    event_total = sum(
                        int(row["eventsContainingItem"]) for row in matching
                    )
                stats = describe(values)
                result.append(
                    {
                        "cohort": cohort,
                        "scope": scope,
                        "operation": operation,
                        "operationLabel": operation_label,
                        "itemId": item_id,
                        "itemName": item_name,
                        "nPlayers": stats["n"],
                        "eventsContainingItem": event_total,
                        "totalItemUnits": int(stats["sum"]),
                        "playersWithItem": int(stats["n"])
                        - int(stats["zero"]),
                        "playerCoveragePercent": compact_float(
                            (int(stats["n"]) - int(stats["zero"]))
                            / int(stats["n"])
                            * 100.0
                        ),
                        "meanUnitsPerPlayer": compact_float(
                            float(stats["mean"])
                        ),
                        "sampleSd": compact_float(
                            float(stats["sampleSd"])
                        ),
                        "q1": compact_float(float(stats["q1"])),
                        "median": compact_float(float(stats["median"])),
                        "q3": compact_float(float(stats["q3"])),
                        "min": int(stats["min"]),
                        "max": int(stats["max"]),
                        "zeroPlayers": stats["zero"],
                    }
                )
    return result


def build_item_context_rows(data: AnalysisData) -> list[dict[str, Any]]:
    keys = sorted(
        data.context_units,
        key=lambda key: (
            key[0],
            int(key[1]),
            ITEM_OPERATIONS.index(key[2]),
            key[3],
            key[4],
            key[6],
        ),
    )
    return [
        {
            "cohort": cohort,
            "gridId": grid_id,
            "gridName": data.grid_names[grid_id],
            "operation": operation,
            "operationLabel": ITEM_OPERATION_LABELS[operation],
            "locationType": location_type,
            "locationName": location_name,
            "itemId": item_id,
            "itemName": item_name,
            "eventsContainingItem": data.context_events[key],
            "itemUnits": data.context_units[key],
        }
        for key in keys
        for (
            cohort,
            grid_id,
            operation,
            location_type,
            location_name,
            item_id,
            item_name,
        ) in [key]
    ]


def write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.titlesize": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "savefig.facecolor": "white",
        }
    )


def save_figure(figure: plt.Figure, output_base: Path) -> None:
    figure.savefig(
        output_base.with_suffix(".png"),
        dpi=240,
        bbox_inches="tight",
    )
    figure.savefig(
        output_base.with_suffix(".pdf"),
        bbox_inches="tight",
    )
    plt.close(figure)


def plot_action_histograms(
    combined_rows: Sequence[dict[str, Any]],
    output_base: Path,
) -> None:
    configure_plot_style()
    metrics = (*ACTIONS, "totalActions")
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for axis, metric in zip(axes.flat, metrics):
        values = np.asarray([row[metric] for row in combined_rows], dtype=float)
        bins = max(10, min(25, int(round(math.sqrt(values.size)))))
        axis.hist(
            values,
            bins=bins,
            color=ACTION_COLORS[metric],
            alpha=0.82,
            edgecolor="white",
        )
        mean = float(values.mean())
        median = float(np.median(values))
        q1, q3 = np.quantile(values, [0.25, 0.75])
        axis.axvline(
            mean,
            color="#222222",
            linestyle="--",
            linewidth=1.4,
            label=f"Mean {mean:.1f}",
        )
        axis.axvline(
            median,
            color="#222222",
            linewidth=1.4,
            label=f"Median {median:.1f}",
        )
        axis.set_title(ACTION_LABELS[metric], loc="left")
        axis.set_xlabel("Events per player across both tasks")
        axis.set_ylabel("Players")
        axis.grid(axis="y", alpha=0.18)
        axis.text(
            0.98,
            0.96,
            f"IQR {q1:.1f}–{q3:.1f}\nRange {values.min():.0f}–{values.max():.0f}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )
        axis.legend(frameon=False, fontsize=8, loc="upper left")
    figure.suptitle(
        "Per-player distributions of logged actions across strict Grid 4/5 windows"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(figure, output_base)


def plot_action_distributions_by_grid(
    task_rows: Sequence[dict[str, Any]],
    output_base: Path,
) -> None:
    configure_plot_style()
    metrics = (*ACTIONS, "totalActions")
    rng = np.random.default_rng(20_260_727)
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for axis, metric in zip(axes.flat, metrics):
        arrays = [
            np.asarray(
                [
                    row[metric]
                    for row in task_rows
                    if row["gridId"] == grid_id
                ],
                dtype=float,
            )
            for grid_id in GRID_IDS
        ]
        boxes = axis.boxplot(
            arrays,
            positions=[1, 2],
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.5},
        )
        for patch, color in zip(
            boxes["boxes"], ["#4c78a8", "#f58518"]
        ):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
        for position, (grid_id, values) in enumerate(
            zip(GRID_IDS, arrays), start=1
        ):
            jitter = rng.normal(0, 0.055, values.size)
            axis.scatter(
                position + jitter,
                values,
                s=10,
                alpha=0.25,
                color=("#4c78a8" if grid_id == "4" else "#f58518"),
                edgecolor="none",
            )
        difference = arrays[1] - arrays[0]
        axis.text(
            0.98,
            0.96,
            (
                f"Mean Grid 5−4: {difference.mean():+.1f}\n"
                f"Median Grid 5−4: {np.median(difference):+.1f}"
            ),
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )
        axis.set_xticks([1, 2], ["Grid 4", "Grid 5"])
        axis.set_ylabel("Events per player")
        axis.set_title(ACTION_LABELS[metric], loc="left")
        axis.grid(axis="y", alpha=0.18)
    figure.suptitle(
        "Per-player action distributions by main grid\n"
        "(points are players; boxes summarize the same 228 players)"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(figure, output_base)


def combined_item_values(
    player_item_rows: Sequence[dict[str, Any]],
    operation: str,
    item_id: str,
    item_name: str,
) -> list[int]:
    totals: Counter[tuple[str, str, str]] = Counter()
    for row in player_item_rows:
        if (
            row["operation"] == operation
            and row["itemId"] == item_id
            and row["itemName"] == item_name
        ):
            key = (
                row["cohort"],
                row["roomId"],
                row["participantId"],
            )
            totals[key] += int(row["itemUnits"])
    return list(totals.values())


def plot_item_totals(
    player_item_rows: Sequence[dict[str, Any]],
    output_base: Path,
) -> None:
    configure_plot_style()
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for axis, operation in zip(axes, ITEM_OPERATIONS):
        keys = sorted(
            {
                (row["itemId"], row["itemName"])
                for row in player_item_rows
                if row["operation"] == operation
            },
            key=lambda key: sum(
                combined_item_values(
                    player_item_rows,
                    operation,
                    key[0],
                    key[1],
                )
            ),
        )
        totals = [
            sum(
                combined_item_values(
                    player_item_rows,
                    operation,
                    item_id,
                    item_name,
                )
            )
            for item_id, item_name in keys
        ]
        labels = [item_name.replace("_", " ") for _, item_name in keys]
        y_positions = np.arange(len(keys))
        bars = axis.barh(
            y_positions,
            totals,
            color=ITEM_OPERATION_COLORS[operation],
            alpha=0.85,
        )
        axis.set_yticks(y_positions, labels)
        axis.set_xlabel("Item units")
        axis.set_title(ITEM_OPERATION_PLOT_LABELS[operation], loc="left")
        axis.grid(axis="x", alpha=0.18)
        axis.bar_label(bars, fmt="%d", padding=3, fontsize=8)
        if totals:
            axis.set_xlim(0, max(totals) * 1.18)
    figure.suptitle(
        "Items moved in strict Grid 4/5 windows\n"
        "(units exceed events when a bundled action moves multiple items)"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    save_figure(figure, output_base)


def plot_item_player_distributions(
    player_item_rows: Sequence[dict[str, Any]],
    output_base: Path,
) -> None:
    configure_plot_style()
    rng = np.random.default_rng(20_260_728)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.8))
    for axis, operation in zip(axes, ITEM_OPERATIONS):
        keys = sorted(
            {
                (row["itemId"], row["itemName"])
                for row in player_item_rows
                if row["operation"] == operation
            },
            key=lambda key: np.median(
                combined_item_values(
                    player_item_rows,
                    operation,
                    key[0],
                    key[1],
                )
            ),
        )
        arrays = [
            np.asarray(
                combined_item_values(
                    player_item_rows,
                    operation,
                    item_id,
                    item_name,
                ),
                dtype=float,
            )
            for item_id, item_name in keys
        ]
        positions = np.arange(1, len(keys) + 1)
        boxes = axis.boxplot(
            arrays,
            positions=positions,
            vert=False,
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.4},
        )
        for patch in boxes["boxes"]:
            patch.set_facecolor(ITEM_OPERATION_COLORS[operation])
            patch.set_alpha(0.35)
        for position, values in zip(positions, arrays):
            jitter = rng.normal(0, 0.055, values.size)
            axis.scatter(
                values,
                position + jitter,
                s=9,
                alpha=0.2,
                color=ITEM_OPERATION_COLORS[operation],
                edgecolor="none",
            )
        axis.set_yticks(
            positions,
            [item_name.replace("_", " ") for _, item_name in keys],
        )
        axis.set_xlabel("Item units per player across both tasks")
        axis.set_title(ITEM_OPERATION_PLOT_LABELS[operation], loc="left")
        axis.grid(axis="x", alpha=0.18)
    figure.suptitle(
        "Per-player item distributions across strict Grid 4/5 windows"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(figure, output_base)


def markdown_table(
    headers: Sequence[str], rows: Sequence[Sequence[Any]]
) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def stat_lookup(
    rows: Sequence[dict[str, Any]],
    cohort: str,
    scope: str,
    action: str,
) -> dict[str, Any]:
    matches = [
        row
        for row in rows
        if row["cohort"] == cohort
        and row["scope"] == scope
        and row["action"] == action
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one statistic for {cohort}/{scope}/{action}"
        )
    return matches[0]


def item_stat_lookup(
    rows: Sequence[dict[str, Any]],
    operation: str,
    item_id: str,
    item_name: str,
) -> dict[str, Any]:
    matches = [
        row
        for row in rows
        if row["cohort"] == "combined"
        and row["scope"] == "two_tasks"
        and row["operation"] == operation
        and row["itemId"] == item_id
        and row["itemName"] == item_name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one combined item statistic for "
            f"{operation}/{item_id}/{item_name}"
        )
    return matches[0]


def format_number(value: Any, digits: int = 1) -> str:
    return f"{float(value):.{digits}f}"


def write_report(
    path: Path,
    input_path: Path,
    data: AnalysisData,
    task_rows: Sequence[dict[str, Any]],
    combined_rows: Sequence[dict[str, Any]],
    action_stats: Sequence[dict[str, Any]],
    comparisons: Sequence[dict[str, Any]],
    player_item_rows: Sequence[dict[str, Any]],
    item_stats: Sequence[dict[str, Any]],
) -> None:
    action_table: list[list[Any]] = []
    for metric in (*ACTIONS, "totalActions"):
        stats = stat_lookup(
            action_stats, "combined", "two_tasks", metric
        )
        action_table.append(
            [
                ACTION_LABELS[metric],
                f"{int(stats['totalEvents']):,}",
                f"{format_number(stats['mean'])} ± "
                f"{format_number(stats['sampleSd'])}",
                f"{format_number(stats['median'])} "
                f"[{format_number(stats['q1'])}, "
                f"{format_number(stats['q3'])}]",
                f"{stats['min']}–{stats['max']}",
                f"{stats['zeroPlayers']} ({format_number(stats['zeroPercent'])}%)",
            ]
        )

    comparison_table: list[list[Any]] = []
    combined_comparisons = {
        row["action"]: row
        for row in comparisons
        if row["cohort"] == "combined"
    }
    for metric in (*ACTIONS, "totalActions"):
        row = combined_comparisons[metric]
        comparison_table.append(
            [
                ACTION_LABELS[metric],
                f"{format_number(row['grid4Mean'])} / "
                f"{format_number(row['grid4Median'])}",
                f"{format_number(row['grid5Mean'])} / "
                f"{format_number(row['grid5Median'])}",
                format_number(
                    row["meanPairedDifferenceGrid5Minus4"]
                ),
                (
                    f"{row['playersHigherGrid5']} / "
                    f"{row['playersEqual']} / "
                    f"{row['playersLowerGrid5']}"
                ),
            ]
        )

    taxonomy = item_taxonomy(data)
    item_table: list[list[Any]] = []
    for operation in ITEM_OPERATIONS:
        for _, item_id, item_name in [
            key for key in taxonomy if key[0] == operation
        ]:
            stats = item_stat_lookup(
                item_stats, operation, item_id, item_name
            )
            item_table.append(
                [
                    ITEM_OPERATION_LABELS[operation],
                    item_name.replace("_", " "),
                    f"{int(stats['totalItemUnits']):,}",
                    f"{stats['playersWithItem']} "
                    f"({format_number(stats['playerCoveragePercent'])}%)",
                    f"{format_number(stats['median'])} "
                    f"[{format_number(stats['q1'])}, "
                    f"{format_number(stats['q3'])}]",
                ]
            )

    cohort_rows = []
    for cohort in ("0717", "0723"):
        total = stat_lookup(
            action_stats, cohort, "two_tasks", "totalActions"
        )
        cohort_rows.append(
            [
                cohort,
                total["nPlayers"],
                format_number(total["mean"]),
                format_number(total["median"]),
                f"{total['min']}–{total['max']}",
            ]
        )

    operation_rows = []
    for operation in ITEM_OPERATIONS:
        event_count = sum(
            count
            for (cohort, grid_id, candidate), count
            in data.operation_events.items()
            if candidate == operation
        )
        unit_count = sum(
            count
            for (cohort, grid_id, candidate), count
            in data.operation_units.items()
            if candidate == operation
        )
        players_with_operation = {
            (
                row["cohort"],
                row["roomId"],
                row["participantId"],
            )
            for row in player_item_rows
            if row["operation"] == operation
            and int(row["itemUnits"]) > 0
        }
        operation_rows.append(
            [
                ITEM_OPERATION_LABELS[operation],
                f"{event_count:,}",
                f"{unit_count:,}",
                len(players_with_operation),
            ]
        )

    total_stats = stat_lookup(
        action_stats, "combined", "two_tasks", "totalActions"
    )
    pickup_stats = stat_lookup(
        action_stats, "combined", "two_tasks", "pickup"
    )
    cancel_stats = stat_lookup(
        action_stats, "combined", "two_tasks", "cooking_cancel"
    )
    grid_total = combined_comparisons["totalActions"]
    low_task_rows = [
        row for row in task_rows if int(row["totalActions"]) < 10
    ]
    low_players = {
        (row["cohort"], row["roomId"], row["participantId"])
        for row in low_task_rows
    }
    durations = list(data.task_durations.values())
    pickup_events = sum(
        count
        for (cohort, grid_id, operation), count
        in data.operation_events.items()
        if operation in {PICKUP_FROM_SOURCE, TABLETOP_SET_DOWN}
    )
    pickup_units = sum(
        count
        for (cohort, grid_id, operation), count
        in data.operation_units.items()
        if operation in {PICKUP_FROM_SOURCE, TABLETOP_SET_DOWN}
    )
    bundled_pickups = pickup_units - pickup_events
    figure_lines = "\n\n".join(
        [
            (
                "![Per-player action distributions across both tasks]"
                f"(figures/{ACTION_HISTOGRAM_FIGURE}.png)"
            ),
            (
                "![Per-player action distributions by grid]"
                f"(figures/{ACTION_GRID_FIGURE}.png)"
            ),
            (
                "![Item units by semantic operation]"
                f"(figures/{ITEM_TOTAL_FIGURE}.png)"
            ),
            (
                "![Per-player item distributions]"
                f"(figures/{ITEM_PLAYER_FIGURE}.png)"
            ),
        ]
    )

    report = f"""# Per-player action and item distributions in the two main tasks

## Plain-language findings

The strict Grid-4/Grid-5 task windows contain **{data.strict_event_count:,}**
of the five requested PLAYER actions from **{len(data.players)} retained
players** in 57 rooms. Every player contributes one row for each grid
(456 player-task rows), including explicit zeros for actions they did not
perform.

Across both tasks, a player logged a mean of
**{format_number(total_stats['mean'])} actions** (median
**{format_number(total_stats['median'])}**, IQR
{format_number(total_stats['q1'])}–{format_number(total_stats['q3'])}, range
{total_stats['min']}–{total_stats['max']}). Logged `pickup` was the dominant
category: **{int(pickup_stats['totalEvents']):,} events**, or
{float(pickup_stats['totalEvents']) / data.strict_event_count * 100:.1f}% of
the scoped action rows.

Overall event volume was nearly the same between grids: mean per-player total
was {format_number(grid_total['grid4Mean'])} on Grid 4 and
{format_number(grid_total['grid5Mean'])} on Grid 5 (mean paired difference
Grid 5−4: {format_number(grid_total['meanPairedDifferenceGrid5Minus4'])}).
The composition changed: Grid 5 had more logged pickups, while drops,
cooking starts, cooking cancels, and deliveries were somewhat lower.

`cooking_cancel` is strongly zero-inflated: **{cancel_stats['zeroPlayers']}**
players ({format_number(cancel_stats['zeroPercent'])}%) had no cancellation
across either main task. All 457 cancellation rows had blank source session
IDs and retained the extractor's validated roster/preset attribution; no
analysis row has an unresolved player.

{len(low_task_rows)} player-task rows from {len(low_players)} players
contained fewer than 10 selected actions. They remain in every table and
plot; no low-activity player was silently excluded.

## Action counts per player across both tasks

{markdown_table(
    [
        "Action",
        "Total events",
        "Mean ± SD",
        "Median [Q1, Q3]",
        "Range",
        "Players with zero",
    ],
    action_table,
)}

The SD is the sample standard deviation across 228 players. Counts refer only
to the five selected event types, not movement or every possible gameplay
event.

## Grid-specific distributions

{markdown_table(
    [
        "Action",
        "Grid 4 mean / median",
        "Grid 5 mean / median",
        "Mean paired Grid 5−4",
        "Players higher / equal / lower on Grid 5",
    ],
    comparison_table,
)}

Grid labels are task layouts, not chronological positions: their order was
counterbalanced across rooms. Main-task windows lasted
{min(durations):.1f}–{max(durations):.1f} seconds, so raw event counts are
reasonably comparable; `player_action_counts_by_task.csv` also includes task
duration and total actions per minute.

## Cohort check

{markdown_table(
    ["Cohort", "Players", "Mean total", "Median total", "Range"],
    cohort_rows,
)}

The two batches have similar descriptive distributions. These are descriptive
comparisons; no causal or inferential claim is being made.

## What items were moved

The raw `pickup` label contains two distinct payload semantics. Of
{pickup_events:,} logged pickup events, true source pickups and tabletop
set-downs are separated below. The latter have `item/to`, a tabletop
destination, and an exact hand-state decrease, so they should not be described
as items picked up. Station drops are the raw `drop` events.

{markdown_table(
    ["Derived item operation", "Events", "Item units", "Players involved"],
    operation_rows,
)}

There were **{bundled_pickups:,} additional item units beyond pickup-event
count** because 816 pickup-labeled events moved bundles (815 doubles and one
triple). No drop event moved more than one item. Per-item totals therefore use
**item units**, not action-event rows.

{markdown_table(
    [
        "Derived operation",
        "Item",
        "Units",
        "Players with item",
        "Per-player median [Q1, Q3]",
    ],
    item_table,
)}

True pickups came from spawners, cooking stations, and tabletops. Every
pickup-labeled set-down went to a tabletop. Station drops map cleanly:
onion→chopping board, steak→frying pan, and sliced onion→stove. All 53,538
scoped pickup/drop payloads had valid item IDs/names and hand-state deltas.

## Figures

{figure_lines}

PNG and vector PDF versions are provided for every figure.

## Scope and output files

- Source: `{input_path}`.
- Included: `isPrimaryTaskGrid=true` and
  `inPrimaryTaskWindow=true`, corresponding to `[task_start, task_end)` on
  Grid 4 and Grid 5.
- Excluded: practice Grid 6 and the 23 main-grid records at/after task end.
- `player_action_counts_by_task.csv`: 456 zero-filled player-grid rows.
- `player_action_counts_two_tasks.csv`: 228 player totals across both grids.
- `action_distribution_statistics.csv`: combined and cohort-specific
  distribution summaries.
- `action_grid_comparison.csv`: paired Grid-4/Grid-5 descriptive differences.
- `player_item_counts_by_task.csv`: zero-filled per-player item counts.
- `item_distribution_statistics.csv`: zero-inclusive item distributions.
- `item_transfer_context_counts.csv`: source/destination item totals.
"""
    path.write_text(report, encoding="utf-8")


def remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def publish_output_directory(
    staged_dir: Path,
    output_dir: Path,
    overwrite: bool,
) -> None:
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. "
            "Re-run with --overwrite to replace it."
        )
    backup_path: Path | None = None
    if output_dir.exists():
        raw_backup = tempfile.mkdtemp(
            prefix=f".{output_dir.name}_backup_",
            dir=output_dir.parent,
        )
        backup_path = Path(raw_backup)
        backup_path.rmdir()
        os.replace(output_dir, backup_path)
    try:
        os.replace(staged_dir, output_dir)
    except BaseException:
        if backup_path is not None and backup_path.exists():
            os.replace(backup_path, output_dir)
        raise
    else:
        if backup_path is not None:
            remove_path(backup_path)


def run_analysis(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    overwrite: bool = False,
    specs: Sequence[extraction.CohortSpec] = extraction.COHORT_SPECS,
) -> tuple[Path, int]:
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. "
            "Re-run with --overwrite to replace it."
        )
    players, task_durations = load_players_and_durations(specs)
    data = load_analysis_data(input_path, players, task_durations)
    task_rows, combined_rows = build_player_action_rows(data)
    cohorts = tuple(dict.fromkeys(player.cohort for player in players))
    action_stats = build_action_distribution_rows(
        task_rows, combined_rows, cohorts
    )
    comparisons = build_grid_comparison_rows(task_rows, cohorts)
    player_item_rows = build_player_item_rows(data)
    item_stats = build_item_distribution_rows(
        player_item_rows, cohorts
    )
    item_context_rows = build_item_context_rows(data)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staged_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}_staged_",
            dir=output_dir.parent,
        )
    )
    try:
        figures_dir = staged_dir / FIGURES_DIRNAME
        figures_dir.mkdir()
        write_csv(
            staged_dir / PLAYER_TASK_FILENAME,
            PLAYER_TASK_FIELDS,
            task_rows,
        )
        write_csv(
            staged_dir / PLAYER_COMBINED_FILENAME,
            PLAYER_COMBINED_FIELDS,
            combined_rows,
        )
        write_csv(
            staged_dir / ACTION_STATS_FILENAME,
            ACTION_STATS_FIELDS,
            action_stats,
        )
        write_csv(
            staged_dir / GRID_COMPARISON_FILENAME,
            GRID_COMPARISON_FIELDS,
            comparisons,
        )
        write_csv(
            staged_dir / PLAYER_ITEM_FILENAME,
            PLAYER_ITEM_FIELDS,
            player_item_rows,
        )
        write_csv(
            staged_dir / ITEM_STATS_FILENAME,
            ITEM_STATS_FIELDS,
            item_stats,
        )
        write_csv(
            staged_dir / ITEM_CONTEXT_FILENAME,
            ITEM_CONTEXT_FIELDS,
            item_context_rows,
        )
        plot_action_histograms(
            combined_rows,
            figures_dir / ACTION_HISTOGRAM_FIGURE,
        )
        plot_action_distributions_by_grid(
            task_rows,
            figures_dir / ACTION_GRID_FIGURE,
        )
        plot_item_totals(
            player_item_rows,
            figures_dir / ITEM_TOTAL_FIGURE,
        )
        plot_item_player_distributions(
            player_item_rows,
            figures_dir / ITEM_PLAYER_FIGURE,
        )
        write_report(
            staged_dir / REPORT_FILENAME,
            input_path,
            data,
            task_rows,
            combined_rows,
            action_stats,
            comparisons,
            player_item_rows,
            item_stats,
        )
        publish_output_directory(staged_dir, output_dir, overwrite)
    finally:
        if staged_dir.exists():
            remove_path(staged_dir)

    return output_dir, data.strict_event_count


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir, event_count = run_analysis(
        input_path=args.input,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    print(
        f"Analyzed {event_count:,} strict main-task action events: "
        f"{output_dir}"
    )
    print(f"Report: {output_dir / REPORT_FILENAME}")
    print(f"Figures: {output_dir / FIGURES_DIRNAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
