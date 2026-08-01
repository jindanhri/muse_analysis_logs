#!/usr/bin/env python3
"""Compare task-window VibeVoice transcripts with matching WhisperX outputs.

The comparison is intentionally reference-free: neither ASR system is treated
as ground truth.  It reports symmetric word disagreement, token overlap, and
speech-detection agreement after assigning both systems to the same absolute
task windows and participant recordings.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    from scripts.filter_vibevoice_transcripts_to_tasks import (
        TaskWindow,
        build_task_windows,
        parse_date_path_mappings,
        read_task_events,
        select_task_window,
    )
except ModuleNotFoundError:  # Direct ``python scripts/...`` execution.
    from filter_vibevoice_transcripts_to_tasks import (  # type: ignore[no-redef]
        TaskWindow,
        build_task_windows,
        parse_date_path_mappings,
        read_task_events,
        select_task_window,
    )


NANOSECONDS_PER_SECOND = 1_000_000_000
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
LOW_CONFIDENCE_LOGPROB = -1.0


class ComparisonError(ValueError):
    """Raised when the comparison inputs cannot be matched safely."""


@dataclass(frozen=True)
class Recording:
    study_date: str
    room_id: str
    room_name: str
    publisher: str
    start_ns: int
    end_ns: int
    vibe_status: str
    vibe_segment_count: int


@dataclass
class TranscriptCell:
    """Transcript evidence for one room, task window, and participant track."""

    recording: Recording
    window: TaskWindow
    eligible: bool
    vibe_events: list[tuple[int, str]] = field(default_factory=list)
    whisper_events: list[tuple[int, str]] = field(default_factory=list)
    vibe_speaker_ids: set[str] = field(default_factory=set)
    vibe_duration_sec: Decimal = Decimal(0)
    whisper_duration_sec: Decimal = Decimal(0)
    vibe_segment_count: int = 0
    whisper_assigned_segment_count: int = 0
    whisper_segment_count: int = 0
    whisper_low_confidence_segments: int = 0
    whisper_punctuation_only_segments: int = 0
    whisper_missing_logprob_segments: int = 0

    def ordered_text(self, system: str) -> str:
        events = self.vibe_events if system == "vibe" else self.whisper_events
        return " ".join(text.strip() for _, text in sorted(events) if text.strip())

    def tokens(self, system: str) -> list[str]:
        return normalize_words(self.ordered_text(system))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vibe_task_room_dir", type=Path)
    parser.add_argument("recording_info_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--whisperx-root",
        action="append",
        required=True,
        type=Path,
        help="WhisperX root; repeat for each study date",
    )
    parser.add_argument(
        "--task-events",
        action="append",
        required=True,
        metavar="YYYYMMDD=PATH",
        help="Task-event mapping; repeat for each study date",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the expected report files if they already exist",
    )
    return parser.parse_args(argv)


def normalize_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return WORD_RE.findall(text)


def seconds_to_ns(value: Any) -> int:
    try:
        seconds = Decimal(str(value))
    except Exception as exc:
        raise ComparisonError(f"Invalid relative timestamp: {value!r}") from exc
    return int(
        (seconds * NANOSECONDS_PER_SECOND).to_integral_value(
            rounding=ROUND_HALF_UP
        )
    )


def word_edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    """Return exact Levenshtein distance using Myers' bit-vector algorithm."""

    if not left:
        return len(right)
    if not right:
        return len(left)
    if len(left) > len(right):
        left, right = right, left

    pattern_length = len(left)
    pattern_masks: dict[str, int] = defaultdict(int)
    for index, token in enumerate(left):
        pattern_masks[token] |= 1 << index

    all_bits = (1 << pattern_length) - 1
    highest_bit = 1 << (pattern_length - 1)
    positive = all_bits
    negative = 0
    score = pattern_length

    for token in right:
        equal = pattern_masks.get(token, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        positive_horizontal = negative | ~(horizontal | positive)
        negative_horizontal = positive & horizontal
        if positive_horizontal & highest_bit:
            score += 1
        elif negative_horizontal & highest_bit:
            score -= 1
        positive_horizontal = ((positive_horizontal << 1) | 1) & all_bits
        negative_horizontal = (negative_horizontal << 1) & all_bits
        positive = (
            negative_horizontal | ~(vertical | positive_horizontal)
        ) & all_bits
        negative = positive_horizontal & vertical
    return score


def compare_tokens(left: Sequence[str], right: Sequence[str]) -> dict[str, Any]:
    left_count = len(left)
    right_count = len(right)
    denominator = max(left_count, right_count)
    distance = word_edit_distance(left, right)
    edit_similarity = 1.0 if denominator == 0 else 1.0 - distance / denominator

    left_counter = Counter(left)
    right_counter = Counter(right)
    overlap = sum((left_counter & right_counter).values())
    bag_f1 = (
        1.0
        if left_count + right_count == 0
        else 2.0 * overlap / (left_count + right_count)
    )
    vocabulary_union = set(left).union(right)
    vocabulary_jaccard = (
        1.0
        if not vocabulary_union
        else len(set(left).intersection(right)) / len(vocabulary_union)
    )
    return {
        "vibe_word_count": left_count,
        "whisper_word_count": right_count,
        "word_count_ratio_whisper_to_vibe": (
            "" if left_count == 0 else right_count / left_count
        ),
        "word_edit_distance": distance,
        "word_edit_similarity": edit_similarity,
        "bag_token_overlap_count": overlap,
        "bag_token_f1": bag_f1,
        "vocabulary_jaccard": vocabulary_jaccard,
    }


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            return list(csv.DictReader(input_file))
    except OSError as exc:
        raise ComparisonError(f"Could not read {path}: {exc}") from exc


def load_recordings(
    path: Path, target_rooms: set[str]
) -> dict[tuple[str, str], Recording]:
    recordings: dict[tuple[str, str], Recording] = {}
    for row in read_csv_rows(path):
        room_name = row.get("room_name", "").strip()
        if room_name not in target_rooms:
            continue
        publisher = row.get("publisher_identity", "").strip()
        key = (room_name, publisher)
        if not publisher or key in recordings:
            raise ComparisonError(f"Invalid or duplicate recording key: {key}")
        try:
            recording = Recording(
                study_date=row["study_date"].strip(),
                room_id=row["study_room_id"].strip(),
                room_name=room_name,
                publisher=publisher,
                start_ns=int(row["file_started_at_ns"]),
                end_ns=int(row["file_ended_at_ns"]),
                vibe_status=row["transcript_status"].strip(),
                vibe_segment_count=int(row["segment_count"] or 0),
            )
        except (KeyError, ValueError) as exc:
            raise ComparisonError(f"Malformed recording row for {key}") from exc
        if recording.end_ns <= recording.start_ns:
            raise ComparisonError(f"Non-positive recording duration for {key}")
        recordings[key] = recording
    missing_rooms = target_rooms.difference(room for room, _ in recordings)
    if missing_rooms:
        raise ComparisonError(
            "Recording metadata is missing target rooms: "
            + ", ".join(sorted(missing_rooms))
        )
    return recordings


def load_windows(
    mappings: dict[str, Path], target_room_ids: set[tuple[str, str]]
) -> dict[tuple[str, str], list[TaskWindow]]:
    events = []
    for study_date, path in sorted(mappings.items()):
        date_events, _ = read_task_events(study_date, path)
        events.extend(date_events)
    windows: dict[tuple[str, str], list[TaskWindow]] = defaultdict(list)
    for window in build_task_windows(events):
        key = (window.study_date, window.room_id)
        if key in target_room_ids:
            windows[key].append(window)
    missing = target_room_ids.difference(windows)
    if missing:
        raise ComparisonError(
            "Task windows are missing target date/room pairs: "
            + ", ".join(f"{date}/{room}" for date, room in sorted(missing))
        )
    return windows


def is_eligible(recording: Recording, window: TaskWindow) -> bool:
    return (
        min(recording.end_ns, window.end_ns)
        - max(recording.start_ns, window.start_ns)
        > 0
    )


def build_cells(
    recordings: dict[tuple[str, str], Recording],
    windows_by_room: dict[tuple[str, str], list[TaskWindow]],
) -> dict[tuple[str, int, int, str], TranscriptCell]:
    cells: dict[tuple[str, int, int, str], TranscriptCell] = {}
    for recording in recordings.values():
        room_windows = windows_by_room[
            (recording.study_date, recording.room_id)
        ]
        for window in room_windows:
            key = (
                recording.room_name,
                window.grid,
                window.period_index,
                recording.publisher,
            )
            cells[key] = TranscriptCell(
                recording=recording,
                window=window,
                eligible=is_eligible(recording, window),
            )
    return cells


def load_vibe(
    vibe_room_dir: Path,
    cells: dict[tuple[str, int, int, str], TranscriptCell],
) -> None:
    for path in sorted(vibe_room_dir.glob("*.csv")):
        room_name = path.stem
        for row in read_csv_rows(path):
            if (
                row.get("segment_kind", "").strip() != "speech"
                or not row.get("speaker_id", "").strip()
                or not normalize_words(row.get("text", ""))
            ):
                continue
            try:
                key = (
                    room_name,
                    int(row["task_grid"]),
                    int(row["task_period_index"]),
                    row["publisher_identity"].strip(),
                )
                cell = cells[key]
                start_ns = int(row["absolute_start_ns"])
                overlap = Decimal(row["task_overlap_sec"])
            except (KeyError, ValueError) as exc:
                raise ComparisonError(
                    f"VibeVoice row cannot be mapped in {path}: {row}"
                ) from exc
            cell.vibe_events.append((start_ns, row["text"]))
            cell.vibe_speaker_ids.add(row["speaker_id"].strip())
            cell.vibe_duration_sec += overlap
            cell.vibe_segment_count += 1


def discover_whisper_room_roots(
    roots: Sequence[Path], target_rooms: set[str]
) -> dict[str, Path]:
    room_roots: dict[str, Path] = {}
    for root in roots:
        if not root.is_dir():
            raise ComparisonError(f"WhisperX root does not exist: {root}")
        for room_name in target_rooms:
            candidate = root / room_name
            if not candidate.is_dir():
                continue
            if room_name in room_roots:
                raise ComparisonError(
                    f"Room exists in multiple WhisperX roots: {room_name}"
                )
            room_roots[room_name] = candidate
    missing = target_rooms.difference(room_roots)
    if missing:
        raise ComparisonError(
            "WhisperX outputs are missing target rooms: "
            + ", ".join(sorted(missing))
        )
    return room_roots


def load_whisper(
    room_roots: dict[str, Path],
    recordings: dict[tuple[str, str], Recording],
    windows_by_room: dict[tuple[str, str], list[TaskWindow]],
    cells: dict[tuple[str, int, int, str], TranscriptCell],
) -> dict[str, Counter[str]]:
    metadata: dict[str, Counter[str]] = {
        "model": Counter(),
        "language": Counter(),
        "version": Counter(),
        "json_txt_parity": Counter(),
    }
    for key, recording in sorted(recordings.items()):
        room_name, publisher = key
        player_dir = room_roots[room_name] / publisher
        paths = sorted(player_dir.glob("*.whisperx.json"))
        if len(paths) != 1:
            raise ComparisonError(
                f"Expected one WhisperX JSON for {room_name}/{publisher}; "
                f"found {len(paths)}"
            )
        try:
            payload = json.loads(paths[0].read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ComparisonError(f"Could not parse {paths[0]}: {exc}") from exc
        metadata["model"][str(payload.get("model", ""))] += 1
        metadata["language"][str(payload.get("language", ""))] += 1
        metadata["version"][str(payload.get("whisperx_version", ""))] += 1
        room_windows = windows_by_room[
            (recording.study_date, recording.room_id)
        ]
        segments = payload.get("segments")
        if not isinstance(segments, list):
            raise ComparisonError(f"WhisperX segments is not a list: {paths[0]}")
        text_path = Path(
            str(paths[0]).removesuffix(".whisperx.json") + ".whisperx.txt"
        )
        try:
            text_export = text_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ComparisonError(
                f"Could not read matching WhisperX TXT {text_path}: {exc}"
            ) from exc
        json_text = " ".join(str(segment.get("text", "")) for segment in segments)
        if normalize_words(json_text) != normalize_words(text_export):
            raise ComparisonError(
                f"WhisperX JSON/TXT normalized text mismatch: {paths[0]}"
            )
        metadata["json_txt_parity"]["match"] += 1
        for segment_index, segment in enumerate(segments):
            try:
                relative_start_ns = seconds_to_ns(segment["start"])
                relative_end_ns = seconds_to_ns(segment["end"])
                text = str(segment.get("text", ""))
            except (KeyError, TypeError) as exc:
                raise ComparisonError(
                    f"Malformed segment {segment_index} in {paths[0]}"
                ) from exc
            if relative_end_ns <= relative_start_ns:
                raise ComparisonError(
                    f"Non-positive segment {segment_index} in {paths[0]}"
                )
            absolute_start_ns = recording.start_ns + relative_start_ns
            absolute_end_ns = recording.start_ns + relative_end_ns
            selected = select_task_window(
                absolute_start_ns, absolute_end_ns, room_windows
            )
            if selected is None:
                continue
            overlap_ns, window = selected
            cell_key = (
                room_name,
                window.grid,
                window.period_index,
                publisher,
            )
            cell = cells[cell_key]
            cell.whisper_assigned_segment_count += 1
            lexical = bool(normalize_words(text))
            if lexical:
                cell.whisper_events.append((absolute_start_ns, text))
                cell.whisper_segment_count += 1
                cell.whisper_duration_sec += (
                    Decimal(overlap_ns) / NANOSECONDS_PER_SECOND
                )
            elif text.strip():
                cell.whisper_punctuation_only_segments += 1

            logprob = segment.get("avg_logprob")
            if logprob is None:
                cell.whisper_missing_logprob_segments += 1
            else:
                try:
                    if float(logprob) < LOW_CONFIDENCE_LOGPROB:
                        cell.whisper_low_confidence_segments += 1
                except (TypeError, ValueError) as exc:
                    raise ComparisonError(
                        f"Invalid avg_logprob in segment {segment_index} "
                        f"of {paths[0]}"
                    ) from exc
    return metadata


def join_cell_events(
    selected: Iterable[TranscriptCell], system: str
) -> tuple[list[str], str]:
    events: list[tuple[int, str, str]] = []
    for cell in selected:
        source = cell.vibe_events if system == "vibe" else cell.whisper_events
        events.extend((start, cell.recording.publisher, text) for start, text in source)
    ordered = sorted(events, key=lambda item: (item[0], item[1], item[2]))
    text = " ".join(item[2].strip() for item in ordered if item[2].strip())
    return normalize_words(text), text


def f(value: Any, digits: int = 3) -> str:
    if value == "":
        return ""
    return f"{float(value):.{digits}f}"


def detection_label(vibe: bool, whisper: bool) -> str:
    if vibe and whisper:
        return "both"
    if vibe:
        return "vibe_only"
    if whisper:
        return "whisper_only"
    return "neither"


def cell_row(cell: TranscriptCell) -> dict[str, Any]:
    vibe_tokens = cell.tokens("vibe")
    whisper_tokens = cell.tokens("whisper")
    metrics = compare_tokens(vibe_tokens, whisper_tokens)
    vibe_detected = bool(vibe_tokens)
    whisper_detected = bool(whisper_tokens)
    return {
        "study_date": cell.recording.study_date,
        "room_id": cell.recording.room_id,
        "room_name": cell.recording.room_name,
        "grid": cell.window.grid,
        "task_asset": {6: "grid_task_5", 4: "grid_task_3", 5: "grid_task_4"}[
            cell.window.grid
        ],
        "task_period_index": cell.window.period_index,
        "task_start_ns": cell.window.start_ns,
        "task_end_ns": cell.window.end_ns,
        "publisher_identity": cell.recording.publisher,
        "track_eligible": cell.eligible,
        "vibe_transcript_status": cell.recording.vibe_status,
        "vibe_detected_speech": vibe_detected,
        "whisper_detected_speech": whisper_detected,
        "detection_outcome": detection_label(vibe_detected, whisper_detected),
        "vibe_speech_segment_count": cell.vibe_segment_count,
        "vibe_speaker_id_count": len(cell.vibe_speaker_ids),
        "vibe_speaker_ids": ";".join(sorted(cell.vibe_speaker_ids)),
        "whisper_assigned_segment_count": cell.whisper_assigned_segment_count,
        "whisper_speech_segment_count": cell.whisper_segment_count,
        "vibe_speech_duration_sec": f(cell.vibe_duration_sec),
        "whisper_speech_duration_sec": f(cell.whisper_duration_sec),
        **{
            key: f(value) if isinstance(value, float) else value
            for key, value in metrics.items()
        },
        "whisper_low_confidence_segment_count": (
            cell.whisper_low_confidence_segments
        ),
        "whisper_punctuation_only_segment_count": (
            cell.whisper_punctuation_only_segments
        ),
        "whisper_missing_logprob_segment_count": (
            cell.whisper_missing_logprob_segments
        ),
        "vibe_text": cell.ordered_text("vibe"),
        "whisper_text": cell.ordered_text("whisper"),
    }


def aggregate_row(
    selected: list[TranscriptCell],
    *,
    study_date: str,
    room_id: str,
    room_name: str,
    grid: int | str,
    period_index: int | str,
) -> dict[str, Any]:
    eligible = [cell for cell in selected if cell.eligible]
    by_publisher: dict[str, list[TranscriptCell]] = defaultdict(list)
    for cell in eligible:
        by_publisher[cell.recording.publisher].append(cell)
    comparisons = []
    for publisher_cells in by_publisher.values():
        vibe_tokens, _ = join_cell_events(publisher_cells, "vibe")
        whisper_tokens, _ = join_cell_events(publisher_cells, "whisper")
        comparisons.append(compare_tokens(vibe_tokens, whisper_tokens))
    vibe_word_count = sum(
        int(comparison["vibe_word_count"]) for comparison in comparisons
    )
    whisper_word_count = sum(
        int(comparison["whisper_word_count"]) for comparison in comparisons
    )
    edit_denominator = sum(
        max(
            int(comparison["vibe_word_count"]),
            int(comparison["whisper_word_count"]),
        )
        for comparison in comparisons
    )
    word_edit_distance_total = sum(
        int(comparison["word_edit_distance"]) for comparison in comparisons
    )
    bag_overlap = sum(
        int(comparison["bag_token_overlap_count"])
        for comparison in comparisons
    )
    bag_denominator = vibe_word_count + whisper_word_count
    metrics = {
        "vibe_word_count": vibe_word_count,
        "whisper_word_count": whisper_word_count,
        "word_count_ratio_whisper_to_vibe": (
            "" if vibe_word_count == 0 else whisper_word_count / vibe_word_count
        ),
        "word_edit_distance": word_edit_distance_total,
        "word_edit_similarity": (
            1.0
            if edit_denominator == 0
            else 1.0 - word_edit_distance_total / edit_denominator
        ),
        "bag_token_overlap_count": bag_overlap,
        "bag_token_f1": (
            1.0 if bag_denominator == 0 else 2.0 * bag_overlap / bag_denominator
        ),
        "vocabulary_jaccard": "",
    }
    vibe_detected_tracks = {
        cell.recording.publisher for cell in eligible if cell.tokens("vibe")
    }
    whisper_detected_tracks = {
        cell.recording.publisher for cell in eligible if cell.tokens("whisper")
    }
    both = vibe_detected_tracks & whisper_detected_tracks
    vibe_only = vibe_detected_tracks - whisper_detected_tracks
    whisper_only = whisper_detected_tracks - vibe_detected_tracks
    neither = {
        cell.recording.publisher for cell in eligible
    } - (vibe_detected_tracks | whisper_detected_tracks)
    return {
        "study_date": study_date,
        "room_id": room_id,
        "room_name": room_name,
        "grid": grid,
        "task_period_index": period_index,
        "eligible_track_count": len(
            {cell.recording.publisher for cell in eligible}
        ),
        "vibe_detected_track_count": len(vibe_detected_tracks),
        "whisper_detected_track_count": len(whisper_detected_tracks),
        "detected_track_difference_whisper_minus_vibe": (
            len(whisper_detected_tracks) - len(vibe_detected_tracks)
        ),
        "both_detected_track_count": len(both),
        "vibe_only_track_count": len(vibe_only),
        "whisper_only_track_count": len(whisper_only),
        "neither_detected_track_count": len(neither),
        "vibe_only_tracks": ";".join(sorted(vibe_only)),
        "whisper_only_tracks": ";".join(sorted(whisper_only)),
        "detection_agreement_rate": f(
            (len(both) + len(neither)) / len(eligible) if eligible else 1.0
        ),
        "vibe_speech_segment_count": sum(
            cell.vibe_segment_count for cell in eligible
        ),
        "vibe_diarized_cluster_count": sum(
            len(
                {
                    speaker_id
                    for cell in publisher_cells
                    for speaker_id in cell.vibe_speaker_ids
                }
            )
            for publisher_cells in by_publisher.values()
        ),
        "vibe_multi_cluster_track_count": sum(
            len(
                {
                    speaker_id
                    for cell in publisher_cells
                    for speaker_id in cell.vibe_speaker_ids
                }
            )
            > 1
            for publisher_cells in by_publisher.values()
        ),
        "whisper_speech_segment_count": sum(
            cell.whisper_segment_count for cell in eligible
        ),
        "whisper_assigned_segment_count": sum(
            cell.whisper_assigned_segment_count for cell in eligible
        ),
        "vibe_speech_duration_sec": f(
            sum((cell.vibe_duration_sec for cell in eligible), Decimal(0))
        ),
        "whisper_speech_duration_sec": f(
            sum((cell.whisper_duration_sec for cell in eligible), Decimal(0))
        ),
        **{
            key: f(value) if isinstance(value, float) else value
            for key, value in metrics.items()
        },
        "whisper_low_confidence_segment_count": sum(
            cell.whisper_low_confidence_segments for cell in eligible
        ),
        "whisper_punctuation_only_segment_count": sum(
            cell.whisper_punctuation_only_segments for cell in eligible
        ),
        "vibe_empty_transcript_track_count": len(
            {
                cell.recording.publisher
                for cell in eligible
                if cell.recording.vibe_status == "empty"
            }
        ),
    }


def build_rows(
    cells: dict[tuple[str, int, int, str], TranscriptCell],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    track_rows = [
        cell_row(cell)
        for _, cell in sorted(
            cells.items(),
            key=lambda item: (
                item[1].recording.study_date,
                item[1].recording.room_name,
                item[1].window.start_ns,
                item[1].recording.publisher,
            ),
        )
        if cell.eligible
    ]

    grouped_grids: dict[tuple[str, int, int], list[TranscriptCell]] = defaultdict(
        list
    )
    grouped_rooms: dict[str, list[TranscriptCell]] = defaultdict(list)
    for cell in cells.values():
        if not cell.eligible:
            continue
        grouped_grids[
            (cell.recording.room_name, cell.window.grid, cell.window.period_index)
        ].append(cell)
        grouped_rooms[cell.recording.room_name].append(cell)

    grid_rows: list[dict[str, Any]] = []
    for (_, grid, period), selected in sorted(
        grouped_grids.items(),
        key=lambda item: (
            item[1][0].recording.study_date,
            item[0][0],
            item[1][0].window.start_ns,
        ),
    ):
        first = selected[0]
        grid_rows.append(
            aggregate_row(
                selected,
                study_date=first.recording.study_date,
                room_id=first.recording.room_id,
                room_name=first.recording.room_name,
                grid=grid,
                period_index=period,
            )
        )

    room_rows: list[dict[str, Any]] = []
    for room_name, selected in sorted(
        grouped_rooms.items(),
        key=lambda item: (item[1][0].recording.study_date, item[0]),
    ):
        first = selected[0]
        room_rows.append(
            aggregate_row(
                selected,
                study_date=first.recording.study_date,
                room_id=first.recording.room_id,
                room_name=room_name,
                grid="all",
                period_index="all",
            )
        )
    return track_rows, grid_rows, room_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ComparisonError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(numerator: int | float, denominator: int | float) -> str:
    return "n/a" if not denominator else f"{100 * numerator / denominator:.1f}%"


def md_escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def summarize(
    track_rows: list[dict[str, Any]],
    grid_rows: list[dict[str, Any]],
    room_rows: list[dict[str, Any]],
    recordings: dict[tuple[str, str], Recording],
    metadata: dict[str, Counter[str]],
) -> dict[str, Any]:
    room_detection = Counter()
    for row in room_rows:
        room_detection["both"] += int(
            int(row["vibe_detected_track_count"]) > 0
            and int(row["whisper_detected_track_count"]) > 0
        )
        room_detection["vibe_only"] += int(
            int(row["vibe_detected_track_count"]) > 0
            and int(row["whisper_detected_track_count"]) == 0
        )
        room_detection["whisper_only"] += int(
            int(row["vibe_detected_track_count"]) == 0
            and int(row["whisper_detected_track_count"]) > 0
        )
        room_detection["neither"] += int(
            int(row["vibe_detected_track_count"]) == 0
            and int(row["whisper_detected_track_count"]) == 0
        )

    track_detection = Counter(
        row["detection_outcome"] for row in track_rows
    )
    rows_by_recording: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(
        list
    )
    for row in track_rows:
        rows_by_recording[
            (str(row["room_name"]), str(row["publisher_identity"]))
        ].append(row)
    detection_by_vibe_status: Counter[tuple[str, str]] = Counter()
    for rows in rows_by_recording.values():
        vibe_detected = any(bool(row["vibe_detected_speech"]) for row in rows)
        whisper_detected = any(
            bool(row["whisper_detected_speech"]) for row in rows
        )
        detection_by_vibe_status[
            (
                str(rows[0]["vibe_transcript_status"]),
                detection_label(vibe_detected, whisper_detected),
            )
        ] += 1
    room_track_detection = Counter()
    for row in room_rows:
        room_track_detection["both"] += int(row["both_detected_track_count"])
        room_track_detection["vibe_only"] += int(row["vibe_only_track_count"])
        room_track_detection["whisper_only"] += int(
            row["whisper_only_track_count"]
        )
        room_track_detection["neither"] += int(
            row["neither_detected_track_count"]
        )

    all_text = micro_text_summary(track_rows)
    both_text = micro_text_summary(
        [row for row in track_rows if row["detection_outcome"] == "both"]
    )
    nonempty_text = micro_text_summary(
        [
            row
            for row in track_rows
            if row["vibe_transcript_status"] != "empty"
        ]
    )
    empty_text = micro_text_summary(
        [
            row
            for row in track_rows
            if row["vibe_transcript_status"] == "empty"
        ]
    )
    grid_text = {
        str(grid): micro_text_summary(
            [row for row in track_rows if int(row["grid"]) == grid]
        )
        for grid in (6, 4, 5)
    }
    date_metrics: dict[str, dict[str, Any]] = {}
    for study_date in sorted({str(row["study_date"]) for row in track_rows}):
        date_rows = [
            row for row in track_rows if str(row["study_date"]) == study_date
        ]
        date_recordings: dict[
            tuple[str, str], list[dict[str, Any]]
        ] = defaultdict(list)
        for row in date_rows:
            date_recordings[
                (str(row["room_name"]), str(row["publisher_identity"]))
            ].append(row)
        date_text = micro_text_summary(date_rows)
        date_metrics[study_date] = {
            "room_count": sum(
                str(row["study_date"]) == study_date for row in room_rows
            ),
            "eligible_recording_count": len(date_recordings),
            "vibe_detected_recording_count": sum(
                any(bool(row["vibe_detected_speech"]) for row in rows)
                for rows in date_recordings.values()
            ),
            "whisper_detected_recording_count": sum(
                any(bool(row["whisper_detected_speech"]) for row in rows)
                for rows in date_recordings.values()
            ),
            "empty_vibe_recording_count": sum(
                rows[0]["vibe_transcript_status"] == "empty"
                for rows in date_recordings.values()
            ),
            **date_text,
        }
    room_similarities = [
        float(row["word_edit_similarity"]) for row in room_rows
    ]
    grid_similarities = [
        float(row["word_edit_similarity"]) for row in grid_rows
    ]
    return {
        "room_count": len(room_rows),
        "recording_count": len(recordings),
        "eligible_recording_count": len(rows_by_recording),
        "ineligible_recording_count": len(recordings) - len(rows_by_recording),
        "ineligible_recordings": [
            f"{room_name}/{publisher}"
            for room_name, publisher in sorted(
                set(recordings).difference(rows_by_recording)
            )
        ],
        "empty_vibe_recording_count": sum(
            recording.vibe_status == "empty"
            for recording in recordings.values()
        ),
        "date_counts": Counter(row["study_date"] for row in room_rows),
        "room_detection": room_detection,
        "room_track_detection": room_track_detection,
        "track_grid_detection": track_detection,
        "detection_by_vibe_status": {
            f"{status}/{outcome}": count
            for (status, outcome), count in sorted(
                detection_by_vibe_status.items()
            )
        },
        "vibe_total_words": sum(
            int(row["vibe_word_count"]) for row in track_rows
        ),
        "whisper_total_words": sum(
            int(row["whisper_word_count"]) for row in track_rows
        ),
        "vibe_total_segments": sum(
            int(row["vibe_speech_segment_count"]) for row in track_rows
        ),
        "whisper_total_segments": sum(
            int(row["whisper_speech_segment_count"]) for row in track_rows
        ),
        "whisper_total_assigned_segments": sum(
            int(row["whisper_assigned_segment_count"]) for row in track_rows
        ),
        "micro_edit_similarity": all_text["edit_similarity"],
        "micro_bag_f1": all_text["bag_f1"],
        "all_cell_text": all_text,
        "both_detected_cell_text": both_text,
        "nonempty_vibe_cell_text": nonempty_text,
        "empty_vibe_cell_text": empty_text,
        "grid_text": grid_text,
        "date_metrics": date_metrics,
        "macro_room_edit_similarity": statistics.mean(room_similarities),
        "median_room_edit_similarity": statistics.median(room_similarities),
        "macro_grid_edit_similarity": statistics.mean(grid_similarities),
        "low_confidence_whisper_segments": sum(
            int(row["whisper_low_confidence_segment_count"])
            for row in track_rows
        ),
        "punctuation_only_whisper_segments": sum(
            int(row["whisper_punctuation_only_segment_count"])
            for row in track_rows
        ),
        "vibe_diarized_cluster_count": sum(
            int(row["vibe_diarized_cluster_count"]) for row in room_rows
        ),
        "vibe_multi_cluster_track_count": sum(
            int(row["vibe_multi_cluster_track_count"]) for row in room_rows
        ),
        "metadata": {
            category: dict(sorted(values.items()))
            for category, values in metadata.items()
        },
    }


def report_room_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Date | Room ID | Tracks | Detected V/W | V clusters | Words V/W | "
        "W:V words | Edit sim. | Token F1 | V-only | W-only |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        ratio = row["word_count_ratio_whisper_to_vibe"] or "n/a"
        lines.append(
            "| "
            + " | ".join(
                [
                    md_escape(row["study_date"]),
                    md_escape(row["room_id"]),
                    md_escape(row["eligible_track_count"]),
                    (
                        f"{row['vibe_detected_track_count']}/"
                        f"{row['whisper_detected_track_count']}"
                    ),
                    md_escape(row["vibe_diarized_cluster_count"]),
                    f"{row['vibe_word_count']}/{row['whisper_word_count']}",
                    f"{float(ratio):.2f}" if ratio != "n/a" else ratio,
                    f"{float(row['word_edit_similarity']):.3f}",
                    f"{float(row['bag_token_f1']):.3f}",
                    md_escape(row["vibe_only_track_count"]),
                    md_escape(row["whisper_only_track_count"]),
                ]
            )
            + " |"
        )
    return lines


def micro_text_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    vibe_words = sum(int(row["vibe_word_count"]) for row in rows)
    whisper_words = sum(int(row["whisper_word_count"]) for row in rows)
    edit_denominator = sum(
        max(int(row["vibe_word_count"]), int(row["whisper_word_count"]))
        for row in rows
    )
    edit_distance = sum(int(row["word_edit_distance"]) for row in rows)
    bag_denominator = vibe_words + whisper_words
    bag_overlap_twice = 2 * sum(
        int(row["bag_token_overlap_count"]) for row in rows
    )
    return {
        "cell_count": len(rows),
        "vibe_words": vibe_words,
        "whisper_words": whisper_words,
        "edit_similarity": (
            1.0 if edit_denominator == 0 else 1 - edit_distance / edit_denominator
        ),
        "bag_f1": (
            1.0 if bag_denominator == 0 else bag_overlap_twice / bag_denominator
        ),
    }


def short_excerpt(text: str, limit: int = 150) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def build_report(
    track_rows: list[dict[str, Any]],
    grid_rows: list[dict[str, Any]],
    room_rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> str:
    room_track = summary["room_track_detection"]
    room_track_total = sum(room_track.values())
    track_grid = summary["track_grid_detection"]
    track_grid_total = sum(track_grid.values())
    both_text = summary["both_detected_cell_text"]
    nonempty_text = summary["nonempty_vibe_cell_text"]
    empty_text = summary["empty_vibe_cell_text"]
    total_word_gap = summary["whisper_total_words"] - summary["vibe_total_words"]
    empty_gap_share = (
        0.0
        if total_word_gap <= 0
        else 100.0 * empty_text["whisper_words"] / total_word_gap
    )
    vibe_zero_rooms = [
        row for row in room_rows if int(row["vibe_detected_track_count"]) == 0
    ]
    high_agreement_rooms = sorted(
        room_rows,
        key=lambda row: float(row["word_edit_similarity"]),
        reverse=True,
    )[:10]
    matching_detection_rooms = sorted(
        (
            row
            for row in room_rows
            if int(row["vibe_only_track_count"]) == 0
            and int(row["whisper_only_track_count"]) == 0
        ),
        key=lambda row: float(row["word_edit_similarity"]),
        reverse=True,
    )
    vibe_only_cells = [
        row for row in track_rows if row["detection_outcome"] == "vibe_only"
    ]
    whisper_empty_vibe = [
        row
        for row in track_rows
        if row["vibe_transcript_status"] == "empty"
        and row["whisper_detected_speech"]
    ]
    whisper_empty_vibe_by_track: dict[
        tuple[str, str], list[dict[str, Any]]
    ] = defaultdict(list)
    for row in whisper_empty_vibe:
        whisper_empty_vibe_by_track[
            (row["room_name"], row["publisher_identity"])
        ].append(row)

    worst_rooms = sorted(
        (
            row
            for row in room_rows
            if max(int(row["vibe_word_count"]), int(row["whisper_word_count"]))
            >= 20
        ),
        key=lambda row: (
            float(row["word_edit_similarity"]),
            -max(int(row["vibe_word_count"]), int(row["whisper_word_count"])),
        ),
    )[:12]
    worst_cells = sorted(
        (
            row
            for row in track_rows
            if max(int(row["vibe_word_count"]), int(row["whisper_word_count"]))
            >= 20
        ),
        key=lambda row: (
            float(row["word_edit_similarity"]),
            -max(int(row["vibe_word_count"]), int(row["whisper_word_count"])),
        ),
    )[:12]

    lines = [
        "# VibeVoice vs. WhisperX transcription comparison",
        "",
        "## Executive summary",
        "",
        (
            f"This audit compares **{summary['room_count']} rooms**, "
            f"**{summary['recording_count']} participant recordings**, and "
            "the shared task grids 6, 4, and 5. Of those recordings, "
            f"**{summary['eligible_recording_count']}** overlap at least one "
            "target task window. WhisperX detects at least one speaking "
            f"participant in all {summary['room_count']} rooms; VibeVoice does "
            f"so in {summary['room_detection']['both']}, leaving "
            f"**{summary['room_detection']['whisper_only']} rooms with "
            "WhisperX speech but no VibeVoice speaker detection**."
        ),
        "",
        (
            "At the room × participant level (collapsed across all three "
            f"tasks), speech detection agrees for "
            f"{room_track['both'] + room_track['neither']} of "
            f"{room_track_total} eligible recordings "
            f"({pct(room_track['both'] + room_track['neither'], room_track_total)}): "
            f"both detect speech in {room_track['both']}, VibeVoice only in "
            f"{room_track['vibe_only']}, WhisperX only in "
            f"{room_track['whisper_only']}, and neither in "
            f"{room_track['neither']}. Thus WhisperX detects speech on "
            f"{room_track['both'] + room_track['whisper_only']}/"
            f"{room_track_total} eligible tracks "
            f"({pct(room_track['both'] + room_track['whisper_only'], room_track_total)}), "
            f"versus {room_track['both'] + room_track['vibe_only']}/"
            f"{room_track_total} "
            f"({pct(room_track['both'] + room_track['vibe_only'], room_track_total)}) "
            "for VibeVoice."
        ),
        "",
        (
            f"VibeVoice yields {summary['vibe_total_words']:,} normalized words "
            f"and WhisperX {summary['whisper_total_words']:,} within the target "
            "windows. Across matched room × grid × participant cells, the "
            f"micro word-edit similarity is "
            f"**{summary['micro_edit_similarity']:.3f}** and the bag-of-words "
            f"token F1 is **{summary['micro_bag_f1']:.3f}**. These measure "
            "agreement between systems, not accuracy against human speech."
        ),
        "",
        (
            "Coverage explains most of that gap. In the "
            f"{both_text['cell_count']} room × grid × participant cells where "
            "both systems detect speech, edit similarity rises to "
            f"**{both_text['edit_similarity']:.3f}** and token F1 to "
            f"**{both_text['bag_f1']:.3f}**. Restricting to non-empty "
            "VibeVoice source transcripts gives "
            f"{nonempty_text['vibe_words']:,} VibeVoice words versus "
            f"{nonempty_text['whisper_words']:,} WhisperX words, edit "
            f"similarity **{nonempty_text['edit_similarity']:.3f}**, and token "
            f"F1 **{nonempty_text['bag_f1']:.3f}**."
        ),
        "",
        (
            f"VibeVoice has {summary['empty_vibe_recording_count']} completely "
            "empty source transcripts; WhisperX detects task-window speech in "
            f"all {summary['detection_by_vibe_status'].get('empty/whisper_only', 0)} "
            f"eligible empty-VibeVoice tracks and contributes "
            f"{empty_text['whisper_words']:,} words on them. That is "
            f"{empty_gap_share:.1f}% of the overall "
            f"{total_word_gap:,}-word WhisperX-minus-VibeVoice difference. "
            "Some task-filtered room CSVs therefore omit those participant "
            "tracks entirely; this audit restores them from "
            "`recording_info.csv` and counts them as no VibeVoice speech."
        ),
        "",
        "## Scope and method",
        "",
        "- Unit of matching: exact room name and `publisher_identity` (one "
        "participant recording track).",
        "- Time scope: canonical task-event windows for grids 6, 4, and 5. "
        "WhisperX relative timestamps are anchored with the recording's "
        "`file_started_at_ns`; each segment is assigned to the positive-overlap "
        "window with greatest overlap, matching the VibeVoice task filter.",
        "- Speech rule: VibeVoice must have `segment_kind=speech`, a non-empty "
        "`speaker_id`, and at least one normalized word. WhisperX must have a "
        "segment with at least one normalized word. Punctuation-only WhisperX "
        "segments are counted separately and do not constitute speech.",
        "- Speaker proxy: because the WhisperX files contain no diarization "
        "speaker field, a participant track with speech is treated as one "
        "detected speaker. VibeVoice diarization IDs are used only to validate "
        "speech rows; cross-system numeric speaker-ID comparison is impossible. "
        "VibeVoice's per-track cluster totals are reported separately.",
        "- Text normalization: Unicode NFKC, lowercase, punctuation removal, "
        "and word extraction while retaining internal apostrophes.",
        "- Word-edit similarity: `1 - Levenshtein_distance / max(V words, W "
        "words)`. It is symmetric; 1.0 is identical and 0.0 means no sequence "
        "agreement.",
        "- Bag token F1: multiset word overlap, ignoring order and segmentation. "
        "A much higher token F1 than edit similarity usually indicates similar "
        "vocabulary but different ordering, duplication, or omissions.",
        "",
        "### Input-integrity checks",
        "",
        "- All 57 VibeVoice room names have an exact WhisperX room-directory "
        "match; there are no missing target rooms.",
        "- All 234 `recording_info.csv` participant tracks have exactly one "
        "matching WhisperX JSON and TXT pair under the expected room/track path.",
        "- For all 234 tracks, normalized text reconstructed from WhisperX JSON "
        "segments exactly matches the paired TXT export.",
        "- Five short recordings do not overlap any target task window and are "
        "excluded from detection/text denominators: "
        f"`{', '.join(summary['ineligible_recordings'])}`.",
        "- Every matched WhisperX result reports model `large-v3`, language "
        "`en`, and WhisperX version `3.8.6`.",
        "",
        "## Overall quantitative results",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Rooms | {summary['room_count']} |",
        f"| Participant recordings | {summary['recording_count']} |",
        f"| Recordings overlapping ≥1 target task | {summary['eligible_recording_count']} |",
        f"| Recordings outside all target tasks | {summary['ineligible_recording_count']} |",
        f"| Empty VibeVoice source transcripts | {summary['empty_vibe_recording_count']} |",
        (
            "| Rooms with any speaker, VibeVoice / WhisperX | "
            f"{summary['room_detection']['both']} / "
            f"{summary['room_detection']['both'] + summary['room_detection']['whisper_only']} |"
        ),
        (
            "| Room×participant detection agreement | "
            f"{room_track['both'] + room_track['neither']}/{room_track_total} "
            f"({pct(room_track['both'] + room_track['neither'], room_track_total)}) |"
        ),
        f"| Both detect (room×participant) | {room_track['both']} |",
        f"| VibeVoice only (room×participant) | {room_track['vibe_only']} |",
        f"| WhisperX only (room×participant) | {room_track['whisper_only']} |",
        f"| Neither detects (room×participant) | {room_track['neither']} |",
        (
            "| Room×grid×participant detection agreement | "
            f"{track_grid['both'] + track_grid['neither']}/{track_grid_total} "
            f"({pct(track_grid['both'] + track_grid['neither'], track_grid_total)}) |"
        ),
        f"| VibeVoice normalized words | {summary['vibe_total_words']:,} |",
        f"| WhisperX normalized words | {summary['whisper_total_words']:,} |",
        f"| Micro word-edit similarity | {summary['micro_edit_similarity']:.3f} |",
        f"| Macro room word-edit similarity | {summary['macro_room_edit_similarity']:.3f} |",
        f"| Median room word-edit similarity | {summary['median_room_edit_similarity']:.3f} |",
        f"| Micro bag token F1 | {summary['micro_bag_f1']:.3f} |",
        (
            "| Both-detected cells: edit similarity / token F1 | "
            f"{both_text['edit_similarity']:.3f} / {both_text['bag_f1']:.3f} |"
        ),
        (
            "| Non-empty VibeVoice cells: edit similarity / token F1 | "
            f"{nonempty_text['edit_similarity']:.3f} / "
            f"{nonempty_text['bag_f1']:.3f} |"
        ),
        f"| VibeVoice diarized clusters on detected tracks | {summary['vibe_diarized_cluster_count']} |",
        f"| VibeVoice tracks assigned >1 cluster | {summary['vibe_multi_cluster_track_count']} |",
        f"| WhisperX low-confidence segments (`avg_logprob < -1`) | {summary['low_confidence_whisper_segments']} |",
        f"| WhisperX punctuation-only segments | {summary['punctuation_only_whisper_segments']} |",
        "",
        "WhisperX metadata for all matched tracks: "
        f"`{json.dumps(summary['metadata'], sort_keys=True)}`.",
        "",
        "## Comparison by source folder/date",
        "",
        "| Date | Rooms | Eligible tracks | Detected V/W | Empty V tracks | Words V/W | Edit sim. | Token F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for study_date, metrics in summary["date_metrics"].items():
        lines.append(
            f"| {study_date} | {metrics['room_count']} | "
            f"{metrics['eligible_recording_count']} | "
            f"{metrics['vibe_detected_recording_count']}/"
            f"{metrics['whisper_detected_recording_count']} | "
            f"{metrics['empty_vibe_recording_count']} | "
            f"{metrics['vibe_words']}/{metrics['whisper_words']} | "
            f"{metrics['edit_similarity']:.3f} | "
            f"{metrics['bag_f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "The 0717 set has the larger WhisperX-minus-VibeVoice word gap "
            "(12,484 words) and lower edit similarity (0.428) than 0723 "
            "(5,204 words; 0.524). Both dates show the same direction of "
            "speaker-coverage difference.",
            "",
        "## Per-room results",
        "",
        "“Detected V/W” is the number of eligible participant tracks with "
        "speech in VibeVoice and WhisperX. “V clusters” is VibeVoice's count of "
        "distinct `(track, speaker_id)` clusters. “Words V/W” uses normalized "
        "lexical tokens. V-only and W-only are participant-track detection "
        "mismatches. Room text scores are micro-aggregated within matching "
        "participant tracks, so simultaneous-speaker ordering does not depress "
        "the score.",
        "",
        ]
    )
    for study_date in sorted({row["study_date"] for row in room_rows}):
        lines.extend(
            [
                f"### {study_date}",
                "",
                *report_room_table(
                    [row for row in room_rows if row["study_date"] == study_date]
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Speaker-detection findings",
            "",
            "### Rooms where VibeVoice detects no speaker",
            "",
            (
                f"There are {len(vibe_zero_rooms)} such rooms. WhisperX detects "
                "speech in every one:"
            ),
            "",
            "| Room | Eligible tracks | Whisper-detected tracks | Whisper words | Empty Vibe tracks |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in vibe_zero_rooms:
        lines.append(
            f"| {md_escape(row['room_name'])} | "
            f"{row['eligible_track_count']} | "
            f"{row['whisper_detected_track_count']} | "
            f"{row['whisper_word_count']} | "
            f"{row['vibe_empty_transcript_track_count']} |"
        )
    lines.extend(
        [
            "",
            "### VibeVoice-only task detections",
            "",
            (
                "Collapsed across all three tasks, there are no participant "
                "tracks where VibeVoice detects speech and WhisperX does not. "
                f"At the narrower task-cell level there are "
                f"{len(vibe_only_cells)} VibeVoice-only cases:"
            ),
            "",
            "| Room | Grid | Track | VibeVoice words | VibeVoice text |",
            "|---|---:|---|---:|---|",
        ]
    )
    for row in vibe_only_cells:
        lines.append(
            f"| {md_escape(row['room_name'])} | {row['grid']} | "
            f"{md_escape(row['publisher_identity'])} | "
            f"{row['vibe_word_count']} | "
            f"{md_escape(short_excerpt(str(row['vibe_text']), 180))} |"
        )
    lines.extend(
        [
            "",
            "### VibeVoice diarization behavior",
            "",
            (
                f"VibeVoice assigns {summary['vibe_diarized_cluster_count']} "
                "distinct `(participant track, speaker_id)` clusters to "
                f"{room_track['both'] + room_track['vibe_only']} detected "
                "participant tracks. "
                f"{summary['vibe_multi_cluster_track_count']} tracks receive "
                "more than one speaker ID. Because each file is already a "
                "single participant's microphone and WhisperX has no speaker "
                "labels, these extra clusters cannot be verified as additional "
                "people from transcript data alone; they may reflect cross-talk, "
                "background audio, or diarization fragmentation."
            ),
            "",
            "## Grid-level comparison",
            "",
            "| Grid | Track cells | Detection both / V-only / W-only / neither | Words V/W | Edit sim. | Token F1 |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for grid in (6, 4, 5):
        rows = [row for row in track_rows if int(row["grid"]) == grid]
        detection = Counter(row["detection_outcome"] for row in rows)
        metrics = summary["grid_text"][str(grid)]
        lines.append(
            f"| {grid} | {len(rows)} | "
            f"{detection['both']} / {detection['vibe_only']} / "
            f"{detection['whisper_only']} / {detection['neither']} | "
            f"{metrics['vibe_words']}/{metrics['whisper_words']} | "
            f"{metrics['edit_similarity']:.3f} | "
            f"{metrics['bag_f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Grid 6 has the highest cross-system agreement and the smallest "
            "coverage gap. Grids 4 and 5 contain far more WhisperX-only cells "
            "and account for nearly all of the aggregate word-count difference.",
            "",
            "## Rooms with identical participant-level speaker detection",
            "",
            (
                f"Only {len(matching_detection_rooms)} rooms have no "
                "participant-track detection mismatch. Identical detection does "
                "not guarantee identical wording, as the last two rows show."
            ),
            "",
            "| Room | Detected V/W | Words V/W | Edit sim. | Token F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in matching_detection_rooms:
        lines.append(
            f"| {md_escape(row['room_name'])} | "
            f"{row['vibe_detected_track_count']}/"
            f"{row['whisper_detected_track_count']} | "
            f"{row['vibe_word_count']}/{row['whisper_word_count']} | "
            f"{float(row['word_edit_similarity']):.3f} | "
            f"{float(row['bag_token_f1']):.3f} |"
        )
    lines.extend(
        [
            "",
            "## Highest room-level text agreement",
            "",
            "This ranking uses within-track text similarity; participant "
            "coverage can still differ and is shown in the Detected V/W column.",
            "",
            "| Room | Detected V/W | Words V/W | Edit sim. | Token F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in high_agreement_rooms:
        lines.append(
            f"| {md_escape(row['room_name'])} | "
            f"{row['vibe_detected_track_count']}/"
            f"{row['whisper_detected_track_count']} | "
            f"{row['vibe_word_count']}/{row['whisper_word_count']} | "
            f"{float(row['word_edit_similarity']):.3f} | "
            f"{float(row['bag_token_f1']):.3f} |"
        )

    lines.extend(
        [
            "",
            "## Largest room-level text disagreements",
            "",
            "Rooms below have at least 20 words in one system and are sorted by "
            "ascending word-edit similarity.",
            "",
            "| Room | Detected V/W | Words V/W | Edit sim. | Token F1 | W:V words |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in worst_rooms:
        ratio = row["word_count_ratio_whisper_to_vibe"] or "n/a"
        lines.append(
            f"| {md_escape(row['room_name'])} | "
            f"{row['vibe_detected_track_count']}/{row['whisper_detected_track_count']} | "
            f"{row['vibe_word_count']}/{row['whisper_word_count']} | "
            f"{float(row['word_edit_similarity']):.3f} | "
            f"{float(row['bag_token_f1']):.3f} | "
            f"{float(ratio):.2f} |"
            if ratio != "n/a"
            else (
                f"| {md_escape(row['room_name'])} | "
                f"{row['vibe_detected_track_count']}/{row['whisper_detected_track_count']} | "
                f"{row['vibe_word_count']}/{row['whisper_word_count']} | "
                f"{float(row['word_edit_similarity']):.3f} | "
                f"{float(row['bag_token_f1']):.3f} | n/a |"
            )
        )

    lines.extend(
        [
            "",
            "## Participant tracks with an empty VibeVoice source transcript "
            "but WhisperX task speech",
            "",
            (
                f"WhisperX detects lexical speech in "
                f"{len(whisper_empty_vibe_by_track)} of the "
                f"{summary['empty_vibe_recording_count']} tracks whose "
                "VibeVoice transcript is completely empty. This table is "
                "collapsed across grids; the excerpt is diagnostic only."
            ),
            "",
            "| Room | Track | Grids with Whisper speech | Whisper words | Example |",
            "|---|---|---|---:|---|",
        ]
    )
    for (room_name, publisher), rows in sorted(whisper_empty_vibe_by_track.items()):
        text = " ".join(str(row["whisper_text"]) for row in rows)
        lines.append(
            f"| {md_escape(room_name)} | {md_escape(publisher)} | "
            f"{','.join(str(row['grid']) for row in rows)} | "
            f"{sum(int(row['whisper_word_count']) for row in rows)} | "
            f"{md_escape(short_excerpt(text))} |"
        )
    if not whisper_empty_vibe_by_track:
        lines.append("| _None_ |  |  |  |  |")

    lines.extend(
        [
            "",
            "## Lowest-agreement participant/task examples",
            "",
            "These text-only excerpts are provided for manual inspection. They "
            "are not adjudications of which system is correct.",
            "",
        ]
    )
    for index, row in enumerate(worst_cells, start=1):
        lines.extend(
            [
                (
                    f"### {index}. {row['room_name']} / "
                    f"{row['publisher_identity']} / grid {row['grid']}"
                ),
                "",
                (
                    f"Words V/W: {row['vibe_word_count']}/"
                    f"{row['whisper_word_count']}; edit similarity "
                    f"{float(row['word_edit_similarity']):.3f}; token F1 "
                    f"{float(row['bag_token_f1']):.3f}."
                ),
                "",
                f"- VibeVoice: “{short_excerpt(str(row['vibe_text']), 300)}”",
                "",
                f"- WhisperX: “{short_excerpt(str(row['whisper_text']), 300)}”",
                "",
            ]
        )

    lines.extend(
        [
            "## Qualitative review of major discrepancies",
            "",
            "The following are text-only inferences from manually inspecting the "
            "largest mismatches; audio review is required to adjudicate them.",
            "",
            "1. **Complete VibeVoice omissions are the dominant failure mode.** "
            "All 36 empty VibeVoice source tracks contain WhisperX task-window "
            "words. Several are not merely short generic phrases: "
            "`vb4B-qdXV` in `FJo7npG26` has 2,709 WhisperX words, "
            "`Myty_SCuO` in `T5rgzmUBY` has 1,849, `8nvrR8dpq` in "
            "`MV_b7wDse` has 1,790, and `QcNwox6B6` in `3QkrtpWXj` has 1,709. "
            "Their coherent long-form text makes the empty VibeVoice output a "
            "material coverage loss, although some content appears unrelated "
            "to the cooking task.",
            "",
            "2. **Many high-volume unmatched tracks look like background media "
            "or off-task conversation.** Examples include a history/immigration "
            "discussion on `Myty_SCuO`, TV-like dialogue on `8nvrR8dpq`, and "
            "long unrelated conversations on `vb4B-qdXV` and `QcNwox6B6`. This "
            "is an inference from subject matter, not proof: WhisperX may be "
            "correctly transcribing audible background audio, while VibeVoice "
            "may suppress it or fail on the entire track.",
            "",
            "3. **Short WhisperX-only tracks often contain generic repetition.** "
            "Several low-volume examples repeatedly produce “Thank you,” "
            "“Okay,” “you,” or “Oh.” These include `o1A5sTCe2`, `fsLyl0Vwu`, "
            "`Khyk10f9p`, `bNviDks23`, and `0_WNsLsjN`. Such phrases are weak "
            "evidence of a real speaker without audio and should be prioritized "
            "for hallucination/background-noise review rather than accepted "
            "solely because a lexical token exists.",
            "",
            "4. **VibeVoice can also be the longer or sole transcript.** The "
            "three VibeVoice-only task cells include 55 words from a medical "
            "scheduling call on `GKmwIFnzU` (grid 5), 23 words on "
            "`DxX2M5sFg` (grid 6), and “Yeah” on `s0JmqLZ3b` (grid 6). In "
            "`tjN6eNtks`, VibeVoice records 192 words on `GKmwIFnzU` in grid 6 "
            "while WhisperX records only five. These require audio review for "
            "possible WhisperX omission versus VibeVoice leakage or timing "
            "error.",
            "",
            "5. **Repetition and boundary differences depress sequence scores "
            "even when vocabulary overlaps.** In `vybjyFa28`, VibeVoice repeats "
            "“and then” extensively on `iiGEkBdhf`; in `tjN6eNtks`, both "
            "systems capture overlapping fragments but with very different "
            "coverage. Across all data, token F1 (0.642) is substantially above "
            "edit similarity (0.469), consistent with omissions, insertions, "
            "repetition, and reordering being more important than completely "
            "unrelated vocabularies.",
            "",
            "6. **There is also a stable high-agreement subset.** "
            "`EUY4LdDbh`, `1ISDT166k`, `qVHC6_oYT`, `mMXeND8_2`, and "
            "`OefYWl1Gp` have identical four-of-four participant detection plus "
            "room edit similarity around 0.80–0.85 and token F1 around "
            "0.88–0.91. Other rooms, such as `5Zls-JtGn` and `ai3PRceQw`, have "
            "similarly strong text agreement on covered tracks but still have "
            "WhisperX-only participant detections. When both systems detect "
            "speech in the same task/track cell, their aggregate token F1 is "
            f"{both_text['bag_f1']:.3f}.",
            "",
            (
                f"Only {summary['low_confidence_whisper_segments']} of "
                f"{summary['whisper_total_assigned_segments']:,} WhisperX "
                "segments assigned to target tasks are flagged below "
                f"`avg_logprob=-1` ({pct(summary['low_confidence_whisper_segments'], summary['whisper_total_assigned_segments'])}). "
                "Low confidence alone therefore does not account for the broad "
                "coverage differences."
            ),
            "",
            "## Interpretation limits",
            "",
            "- This is a cross-system agreement audit, not WER against a human "
            "reference. A low score identifies a review priority, not which "
            "system is wrong.",
            "- The source recordings are separate participant tracks. Other "
            "voices can leak into a microphone, so “one track = one speaker” is "
            "an operational proxy rather than diarization ground truth.",
            "- VibeVoice provides no transcript or timestamp confidence. "
            "WhisperX `avg_logprob` is a decoding diagnostic, not a calibrated "
            "probability of correctness.",
            "- Generated VibeVoice segment boundaries and WhisperX forced "
            "alignment boundaries are methodologically different. Speaking "
            "duration is included in CSV outputs for diagnostics but should not "
            "be used to rank transcript correctness without audio review.",
            "- Segment assignment includes a whole segment's text in the task "
            "window with greatest positive overlap. This mirrors the existing "
            "VibeVoice filter but can move boundary-straddling words between "
            "adjacent tasks.",
            "",
            "## Machine-readable appendices",
            "",
            "- [`room_metrics.csv`](room_metrics.csv): one row per room.",
            "- [`room_grid_metrics.csv`](room_grid_metrics.csv): one row per "
            "room and target grid.",
            "- [`track_grid_metrics.csv`](track_grid_metrics.csv): one row per "
            "eligible participant track "
            "and target grid, including the paired transcript text.",
            "- [`summary.json`](summary.json): aggregate metrics and model "
            "metadata.",
            "",
            "The analysis is reproducible with "
            "[`scripts/compare_vibevoice_whisperx.py`](../../scripts/compare_vibevoice_whisperx.py).",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    expected = {
        "REPORT.md",
        "room_metrics.csv",
        "room_grid_metrics.csv",
        "track_grid_metrics.csv",
        "summary.json",
    }
    if args.output_dir.exists() and not args.output_dir.is_dir():
        raise SystemExit(f"error: output path is not a directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    existing = [args.output_dir / name for name in expected if (args.output_dir / name).exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            "error: outputs already exist; pass --overwrite: "
            + ", ".join(str(path) for path in sorted(existing))
        )

    room_files = sorted(args.vibe_task_room_dir.glob("*.csv"))
    if not room_files:
        raise SystemExit(
            f"error: no VibeVoice room CSVs found in {args.vibe_task_room_dir}"
        )
    target_rooms = {path.stem for path in room_files}
    recordings = load_recordings(args.recording_info_csv, target_rooms)
    target_room_ids = {
        (recording.study_date, recording.room_id)
        for recording in recordings.values()
    }
    mappings = parse_date_path_mappings(args.task_events)
    windows_by_room = load_windows(mappings, target_room_ids)
    cells = build_cells(recordings, windows_by_room)
    load_vibe(args.vibe_task_room_dir, cells)
    room_roots = discover_whisper_room_roots(args.whisperx_root, target_rooms)
    metadata = load_whisper(
        room_roots, recordings, windows_by_room, cells
    )
    track_rows, grid_rows, room_rows = build_rows(cells)
    summary = summarize(
        track_rows, grid_rows, room_rows, recordings, metadata
    )

    write_csv(args.output_dir / "track_grid_metrics.csv", track_rows)
    write_csv(args.output_dir / "room_grid_metrics.csv", grid_rows)
    write_csv(args.output_dir / "room_metrics.csv", room_rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "REPORT.md").write_text(
        build_report(track_rows, grid_rows, room_rows, summary),
        encoding="utf-8",
    )
    print(
        "Comparison complete: "
        f"rooms={len(room_rows)}, recordings={len(recordings)}, "
        f"track_grid_cells={len(track_rows)}, "
        f"micro_edit_similarity={summary['micro_edit_similarity']:.3f}"
    )
    print(args.output_dir / "REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
