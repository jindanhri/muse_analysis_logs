#!/usr/bin/env python3
"""Build representative audio-review clips for grouped off-task candidates.

This script does not cut audio.  It validates the canonical off-task group and
segment CSVs, chooses representative segments deterministically, and writes a
manifest accepted by ``slice_audio_segments.py``.

Usage::

    python scripts/build_off_task_audio_manifest.py \
      OFF_TASK_GROUPS_CSV OFF_TASK_SEGMENTS_CSV AUDIO_ROOT OUTPUT_MANIFEST_CSV \
      [--overwrite] [--samples-per-group 3] [--padding-sec 4]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Sequence


GROUP_REQUIRED_COLUMNS = ("selected_segment_count",)
SEGMENT_REQUIRED_COLUMNS = (
    "source_csv_line",
    "media_relative_path",
    "recording_start_sec",
    "recording_end_sec",
    "segment_index",
    "text",
    "avg_logprob",
)
GROUP_ID_COLUMNS = ("review_group_id", "group_id")
OUTPUT_COLUMNS = (
    "source_audio",
    "segment_id",
    "start",
    "end",
    "review_group_id",
    "clip_label",
    "source_csv_line",
    "representative_segment_index",
    "representative_text",
    "representative_avg_logprob",
)
LEXICAL_WORD_RE = re.compile(
    r"[^\W_]+(?:['\N{RIGHT SINGLE QUOTATION MARK}][^\W_]+)*", re.UNICODE
)


class ManifestError(ValueError):
    """An input or output condition prevents safe manifest generation."""


@dataclass(frozen=True)
class CsvDocument:
    path: Path
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class Segment:
    review_group_id: str
    source_csv_line: int
    source_csv_line_text: str
    media_relative_path: str
    start: Decimal
    end: Decimal
    segment_index: str
    text: str
    avg_logprob: str

    @property
    def duration(self) -> Decimal:
        return self.end - self.start


def positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def nonnegative_decimal_argument(value: str) -> Decimal:
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(
            "must be a finite, non-negative number"
        ) from exc
    if not parsed.is_finite() or parsed < 0:
        raise argparse.ArgumentTypeError("must be a finite, non-negative number")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Choose representative off-task transcript segments and build an "
            "audio-slicing manifest."
        )
    )
    parser.add_argument("off_task_groups_csv", type=Path)
    parser.add_argument("off_task_segments_csv", type=Path)
    parser.add_argument("audio_root", type=Path)
    parser.add_argument("output_manifest_csv", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace OUTPUT_MANIFEST_CSV if it already exists.",
    )
    parser.add_argument(
        "--samples-per-group",
        type=positive_integer,
        default=3,
        help="Maximum representatives per group (default: 3).",
    )
    parser.add_argument(
        "--padding-sec",
        type=nonnegative_decimal_argument,
        default=Decimal("4"),
        help="Audio context before and after each representative (default: 4).",
    )
    return parser.parse_args(argv)


def read_csv_document(path: Path, label: str) -> CsvDocument:
    if not path.is_file():
        raise ManifestError(f"{label} CSV does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as input_file:
            reader = csv.reader(input_file)
            try:
                header = tuple(next(reader))
            except StopIteration as exc:
                raise ManifestError(f"{label} CSV is empty: {path}") from exc
            if not header or any(not name for name in header):
                raise ManifestError(f"{label} CSV has an empty column name: {path}")
            duplicates = sorted({name for name in header if header.count(name) > 1})
            if duplicates:
                raise ManifestError(
                    f"{label} CSV has duplicate columns: {', '.join(duplicates)}"
                )

            rows: list[dict[str, str]] = []
            for line_number, values in enumerate(reader, start=2):
                if len(values) != len(header):
                    raise ManifestError(
                        f"{label} CSV line {line_number} has {len(values)} values; "
                        f"expected {len(header)}."
                    )
                rows.append(dict(zip(header, values)))
    except UnicodeError as exc:
        raise ManifestError(f"{label} CSV is not valid UTF-8: {path}: {exc}") from exc
    except csv.Error as exc:
        raise ManifestError(f"Could not parse {label} CSV {path}: {exc}") from exc
    except OSError as exc:
        raise ManifestError(f"Could not read {label} CSV {path}: {exc}") from exc
    return CsvDocument(path=path, fieldnames=header, rows=tuple(rows))


def require_columns(
    document: CsvDocument, required: Sequence[str], label: str
) -> None:
    missing = [column for column in required if column not in document.fieldnames]
    if missing:
        raise ManifestError(
            f"{label} CSV is missing required columns: {', '.join(missing)}"
        )


def resolve_group_id_column(document: CsvDocument, label: str) -> str:
    available = [
        column for column in GROUP_ID_COLUMNS if column in document.fieldnames
    ]
    if not available:
        raise ManifestError(
            f"{label} CSV is missing required group ID column; expected "
            "review_group_id or group_id."
        )
    return available[0]


def parse_nonnegative_decimal(value: str, label: str) -> Decimal:
    cleaned = value.strip()
    if not cleaned:
        raise ManifestError(f"{label} is blank.")
    try:
        parsed = Decimal(cleaned)
    except InvalidOperation as exc:
        raise ManifestError(f"{label} is not a valid number: {value!r}.") from exc
    if not parsed.is_finite() or parsed < 0:
        raise ManifestError(
            f"{label} must be a finite, non-negative number: {value!r}."
        )
    return parsed


def parse_positive_csv_integer(value: str, label: str) -> int:
    cleaned = value.strip()
    try:
        parsed = int(cleaned)
    except ValueError as exc:
        raise ManifestError(f"{label} must be a positive integer: {value!r}.") from exc
    if parsed <= 0 or str(parsed) != cleaned:
        raise ManifestError(f"{label} must be a positive integer: {value!r}.")
    return parsed


def validate_relative_media_path(
    value: str, audio_root: Path, label: str
) -> tuple[str, Path]:
    cleaned = value.strip()
    if not cleaned:
        raise ManifestError(f"{label} is blank.")
    relative = Path(cleaned)
    if relative.is_absolute() or ".." in relative.parts:
        raise ManifestError(
            f"{label} must be a path relative to AUDIO_ROOT: {value!r}."
        )
    source_path = audio_root / relative
    if not source_path.is_file():
        raise ManifestError(f"{label} source media does not exist: {source_path}")
    return cleaned, source_path


def load_and_validate(
    groups_csv: Path,
    segments_csv: Path,
    audio_root: Path,
) -> dict[str, list[Segment]]:
    if not audio_root.is_dir():
        raise ManifestError(f"AUDIO_ROOT is not a directory: {audio_root}")

    groups = read_csv_document(groups_csv, "Off-task groups")
    segments = read_csv_document(segments_csv, "Off-task segments")
    require_columns(groups, GROUP_REQUIRED_COLUMNS, "Off-task groups")
    require_columns(segments, SEGMENT_REQUIRED_COLUMNS, "Off-task segments")
    groups_id_column = resolve_group_id_column(groups, "Off-task groups")
    segments_id_column = resolve_group_id_column(segments, "Off-task segments")
    if not groups.rows:
        raise ManifestError("Off-task groups CSV has no data rows.")
    if not segments.rows:
        raise ManifestError("Off-task segments CSV has no data rows.")

    expected_counts: dict[str, int] = {}
    group_lines: dict[str, int] = {}
    for line_number, row in enumerate(groups.rows, start=2):
        group_id = row[groups_id_column].strip()
        if not group_id:
            raise ManifestError(
                f"Off-task groups CSV line {line_number} has blank review_group_id."
            )
        if group_id in expected_counts:
            raise ManifestError(
                "Off-task groups CSV has duplicate review_group_id "
                f"{group_id!r} at lines {group_lines[group_id]} and {line_number}."
            )
        expected_counts[group_id] = parse_positive_csv_integer(
            row["selected_segment_count"],
            f"Off-task groups CSV line {line_number} selected_segment_count",
        )
        group_lines[group_id] = line_number

    by_group: dict[str, list[Segment]] = {group_id: [] for group_id in expected_counts}
    seen_source_lines: dict[int, int] = {}
    group_media: dict[str, tuple[str, int]] = {}
    for line_number, row in enumerate(segments.rows, start=2):
        group_id = row[segments_id_column].strip()
        if not group_id:
            raise ManifestError(
                f"Off-task segments CSV line {line_number} has blank review_group_id."
            )
        if group_id not in expected_counts:
            raise ManifestError(
                f"Off-task segments CSV line {line_number} refers to unknown "
                f"review_group_id {group_id!r}."
            )
        source_line = parse_positive_csv_integer(
            row["source_csv_line"],
            f"Off-task segments CSV line {line_number} source_csv_line",
        )
        if source_line in seen_source_lines:
            raise ManifestError(
                f"Off-task segments CSV has duplicate source_csv_line {source_line} "
                f"at lines {seen_source_lines[source_line]} and {line_number}."
            )
        seen_source_lines[source_line] = line_number

        media_relative_path, _ = validate_relative_media_path(
            row["media_relative_path"],
            audio_root,
            f"Off-task segments CSV line {line_number} media_relative_path",
        )
        prior_media = group_media.get(group_id)
        if prior_media is not None and prior_media[0] != media_relative_path:
            raise ManifestError(
                f"Off-task group {group_id!r} contains multiple media paths: "
                f"{prior_media[0]!r} (line {prior_media[1]}) and "
                f"{media_relative_path!r} (line {line_number})."
            )
        group_media[group_id] = (media_relative_path, line_number)

        start = parse_nonnegative_decimal(
            row["recording_start_sec"],
            f"Off-task segments CSV line {line_number} recording_start_sec",
        )
        end = parse_nonnegative_decimal(
            row["recording_end_sec"],
            f"Off-task segments CSV line {line_number} recording_end_sec",
        )
        if end <= start:
            raise ManifestError(
                f"Off-task segments CSV line {line_number} recording_end_sec "
                "must be greater than recording_start_sec."
            )
        segment_index = row["segment_index"].strip()
        if not segment_index:
            raise ManifestError(
                f"Off-task segments CSV line {line_number} has blank segment_index."
            )

        by_group[group_id].append(
            Segment(
                review_group_id=group_id,
                source_csv_line=source_line,
                source_csv_line_text=row["source_csv_line"].strip(),
                media_relative_path=media_relative_path,
                start=start,
                end=end,
                segment_index=segment_index,
                text=row["text"],
                avg_logprob=row["avg_logprob"].strip(),
            )
        )

    actual_group_ids = {group_id for group_id, rows in by_group.items() if rows}
    expected_group_ids = set(expected_counts)
    missing_groups = sorted(expected_group_ids - actual_group_ids)
    if missing_groups:
        raise ManifestError(
            "Off-task segments CSV is missing group(s) declared by the groups CSV: "
            + ", ".join(repr(group_id) for group_id in missing_groups)
        )

    count_mismatches = [
        (group_id, expected_counts[group_id], len(by_group[group_id]))
        for group_id in sorted(expected_counts)
        if expected_counts[group_id] != len(by_group[group_id])
    ]
    if count_mismatches:
        details = "; ".join(
            f"{group_id!r}: expected {expected}, found {actual}"
            for group_id, expected, actual in count_mismatches
        )
        raise ManifestError(
            f"Off-task group selected_segment_count mismatch: {details}"
        )
    return by_group


def lexical_word_count(text: str) -> int:
    """Count Unicode letter/number tokens, excluding punctuation and emoji."""

    return len(LEXICAL_WORD_RE.findall(text))


def choose_representatives(
    segments: Sequence[Segment], samples_per_group: int
) -> list[Segment]:
    """Choose one strong representative from each chronological quantile bin."""

    if samples_per_group <= 0:
        raise ManifestError("samples_per_group must be a positive integer.")
    ordered = sorted(
        segments,
        key=lambda segment: (
            segment.start,
            segment.end,
            segment.source_csv_line,
            segment.segment_index,
        ),
    )
    sample_count = min(samples_per_group, len(ordered))
    chosen: list[Segment] = []
    for bin_index in range(sample_count):
        first = bin_index * len(ordered) // sample_count
        after_last = (bin_index + 1) * len(ordered) // sample_count
        candidates = ordered[first:after_last]
        representative = max(
            candidates,
            key=lambda segment: (
                lexical_word_count(segment.text),
                segment.duration,
                -segment.start,
                -segment.end,
                -segment.source_csv_line,
            ),
        )
        chosen.append(representative)
    return chosen


def format_decimal(value: Decimal) -> str:
    rendered = format(value, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered or "0"


def safe_group_slug(group_id: str) -> str:
    slug = "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in group_id
    ).strip("._-")
    slug = slug[:36] or "group"
    digest = hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8]
    return f"{slug}-{digest}"


def build_manifest_rows(
    by_group: dict[str, list[Segment]],
    samples_per_group: int = 3,
    padding_sec: Decimal = Decimal("4"),
) -> list[dict[str, str]]:
    if samples_per_group <= 0:
        raise ManifestError("samples_per_group must be a positive integer.")
    if not padding_sec.is_finite() or padding_sec < 0:
        raise ManifestError("padding_sec must be finite and non-negative.")

    output: list[dict[str, str]] = []
    for group_id in sorted(by_group):
        representatives = choose_representatives(
            by_group[group_id], samples_per_group
        )
        group_slug = safe_group_slug(group_id)
        for sample_number, segment in enumerate(representatives, start=1):
            clip_start = max(Decimal(0), segment.start - padding_sec)
            clip_end = segment.end + padding_sec
            if clip_start > segment.start or clip_end < segment.end:
                raise AssertionError("Padded clip does not contain its target segment.")
            output.append(
                {
                    "source_audio": segment.media_relative_path,
                    "segment_id": (
                        f"offtask-{group_slug}-sample-{sample_number:02d}"
                    ),
                    "start": format_decimal(clip_start),
                    "end": format_decimal(clip_end),
                    "review_group_id": group_id,
                    "clip_label": (
                        f"{group_id}: representative {sample_number} of "
                        f"{len(representatives)}"
                    ),
                    "source_csv_line": segment.source_csv_line_text,
                    "representative_segment_index": segment.segment_index,
                    "representative_text": segment.text,
                    "representative_avg_logprob": segment.avg_logprob,
                }
            )
    return output


def atomic_write_manifest(
    output_path: Path,
    rows: Sequence[dict[str, str]],
    overwrite: bool = False,
) -> None:
    if output_path.exists() and not overwrite:
        raise ManifestError(
            f"Output manifest already exists: {output_path}. "
            "Re-run with --overwrite to replace it."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(
            file_descriptor, "w", encoding="utf-8", newline=""
        ) as output_file:
            writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            output_file.flush()
            os.fsync(output_file.fileno())
        if output_path.exists() and not overwrite:
            raise ManifestError(
                f"Output manifest already exists: {output_path}. "
                "Re-run with --overwrite to replace it."
            )
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def run(
    groups_csv: Path,
    segments_csv: Path,
    audio_root: Path,
    output_manifest_csv: Path,
    *,
    samples_per_group: int = 3,
    padding_sec: Decimal = Decimal("4"),
    overwrite: bool = False,
) -> list[dict[str, str]]:
    if output_manifest_csv.exists() and not overwrite:
        raise ManifestError(
            f"Output manifest already exists: {output_manifest_csv}. "
            "Re-run with --overwrite to replace it."
        )
    by_group = load_and_validate(groups_csv, segments_csv, audio_root)
    rows = build_manifest_rows(by_group, samples_per_group, padding_sec)
    atomic_write_manifest(output_manifest_csv, rows, overwrite=overwrite)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        rows = run(
            args.off_task_groups_csv,
            args.off_task_segments_csv,
            args.audio_root,
            args.output_manifest_csv,
            samples_per_group=args.samples_per_group,
            padding_sec=args.padding_sec,
            overwrite=args.overwrite,
        )
    except (ManifestError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    group_count = len({row["review_group_id"] for row in rows})
    print(
        f"Wrote {len(rows)} representative clip(s) for {group_count} group(s): "
        f"{args.output_manifest_csv}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
