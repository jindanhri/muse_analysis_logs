"""Slice MP3/MP4 audio into timestamp-defined WAV clips with ffmpeg.

Usage examples:
    python3 scripts/slice_audio_segments.py timestamps.csv \
        --audio-root datafiles/audio \
        --output-dir datafiles/audio_segments
    python3 scripts/slice_audio_segments.py timestamps.csv \
        --output-dir datafiles/audio_segments \
        --dry-run

The timestamp CSV must include these columns:
    source_audio, segment_id, start, end

Timestamps may be decimal seconds, such as 12.5, or clock values, such as
00:01:12.500. Relative source_audio paths are resolved against --audio-root
when provided, otherwise against the manifest CSV directory.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".mp4"}
REQUIRED_COLUMNS = ("source_audio", "segment_id", "start", "end")
INDEX_COLUMNS = (
    "source_audio",
    "segment_id",
    "start",
    "end",
    "duration",
    "output_path",
)


@dataclass(frozen=True)
class Segment:
    """A validated audio segment ready to be cut."""

    row_number: int
    source_audio: Path
    segment_id: str
    start: float
    end: float
    output_path: Path
    metadata: dict[str, str]

    @property
    def duration(self) -> float:
        return self.end - self.start


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cut timestamp-defined audio clips from MP3/MP4 inputs."
    )
    parser.add_argument(
        "manifest_csv",
        type=Path,
        help="CSV containing source_audio, segment_id, start, and end columns.",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=None,
        help=(
            "Directory used to resolve relative source_audio paths. "
            "Defaults to the manifest CSV directory."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where WAV clips and segments_index.csv will be written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing clips and index files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print planned cuts without writing files.",
    )
    parser.add_argument(
        "--ffmpeg-bin",
        default="ffmpeg",
        help="ffmpeg executable to use. Defaults to 'ffmpeg'.",
    )
    return parser.parse_args(argv)


def parse_timestamp(value: str) -> float:
    timestamp = str(value).strip()
    if not timestamp:
        raise ValueError("Timestamp is empty.")

    if ":" not in timestamp:
        try:
            seconds = float(timestamp)
        except ValueError as exc:
            raise ValueError(f"Invalid timestamp: {value}") from exc
        if seconds < 0:
            raise ValueError(f"Timestamp must be non-negative: {value}")
        return seconds

    parts = timestamp.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"Invalid clock timestamp: {value}")

    if any(not part.strip() for part in parts):
        raise ValueError(f"Invalid clock timestamp: {value}")

    try:
        higher_order_parts = [int(part) for part in parts[:-1]]
        seconds = float(parts[-1])
    except ValueError as exc:
        raise ValueError(f"Invalid clock timestamp: {value}") from exc

    if seconds < 0 or any(part < 0 for part in higher_order_parts):
        raise ValueError(f"Timestamp must be non-negative: {value}")

    if len(parts) == 2:
        minutes = higher_order_parts[0]
        hours = 0.0
    else:
        hours, minutes = higher_order_parts

    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"Clock timestamp minutes/seconds out of range: {value}")

    return hours * 3600 + minutes * 60 + seconds


def format_seconds(seconds: float) -> str:
    formatted = f"{seconds:.6f}".rstrip("0").rstrip(".")
    return formatted or "0"


def validate_segment_id(segment_id: str, row_number: int) -> str:
    cleaned = str(segment_id).strip()
    if not cleaned:
        raise ValueError(f"Row {row_number}: segment_id is required.")
    if cleaned in {".", ".."} or "/" in cleaned or "\\" in cleaned:
        raise ValueError(
            f"Row {row_number}: segment_id must be a file name, not a path."
        )
    return cleaned


def resolve_source_audio(
    source_audio_value: str,
    manifest_path: Path,
    audio_root: Path | None,
) -> Path:
    source_audio = Path(str(source_audio_value).strip())
    if source_audio.is_absolute():
        return source_audio

    base_dir = audio_root if audio_root is not None else manifest_path.parent
    return base_dir / source_audio


def load_segments(
    manifest_csv: Path,
    output_dir: Path,
    audio_root: Path | None = None,
    overwrite: bool = False,
) -> tuple[list[Segment], list[str]]:
    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Manifest CSV does not exist: {manifest_csv}")

    errors: list[str] = []
    segments: list[Segment] = []
    output_paths: set[Path] = set()

    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        fieldnames = reader.fieldnames or []
        missing_columns = [
            column for column in REQUIRED_COLUMNS if column not in fieldnames
        ]
        if missing_columns:
            missing = ", ".join(missing_columns)
            raise ValueError(f"Missing required column(s): {missing}")

        metadata_columns = [
            column for column in fieldnames if column not in REQUIRED_COLUMNS
        ]

        for row_number, row in enumerate(reader, start=2):
            try:
                segment_id = validate_segment_id(
                    row.get("segment_id", ""),
                    row_number,
                )
                start = parse_timestamp(row.get("start", ""))
                end = parse_timestamp(row.get("end", ""))
            except ValueError as exc:
                errors.append(str(exc))
                continue

            source_audio = resolve_source_audio(
                row.get("source_audio", ""),
                manifest_csv,
                audio_root,
            )
            source_extension = source_audio.suffix.lower()
            output_path = output_dir / source_audio.stem / f"{segment_id}.wav"

            if not source_audio.is_file():
                errors.append(
                    f"Row {row_number}: source_audio does not exist: {source_audio}"
                )
            if source_extension not in SUPPORTED_AUDIO_EXTENSIONS:
                supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
                errors.append(
                    f"Row {row_number}: unsupported source_audio extension "
                    f"{source_extension!r}; expected one of {supported}."
                )
            if end <= start:
                errors.append(
                    f"Row {row_number}: end must be greater than start "
                    f"({format_seconds(start)} >= {format_seconds(end)})."
                )
            if output_path in output_paths:
                errors.append(
                    f"Row {row_number}: duplicate output path: {output_path}"
                )
            if output_path.exists() and not overwrite:
                errors.append(
                    f"Row {row_number}: output already exists: {output_path}. "
                    "Re-run with --overwrite to replace it."
                )

            output_paths.add(output_path)
            metadata = {column: row.get(column, "") for column in metadata_columns}
            segments.append(
                Segment(
                    row_number=row_number,
                    source_audio=source_audio,
                    segment_id=segment_id,
                    start=start,
                    end=end,
                    output_path=output_path,
                    metadata=metadata,
                )
            )

    if not segments and not errors:
        errors.append("Manifest CSV contains no segment rows.")
    if errors:
        raise ValueError("Validation failed:\n" + "\n".join(errors))

    return segments, metadata_columns


def build_ffmpeg_command(
    ffmpeg_bin: str,
    segment: Segment,
    output_path: Path,
) -> list[str]:
    return [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(segment.source_audio),
        "-ss",
        format_seconds(segment.start),
        "-t",
        format_seconds(segment.duration),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-y",
        str(output_path),
    ]


def cut_segment(
    segment: Segment,
    ffmpeg_bin: str = "ffmpeg",
    overwrite: bool = False,
) -> None:
    segment.output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{segment.output_path.stem}.",
        suffix=".wav",
        dir=segment.output_path.parent,
    )
    os.close(fd)
    temp_path = Path(temp_name)

    try:
        command = build_ffmpeg_command(ffmpeg_bin, segment, temp_path)
        subprocess.run(command, check=True, capture_output=True, text=True)

        if segment.output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Output already exists: {segment.output_path}. "
                "Re-run with --overwrite to replace it."
            )
        temp_path.replace(segment.output_path)
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        message = (
            f"ffmpeg failed for row {segment.row_number}: {segment.source_audio}"
        )
        if stderr:
            message = f"{message}\n{stderr}"
        raise RuntimeError(message) from exc
    finally:
        if temp_path.exists():
            temp_path.unlink()


def write_index(
    segments: list[Segment],
    metadata_columns: list[str],
    index_path: Path,
    overwrite: bool = False,
) -> None:
    if index_path.exists() and not overwrite:
        raise FileExistsError(
            f"Index already exists: {index_path}. "
            "Re-run with --overwrite to replace it."
        )

    index_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(INDEX_COLUMNS) + metadata_columns
    with index_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for segment in segments:
            row = {
                "source_audio": str(segment.source_audio),
                "segment_id": segment.segment_id,
                "start": format_seconds(segment.start),
                "end": format_seconds(segment.end),
                "duration": format_seconds(segment.duration),
                "output_path": str(segment.output_path),
            }
            row.update(segment.metadata)
            writer.writerow(row)


def print_dry_run(segments: list[Segment]) -> None:
    for segment in segments:
        print(
            f"{segment.segment_id}: {segment.source_audio} "
            f"[{format_seconds(segment.start)} - {format_seconds(segment.end)}] "
            f"-> {segment.output_path}"
        )
    print(f"Dry run validated {len(segments)} segment(s). No files written.")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    segments, metadata_columns = load_segments(
        manifest_csv=args.manifest_csv,
        output_dir=args.output_dir,
        audio_root=args.audio_root,
        overwrite=args.overwrite or args.dry_run,
    )
    index_path = args.output_dir / "segments_index.csv"

    if args.dry_run:
        print_dry_run(segments)
        return 0

    if index_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Index already exists: {index_path}. "
            "Re-run with --overwrite to replace it."
        )

    for segment in segments:
        cut_segment(segment, ffmpeg_bin=args.ffmpeg_bin, overwrite=args.overwrite)
        print(f"Wrote clip: {segment.output_path}")

    write_index(
        segments=segments,
        metadata_columns=metadata_columns,
        index_path=index_path,
        overwrite=args.overwrite,
    )
    print(f"Wrote index: {index_path}")
    print(f"Finished slicing {len(segments)} segment(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
