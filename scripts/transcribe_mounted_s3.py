#!/usr/bin/env python3
"""Transcribe timestamped player recordings from a locally mounted S3 tree.

Expected input layout::

    <input-root>/
      session_20260710-174718_vQkYsp7L8/
        oHFQed8Q9/
          oHFQed8Q9.mp4
          EG_pJJ62CjorYaa.json

The JSON metadata filename is normally the egress ID, while the audio filename
and parent directory are the player session ID. ``started_at`` and ``ended_at``
are Unix timestamps in nanoseconds.

The script uses OpenAI ``whisper-1`` with segment and word timestamps. It writes
per-player transcripts and a merged session timeline without changing anything
under ``--input-root``.

Example::

    export OPENAI_API_KEY="..."
    python scripts/transcribe_mounted_s3.py \
      --input-root /home/jindanhuang/mys3bucket/recordings \
      --folder-prefix session_20260710 \
      --output-root /path/to/transcription-results
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import csv
import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from openai import OpenAI
from tqdm import tqdm

AUDIO_EXTENSIONS = {
    ".flac",
    ".m4a",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".ogg",
    ".wav",
    ".webm",
}
# ASR_MODEL = "whisper-1"
ASR_PROVIDER = "openai"
PIPELINE_VERSION = "v2"
# RESPONSE_FORMAT = "verbose_json"
# TIMESTAMP_GRANULARITIES = ["segment", "word"]
NANOSECONDS_PER_SECOND = 1_000_000_000
ASR_MODEL = "gpt-4o-transcribe"
RESPONSE_FORMAT = "json"
TIMESTAMP_GRANULARITIES = []

SEGMENT_FIELDNAMES = [
    "room_name",
    "room_id",
    "session_date",
    "recording_id",
    "player_session_id",
    "publisher_identity",
    "egress_id",
    "speaker_label",
    "chunk_id",
    "source_segment_id",
    "segment_id",
    "recording_start_sec",
    "recording_end_sec",
    "session_start_sec",
    "session_end_sec",
    "absolute_start_ns",
    "absolute_end_ns",
    "absolute_start_utc",
    "absolute_end_utc",
    "text",
    "avg_logprob",
    "compression_ratio",
    "no_speech_prob",
    "timestamp_source",
    "asr_provider",
    "asr_model",
    "pipeline_version",
]

WORD_FIELDNAMES = [
    "room_name",
    "room_id",
    "session_date",
    "recording_id",
    "player_session_id",
    "publisher_identity",
    "egress_id",
    "speaker_label",
    "chunk_id",
    "word_index",
    "word",
    "recording_start_sec",
    "recording_end_sec",
    "session_start_sec",
    "session_end_sec",
    "absolute_start_ns",
    "absolute_end_ns",
    "absolute_start_utc",
    "absolute_end_utc",
    "asr_provider",
    "asr_model",
    "pipeline_version",
]


@dataclasses.dataclass
class ManifestRow:
    """One validated player recording ready for transcription."""

    recording_id: str
    room_name: str
    room_id: Optional[str]
    session_date: str
    session_dir: str
    session_start_ns: str
    player_session_id: str
    publisher_identity: Optional[str]
    egress_id: Optional[str]
    source_audio_path: str
    source_metadata_path: str
    started_at_ns: str
    ended_at_ns: Optional[str]
    duration_sec: Optional[float]
    output_dir: str
    asr_provider: str = ASR_PROVIDER
    asr_model: str = ASR_MODEL
    response_format: str = RESPONSE_FORMAT
    timestamp_granularities: List[str] = dataclasses.field(
        default_factory=lambda: list(TIMESTAMP_GRANULARITIES)
    )
    pipeline_version: str = PIPELINE_VERSION
    status: str = "DISCOVERED"
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class ChunkInfo:
    chunk_id: int
    path: str
    chunk_start_sec: float
    chunk_end_sec: float
    duration_sec: float
    file_size_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


def slug_path_part(value: Optional[str], fallback: str = "unknown") -> str:
    """Make a value safe as one path component while preserving useful IDs."""
    text = str(value or fallback).strip()
    text = re.sub(r"[^A-Za-z0-9._=-]+", "_", text)
    text = text.strip("._-")
    return text or fallback


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as file_obj:
        value = json.load(file_obj)
    if not isinstance(value, dict):
        raise ValueError("metadata JSON must contain an object")
    return value


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_obj:
        json.dump(obj, file_obj, ensure_ascii=False, indent=2)
        file_obj.write("\n")


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_obj:
        file_obj.write(content)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_obj:
        for row in rows:
            file_obj.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            file_obj.write("\n")


def write_csv(
    path: Path,
    rows: Iterable[Dict[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_ns(value: Any) -> Optional[str]:
    """Parse an exact non-negative integer nanosecond timestamp.

    Floats are rejected because epoch nanoseconds cannot be represented exactly
    by a binary float at the magnitudes used by these recordings.
    """
    if isinstance(value, bool) or value is None or isinstance(value, float):
        return None
    if isinstance(value, int):
        return str(value) if value >= 0 else None
    text = str(value).strip()
    return text if re.fullmatch(r"\d+", text) else None


def ns_to_duration_sec(
    started_at_ns: Optional[str],
    ended_at_ns: Optional[str],
) -> Optional[float]:
    if not started_at_ns or not ended_at_ns:
        return None
    duration_ns = int(ended_at_ns) - int(started_at_ns)
    if duration_ns < 0:
        return None
    return duration_ns / NANOSECONDS_PER_SECOND


def ns_to_utc_iso(timestamp_ns: str | int) -> str:
    """Format epoch nanoseconds as UTC ISO-8601 with nine fractional digits."""
    whole_seconds, nanoseconds = divmod(int(timestamp_ns), NANOSECONDS_PER_SECOND)
    timestamp = datetime.fromtimestamp(whole_seconds, tz=timezone.utc)
    return f"{timestamp:%Y-%m-%dT%H:%M:%S}.{nanoseconds:09d}Z"


def parse_session_date(room_name: str) -> str:
    """Parse ``session_YYYYMMDD-HHMMSS_xxx`` into ``YYYY-MM-DD``."""
    match = re.match(r"session_(\d{4})(\d{2})(\d{2})-\d{6}_", room_name)
    if not match:
        return "unknown"
    year, month, day = match.groups()
    return f"{year}-{month}-{day}"


def stable_recording_id(
    egress_id: Optional[str],
    player_session_id: str,
    audio_path: Path,
) -> str:
    if egress_id:
        return f"{egress_id}__{player_session_id}"
    digest = hashlib.sha256(str(audio_path.resolve()).encode("utf-8")).hexdigest()[:16]
    return f"noegress__{player_session_id}__{digest}"


def run_command(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for chunking but was not found on PATH")
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe is required for chunking but was not found on PATH")


def ffprobe_duration_sec(audio_path: Path) -> Optional[float]:
    if shutil.which("ffprobe") is None:
        return None
    try:
        result = run_command(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ]
        )
        value = result.stdout.strip()
        return float(value) if value else None
    except Exception:
        return None


def discover_session_dirs(
    input_root: Path,
    folder_prefix: str,
    start_folder: Optional[str] = None,
) -> List[Path]:
    """Find matching session folders in deterministic order.

    ``start_folder`` is inclusive and refers to one exact matching basename.
    """
    if not folder_prefix:
        raise ValueError("folder_prefix must not be empty")

    if input_root.is_dir() and input_root.name.startswith(folder_prefix):
        session_dirs = [input_root]
    else:
        session_dirs = sorted(
            (
                path
                for path in input_root.iterdir()
                if path.is_dir() and path.name.startswith(folder_prefix)
            ),
            key=lambda path: path.name,
        )

    if start_folder is None:
        return session_dirs

    matching_indexes = [
        index for index, path in enumerate(session_dirs) if path.name == start_folder
    ]
    if not matching_indexes:
        raise ValueError(
            f"start folder {start_folder!r} was not found among folders beginning "
            f"with {folder_prefix!r} under {input_root}"
        )
    if len(matching_indexes) > 1:
        matches = ", ".join(str(session_dirs[index]) for index in matching_indexes)
        raise ValueError(
            f"start folder name {start_folder!r} is ambiguous; matching paths: {matches}"
        )
    return session_dirs[matching_indexes[0] :]


def choose_audio_file(player_dir: Path) -> Path:
    candidates = sorted(
        path
        for path in player_dir.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not candidates:
        raise ValueError("no supported audio file found")
    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)
        raise ValueError(f"multiple supported audio files found: {names}")

    audio_path = candidates[0]
    expected_stem = player_dir.name
    if audio_path.stem != expected_stem:
        raise ValueError(
            f"audio filename {audio_path.name!r} does not match player folder "
            f"{expected_stem!r}"
        )
    return audio_path


def choose_metadata_file(player_dir: Path) -> Path:
    candidates = sorted(
        path
        for path in player_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".json"
    )
    if not candidates:
        raise ValueError("no metadata JSON file found")
    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)
        raise ValueError(f"multiple metadata JSON files found: {names}")
    return candidates[0]


def validation_issue(
    session_dir: Path,
    player_dir: Optional[Path],
    message: str,
) -> Dict[str, Any]:
    return {
        "room_name": session_dir.name,
        "session_dir": str(session_dir),
        "player_session_id": player_dir.name if player_dir is not None else None,
        "player_dir": str(player_dir) if player_dir is not None else None,
        "status": "VALIDATION_FAILED",
        "error_message": message,
    }


def discover_recordings(
    input_root: Path,
    output_root: Path,
    folder_prefix: str,
    start_folder: Optional[str] = None,
) -> Tuple[List[ManifestRow], List[Dict[str, Any]]]:
    """Discover valid recordings and separately return validation failures."""
    rows: List[ManifestRow] = []
    issues: List[Dict[str, Any]] = []
    session_dirs = discover_session_dirs(input_root, folder_prefix, start_folder)

    for session_dir in session_dirs:
        player_dirs = sorted(path for path in session_dir.iterdir() if path.is_dir())
        if not player_dirs:
            issues.append(validation_issue(session_dir, None, "no player folders found"))
            continue

        candidates: List[Dict[str, Any]] = []
        for player_dir in player_dirs:
            try:
                audio_path = choose_audio_file(player_dir)
                metadata_path = choose_metadata_file(player_dir)
                metadata = read_json(metadata_path)

                room_name_value = metadata.get("room_name")
                if not isinstance(room_name_value, str) or not room_name_value.strip():
                    raise ValueError("metadata field 'room_name' is missing or empty")
                room_name = room_name_value.strip()
                if room_name != session_dir.name:
                    raise ValueError(
                        f"metadata room_name {room_name!r} does not match session folder "
                        f"{session_dir.name!r}"
                    )

                started_at_ns = parse_ns(metadata.get("started_at"))
                if started_at_ns is None:
                    raise ValueError(
                        "metadata field 'started_at' must be an exact integer epoch-nanosecond value"
                    )

                ended_at_value = metadata.get("ended_at")
                ended_at_ns = parse_ns(ended_at_value)
                if ended_at_value is not None and ended_at_ns is None:
                    raise ValueError(
                        "metadata field 'ended_at' must be an exact integer epoch-nanosecond value"
                    )
                if ended_at_ns is not None and int(ended_at_ns) < int(started_at_ns):
                    raise ValueError("metadata ended_at is earlier than started_at")

                publisher_identity_value = metadata.get("publisher_identity")
                publisher_identity = (
                    str(publisher_identity_value)
                    if publisher_identity_value is not None
                    else None
                )
                if publisher_identity is not None and publisher_identity != player_dir.name:
                    raise ValueError(
                        f"publisher_identity {publisher_identity!r} does not match player folder "
                        f"{player_dir.name!r}"
                    )

                egress_value = metadata.get("egress_id")
                egress_id = str(egress_value) if egress_value is not None else None
                if egress_id is not None and metadata_path.stem != egress_id:
                    raise ValueError(
                        f"metadata filename {metadata_path.name!r} does not match egress_id "
                        f"{egress_id!r}"
                    )

                room_id_value = metadata.get("room_id")
                room_id = str(room_id_value) if room_id_value is not None else None
                duration_sec = ns_to_duration_sec(started_at_ns, ended_at_ns)

                candidates.append(
                    {
                        "audio_path": audio_path,
                        "metadata_path": metadata_path,
                        "room_name": room_name,
                        "room_id": room_id,
                        "player_session_id": player_dir.name,
                        "publisher_identity": publisher_identity,
                        "egress_id": egress_id,
                        "started_at_ns": started_at_ns,
                        "ended_at_ns": ended_at_ns,
                        "duration_sec": duration_sec,
                    }
                )
            except Exception as exc:
                issues.append(validation_issue(session_dir, player_dir, str(exc)))

        if not candidates:
            continue

        session_start_ns = str(
            min(int(candidate["started_at_ns"]) for candidate in candidates)
        )
        for candidate in candidates:
            audio_path = candidate["audio_path"]
            player_session_id = candidate["player_session_id"]
            recording_id = stable_recording_id(
                candidate["egress_id"], player_session_id, audio_path
            )
            output_dir = (
                output_root
                / "sessions"
                / slug_path_part(candidate["room_name"])
                / "players"
                / slug_path_part(player_session_id)
            )
            rows.append(
                ManifestRow(
                    recording_id=recording_id,
                    room_name=candidate["room_name"],
                    room_id=candidate["room_id"],
                    session_date=parse_session_date(candidate["room_name"]),
                    session_dir=str(session_dir),
                    session_start_ns=session_start_ns,
                    player_session_id=player_session_id,
                    publisher_identity=candidate["publisher_identity"],
                    egress_id=candidate["egress_id"],
                    source_audio_path=str(audio_path),
                    source_metadata_path=str(candidate["metadata_path"]),
                    started_at_ns=candidate["started_at_ns"],
                    ended_at_ns=candidate["ended_at_ns"],
                    duration_sec=candidate["duration_sec"],
                    output_dir=str(output_dir),
                )
            )

    rows.sort(key=lambda row: (row.room_name, int(row.started_at_ns), row.player_session_id))
    return rows, issues


def make_chunks(
    audio_path: Path,
    tmpdir: Path,
    duration_sec: Optional[float],
    chunk_seconds: int,
    overlap_seconds: int,
    max_upload_bytes: int,
    always_chunk: bool,
    audio_bitrate: str,
    sample_rate: int,
) -> List[ChunkInfo]:
    """Return the original file when safe, otherwise compressed MP3 chunks."""
    original_size = audio_path.stat().st_size
    if not always_chunk and original_size <= max_upload_bytes:
        duration = float(duration_sec or 0.0)
        return [
            ChunkInfo(
                chunk_id=0,
                path=str(audio_path),
                chunk_start_sec=0.0,
                chunk_end_sec=duration,
                duration_sec=duration,
                file_size_bytes=original_size,
            )
        ]

    require_ffmpeg()
    if duration_sec is None or duration_sec <= 0:
        raise RuntimeError(f"could not determine audio duration for chunking: {audio_path}")
    if chunk_seconds <= overlap_seconds:
        raise ValueError("chunk_seconds must be greater than overlap_seconds")

    chunk_dir = tmpdir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks: List[ChunkInfo] = []
    step = chunk_seconds - overlap_seconds
    start = 0.0

    while start < duration_sec:
        chunk_id = len(chunks)
        end = min(start + chunk_seconds, duration_sec)
        length = end - start
        chunk_path = chunk_dir / f"chunk_{chunk_id:04d}.mp3"
        run_command(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{length:.3f}",
                "-i",
                str(audio_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-b:a",
                audio_bitrate,
                str(chunk_path),
            ]
        )

        size = chunk_path.stat().st_size
        if size > max_upload_bytes:
            raise RuntimeError(
                f"chunk {chunk_path} is {size / 1_000_000:.1f} MB, above the "
                "upload target; lower --chunk-seconds or --audio-bitrate"
            )
        chunks.append(
            ChunkInfo(
                chunk_id=chunk_id,
                path=str(chunk_path),
                chunk_start_sec=start,
                chunk_end_sec=end,
                duration_sec=length,
                file_size_bytes=size,
            )
        )
        if end >= duration_sec:
            break
        start += step

    return chunks


def openai_obj_to_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if hasattr(obj, "dict"):
        return obj.dict()
    if hasattr(obj, "model_dump_json"):
        return json.loads(obj.model_dump_json())
    raise TypeError(f"cannot convert OpenAI response of type {type(obj)} to a dictionary")


def transcribe_chunk(
    chunk_path: Path,
    language: Optional[str],
    prompt: Optional[str],
    timeout_seconds: float,
    max_retries: int,
) -> Dict[str, Any]:
    client = OpenAI(timeout=timeout_seconds, max_retries=0)
    kwargs: Dict[str, Any] = {
        "model": ASR_MODEL,
        "response_format": RESPONSE_FORMAT,
        # "timestamp_granularities": list(TIMESTAMP_GRANULARITIES),
        "temperature": 0,
    }
    if TIMESTAMP_GRANULARITIES:
        kwargs["timestamp_granularities"] = list(TIMESTAMP_GRANULARITIES)
    if language:
        kwargs["language"] = language
    if prompt:
        kwargs["prompt"] = prompt

    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            with chunk_path.open("rb") as audio_file:
                result = client.audio.transcriptions.create(file=audio_file, **kwargs)
            return openai_obj_to_dict(result)
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            sleep_seconds = min(60.0, 2.0**attempt)
            eprint(
                f"OpenAI transcription failed for {chunk_path.name}; retrying in "
                f"{sleep_seconds:.1f}s: {exc}"
            )
            time.sleep(sleep_seconds)
    raise RuntimeError(
        f"OpenAI transcription failed after {max_retries + 1} attempts: {last_error}"
    )


def absolute_ns(started_at_ns: str, recording_relative_sec: float) -> str:
    return str(
        int(started_at_ns)
        + round(recording_relative_sec * NANOSECONDS_PER_SECOND)
    )


def timestamp_fields(
    row: ManifestRow,
    recording_start_sec: float,
    recording_end_sec: float,
) -> Dict[str, Any]:
    absolute_start = absolute_ns(row.started_at_ns, recording_start_sec)
    absolute_end = absolute_ns(row.started_at_ns, recording_end_sec)
    return {
        "recording_start_sec": round(recording_start_sec, 9),
        "recording_end_sec": round(recording_end_sec, 9),
        "session_start_sec": round(
            (int(absolute_start) - int(row.session_start_ns)) / NANOSECONDS_PER_SECOND,
            9,
        ),
        "session_end_sec": round(
            (int(absolute_end) - int(row.session_start_ns)) / NANOSECONDS_PER_SECOND,
            9,
        ),
        "absolute_start_ns": absolute_start,
        "absolute_end_ns": absolute_end,
        "absolute_start_utc": ns_to_utc_iso(absolute_start),
        "absolute_end_utc": ns_to_utc_iso(absolute_end),
    }


def is_overlap_duplicate(
    chunk: ChunkInfo,
    recording_start_sec: float,
    recording_end_sec: float,
    overlap_seconds: int,
) -> bool:
    if chunk.chunk_id == 0 or overlap_seconds <= 0:
        return False
    midpoint = (recording_start_sec + recording_end_sec) / 2
    return midpoint <= chunk.chunk_start_sec + overlap_seconds


def common_transcript_fields(row: ManifestRow, chunk_id: int) -> Dict[str, Any]:
    return {
        "room_name": row.room_name,
        "room_id": row.room_id,
        "session_date": row.session_date,
        "recording_id": row.recording_id,
        "player_session_id": row.player_session_id,
        "publisher_identity": row.publisher_identity,
        "egress_id": row.egress_id,
        "speaker_label": f"player_{row.player_session_id}",
        "chunk_id": chunk_id,
        "asr_provider": row.asr_provider,
        "asr_model": row.asr_model,
        "pipeline_version": row.pipeline_version,
    }


def normalize_transcripts(
    row: ManifestRow,
    chunks: List[ChunkInfo],
    raw_results: List[Dict[str, Any]],
    overlap_seconds: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    if len(chunks) != len(raw_results):
        raise ValueError("chunks and raw_results must have the same length")

    segments_out: List[Dict[str, Any]] = []
    words_out: List[Dict[str, Any]] = []

    for chunk, raw in zip(chunks, raw_results):
        text = str(raw.get("text") or "").strip()
        raw_segments = raw.get("segments", []) or []

        for segment in raw_segments:
            local_start = float(segment.get("start", 0.0))
            local_end = float(segment.get("end", local_start))
            recording_start = chunk.chunk_start_sec + local_start
            recording_end = chunk.chunk_start_sec + local_end
            if is_overlap_duplicate(
                chunk, recording_start, recording_end, overlap_seconds
            ):
                continue

            segments_out.append(
                {
                    **common_transcript_fields(row, chunk.chunk_id),
                    "source_segment_id": segment.get("id"),
                    "segment_id": len(segments_out),
                    **timestamp_fields(row, recording_start, recording_end),
                    "text": str(segment.get("text") or "").strip(),
                    "avg_logprob": segment.get("avg_logprob"),
                    "compression_ratio": segment.get("compression_ratio"),
                    "no_speech_prob": segment.get("no_speech_prob"),
                    "timestamp_source": "openai_segment",
                }
            )

        if not raw_segments and text:
            fallback_start = chunk.chunk_start_sec
            if chunk.chunk_id > 0:
                fallback_start += overlap_seconds
            fallback_end = max(fallback_start, chunk.chunk_end_sec)
            segments_out.append(
                {
                    **common_transcript_fields(row, chunk.chunk_id),
                    "source_segment_id": None,
                    "segment_id": len(segments_out),
                    **timestamp_fields(row, fallback_start, fallback_end),
                    "text": text,
                    "avg_logprob": None,
                    "compression_ratio": None,
                    "no_speech_prob": None,
                    "timestamp_source": "chunk_bounds",
                }
            )

        for word in raw.get("words", []) or []:
            local_start = float(word.get("start", 0.0))
            local_end = float(word.get("end", local_start))
            recording_start = chunk.chunk_start_sec + local_start
            recording_end = chunk.chunk_start_sec + local_end
            if is_overlap_duplicate(
                chunk, recording_start, recording_end, overlap_seconds
            ):
                continue
            words_out.append(
                {
                    **common_transcript_fields(row, chunk.chunk_id),
                    "word_index": len(words_out),
                    "word": str(word.get("word") or ""),
                    **timestamp_fields(row, recording_start, recording_end),
                }
            )

    transcript_text = make_player_transcript(segments_out)
    return segments_out, words_out, transcript_text


def format_seconds(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000))
    milliseconds = total_ms % 1000
    total_seconds = total_ms // 1000
    second = total_seconds % 60
    total_minutes = total_seconds // 60
    minute = total_minutes % 60
    hour = total_minutes // 60
    return f"{hour:02d}:{minute:02d}:{second:02d}.{milliseconds:03d}"


def make_player_transcript(segments: List[Dict[str, Any]]) -> str:
    lines = []
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        lines.append(
            f"[{segment['absolute_start_utc']} --> {segment['absolute_end_utc']} | "
            f"recording {format_seconds(float(segment['recording_start_sec']))} --> "
            f"{format_seconds(float(segment['recording_end_sec']))} | session "
            f"{format_seconds(float(segment['session_start_sec']))} --> "
            f"{format_seconds(float(segment['session_end_sec']))}] {text}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def make_vtt(
    segments: List[Dict[str, Any]],
    start_key: str,
    end_key: str,
    include_speaker: bool = False,
) -> str:
    lines = ["WEBVTT", ""]
    cue_number = 1
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        if include_speaker:
            speaker = (
                segment.get("speaker_label")
                or segment.get("player_session_id")
                or "speaker"
            )
            text = f"{speaker}: {text}"
        lines.extend(
            [
                str(cue_number),
                f"{format_seconds(float(segment[start_key]))} --> "
                f"{format_seconds(float(segment[end_key]))}",
                text,
                "",
            ]
        )
        cue_number += 1
    return "\n".join(lines)


def process_recording(
    row_dict: Dict[str, Any],
    args_dict: Dict[str, Any],
) -> Dict[str, Any]:
    row = ManifestRow(**row_dict)
    audio_path = Path(row.source_audio_path)
    output_dir = Path(row.output_dir)
    success_path = output_dir / "_SUCCESS"

    if success_path.exists() and not args_dict["overwrite"]:
        result = row.to_dict()
        result["status"] = "SKIPPED_ALREADY_COMPLETE"
        return result

    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="openai_transcribe_") as temp_dir:
            max_upload_bytes = args_dict["max_upload_mb"] * 1_000_000
            needs_chunking = (
                args_dict["always_chunk"]
                or audio_path.stat().st_size > max_upload_bytes
            )
            if needs_chunking or row.duration_sec is None:
                duration_sec = ffprobe_duration_sec(audio_path) or row.duration_sec
            else:
                duration_sec = row.duration_sec
            chunks = make_chunks(
                audio_path=audio_path,
                tmpdir=Path(temp_dir),
                duration_sec=duration_sec,
                chunk_seconds=args_dict["chunk_seconds"],
                overlap_seconds=args_dict["overlap_seconds"],
                max_upload_bytes=max_upload_bytes,
                always_chunk=args_dict["always_chunk"],
                audio_bitrate=args_dict["audio_bitrate"],
                sample_rate=args_dict["sample_rate"],
            )

            raw_results = [
                transcribe_chunk(
                    chunk_path=Path(chunk.path),
                    language=args_dict["language"],
                    prompt=args_dict["prompt"],
                    timeout_seconds=args_dict["timeout_seconds"],
                    max_retries=args_dict["max_retries"],
                )
                for chunk in chunks
            ]
            segments, words, transcript_text = normalize_transcripts(
                row=row,
                chunks=chunks,
                raw_results=raw_results,
                overlap_seconds=args_dict["overlap_seconds"],
            )

            combined_raw = {
                "recording_id": row.recording_id,
                "source_audio_path": row.source_audio_path,
                "asr_provider": row.asr_provider,
                "asr_model": row.asr_model,
                "response_format": row.response_format,
                "timestamp_granularities": row.timestamp_granularities,
                "chunks": [
                    {
                        **chunks[index].to_dict(),
                        "openai_result": raw_results[index],
                    }
                    for index in range(len(chunks))
                ],
            }
            normalized_metadata = row.to_dict()
            normalized_metadata["started_at_utc"] = ns_to_utc_iso(row.started_at_ns)
            normalized_metadata["session_start_utc"] = ns_to_utc_iso(
                row.session_start_ns
            )
            normalized_metadata["processed_at_utc"] = datetime.now(
                timezone.utc
            ).isoformat()
            qc = {
                "recording_id": row.recording_id,
                "source_audio_path": row.source_audio_path,
                "source_metadata_path": row.source_metadata_path,
                "duration_sec": duration_sec,
                "num_chunks": len(chunks),
                "num_segments": len(segments),
                "num_words": len(words),
                "empty_transcript": not bool(transcript_text.strip()),
                "asr_provider": row.asr_provider,
                "asr_model": row.asr_model,
                "pipeline_version": row.pipeline_version,
            }

            if success_path.exists():
                success_path.unlink()
            write_json(
                output_dir / "source_metadata.normalized.json", normalized_metadata
            )
            write_json(output_dir / "chunks.json", [chunk.to_dict() for chunk in chunks])
            write_json(output_dir / "transcript.raw.openai.json", combined_raw)
            write_jsonl(output_dir / "transcript.segments.jsonl", segments)
            write_csv(
                output_dir / "transcript.segments.csv", segments, SEGMENT_FIELDNAMES
            )
            write_jsonl(output_dir / "transcript.words.jsonl", words)
            write_csv(output_dir / "transcript.words.csv", words, WORD_FIELDNAMES)
            write_text(output_dir / "transcript.txt", transcript_text)
            write_text(
                output_dir / "transcript.vtt",
                make_vtt(
                    segments,
                    start_key="recording_start_sec",
                    end_key="recording_end_sec",
                ),
            )
            write_json(output_dir / "qc.json", qc)
            write_text(success_path, "")

        result = row.to_dict()
        result["status"] = "COMPLETE"
        result["error_message"] = None
        return result
    except Exception as exc:
        result = row.to_dict()
        result["status"] = "FAILED"
        result["error_message"] = str(exc)
        try:
            write_json(output_dir / "error.json", result)
        except Exception:
            pass
        return result


def group_completed_by_room(
    results: List[Dict[str, Any]],
    output_root: Path,
) -> None:
    """Merge completed player transcripts on their shared session timeline."""
    by_room: Dict[str, List[Dict[str, Any]]] = {}
    for row in results:
        if row.get("status") not in {"COMPLETE", "SKIPPED_ALREADY_COMPLETE"}:
            continue
        by_room.setdefault(str(row["room_name"]), []).append(row)

    for room_name, rows in by_room.items():
        merged_segments: List[Dict[str, Any]] = []
        players: List[Dict[str, Any]] = []
        for row in sorted(rows, key=lambda item: str(item["player_session_id"])):
            players.append(
                {
                    "player_session_id": row.get("player_session_id"),
                    "publisher_identity": row.get("publisher_identity"),
                    "recording_id": row.get("recording_id"),
                    "started_at_ns": row.get("started_at_ns"),
                    "output_dir": row.get("output_dir"),
                }
            )
            segment_path = Path(str(row["output_dir"])) / "transcript.segments.jsonl"
            if not segment_path.exists():
                continue
            with segment_path.open("r", encoding="utf-8") as file_obj:
                for line in file_obj:
                    if line.strip():
                        merged_segments.append(json.loads(line))

        merged_segments.sort(
            key=lambda segment: (
                int(segment["absolute_start_ns"]),
                str(segment.get("player_session_id") or ""),
                int(segment.get("segment_id") or 0),
            )
        )
        session_dir = output_root / "sessions" / slug_path_part(room_name)
        merged_text_lines = []
        for segment in merged_segments:
            text = str(segment.get("text") or "").strip()
            if not text:
                continue
            speaker = (
                segment.get("speaker_label")
                or segment.get("player_session_id")
                or "speaker"
            )
            merged_text_lines.append(
                f"[{segment['absolute_start_utc']} --> {segment['absolute_end_utc']} | "
                f"session {format_seconds(float(segment['session_start_sec']))} --> "
                f"{format_seconds(float(segment['session_end_sec']))}] {speaker}: {text}"
            )

        session_start_ns = min(
            (int(row["session_start_ns"]) for row in rows), default=None
        )
        session_qc = {
            "room_name": room_name,
            "session_date": rows[0].get("session_date"),
            "session_start_ns": str(session_start_ns)
            if session_start_ns is not None
            else None,
            "session_start_utc": ns_to_utc_iso(session_start_ns)
            if session_start_ns is not None
            else None,
            "asr_provider": ASR_PROVIDER,
            "asr_model": ASR_MODEL,
            "num_player_recordings": len(rows),
            "num_merged_segments": len(merged_segments),
            "players": players,
            "pipeline_version": PIPELINE_VERSION,
        }

        write_jsonl(session_dir / "merged.segments.jsonl", merged_segments)
        write_csv(
            session_dir / "merged.segments.csv",
            merged_segments,
            SEGMENT_FIELDNAMES,
        )
        write_text(
            session_dir / "merged.transcript.txt",
            "\n".join(merged_text_lines) + ("\n" if merged_text_lines else ""),
        )
        write_text(
            session_dir / "merged.timeline.vtt",
            make_vtt(
                merged_segments,
                start_key="session_start_sec",
                end_key="session_end_sec",
                include_speaker=True,
            ),
        )
        write_json(session_dir / "session_qc.json", session_qc)
        write_text(session_dir / "_SUCCESS", "")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Transcribe mounted player recordings with OpenAI whisper-1 and "
            "anchor timestamps to metadata started_at values."
        )
    )
    parser.add_argument(
        "--input-root",
        required=True,
        type=Path,
        help="Mounted recordings root, e.g. /home/user/mys3bucket/recordings",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Separate destination for manifests and transcripts",
    )
    parser.add_argument(
        "--folder-prefix",
        required=True,
        help="Only process session folder names beginning with this value",
    )
    parser.add_argument(
        "--start-folder",
        default=None,
        help="Start at this exact matching folder name, inclusively",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="ISO-639-1 language code; use 'auto' to omit the language hint",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=int,
        default=600,
        help="Maximum chunk duration for large files (default: 600)",
    )
    parser.add_argument(
        "--overlap-seconds",
        type=int,
        default=5,
        help="Overlap between consecutive chunks (default: 5)",
    )
    parser.add_argument(
        "--max-upload-mb",
        type=int,
        default=24,
        help="Maximum target size for each API upload (default: 24)",
    )
    parser.add_argument(
        "--always-chunk",
        action="store_true",
        help="Transcode and chunk even when the original file is under the size limit",
    )
    parser.add_argument(
        "--audio-bitrate",
        default="64k",
        help="ffmpeg audio bitrate for generated chunks (default: 64k)",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="ffmpeg sample rate for generated chunks (default: 16000)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional transcription glossary/prompt in the audio language",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of recordings to transcribe concurrently (default: 1)",
    )
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=600.0)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess recordings whose player directory already has _SUCCESS",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Validate discovery and write a manifest without calling OpenAI",
    )
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if not args.folder_prefix.strip():
        raise ValueError("--folder-prefix must not be empty")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.chunk_seconds <= 0:
        raise ValueError("--chunk-seconds must be positive")
    if args.overlap_seconds < 0:
        raise ValueError("--overlap-seconds must not be negative")
    if args.chunk_seconds <= args.overlap_seconds:
        raise ValueError("--chunk-seconds must be greater than --overlap-seconds")
    if not 0 < args.max_upload_mb <= 25:
        raise ValueError("--max-upload-mb must be between 1 and 25")
    if args.sample_rate <= 0:
        raise ValueError("--sample-rate must be positive")
    if args.max_retries < 0:
        raise ValueError("--max-retries must not be negative")
    if args.timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be positive")


def path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        eprint(f"ERROR: {exc}")
        return 2

    if not args.input_root.is_dir():
        eprint(f"ERROR: input root does not exist or is not a directory: {args.input_root}")
        return 2
    if path_is_within(args.output_root, args.input_root):
        eprint("ERROR: --output-root must be outside --input-root")
        return 2
    if not os.getenv("OPENAI_API_KEY") and not args.manifest_only:
        eprint("ERROR: OPENAI_API_KEY is not set")
        return 2

    try:
        rows, discovery_issues = discover_recordings(
            input_root=args.input_root,
            output_root=args.output_root,
            folder_prefix=args.folder_prefix,
            start_folder=args.start_folder,
        )
    except (OSError, ValueError) as exc:
        eprint(f"ERROR: {exc}")
        return 2

    if not rows and not discovery_issues:
        eprint(
            f"ERROR: no session folders beginning with {args.folder_prefix!r} were "
            f"found under {args.input_root}"
        )
        return 2

    args.output_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d-%H%M%S-%f_utc")
    manifest_dir = args.output_root / "manifests" / run_id
    manifest_path = manifest_dir / "recordings_manifest.jsonl"
    write_jsonl(
        manifest_path,
        [row.to_dict() for row in rows] + discovery_issues,
    )
    print(
        f"Discovered {len(rows)} valid recording(s) and "
        f"{len(discovery_issues)} validation failure(s)."
    )
    print(
        f"Model: {ASR_MODEL}; response format: {RESPONSE_FORMAT}; "
        f"folder prefix: {args.folder_prefix!r}"
    )
    print(f"Wrote manifest: {manifest_path}")

    if args.manifest_only:
        return 1 if discovery_issues else 0

    language = None if args.language.lower() == "auto" else args.language
    args_dict = {
        "language": language,
        "chunk_seconds": args.chunk_seconds,
        "overlap_seconds": args.overlap_seconds,
        "max_upload_mb": args.max_upload_mb,
        "always_chunk": args.always_chunk,
        "audio_bitrate": args.audio_bitrate,
        "sample_rate": args.sample_rate,
        "prompt": args.prompt,
        "timeout_seconds": args.timeout_seconds,
        "max_retries": args.max_retries,
        "overwrite": args.overwrite,
    }
    processed_results: List[Dict[str, Any]] = []
    row_dicts = [row.to_dict() for row in rows]

    if args.workers == 1:
        for row_dict in tqdm(row_dicts, desc="Transcribing recordings"):
            processed_results.append(process_recording(row_dict, args_dict))
    else:
        with futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            submitted = [
                executor.submit(process_recording, row_dict, args_dict)
                for row_dict in row_dicts
            ]
            for future in tqdm(
                futures.as_completed(submitted),
                total=len(submitted),
                desc="Transcribing recordings",
            ):
                processed_results.append(future.result())

    results = discovery_issues + processed_results
    results_path = manifest_dir / "recordings_manifest.results.jsonl"
    write_jsonl(results_path, results)
    print(f"Wrote results manifest: {results_path}")

    complete = sum(row.get("status") == "COMPLETE" for row in results)
    skipped = sum(
        row.get("status") == "SKIPPED_ALREADY_COMPLETE" for row in results
    )
    failed = sum(
        row.get("status") in {"FAILED", "VALIDATION_FAILED"} for row in results
    )
    print(f"Complete: {complete}; skipped: {skipped}; failed: {failed}")

    if failed:
        failures_path = manifest_dir / "failed_recordings.jsonl"
        write_jsonl(
            failures_path,
            [
                row
                for row in results
                if row.get("status") in {"FAILED", "VALIDATION_FAILED"}
            ],
        )
        print(f"Wrote failures: {failures_path}")

    group_completed_by_room(processed_results, args.output_root)
    print("Wrote merged session transcripts under sessions/<session-name>/.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
