#!/usr/bin/env python3
"""Export one VibeVoice-ASR result as analysis-friendly transcript files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


EVENT_TAGS = {
    "[Unintelligible Speech]": "unintelligible_speech",
    "[Music]": "music",
    "[Human Sounds]": "human_sounds",
    "[Environmental Sounds]": "environmental_sounds",
    "[Noise]": "noise",
    "[Silence]": "silence",
}
BACKGROUND_NOISE_LABELS = {"music", "environmental_sounds", "noise"}
OPTIONAL_ALIGNMENT_FILES = ("word_alignment.json", "words.csv")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_json", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-file", required=True, type=Path)
    parser.add_argument("--source-duration", required=True, type=float)
    parser.add_argument("--recording-id", required=True)
    parser.add_argument("--publisher-identity")
    parser.add_argument("--word-alignment-json", type=Path)
    parser.add_argument("--inference-audio-file", type=Path)
    parser.add_argument("--inference-audio-duration", type=float)
    parser.add_argument(
        "--inference-audio-description",
        help="How the inference input was derived from the original source.",
    )
    parser.add_argument("--model-id", default="microsoft/VibeVoice-ASR")
    parser.add_argument("--model-revision")
    parser.add_argument("--source-code-revision")
    parser.add_argument("--generation-max-new-tokens", type=int)
    return parser.parse_args(argv)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file_obj:
            temporary_name = file_obj.name
            file_obj.write(content)
            file_obj.flush()
            os.fsync(file_obj.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def speaker_sort_key(value: Any) -> Tuple[int, Any]:
    text = str(value)
    if re.fullmatch(r"-?\d+", text):
        return (0, int(text))
    return (1, text)


def srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return (
        f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},"
        f"{milliseconds:03d}"
    )


def csv_text(headers: Sequence[str], rows: Iterable[Dict[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(headers), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def normalize_segments(
    raw_segments: Any,
    source_duration: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, str], List[Dict[str, Any]], List[str]]:
    if not isinstance(raw_segments, list):
        raise ValueError("result field 'segments' must be a list")
    if not raw_segments:
        raise ValueError("result contains no parsed VibeVoice segments")

    raw_speakers = {
        item["speaker_id"]
        for item in raw_segments
        if isinstance(item, dict) and item.get("speaker_id") is not None
        and EVENT_TAGS.get(str(item.get("text", "")).strip()) is None
    }
    speaker_map = {
        str(raw_speaker): f"SPEAKER_{index:02d}"
        for index, raw_speaker in enumerate(
            sorted(raw_speakers, key=speaker_sort_key)
        )
    }

    segments: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    warnings: List[str] = []
    previous_start = -1.0
    previous_end = 0.0

    for index, item in enumerate(raw_segments):
        if not isinstance(item, dict):
            raise ValueError(f"segment {index} must be an object")
        start = finite_number(item.get("start_time"), f"segment {index} start_time")
        end = finite_number(item.get("end_time"), f"segment {index} end_time")
        if start < 0 or end <= start:
            raise ValueError(f"segment {index} has an invalid time range")
        if start < previous_start:
            raise ValueError("segments are not ordered by start time")
        if end > source_duration + 0.25:
            raise ValueError(
                f"segment {index} ends beyond the source duration: {end}"
            )
        if start < previous_end:
            warnings.append(
                f"segment {index} overlaps the preceding segment by "
                f"{previous_end - start:.3f}s"
            )
        previous_start = start
        previous_end = max(previous_end, end)

        text = str(item.get("text", "")).strip()
        event_label = EVENT_TAGS.get(text)
        raw_speaker = item.get("speaker_id")
        speaker_id = (
            None
            if event_label
            else (
                speaker_map[str(raw_speaker)]
                if raw_speaker is not None
                else "SPEAKER_UNKNOWN"
            )
        )
        kind = "acoustic_event" if event_label else "speech"
        segment = {
            "id": f"segment_{index:04d}",
            "kind": kind,
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "duration_s": round(end - start, 3),
            "speaker_id": speaker_id,
            "raw_speaker_id": raw_speaker,
            "text": text,
            "confidence": None,
            "native_event_tags": [text] if event_label else [],
        }
        segments.append(segment)
        if event_label:
            events.append(
                {
                    "segment_id": segment["id"],
                    "start_s": segment["start_s"],
                    "end_s": segment["end_s"],
                    "label": event_label,
                    "native_tag": text,
                    "source": "vibevoice_native_tag",
                    "confidence": None,
                }
            )

    return segments, speaker_map, events, warnings


def timeline_coverage(
    segments: Sequence[Dict[str, Any]],
    source_duration: float,
) -> Dict[str, Any]:
    cursor = 0.0
    covered_duration = 0.0
    gaps: List[Dict[str, float]] = []

    for segment in segments:
        start = min(float(segment["start_s"]), source_duration)
        end = min(float(segment["end_s"]), source_duration)
        if start > cursor:
            gaps.append(
                {
                    "start_s": round(cursor, 3),
                    "end_s": round(start, 3),
                    "duration_s": round(start - cursor, 3),
                }
            )
        if end > cursor:
            covered_duration += end - max(start, cursor)
            cursor = end

    if cursor < source_duration:
        gaps.append(
            {
                "start_s": round(cursor, 3),
                "end_s": round(source_duration, 3),
                "duration_s": round(source_duration - cursor, 3),
            }
        )

    gap_duration = max(0.0, source_duration - covered_duration)
    return {
        "native_interval_coverage_s": round(covered_duration, 3),
        "native_interval_coverage_fraction": round(
            covered_duration / source_duration,
            6,
        ),
        "unlabeled_gap_duration_s": round(gap_duration, 3),
        "unlabeled_gaps": gaps,
        "note": (
            "Unlabeled gaps are not automatically classified as silence or "
            "background noise."
        ),
    }


def containing_native_segment(
    start: float,
    end: float,
    native_speech_segments: Sequence[Dict[str, Any]],
    tolerance: float = 0.05,
) -> Optional[Dict[str, Any]]:
    matches = [
        segment
        for segment in native_speech_segments
        if start >= float(segment["start_s"]) - tolerance
        and end <= float(segment["end_s"]) + tolerance
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def normalize_word_alignment(
    path: Path,
    source_duration: float,
    native_speech_segments: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    raw = read_json(path)
    if not isinstance(raw, dict) or not isinstance(raw.get("segments"), list):
        raise ValueError("word-alignment JSON must contain a segments list")

    aligned_segments: List[Dict[str, Any]] = []
    word_rows: List[Dict[str, Any]] = []
    top_level_words: List[Dict[str, Any]] = []
    global_word_index = 0
    previous_segment_start = -1.0
    previous_word_start = -1.0

    for segment_index, raw_segment in enumerate(raw["segments"]):
        if not isinstance(raw_segment, dict):
            raise ValueError(f"aligned segment {segment_index} must be an object")
        start = finite_number(raw_segment.get("start"), "aligned segment start")
        end = finite_number(raw_segment.get("end"), "aligned segment end")
        if start < 0 or end <= start or end > source_duration + 0.25:
            raise ValueError(f"aligned segment {segment_index} has invalid times")
        if start < previous_segment_start:
            raise ValueError("aligned segments are not ordered by start time")
        previous_segment_start = start
        segment_id = f"aligned_segment_{segment_index:04d}"
        native_segment = containing_native_segment(
            start,
            end,
            native_speech_segments,
        )
        native_segment_id = (
            native_segment["id"] if native_segment is not None else None
        )
        speaker_id = (
            native_segment["speaker_id"] if native_segment is not None else None
        )
        words: List[Dict[str, Any]] = []
        raw_words = raw_segment.get("words", [])
        if not isinstance(raw_words, list):
            raise ValueError(f"aligned segment {segment_index} words must be a list")

        for local_index, raw_word in enumerate(raw_words):
            if not isinstance(raw_word, dict):
                continue
            if raw_word.get("start") is None or raw_word.get("end") is None:
                continue
            word_start = finite_number(raw_word["start"], "word start")
            word_end = finite_number(raw_word["end"], "word end")
            if (
                word_start < 0
                or word_end <= word_start
                or word_end > source_duration + 0.25
            ):
                raise ValueError(
                    f"aligned word {global_word_index} has invalid times"
                )
            if word_start < previous_word_start:
                raise ValueError("aligned words are not ordered by start time")
            if word_start < start - 0.05 or word_end > end + 0.05:
                raise ValueError(
                    f"aligned word {global_word_index} falls outside its "
                    "aligned segment"
                )
            previous_word_start = word_start
            score_value = raw_word.get("score")
            score = (
                round(finite_number(score_value, "word score"), 3)
                if score_value is not None
                else None
            )
            word = {
                "index": global_word_index,
                "word": str(raw_word.get("word", "")),
                "start_s": round(word_start, 3),
                "end_s": round(word_end, 3),
                "alignment_score": score,
                "native_segment_id": native_segment_id,
                "speaker_id": speaker_id,
            }
            words.append(word)
            top_level_words.append({"segment_id": segment_id, **word})
            word_rows.append(
                {
                    "segment_id": segment_id,
                    "native_segment_id": native_segment_id or "",
                    "speaker_id": speaker_id or "",
                    "word_index": global_word_index,
                    "word": word["word"],
                    "start_s": f"{word_start:.3f}",
                    "end_s": f"{word_end:.3f}",
                    "alignment_score": "" if score is None else f"{score:.3f}",
                }
            )
            global_word_index += 1

        aligned_segments.append(
            {
                "id": segment_id,
                "native_segment_id": native_segment_id,
                "start_s": round(start, 3),
                "end_s": round(end, 3),
                "speaker_id": speaker_id,
                "text": str(raw_segment.get("text", "")).strip(),
                "words": words,
            }
        )

    payload = {
        "schema_version": "1.0",
        "method": "whisperx_forced_alignment",
        "authoritative_transcript": "VibeVoice-ASR",
        "score_note": (
            "alignment_score measures acoustic/text alignment compatibility; "
            "it is not an ASR correctness probability"
        ),
        "speaker_assignment": (
            "Inherited only when the aligned span is contained in exactly one "
            "native VibeVoice speech interval."
        ),
        "segments": aligned_segments,
        "word_segments": top_level_words,
    }
    return payload, word_rows


def build_srt(speech_segments: Sequence[Dict[str, Any]]) -> str:
    cues = []
    for cue_index, segment in enumerate(speech_segments, start=1):
        speaker = segment["speaker_id"] or "SPEAKER_UNKNOWN"
        cues.append(
            f"{cue_index}\n"
            f"{srt_timestamp(segment['start_s'])} --> "
            f"{srt_timestamp(segment['end_s'])}\n"
            f"[{speaker}] {segment['text']}\n"
        )
    return "\n".join(cues)


def build_rttm(recording_id: str, speech_segments: Sequence[Dict[str, Any]]) -> str:
    lines = []
    for segment in speech_segments:
        speaker = segment["speaker_id"] or "SPEAKER_UNKNOWN"
        lines.append(
            f"SPEAKER {recording_id} 1 {segment['start_s']:.3f} "
            f"{segment['duration_s']:.3f} <NA> <NA> {speaker} <NA> <NA>"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.source_duration <= 0 or not math.isfinite(args.source_duration):
        print("ERROR: --source-duration must be positive and finite", file=sys.stderr)
        return 2
    if (
        args.generation_max_new_tokens is not None
        and args.generation_max_new_tokens < 1
    ):
        print(
            "ERROR: --generation-max-new-tokens must be positive",
            file=sys.stderr,
        )
        return 2
    if not args.result_json.is_file():
        print(f"ERROR: result JSON does not exist: {args.result_json}", file=sys.stderr)
        return 2
    if not args.source_file.is_file():
        print(f"ERROR: source file does not exist: {args.source_file}", file=sys.stderr)
        return 2
    if args.word_alignment_json is not None and not args.word_alignment_json.is_file():
        print(
            f"ERROR: word-alignment JSON does not exist: {args.word_alignment_json}",
            file=sys.stderr,
        )
        return 2
    if args.inference_audio_file is not None:
        if not args.inference_audio_file.is_file():
            print(
                "ERROR: inference audio file does not exist: "
                f"{args.inference_audio_file}",
                file=sys.stderr,
            )
            return 2
        if (
            args.inference_audio_duration is None
            or args.inference_audio_duration <= 0
            or not math.isfinite(args.inference_audio_duration)
        ):
            print(
                "ERROR: --inference-audio-duration must be positive and "
                "finite when --inference-audio-file is used",
                file=sys.stderr,
            )
            return 2
    elif (
        args.inference_audio_duration is not None
        or args.inference_audio_description is not None
    ):
        print(
            "ERROR: inference-audio metadata requires "
            "--inference-audio-file",
            file=sys.stderr,
        )
        return 2

    try:
        result = read_json(args.result_json)
        if not isinstance(result, dict):
            raise ValueError("result JSON must be an object")
        if result.get("parse_error"):
            raise ValueError(
                f"result contains a VibeVoice parse error: {result['parse_error']}"
            )
        segments, speaker_map, events, warnings = normalize_segments(
            result.get("segments"),
            args.source_duration,
        )
        speech_segments = [item for item in segments if item["kind"] == "speech"]
        event_labels = {item["label"] for item in events}
        native_noise_labels = sorted(event_labels & BACKGROUND_NOISE_LABELS)
        coverage = timeline_coverage(segments, args.source_duration)
        generation_limit = result.get("max_new_tokens")
        if generation_limit is None:
            generation_limit = args.generation_max_new_tokens
        hit_generation_limit = result.get("hit_max_new_tokens")
        if (
            hit_generation_limit is None
            and isinstance(result.get("generated_tokens"), int)
            and isinstance(generation_limit, int)
        ):
            hit_generation_limit = result["generated_tokens"] >= generation_limit
        background_noise = {
            "status": (
                "coarse_acoustic_event_detected"
                if native_noise_labels
                else "unknown"
            ),
            "native_coarse_event_labels": native_noise_labels,
            "native_event_method": "vibevoice_native_tag",
            "background_under_speech_status": "not_evaluated",
            "confidence": None,
            "note": (
                "No native background-noise tag was generated; this does not "
                "establish that the recording is noise-free."
                if not native_noise_labels
                else (
                    "One or more native coarse acoustic-event tags were "
                    "generated. They do not establish whether noise is in the "
                    "background or overlaps speech."
                )
            ),
        }
        warnings.extend(
            [
                (
                    "VibeVoice timestamps are generated utterance boundaries, "
                    "not forced word alignment."
                ),
                "VibeVoice does not return timestamp or transcript confidence.",
                (
                    "Speaker labels are anonymous model-local IDs and do not "
                    "identify a person by name."
                ),
                (
                    "Background noise underneath speech was not evaluated by "
                    "a dedicated detector."
                ),
            ]
        )
        if coverage["unlabeled_gap_duration_s"] > 0:
            warnings.append(
                "The native intervals do not cover the full source timeline; "
                "unlabeled gaps are not assumed to be silence."
            )
        if hit_generation_limit is True:
            warnings.append(
                "Generation reached max_new_tokens; the transcript may be "
                "truncated."
            )
        elif hit_generation_limit is None:
            warnings.append(
                "This run did not record whether generation reached its token "
                "limit."
            )

        source = {
            "path": str(args.source_file.resolve()),
            "recording_id": args.recording_id,
            "publisher_identity": args.publisher_identity,
            "size_bytes": args.source_file.stat().st_size,
            "sha256": sha256_file(args.source_file),
            "duration_s": round(args.source_duration, 6),
        }
        if args.inference_audio_file is not None:
            inference_audio_sha256 = sha256_file(args.inference_audio_file)
            inference_audio = {
                "path_at_export": str(args.inference_audio_file.resolve()),
                "recorded_runner_path": result.get("audio"),
                "size_bytes": args.inference_audio_file.stat().st_size,
                "sha256": inference_audio_sha256,
                "duration_s": round(float(args.inference_audio_duration), 6),
                "description": args.inference_audio_description,
                "same_bytes_as_source": inference_audio_sha256 == source["sha256"],
                "provenance_verified_at_export": True,
            }
        else:
            inference_audio = {
                "path_at_export": None,
                "recorded_runner_path": result.get("audio"),
                "size_bytes": None,
                "sha256": None,
                "duration_s": None,
                "description": None,
                "same_bytes_as_source": None,
                "provenance_verified_at_export": False,
            }
        generation_seconds = result.get("generation_seconds")
        real_time_factor = None
        if isinstance(generation_seconds, (int, float)):
            rtf_duration = (
                float(args.inference_audio_duration)
                if args.inference_audio_duration is not None
                else args.source_duration
            )
            real_time_factor = round(
                float(generation_seconds) / rtf_duration,
                4,
            )
        inference = {
            "model": args.model_id,
            "model_revision": args.model_revision,
            "source_code_revision": args.source_code_revision,
            "device": result.get("device"),
            "dtype": result.get("dtype"),
            "attention": result.get("attention"),
            "seed": result.get("seed"),
            "max_new_tokens": generation_limit,
            "input_tokens": result.get("input_tokens"),
            "generated_tokens": result.get("generated_tokens"),
            "hit_max_new_tokens": hit_generation_limit,
            "model_load_seconds": result.get("model_load_seconds"),
            "generation_seconds": generation_seconds,
            "total_seconds": result.get("total_seconds"),
            "generation_real_time_factor": real_time_factor,
            "timestamp_scope": "speaker_utterance",
            "audio_input": inference_audio,
            "device_details": result.get("device_details"),
        }

        refined_summary = None
        word_rows: List[Dict[str, Any]] = []
        if args.word_alignment_json is not None:
            word_alignment, word_rows = normalize_word_alignment(
                args.word_alignment_json,
                args.source_duration,
                speech_segments,
            )
            atomic_write_json(args.output_dir / "word_alignment.json", word_alignment)
            atomic_write(
                args.output_dir / "words.csv",
                csv_text(
                    (
                        "segment_id",
                        "native_segment_id",
                        "speaker_id",
                        "word_index",
                        "word",
                        "start_s",
                        "end_s",
                        "alignment_score",
                    ),
                    word_rows,
                ),
            )
            refined_summary = {
                "method": "whisperx_forced_alignment",
                "file": "word_alignment.json",
                "segments": len(word_alignment["segments"]),
                "words": len(word_alignment["word_segments"]),
                "canonical_transcript_and_turn_structure": "VibeVoice-ASR",
                "timing_role": "optional_boundary_refinement",
            }
        else:
            for filename in OPTIONAL_ALIGNMENT_FILES:
                try:
                    (args.output_dir / filename).unlink()
                except FileNotFoundError:
                    pass

        raw_speaker_values = {
            str(item["raw_speaker_id"]): item["raw_speaker_id"]
            for item in speech_segments
            if item["raw_speaker_id"] is not None
        }
        transcript = {
            "schema_version": "1.0",
            "time_unit": "seconds",
            "source": source,
            "inference": inference,
            "speaker_map": speaker_map,
            "speakers": [
                {
                    "id": mapped,
                    "raw_model_id": raw_speaker_values[raw],
                    "resolved_identity": None,
                    "identity_resolution": "unresolved",
                }
                for raw, mapped in speaker_map.items()
            ],
            "segments": segments,
            "acoustic_events": events,
            "background_noise": background_noise,
            "timeline_coverage": coverage,
            "refined_alignment": refined_summary,
            "warnings": warnings,
        }
        quality = {
            "schema_version": "1.0",
            "source": source,
            "counts": {
                "all_segments": len(segments),
                "speech_segments": len(speech_segments),
                "acoustic_events": len(events),
                "speakers": len(speaker_map),
            },
            "acoustic_events": events,
            "background_noise": background_noise,
            "timeline_coverage": coverage,
            "warnings": warnings,
        }
        segment_rows = [
            {
                "segment_id": item["id"],
                "kind": item["kind"],
                "start_s": f"{item['start_s']:.3f}",
                "end_s": f"{item['end_s']:.3f}",
                "duration_s": f"{item['duration_s']:.3f}",
                "speaker_id": item["speaker_id"] or "",
                "raw_speaker_id": (
                    "" if item["raw_speaker_id"] is None else item["raw_speaker_id"]
                ),
                "text": item["text"],
                "native_event_tags": "|".join(item["native_event_tags"]),
                "confidence": "",
            }
            for item in segments
        ]

        args.output_dir.mkdir(parents=True, exist_ok=True)
        atomic_write(
            args.output_dir / "raw.txt",
            str(result.get("raw_text", "")),
        )
        atomic_write_json(args.output_dir / "transcript.json", transcript)
        atomic_write_json(args.output_dir / "quality.json", quality)
        atomic_write(
            args.output_dir / "segments.csv",
            csv_text(
                (
                    "segment_id",
                    "kind",
                    "start_s",
                    "end_s",
                    "duration_s",
                    "speaker_id",
                    "raw_speaker_id",
                    "text",
                    "native_event_tags",
                    "confidence",
                ),
                segment_rows,
            ),
        )
        atomic_write(args.output_dir / "transcript.srt", build_srt(speech_segments))
        atomic_write(
            args.output_dir / "diarization.rttm",
            build_rttm(args.recording_id, speech_segments),
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(
        f"Exported {len(speech_segments)} speech segment(s), "
        f"{len(events)} acoustic event(s), and {len(word_rows)} aligned word(s) "
        f"to {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
