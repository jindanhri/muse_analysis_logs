#!/usr/bin/env python3
"""Batch-transcribe mounted single-player MP4 recordings with WhisperX.

The script deliberately keeps discovery and ``--dry-run`` independent of the
heavy WhisperX/Torch imports. Real transcription requires WhisperX 3.8.6 on
Python 3.10 through 3.13. Speaker diarization is intentionally not used.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.metadata
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


SUPPORTED_SUFFIX = ".mp4"
WORK_DIRECTORY_NAME = ".whisperx-work"
CHECKPOINT_SCHEMA_VERSION = 1
MIN_PYTHON = (3, 10)
MAX_PYTHON_EXCLUSIVE = (3, 14)


@dataclass(frozen=True)
class Recording:
    """One non-empty MP4 selected for transcription."""

    source_path: Path
    relative_path: Path
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True)
class InvalidRecording:
    """One selected MP4 that cannot be sent to WhisperX."""

    source_path: Path
    relative_path: Path
    reason: str


@dataclass(frozen=True)
class RecordingOutputs:
    json_path: Path
    text_path: Path
    checkpoint_path: Path


@dataclass
class RunCounts:
    completed: int = 0
    skipped: int = 0
    invalid: int = 0
    failed: int = 0


@dataclass(frozen=True)
class RuntimeModules:
    whisperx: Any
    torch: Any
    whisperx_version: str


class PipelineSetupError(RuntimeError):
    """A run-wide dependency or model setup failure."""


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively transcribe single-player MP4 recordings with WhisperX "
            "without speaker diarization."
        )
    )
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--prefix",
        action="append",
        default=[],
        help=(
            "Case-sensitive prefix of a root-relative POSIX MP4 path; repeat "
            "to select the union of several prefixes"
        ),
    )
    parser.add_argument("--model", default="large-v3")
    parser.add_argument(
        "--language",
        default="en",
        help="Language code for every recording, or 'auto' for per-file detection",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument(
        "--compute-type",
        choices=("default", "float16", "float32", "int8"),
        default="float16",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Optional directory used for downloaded ASR/alignment models",
    )
    parser.add_argument(
        "--no-align",
        action="store_true",
        help="Skip forced alignment and word-level timestamps",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute selected recordings even when complete outputs exist",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate discovery and show output mappings",
    )
    return parser.parse_args(argv)


def path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def normalize_prefixes(prefixes: Iterable[str]) -> List[str]:
    normalized: List[str] = []
    for raw_prefix in prefixes:
        prefix = raw_prefix.replace(os.sep, "/")
        if not prefix:
            raise ValueError("--prefix must not be empty")
        if prefix.startswith("/"):
            raise ValueError("--prefix must be relative to --input-root")
        normalized.append(prefix)
    return normalized


def validate_args(args: argparse.Namespace) -> List[str]:
    if not args.input_root.is_dir():
        raise ValueError(
            f"input root does not exist or is not a directory: {args.input_root}"
        )
    if path_is_within(args.output_root, args.input_root):
        raise ValueError("--output-root must not be inside --input-root")
    if args.output_root.exists() and not args.output_root.is_dir():
        raise ValueError(
            f"output root exists but is not a directory: {args.output_root}"
        )
    if args.device_index < 0:
        raise ValueError("--device-index must not be negative")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if not args.model.strip():
        raise ValueError("--model must not be empty")
    if not args.language.strip():
        raise ValueError("--language must not be empty")
    if args.device == "cpu" and args.compute_type == "float16":
        raise ValueError(
            "float16 is not a supported CPU default; use --compute-type int8 "
            "or --compute-type float32"
        )
    return normalize_prefixes(args.prefix)


def relative_path_matches(relative_path: Path, prefixes: Sequence[str]) -> bool:
    relative_text = relative_path.as_posix()
    return not prefixes or any(relative_text.startswith(prefix) for prefix in prefixes)


def iter_regular_mp4_paths(search_roots: Iterable[Path]) -> Iterable[Path]:
    """Walk roots with scandir to avoid repeated remote-mount stat calls."""
    directory_stack: List[Path] = []
    for search_root in search_roots:
        if search_root.is_symlink():
            continue
        if search_root.is_dir():
            directory_stack.append(search_root)
        elif search_root.is_file() and search_root.suffix.lower() == SUPPORTED_SUFFIX:
            yield search_root

    while directory_stack:
        directory = directory_stack.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_symlink():
                    continue
                entry_path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    directory_stack.append(entry_path)
                elif (
                    entry.name.lower().endswith(SUPPORTED_SUFFIX)
                    and entry.is_file(follow_symlinks=False)
                ):
                    yield entry_path


def discover_recordings(
    input_root: Path,
    prefixes: Sequence[str] = (),
) -> Tuple[List[Recording], List[InvalidRecording]]:
    """Find selected MP4s in deterministic root-relative path order."""
    recordings: List[Recording] = []
    invalid: List[InvalidRecording] = []

    # Literal prefixes normally begin with a top-level session directory. Limit
    # recursion to matching top-level entries so selecting one session does not
    # have to walk the entire mounted bucket.
    if prefixes:
        top_level_entries = list(input_root.iterdir())
        search_roots = {
            entry
            for prefix in prefixes
            for entry in top_level_entries
            if entry.name.startswith(prefix.split("/", 1)[0])
        }
    else:
        search_roots = {input_root}

    candidates = sorted(
        iter_regular_mp4_paths(search_roots),
        key=lambda path: path.relative_to(input_root).as_posix(),
    )

    for source_path in candidates:
        relative_path = source_path.relative_to(input_root)
        if not relative_path_matches(relative_path, prefixes):
            continue
        try:
            stat_result = source_path.stat()
        except OSError as exc:
            invalid.append(
                InvalidRecording(
                    source_path=source_path,
                    relative_path=relative_path,
                    reason=f"could not stat file: {exc}",
                )
            )
            continue
        if stat_result.st_size == 0:
            invalid.append(
                InvalidRecording(
                    source_path=source_path,
                    relative_path=relative_path,
                    reason="file is empty (0 bytes)",
                )
            )
            continue
        recordings.append(
            Recording(
                source_path=source_path,
                relative_path=relative_path,
                size_bytes=stat_result.st_size,
                mtime_ns=stat_result.st_mtime_ns,
            )
        )
    return recordings, invalid


def output_paths(recording: Recording, output_root: Path) -> RecordingOutputs:
    relative_parent = recording.relative_path.parent
    output_name = recording.relative_path.name
    output_parent = output_root / relative_parent
    work_parent = output_root / WORK_DIRECTORY_NAME / relative_parent
    return RecordingOutputs(
        json_path=output_parent / f"{output_name}.whisperx.json",
        text_path=output_parent / f"{output_name}.whisperx.txt",
        checkpoint_path=work_parent / f"{output_name}.raw.json",
    )


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file_obj:
            temp_name = file_obj.name
            file_obj.write(content)
            file_obj.flush()
            os.fsync(file_obj.fileno())
        os.replace(temp_name, path)
        temp_name = None
    finally:
        if temp_name is not None:
            try:
                Path(temp_name).unlink()
            except FileNotFoundError:
                pass


def atomic_write_json(path: Path, value: Any) -> None:
    serialized = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, serialized)


def completed_outputs(outputs: RecordingOutputs) -> bool:
    if not outputs.json_path.is_file() or not outputs.text_path.is_file():
        return False
    try:
        value = read_json(outputs.json_path)
    except (OSError, ValueError, TypeError):
        return False
    return (
        isinstance(value, dict)
        and isinstance(value.get("segments"), list)
        and isinstance(value.get("word_segments"), list)
        and isinstance(value.get("language"), str)
        and isinstance(value.get("aligned"), bool)
    )


def checkpoint_fingerprint(
    recording: Recording,
    args: argparse.Namespace,
    whisperx_version: str,
) -> Dict[str, Any]:
    requested_language = (
        None if args.language.lower() == "auto" else args.language.lower()
    )
    return {
        "source_relative_path": recording.relative_path.as_posix(),
        "source_size_bytes": recording.size_bytes,
        "source_mtime_ns": recording.mtime_ns,
        "whisperx_version": whisperx_version,
        "model": args.model,
        "requested_language": requested_language,
        "device": args.device,
        "device_index": args.device_index,
        "compute_type": args.compute_type,
        "batch_size": args.batch_size,
    }


def load_valid_checkpoint(
    path: Path,
    expected_fingerprint: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        checkpoint = read_json(path)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(checkpoint, dict):
        return None
    if checkpoint.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        return None
    if checkpoint.get("fingerprint") != expected_fingerprint:
        return None
    raw_result = checkpoint.get("raw_result")
    if not isinstance(raw_result, dict):
        return None
    if not isinstance(raw_result.get("segments"), list):
        return None
    language = raw_result.get("language")
    if not isinstance(language, str) or not language:
        return None
    return raw_result


def write_checkpoint(
    path: Path,
    fingerprint: Dict[str, Any],
    raw_result: Dict[str, Any],
) -> None:
    atomic_write_json(
        path,
        {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "raw_result": raw_result,
        },
    )


def remove_checkpoint(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def transcript_text(segments: Iterable[Dict[str, Any]]) -> str:
    lines = []
    for segment in segments:
        text_value = str(segment.get("text", "")).strip()
        if text_value:
            lines.append(text_value)
    return "\n".join(lines) + ("\n" if lines else "")


def final_payload(
    recording: Recording,
    args: argparse.Namespace,
    whisperx_version: str,
    language: str,
    result: Dict[str, Any],
    aligned: bool,
) -> Dict[str, Any]:
    segments = result.get("segments", [])
    word_segments = result.get("word_segments", []) if aligned else []
    if not isinstance(segments, list):
        raise ValueError("WhisperX result field 'segments' is not a list")
    if not isinstance(word_segments, list):
        raise ValueError("WhisperX result field 'word_segments' is not a list")
    return {
        "source_relative_path": recording.relative_path.as_posix(),
        "whisperx_version": whisperx_version,
        "model": args.model,
        "language": language,
        "aligned": aligned,
        "segments": segments,
        "word_segments": word_segments,
    }


def write_final_outputs(outputs: RecordingOutputs, payload: Dict[str, Any]) -> None:
    # The JSON is the completion marker. Invalidate an older marker before
    # replacing TXT so an interrupted overwrite cannot look like a complete,
    # mixed-generation pair on the next run.
    try:
        outputs.json_path.unlink()
    except FileNotFoundError:
        pass
    atomic_write_text(outputs.text_path, transcript_text(payload["segments"]))
    atomic_write_json(outputs.json_path, payload)


def python_version_supported() -> bool:
    return MIN_PYTHON <= sys.version_info[:2] < MAX_PYTHON_EXCLUSIVE


def load_runtime_modules() -> RuntimeModules:
    try:
        whisperx = importlib.import_module("whisperx")
        torch = importlib.import_module("torch")
    except (ImportError, OSError, RuntimeError) as exc:
        raise PipelineSetupError(
            "WhisperX is not installed. Use Python 3.10-3.13 and install "
            "the project with: python -m pip install -e '.[whisperx]'"
        ) from exc
    try:
        whisperx_version = importlib.metadata.version("whisperx")
    except importlib.metadata.PackageNotFoundError:
        whisperx_version = str(getattr(whisperx, "__version__", "unknown"))
    return RuntimeModules(
        whisperx=whisperx,
        torch=torch,
        whisperx_version=whisperx_version,
    )


def preflight_runtime(args: argparse.Namespace, runtime: RuntimeModules) -> None:
    if shutil.which("ffmpeg") is None:
        raise PipelineSetupError("ffmpeg is required but was not found on PATH")
    if args.device != "cuda":
        return
    cuda = getattr(runtime.torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        raise PipelineSetupError(
            "CUDA was requested but PyTorch cannot access it. Install a working "
            "NVIDIA driver and the CUDA 12.8-compatible WhisperX environment, "
            "or explicitly use --device cpu --compute-type int8 --model small.en."
        )
    device_count = int(cuda.device_count())
    if args.device_index >= device_count:
        raise PipelineSetupError(
            f"CUDA device index {args.device_index} is unavailable; "
            f"PyTorch reports {device_count} device(s)"
        )
    try:
        cuda.set_device(args.device_index)
    except Exception as exc:
        raise PipelineSetupError(
            f"could not select CUDA device index {args.device_index}: {exc}"
        ) from exc


def release_models(runtime: RuntimeModules, use_cuda: bool) -> None:
    gc.collect()
    if use_cuda:
        try:
            runtime.torch.cuda.empty_cache()
        except Exception:
            pass


def coerce_raw_result(value: Any, requested_language: Optional[str]) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("WhisperX transcribe() did not return a dictionary")
    segments = value.get("segments")
    if not isinstance(segments, list):
        raise ValueError("WhisperX result field 'segments' is not a list")
    language = value.get("language") or requested_language
    if not isinstance(language, str) or not language:
        raise ValueError("WhisperX did not return a detected language")
    result = dict(value)
    result["language"] = language.lower()
    return result


def load_asr_model(args: argparse.Namespace, runtime: RuntimeModules) -> Any:
    requested_language = (
        None if args.language.lower() == "auto" else args.language.lower()
    )
    kwargs: Dict[str, Any] = {
        "compute_type": args.compute_type,
        "language": requested_language,
        "device_index": args.device_index,
    }
    if args.model_dir is not None:
        kwargs["download_root"] = str(args.model_dir)
    try:
        return runtime.whisperx.load_model(args.model, args.device, **kwargs)
    except Exception as exc:
        raise PipelineSetupError(f"could not load WhisperX ASR model: {exc}") from exc


def finalize_without_alignment(
    ready: List[Tuple[Recording, RecordingOutputs, Dict[str, Any]]],
    args: argparse.Namespace,
    runtime: RuntimeModules,
    counts: RunCounts,
) -> None:
    for recording, outputs, raw_result in ready:
        try:
            language = str(raw_result["language"])
            payload = final_payload(
                recording,
                args,
                runtime.whisperx_version,
                language,
                raw_result,
                aligned=False,
            )
            write_final_outputs(outputs, payload)
            remove_checkpoint(outputs.checkpoint_path)
            counts.completed += 1
            print(f"COMPLETE (unaligned): {recording.relative_path.as_posix()}")
        except Exception as exc:
            counts.failed += 1
            eprint(f"FAILED: {recording.relative_path.as_posix()}: {exc}")


def align_ready_recordings(
    ready: List[Tuple[Recording, RecordingOutputs, Dict[str, Any]]],
    args: argparse.Namespace,
    runtime: RuntimeModules,
    counts: RunCounts,
) -> None:
    by_language: Dict[
        str, List[Tuple[Recording, RecordingOutputs, Dict[str, Any]]]
    ] = {}
    for item in ready:
        raw_language = item[2].get("language")
        if not isinstance(raw_language, str) or not raw_language:
            counts.failed += 1
            eprint(
                f"FAILED: {item[0].relative_path.as_posix()}: "
                "checkpoint has no language"
            )
            continue
        by_language.setdefault(raw_language.lower(), []).append(item)

    for language in sorted(by_language):
        items = by_language[language]
        nonempty_items = [item for item in items if item[2]["segments"]]
        empty_items = [item for item in items if not item[2]["segments"]]

        for recording, outputs, _raw_result in empty_items:
            try:
                payload = final_payload(
                    recording,
                    args,
                    runtime.whisperx_version,
                    language,
                    {"segments": [], "word_segments": []},
                    aligned=True,
                )
                write_final_outputs(outputs, payload)
                remove_checkpoint(outputs.checkpoint_path)
                counts.completed += 1
                print(f"COMPLETE (empty): {recording.relative_path.as_posix()}")
            except Exception as exc:
                counts.failed += 1
                eprint(f"FAILED: {recording.relative_path.as_posix()}: {exc}")

        if not nonempty_items:
            continue

        align_model = None
        try:
            kwargs: Dict[str, Any] = {}
            if args.model_dir is not None:
                kwargs["model_dir"] = str(args.model_dir)
            align_model, align_metadata = runtime.whisperx.load_align_model(
                language_code=language,
                device=args.device,
                **kwargs,
            )
        except Exception as exc:
            for recording, _outputs, _raw_result in nonempty_items:
                counts.failed += 1
                eprint(
                    f"FAILED: {recording.relative_path.as_posix()}: "
                    f"could not load {language!r} alignment model: {exc}"
                )
            release_models(runtime, args.device == "cuda")
            continue

        try:
            for recording, outputs, raw_result in nonempty_items:
                try:
                    aligned_result = runtime.whisperx.align(
                        raw_result["segments"],
                        align_model,
                        align_metadata,
                        str(recording.source_path),
                        args.device,
                        return_char_alignments=False,
                    )
                    if not isinstance(aligned_result, dict):
                        raise ValueError("WhisperX align() did not return a dictionary")
                    payload = final_payload(
                        recording,
                        args,
                        runtime.whisperx_version,
                        language,
                        aligned_result,
                        aligned=True,
                    )
                    write_final_outputs(outputs, payload)
                    remove_checkpoint(outputs.checkpoint_path)
                    counts.completed += 1
                    print(f"COMPLETE: {recording.relative_path.as_posix()}")
                except Exception as exc:
                    counts.failed += 1
                    eprint(f"FAILED: {recording.relative_path.as_posix()}: {exc}")
        finally:
            del align_model
            release_models(runtime, args.device == "cuda")


def run_pipeline(
    recordings: Sequence[Recording],
    args: argparse.Namespace,
    runtime: RuntimeModules,
    counts: RunCounts,
) -> None:
    need_asr: List[Tuple[Recording, RecordingOutputs, Dict[str, Any]]] = []
    ready: List[Tuple[Recording, RecordingOutputs, Dict[str, Any]]] = []

    for recording in recordings:
        outputs = output_paths(recording, args.output_root)
        fingerprint = checkpoint_fingerprint(
            recording, args, runtime.whisperx_version
        )
        if not args.overwrite and completed_outputs(outputs):
            counts.skipped += 1
            print(f"SKIP (complete): {recording.relative_path.as_posix()}")
            continue
        if args.overwrite:
            remove_checkpoint(outputs.checkpoint_path)
        else:
            raw_result = load_valid_checkpoint(outputs.checkpoint_path, fingerprint)
            if raw_result is not None:
                ready.append((recording, outputs, raw_result))
                print(f"RESUME (checkpoint): {recording.relative_path.as_posix()}")
                continue
        need_asr.append((recording, outputs, fingerprint))

    asr_setup_error: Optional[PipelineSetupError] = None
    if need_asr:
        try:
            model = load_asr_model(args, runtime)
        except PipelineSetupError as exc:
            asr_setup_error = exc
            counts.failed += len(need_asr)
            for recording, _outputs, _fingerprint in need_asr:
                eprint(f"FAILED: {recording.relative_path.as_posix()}: {exc}")
        else:
            requested_language = (
                None if args.language.lower() == "auto" else args.language.lower()
            )
            try:
                for recording, outputs, fingerprint in need_asr:
                    try:
                        print(f"TRANSCRIBE: {recording.relative_path.as_posix()}")
                        audio = runtime.whisperx.load_audio(str(recording.source_path))
                        raw_value = model.transcribe(audio, batch_size=args.batch_size)
                        raw_result = coerce_raw_result(raw_value, requested_language)
                        write_checkpoint(
                            outputs.checkpoint_path, fingerprint, raw_result
                        )
                        ready.append((recording, outputs, raw_result))
                    except Exception as exc:
                        counts.failed += 1
                        eprint(
                            f"FAILED: {recording.relative_path.as_posix()}: {exc}"
                        )
            finally:
                del model
                release_models(runtime, args.device == "cuda")

    if args.no_align:
        finalize_without_alignment(ready, args, runtime, counts)
    else:
        align_ready_recordings(ready, args, runtime, counts)

    if asr_setup_error is not None:
        raise asr_setup_error


def print_summary(counts: RunCounts) -> None:
    print(
        "Summary: "
        f"completed={counts.completed}; "
        f"skipped={counts.skipped}; "
        f"invalid={counts.invalid}; "
        f"failed={counts.failed}"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        prefixes = validate_args(args)
    except ValueError as exc:
        eprint(f"ERROR: {exc}")
        return 2

    try:
        recordings, invalid_recordings = discover_recordings(
            args.input_root, prefixes
        )
    except OSError as exc:
        eprint(f"ERROR: could not scan input root: {exc}")
        return 2
    selected_count = len(recordings) + len(invalid_recordings)
    if selected_count == 0:
        eprint("ERROR: no MP4 files matched the requested input and prefixes")
        return 2

    counts = RunCounts(invalid=len(invalid_recordings))
    print(
        f"Selected {selected_count} MP4 file(s): "
        f"valid={len(recordings)}; invalid={len(invalid_recordings)}"
    )
    for invalid in invalid_recordings:
        eprint(f"INVALID: {invalid.relative_path.as_posix()}: {invalid.reason}")

    if args.dry_run:
        for recording in recordings:
            outputs = output_paths(recording, args.output_root)
            print(
                f"DRY-RUN: {recording.relative_path.as_posix()} -> "
                f"{outputs.json_path} ; {outputs.text_path}"
            )
        print_summary(counts)
        return 1 if counts.invalid else 0

    if not recordings:
        print_summary(counts)
        return 1

    # A completed rerun should not need to import WhisperX/Torch or have ffmpeg
    # and CUDA available merely to report that there is no work left.
    if not args.overwrite:
        pending_recordings = []
        for recording in recordings:
            if completed_outputs(output_paths(recording, args.output_root)):
                counts.skipped += 1
                print(f"SKIP (complete): {recording.relative_path.as_posix()}")
            else:
                pending_recordings.append(recording)
        recordings = pending_recordings
        if not recordings:
            print_summary(counts)
            return 1 if counts.invalid else 0

    if not python_version_supported():
        eprint(
            "ERROR: WhisperX 3.8.6 requires Python 3.10 through 3.13; "
            f"this interpreter is {sys.version.split()[0]}"
        )
        return 2

    try:
        runtime = load_runtime_modules()
        preflight_runtime(args, runtime)
        args.output_root.mkdir(parents=True, exist_ok=True)
        run_pipeline(recordings, args, runtime, counts)
    except (PipelineSetupError, OSError) as exc:
        eprint(f"ERROR: {exc}")
        print_summary(counts)
        return 2

    print_summary(counts)
    return 1 if counts.invalid or counts.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
