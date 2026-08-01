"""Transcribe audio locally with the open-source openai/whisper package.

Usage examples:
    python3 scripts/transcribe_whisper_local.py path/to/audio.wav
    python3 scripts/transcribe_whisper_local.py path/to/folder --recursive --model base
    python3 scripts/transcribe_whisper_local.py path/to/audio.wav --task translate --save-json


Requires the openai-whisper package, which can be installed with:
    pip install -U openai-whisper
Also requires ffmpeg to be installed and available in the system PATH, which can be installed with:
    # On Debian/Ubuntu:
    sudo apt update && sudo apt install ffmpeg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".mp4", ".mpeg", ".mpga", ".webm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract transcripts from audio files using the local open-source Whisper library."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to an audio file or a directory containing audio files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write transcripts to. Defaults to the source file directory.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="large",
        help="Whisper model size to load, such as tiny, base, small, medium, large, or turbo.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="Optional language hint, such as 'en' or 'Japanese'.",
    )
    parser.add_argument(
        "--task",
        choices=("transcribe", "translate"),
        default="transcribe",
        help="Use 'translate' to translate speech into English instead of transcribing in-place.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override, such as 'cpu' or 'cuda'.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search subdirectories when input_path is a directory.",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Also save the raw Whisper result as a .json file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing transcript files if they already exist.",
    )
    return parser.parse_args()


def find_audio_files(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(f"Unsupported audio file type: {input_path}")
        return [input_path]

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    pattern = "**/*" if recursive else "*"
    return sorted(
        path
        for path in input_path.glob(pattern)
        if path.is_file() and path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
    )


def output_paths(audio_path: Path, output_dir: Path | None) -> tuple[Path, Path]:
    base_dir = output_dir if output_dir is not None else audio_path.parent
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / f"{audio_path.stem}.txt", base_dir / f"{audio_path.stem}.json"


def write_outputs(
    result: dict,
    transcript_path: Path,
    raw_json_path: Path,
    save_json: bool,
    overwrite: bool,
) -> None:
    if transcript_path.exists() and not overwrite:
        raise FileExistsError(
            f"Transcript already exists: {transcript_path}. Re-run with --overwrite to replace it."
        )

    transcript_text = str(result.get("text", "")).strip()
    transcript_path.write_text(transcript_text + "\n", encoding="utf-8")

    if save_json:
        if raw_json_path.exists() and not overwrite:
            raise FileExistsError(
                f"JSON output already exists: {raw_json_path}. Re-run with --overwrite to replace it."
            )
        raw_json_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )


def main() -> int:
    args = parse_args()
    audio_paths = find_audio_files(args.input_path, args.recursive)

    if not audio_paths:
        raise FileNotFoundError(
            f"No supported audio files found under: {args.input_path}"
        )

    try:
        import whisper
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The 'openai-whisper' package is required for this script. "
            "Install it with 'pip install -U openai-whisper'."
        ) from exc

    model = whisper.load_model(args.model, device=args.device)

    for audio_path in audio_paths:
        transcript_path, raw_json_path = output_paths(audio_path, args.output_dir)
        result = model.transcribe(
            str(audio_path),
            language=args.language,
            task=args.task,
        )
        write_outputs(
            result=result,
            transcript_path=transcript_path,
            raw_json_path=raw_json_path,
            save_json=args.save_json,
            overwrite=args.overwrite,
        )
        print(f"Wrote transcript: {transcript_path}")

    print(f"Finished transcribing {len(audio_paths)} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
