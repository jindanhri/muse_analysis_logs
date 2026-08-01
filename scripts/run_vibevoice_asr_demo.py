#!/usr/bin/env python3
"""Run one VibeVoice-ASR file and save its raw and parsed model output.

This is intentionally a small proof-of-concept runner.  Install VibeVoice and
its dependencies separately; the project does not add the large ASR stack to
its normal dependency set.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps", "xpu"),
        default="cpu",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16", "float16"),
        default="float32",
    )
    parser.add_argument(
        "--attention",
        choices=("sdpa", "eager", "flash_attention_2"),
        default="sdpa",
    )
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--context",
        default=None,
        help="Optional hotwords or domain context supplied to VibeVoice.",
    )
    return parser.parse_args(argv)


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


def synchronize_device(torch_module: Any, device: str) -> None:
    if device == "cuda":
        torch_module.cuda.synchronize()
    elif device == "xpu":
        torch_module.xpu.synchronize()
    elif device == "mps":
        torch_module.mps.synchronize()


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.audio.is_file():
        print(f"ERROR: audio file does not exist: {args.audio}", file=sys.stderr)
        return 2
    if args.max_new_tokens < 1:
        print("ERROR: --max-new-tokens must be positive", file=sys.stderr)
        return 2
    if args.threads < 0:
        print("ERROR: --threads must not be negative", file=sys.stderr)
        return 2

    try:
        import torch
        import numpy as np
        from vibevoice.modular.modeling_vibevoice_asr import (
            VibeVoiceASRForConditionalGeneration,
        )
        from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor
    except (ImportError, OSError, RuntimeError) as exc:
        print(
            "ERROR: VibeVoice-ASR is not importable in this environment: "
            f"{exc}",
            file=sys.stderr,
        )
        return 2

    if args.threads:
        torch.set_num_threads(args.threads)
        try:
            torch.set_num_interop_threads(max(1, min(args.threads, 4)))
        except RuntimeError:
            pass

    dtype = getattr(torch, args.dtype)
    started = time.perf_counter()

    print("Loading VibeVoice processor...", flush=True)
    processor = VibeVoiceASRProcessor.from_pretrained(
        args.model_path,
        language_model_pretrained_name=args.tokenizer_path,
        local_files_only=True,
    )

    print("Loading VibeVoice model...", flush=True)
    model_load_started = time.perf_counter()
    model = VibeVoiceASRForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation=args.attention,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=True,
    )
    if args.device != "cpu":
        model = model.to(args.device)
        synchronize_device(torch, args.device)
    model.eval().requires_grad_(False)
    model_load_seconds = time.perf_counter() - model_load_started
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print("Preparing audio...", flush=True)
    processor_kwargs: Dict[str, Any] = {
        "audio": str(args.audio),
        "sampling_rate": None,
        "return_tensors": "pt",
        "padding": True,
        "add_generation_prompt": True,
    }
    if args.context:
        processor_kwargs["context_info"] = args.context
    inputs = processor(**processor_kwargs)
    inputs = {
        key: value.to(args.device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }
    input_length = int(inputs["input_ids"].shape[1])

    print("Generating transcription...", flush=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    synchronize_device(torch, args.device)
    generation_started = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=processor.pad_id,
            eos_token_id=processor.tokenizer.eos_token_id,
            use_cache=True,
        )
    synchronize_device(torch, args.device)
    generation_seconds = time.perf_counter() - generation_started

    generated_ids = output_ids[0, input_length:]
    hit_token_limit = int(generated_ids.shape[0]) >= args.max_new_tokens
    raw_text = processor.decode(generated_ids, skip_special_tokens=True)
    try:
        segments = processor.post_process_transcription(raw_text)
        parse_error = (
            None
            if segments
            else "No structured segments were parsed from the model output."
        )
    except Exception as exc:
        segments = []
        parse_error = f"{type(exc).__name__}: {exc}"

    device_details: Dict[str, Any] = {}
    if args.device == "cuda":
        device_index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device_index)
        device_details = {
            "device_index": device_index,
            "device_name": properties.name,
            "device_total_memory_bytes": properties.total_memory,
            "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(
                device_index
            ),
            "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(
                device_index
            ),
        }

    payload = {
        "schema_version": 1,
        "audio": str(args.audio.resolve()),
        "model_path": args.model_path,
        "tokenizer_path": args.tokenizer_path,
        "device": args.device,
        "dtype": args.dtype,
        "attention": args.attention,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "input_tokens": input_length,
        "generated_tokens": int(generated_ids.shape[0]),
        "hit_max_new_tokens": hit_token_limit,
        "model_load_seconds": round(model_load_seconds, 3),
        "generation_seconds": round(generation_seconds, 3),
        "total_seconds": round(time.perf_counter() - started, 3),
        "device_details": device_details,
        "raw_text": raw_text,
        "segments": segments,
        "parse_error": parse_error,
    }
    atomic_write(
        args.output_json,
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )
    if args.raw_output is not None:
        atomic_write(args.raw_output, raw_text.rstrip() + "\n")

    print(
        f"Saved {len(segments)} parsed segment(s) to {args.output_json}",
        flush=True,
    )
    return 0 if segments else 1


if __name__ == "__main__":
    raise SystemExit(main())
