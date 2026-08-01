# VibeVoice-ASR proof of concept

This bundle is a real inference result from the full
`microsoft/VibeVoice-ASR` model, not a fabricated fixture.

## Demo source

- Recording:
  `0723recordings/session_20260723-203537_7Vfpw46I4/PTQHnIno4/PTQHnIno4.mp4`
- Publisher identity: `PTQHnIno4`
- Media duration: 98.615011 seconds
- SHA-256:
  `5ec78715f1b8b2780797468bb2fc2aef1ac6b04481297e90d8c2f2ff98f75213`
- Reason selected: it is a short, speech-rich file suitable for CPU/GPU
  comparison.

Room `7Vfpw46I4` is already excluded from the primary transcript analysis, so
this result is an engineering demonstration rather than a study result.

## Result

The model returned 28 ordered native intervals: 16 speech intervals from one
anonymous speaker and 12 explicit `[Silence]` intervals. It produced no native
`[Noise]`, `[Music]`, or `[Environmental Sounds]` tag. The background-noise
status is therefore recorded as `unknown`, not `false`.

The native intervals cover 93.230 seconds (94.54%) of the original MP4
timeline. Five gaps totaling 5.385 seconds are explicitly recorded as
unlabeled; they are not silently treated as either silence or noise.

Example native intervals:

```text
  6.93 -   8.48  SPEAKER_00  What's going on?
  9.91 -  11.09  SPEAKER_00  Yo.
 12.41 -  14.27  SPEAKER_00  Let me get my headphones on.
 15.49 -  18.47  SPEAKER_00  What's going on, guys? You ready to get this shit done?
 18.47 -  22.37  EVENT       [Silence]
```

Full-model inference used CPU FP32 with SDPA:

- VibeVoice source revision:
  `94da20d98b2fa7688e9cbfaf7692ddb4954f7600`
- Model revision: `d0c9efdb8d614685062c04425d91e01b6f37d944`
- Model generation: 488.600 seconds
- Runner total: 492.416 seconds
- Generation real-time factor: 4.9558
- Peak resident memory observed by `/usr/bin/time`: about 39.7 GiB
- Generated tokens: 819; the 2,048-token run limit was not reached

The actual model input was a derived 98.591917-second mono, 24 kHz, signed
16-bit PCM WAV. Its SHA-256 is
`5419b545d41b2972d78d8f0336e233894c6e424aed4b6064aedad179a1b07c70`.
The structured result preserves provenance for both that inference input and
the original MP4.

The demo was generated before the runner began recording its seed, so the
stored seed is `null`. Generation was greedy. The current runner defaults to
seed 0 and records it in subsequent results.

## GPU benchmark

The same WAV was subsequently run on GPU 0, one of two NVIDIA RTX A5000 cards
in this machine. Each card has 24,564 MiB VRAM. The existing PyTorch 2.8.0
environment supports CUDA 12.8 and sees both devices outside the restricted
Codex sandbox.

| Measurement | CPU FP32 | RTX A5000 BF16 |
|---|---:|---:|
| Model generation | 488.600 s | 23.977 s |
| Runner total | 492.416 s | 28.783 s |
| Generation RTF | 4.9558 | 0.2432 |
| Generation speedup | 1.00x | 20.38x |
| Peak model memory | about 39.7 GiB RAM | 19.39 GiB allocated / 19.93 GiB reserved VRAM |

The external GPU process wall time was 33.22 seconds. The GPU result is in
`session_20260723-203537_7Vfpw46I4/PTQHnIno4_gpu_bfloat16/`.

The BF16 output is coherent but is not byte-identical to the CPU FP32 output:
it contains 31 native intervals and two anonymous speaker labels, while the CPU
result contains 28 intervals and one label. This is a model/precision outcome,
not a speed-test error, and it needs human validation before choosing which
speaker attribution is correct.

The sample left about 3.62 GiB of GPU memory headroom. Long recordings can
require more cache, so the longest files should be smoke-tested before a bulk
run. A simple generation-only extrapolation is about 17.3 hours for the
71-hour corpus on one GPU or 8.6 hours with two independent GPU workers. Those
are sizing estimates from one short clip, not full-corpus benchmarks.

## Longer GPU run

The 26:46.751 recording for publisher `-kOzQ5lVP` was also completed on one
RTX A5000. Generation took 183.022 seconds (RTF 0.1139), peak reserved GPU
memory was 20.80 GiB, and the 32,768-token limit was not reached. It produced
93 speech intervals, 52 `[Silence]` intervals, and 27 `[Human Sounds]`
intervals. Its bundle and interpretation notes are in
`session_20260723-173804_OefYWl1Gp/-kOzQ5lVP_gpu_bfloat16/`.

## Output files

The recording-specific bundle is in
`session_20260723-203537_7Vfpw46I4/PTQHnIno4/`:

- `transcript.json`: canonical structured result, provenance, warnings,
  speakers, speech intervals, acoustic-event intervals, and noise status.
- `segments.csv`: flat native VibeVoice intervals for analysis.
- `transcript.srt`: speech-only subtitle file.
- `diarization.rttm`: speech-only speaker turns in standard RTTM format.
- `raw.txt`: unmodified decoded VibeVoice response.
- `quality.json`: counts, events, noise status, and interpretation warnings.
- `word_alignment.json` and `words.csv`: optional WhisperX forced-alignment
  refinement containing 29 sentence spans and 129 timed words.

All times are seconds from the beginning of the media file. The VibeVoice
transcript and speaker-turn structure are canonical. WhisperX supplies optional
word and boundary refinements. Forced-alignment scores measure audio/text
alignment compatibility; they are not probabilities that the recognized words
are correct.

VibeVoice does not provide transcript confidence or timestamp confidence.
Speaker labels are anonymous and local to this inference run. An absent native
noise tag cannot establish that no noise is present, especially when noise
occurs underneath speech.

## Feasibility conclusion

The full model meets the mandatory requirement at speaker-utterance level:
each item contains anonymous speaker, start, end, and text. It does not provide
word timestamps, so the included WhisperX pass is useful when word or tighter
speech boundaries are required.

The official CPU-focused VibeVoice-ASR-BitNet runtime was also tested on this
clip. It produced a coherent transcript in 53.709 seconds (RTF 0.5448), but it
returned plain text even when JSON output was requested. It is promising for a
fast transcript-plus-forced-alignment pipeline, but this test does not support
using it alone for mandatory speaker/timestamp output.

The `0723recordings` tree contains 240 nonempty recordings totaling about 71
hours, plus one zero-byte MP4. A simple one-clip extrapolation of the observed
full-model CPU RTF is about 352 compute-hours, or 14.7 days sequentially on this
host. The GPU benchmark above confirms that the installed A5000s are the
practical choice for a full-corpus run.

## Reproduce

After installing VibeVoice and downloading its model and base tokenizer:

```bash
ffmpeg -i \
  0723recordings/session_20260723-203537_7Vfpw46I4/PTQHnIno4/PTQHnIno4.mp4 \
  -vn -ac 1 -ar 24000 -c:a pcm_s16le /tmp/PTQHnIno4.wav

python scripts/run_vibevoice_asr_demo.py \
  --audio /tmp/PTQHnIno4.wav \
  --model-path /path/to/VibeVoice-ASR \
  --tokenizer-path /path/to/Qwen2.5-7B \
  --device cpu \
  --dtype float32 \
  --attention sdpa \
  --threads 18 \
  --max-new-tokens 2048 \
  --output-json /tmp/PTQHnIno4.vibevoice.json \
  --raw-output /tmp/PTQHnIno4.vibevoice.txt
```

For GPU 0, set `CUDA_VISIBLE_DEVICES=0`, use `--device cuda --dtype bfloat16`,
and keep `--attention sdpa`. FP32 does not fit on one A5000. FlashAttention is
not needed for the demonstrated speedup.

The checked-in files were normalized with
`scripts/export_vibevoice_asr.py`. Pass `--word-alignment-json` only when an
optional forced-alignment result is available.
