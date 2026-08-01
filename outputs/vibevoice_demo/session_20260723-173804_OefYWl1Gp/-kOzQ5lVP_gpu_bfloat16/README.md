# VibeVoice-ASR GPU result for `-kOzQ5lVP`

This is a real full-model inference result for:

`0723recordings/session_20260723-173804_OefYWl1Gp/-kOzQ5lVP/-kOzQ5lVP.mp4`

The original MP4 is 1,606.751333 seconds (26:46.751), with SHA-256
`7ddd866e3da0ce86f8beb66eba654b354bbf5eb78788af549f308db18a365141`.
Inference used a derived 1,606.728-second mono, 24 kHz PCM WAV. Both source
and inference-input provenance are stored in `transcript.json`.

## Inference result

- Model: `microsoft/VibeVoice-ASR`
- Model revision: `d0c9efdb8d614685062c04425d91e01b6f37d944`
- VibeVoice code revision:
  `94da20d98b2fa7688e9cbfaf7692ddb4954f7600`
- Device: NVIDIA RTX A5000, BF16, SDPA
- Model generation: 183.022 seconds
- Runner total: 187.686 seconds
- External process wall time: 191.99 seconds
- Generation RTF: 0.1139, about 8.8 times faster than real time
- Peak GPU memory: 20.63 GiB allocated, 20.80 GiB reserved
- Input/generated tokens: 12,113 / 5,785
- Generation limit: 32,768 tokens; the limit was not reached

The model produced 172 ordered native intervals:

- 93 speech intervals
- 52 `[Silence]` intervals
- 27 `[Human Sounds]` intervals
- One anonymous speaker label, `SPEAKER_00`

The first recognized speech begins at 196.19 seconds. The final interval ends
at 1,606.73 seconds. Native intervals cover 98.72% of the MP4 timeline; 16
unlabeled gaps total 20.611 seconds and are not assumed to be silence.

`[Human Sounds]` is a coarse native acoustic-event label. The model generated
no `[Noise]`, `[Music]`, or `[Environmental Sounds]` tag, so background noise
remains `unknown`; noise underneath speech was not evaluated.

Speaker labels are anonymous and local to this run. Publisher identity
`-kOzQ5lVP` is retained as source metadata but is not asserted to be the
resolved identity of `SPEAKER_00`.

## Files

- `transcript.json`: structured canonical result, provenance, inference
  metrics, speaker map, events, coverage, and warnings.
- `segments.csv`: flat speech and event intervals.
- `transcript.srt`: speech-only subtitles.
- `diarization.rttm`: speech-only speaker turns.
- `raw.txt`: exact decoded model response.
- `quality.json`: counts, acoustic events, coverage, and noise status.

This run contains native utterance timing, not forced word alignment, and has
not been checked against a human reference transcript. VibeVoice provides no
transcript or timestamp confidence values.
