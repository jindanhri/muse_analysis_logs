# Sparse-speaker transcript review

## Scope

- Final cleaned transcript rows checked: 3212
- Sparse participant-room records with 1–9 retained utterances: 34
- Queued utterances requiring audio review: 104
- Participant-room records with zero retained utterances: 27
- Rooms represented in the audio queue: 20
- Counts are totals across task grids 4, 5, and 6, not per-grid thresholds.

## Participant totals

- 0 utterances: 27 participant-room record(s)
- 1 utterances: 13 participant-room record(s)
- 2 utterances: 4 participant-room record(s)
- 3 utterances: 4 participant-room record(s)
- 4 utterances: 5 participant-room record(s)
- 5 utterances: 4 participant-room record(s)
- 6 utterances: 0 participant-room record(s)
- 7 utterances: 2 participant-room record(s)
- 8 utterances: 1 participant-room record(s)
- 9 utterances: 1 participant-room record(s)

## Raw evidence signals in queued utterances

- `isolated_raw_segment`: 53
- `low_avg_logprob`: 17
- `low_word_alignment`: 4

## Decision guidance

- **Keep**: the rostered participant is audibly speaking, the wording is sufficiently accurate, and the speech belongs in the task transcript.
- **Remove**: the row is silence or hallucination, comes from background media or another person, is off-task, or has materially incorrect wording.
- **Defer**: the speaker or speech is genuinely uncertain after listening.
- Every recommendation is `listen`; no row is automatically removed.
- The participant summary includes zero-utterance cases for visibility, but those cases have no retained utterance to clip and require a separate recording-coverage audit.
- `avg_logprob` and WhisperX word scores are heuristics, not calibrated correctness probabilities. Audio is authoritative.
