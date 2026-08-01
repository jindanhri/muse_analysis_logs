# Preliminary sparse-speaker findings

## Scope correction

The originally supplied `outputs/speaking_time/room_grid_speaking_summary.csv`
contains 3,331 transcript rows and still includes the subsequently excluded
room `JM7dHcNmL`. The review uses the regenerated 29-room summary in
`outputs/speaking_time/final_29_rooms/room_grid_speaking_summary.csv`, which
reproduces all 3,212 rows of the current cleaned transcript.

An "utterance" here is one retained WhisperX segment, not necessarily one
conversational turn. Participant counts are summed across grids 4, 5, and 6
within the same room.

- 34 participant-recordings have 1–9 retained utterances (104 rows).
- 21 have 1–3 retained utterances (33 high-priority rows).
- 27 rostered participant-recordings have zero retained utterances. They have
  no retained clip to review; 18 previously had task rows that were removed,
  while nine never had a task-period transcript row.
- 27 of the 34 positive sparse recordings previously lost at least one row in
  quality review, so a low retained count often reflects cleanup rather than
  original silence.

## Preliminary assessment of the 1–3 group

These are evidence-based triage judgments, not final decisions. Audio remains
authoritative.

### Likely participant/task speech — spot-check

| Room | Publisher/session | Retained | Reason |
|---|---|---:|---|
| NaJ7mkBdD | `fZNcew5UG` | 1 | `Sorry.` has strong word alignment and plausible task context. |
| OH3o5dl0K | `6hgmgM_lb` | 1 | `Oh, oh.` has strong word alignment near an onion-task exchange. |
| bi3Dh_h1d | `zE7gCr5xN` | 1 | A long restaurant/game comment receives a coherent teammate reply less than a second later. |
| GRnOcCOTe | `D7SrWrXY5` | 2 | Both rows directly answer a teammate asking whether the group can hear them. |
| 7vQckUpij | `nxVqfUZN8` | 3 | Greetings and the already-ready comment fit the live room and cooking task. |
| VR0MaNxeI | `n-bnbbNFu` | 3 | Coherent frozen-game/start-over reaction overlaps a teammate response. |

### Likely removal — confirm with audio

| Room | Publisher/session | Retained | Reason |
|---|---|---:|---|
| GRnOcCOTe | `6ohWZ7KDm` | 1 | `Yes ma'am.` continues the previously removed TANF caseworker phone call; likely real but off-task. |
| LYgl9Xhhf | `46V34UYbG` | 1 | Isolated `Bye.` with `avg_logprob=-0.996` on a sparse track with confirmed false generic phrases. |
| TO_4W6nEk | `tE68YKLXy` | 1 | Food/buddy speech continues nearby child-directed speech rather than teammate communication. |
| m5GY9IZQ_ | `7_rfG4c05` | 1 | Isolated `Bye.` on a track dominated by previously confirmed false outputs. |
| mMXeND8_2 | `ld9T3l7Ua` | 1 | Phrase is embedded in unrelated dating/podcast/song dialogue. |
| rjnVRWaqT | `hze9Tdb-A` | 1 | Isolated low-confidence `Thanks.` on a sparse false-generic track. |
| w0hvdqHSM | `o1A5sTCe2` | 1 | `Mm hmm.` has low segment and word-alignment confidence on an otherwise false sparse track. |
| m5GY9IZQ_ | `jJmw2-dvs` | 2 | `Tricking show.` spans 22.8 seconds with low confidence; `Hmm.` is 0.09 seconds with a 0.015 word score. |

### Manual review needed

| Room | Publisher/session | Retained | Reason |
|---|---|---:|---|
| 1kbM_bzLq | `vfmH-FgBQ` | 1 | Only raw segment; odd wording and `avg_logprob=-0.977`. |
| 5Zls-JtGn | `y_dUM-gUN` | 1 | Incomplete `This could.` with only 0.107 seconds inside the task window. |
| VR0MaNxeI | `DxX2M5sFg` | 1 | Task-like wording, but the same mic contains ads/media and one word score is 0.004. |
| Rh5h4ERlv | `Q3It_4Typ` | 2 | Two tiny fragments on a mic with many confirmed false generic phrases. |
| jn5u_cZqG | `A5nBt-6c6` | 2 | Plausible `Got it.`/`Oh.`, but weak word alignment and little dialogue context. |
| LYgl9Xhhf | `dTsejcK94` | 3 | Speech appears real; task relevance and attribution of the later exchange are uncertain. |
| TO_4W6nEk | `2MtG6xZgG` | 3 | `Okay.` was previously audio-verified and kept; the tiny `Oh.` and `I mean,` fragments still need review. |

## Manual-review instructions

1. Open `sparse_speaker_review_dashboard.html`.
2. Select **Priority: high** to review the 33 utterances belonging to the
   21 participants with only 1–3 retained utterances.
3. Choose **keep** only when the rostered participant is audibly speaking, the
   wording is sufficiently accurate, and the speech belongs in the task
   transcript. Choose **remove** for silence/hallucination, background media,
   another speaker, off-task speech, or materially incorrect wording. Use
   **defer** when uncertain.
4. Export the decisions CSV from the dashboard and return it for guarded
   application to the cleaned transcript.

The medium-priority filter contains the remaining 71 rows from participants
with 4–9 utterances. The complete participant-level triage is recorded in
`independent_participant_triage.csv`.
