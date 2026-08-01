# VibeVoice vs. WhisperX transcription comparison

## Executive summary

This audit compares **57 rooms**, **234 participant recordings**, and the shared task grids 6, 4, and 5. Of those recordings, **229** overlap at least one target task window. WhisperX detects at least one speaking participant in all 57 rooms; VibeVoice does so in 48, leaving **9 rooms with WhisperX speech but no VibeVoice speaker detection**.

At the room × participant level (collapsed across all three tasks), speech detection agrees for 123 of 229 eligible recordings (53.7%): both detect speech in 102, VibeVoice only in 0, WhisperX only in 106, and neither in 21. Thus WhisperX detects speech on 208/229 eligible tracks (90.8%), versus 102/229 (44.5%) for VibeVoice.

VibeVoice yields 33,499 normalized words and WhisperX 51,187 within the target windows. Across matched room × grid × participant cells, the micro word-edit similarity is **0.469** and the bag-of-words token F1 is **0.642**. These measure agreement between systems, not accuracy against human speech.

Coverage explains most of that gap. In the 262 room × grid × participant cells where both systems detect speech, edit similarity rises to **0.731** and token F1 to **0.835**. Restricting to non-empty VibeVoice source transcripts gives 33,499 VibeVoice words versus 34,108 WhisperX words, edit similarity **0.683**, and token F1 **0.804**.

VibeVoice has 36 completely empty source transcripts; WhisperX detects task-window speech in all 36 eligible empty-VibeVoice tracks and contributes 17,079 words on them. That is 96.6% of the overall 17,688-word WhisperX-minus-VibeVoice difference. Some task-filtered room CSVs therefore omit those participant tracks entirely; this audit restores them from `recording_info.csv` and counts them as no VibeVoice speech.

## Scope and method

- Unit of matching: exact room name and `publisher_identity` (one participant recording track).
- Time scope: canonical task-event windows for grids 6, 4, and 5. WhisperX relative timestamps are anchored with the recording's `file_started_at_ns`; each segment is assigned to the positive-overlap window with greatest overlap, matching the VibeVoice task filter.
- Speech rule: VibeVoice must have `segment_kind=speech`, a non-empty `speaker_id`, and at least one normalized word. WhisperX must have a segment with at least one normalized word. Punctuation-only WhisperX segments are counted separately and do not constitute speech.
- Speaker proxy: because the WhisperX files contain no diarization speaker field, a participant track with speech is treated as one detected speaker. VibeVoice diarization IDs are used only to validate speech rows; cross-system numeric speaker-ID comparison is impossible. VibeVoice's per-track cluster totals are reported separately.
- Text normalization: Unicode NFKC, lowercase, punctuation removal, and word extraction while retaining internal apostrophes.
- Word-edit similarity: `1 - Levenshtein_distance / max(V words, W words)`. It is symmetric; 1.0 is identical and 0.0 means no sequence agreement.
- Bag token F1: multiset word overlap, ignoring order and segmentation. A much higher token F1 than edit similarity usually indicates similar vocabulary but different ordering, duplication, or omissions.

### Input-integrity checks

- All 57 VibeVoice room names have an exact WhisperX room-directory match; there are no missing target rooms.
- All 234 `recording_info.csv` participant tracks have exactly one matching WhisperX JSON and TXT pair under the expected room/track path.
- For all 234 tracks, normalized text reconstructed from WhisperX JSON segments exactly matches the paired TXT export.
- Five short recordings do not overlap any target task window and are excluded from detection/text denominators: `session_20260717-192003_5Zls-JtGn/PcWKUGAxA, session_20260717-193550_Rh5h4ERlv/ZoZ4dJIik, session_20260717-194536_tjN6eNtks/hldrNKa8g, session_20260723-175736_ZTvCUFMcv/4-Z5Kg5nx, session_20260723-204347_a47pxebMr/I_C5PoL3G`.
- Every matched WhisperX result reports model `large-v3`, language `en`, and WhisperX version `3.8.6`.

## Overall quantitative results

| Metric | Result |
|---|---:|
| Rooms | 57 |
| Participant recordings | 234 |
| Recordings overlapping ≥1 target task | 229 |
| Recordings outside all target tasks | 5 |
| Empty VibeVoice source transcripts | 36 |
| Rooms with any speaker, VibeVoice / WhisperX | 48 / 57 |
| Room×participant detection agreement | 123/229 (53.7%) |
| Both detect (room×participant) | 102 |
| VibeVoice only (room×participant) | 0 |
| WhisperX only (room×participant) | 106 |
| Neither detects (room×participant) | 21 |
| Room×grid×participant detection agreement | 431/685 (62.9%) |
| VibeVoice normalized words | 33,499 |
| WhisperX normalized words | 51,187 |
| Micro word-edit similarity | 0.469 |
| Macro room word-edit similarity | 0.379 |
| Median room word-edit similarity | 0.345 |
| Micro bag token F1 | 0.642 |
| Both-detected cells: edit similarity / token F1 | 0.731 / 0.835 |
| Non-empty VibeVoice cells: edit similarity / token F1 | 0.683 / 0.804 |
| VibeVoice diarized clusters on detected tracks | 122 |
| VibeVoice tracks assigned >1 cluster | 17 |
| WhisperX low-confidence segments (`avg_logprob < -1`) | 235 |
| WhisperX punctuation-only segments | 40 |

WhisperX metadata for all matched tracks: `{"json_txt_parity": {"match": 234}, "language": {"en": 234}, "model": {"large-v3": 234}, "version": {"3.8.6": 234}}`.

## Comparison by source folder/date

| Date | Rooms | Eligible tracks | Detected V/W | Empty V tracks | Words V/W | Edit sim. | Token F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20260717 | 29 | 117 | 57/107 | 17 | 17260/29744 | 0.428 | 0.606 |
| 20260723 | 28 | 112 | 45/101 | 19 | 16239/21443 | 0.524 | 0.688 |

The 0717 set has the larger WhisperX-minus-VibeVoice word gap (12,484 words) and lower edit similarity (0.428) than 0723 (5,204 words; 0.524). Both dates show the same direction of speaker-coverage difference.

## Per-room results

“Detected V/W” is the number of eligible participant tracks with speech in VibeVoice and WhisperX. “V clusters” is VibeVoice's count of distinct `(track, speaker_id)` clusters. “Words V/W” uses normalized lexical tokens. V-only and W-only are participant-track detection mismatches. Room text scores are micro-aggregated within matching participant tracks, so simultaneous-speaker ordering does not depress the score.

### 20260717

| Date | Room ID | Tracks | Detected V/W | V clusters | Words V/W | W:V words | Edit sim. | Token F1 | V-only | W-only |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20260717 | rjnVRWaqT | 4 | 1/4 | 1 | 279/385 | 1.38 | 0.556 | 0.735 | 0 | 3 |
| 20260717 | OH3o5dl0K | 4 | 2/4 | 2 | 1664/1582 | 0.95 | 0.842 | 0.897 | 0 | 2 |
| 20260717 | 1kbM_bzLq | 4 | 3/4 | 3 | 391/383 | 0.98 | 0.815 | 0.889 | 0 | 1 |
| 20260717 | FJo7npG26 | 4 | 0/3 | 0 | 0/2836 | n/a | 0.000 | 0.000 | 0 | 3 |
| 20260717 | bi3Dh_h1d | 4 | 1/3 | 3 | 301/401 | 1.33 | 0.607 | 0.758 | 0 | 2 |
| 20260717 | BHChOhKLd | 4 | 3/4 | 4 | 1119/2739 | 2.45 | 0.333 | 0.515 | 0 | 1 |
| 20260717 | LYgl9Xhhf | 4 | 1/3 | 1 | 102/148 | 1.45 | 0.345 | 0.520 | 0 | 2 |
| 20260717 | mMXeND8_2 | 4 | 4/4 | 7 | 1522/1479 | 0.97 | 0.803 | 0.876 | 0 | 0 |
| 20260717 | qVHC6_oYT | 4 | 4/4 | 4 | 968/915 | 0.94 | 0.805 | 0.892 | 0 | 0 |
| 20260717 | GRnOcCOTe | 4 | 1/4 | 1 | 125/328 | 2.62 | 0.181 | 0.340 | 0 | 3 |
| 20260717 | 5Zls-JtGn | 4 | 2/4 | 3 | 2263/2325 | 1.03 | 0.849 | 0.916 | 0 | 2 |
| 20260717 | TeDJgLdXM | 4 | 2/4 | 2 | 579/698 | 1.21 | 0.696 | 0.825 | 0 | 2 |
| 20260717 | mADtR7bv6 | 4 | 1/2 | 1 | 102/1321 | 12.95 | 0.066 | 0.132 | 0 | 1 |
| 20260717 | jn5u_cZqG | 4 | 1/4 | 1 | 11/1267 | 115.18 | 0.007 | 0.017 | 0 | 3 |
| 20260717 | Rh5h4ERlv | 4 | 1/4 | 2 | 1230/1718 | 1.40 | 0.598 | 0.757 | 0 | 3 |
| 20260717 | MV_b7wDse | 4 | 2/4 | 2 | 426/2467 | 5.79 | 0.145 | 0.256 | 0 | 2 |
| 20260717 | tjN6eNtks | 4 | 4/4 | 5 | 497/435 | 0.88 | 0.300 | 0.509 | 0 | 0 |
| 20260717 | TO_4W6nEk | 4 | 2/4 | 3 | 380/345 | 0.91 | 0.700 | 0.839 | 0 | 2 |
| 20260717 | 7vQckUpij | 4 | 3/4 | 3 | 258/430 | 1.67 | 0.440 | 0.608 | 0 | 1 |
| 20260717 | jzQTUjbT6 | 4 | 2/3 | 2 | 583/773 | 1.33 | 0.470 | 0.706 | 0 | 1 |
| 20260717 | 3QkrtpWXj | 5 | 2/3 | 2 | 48/1796 | 37.42 | 0.022 | 0.046 | 0 | 1 |
| 20260717 | WJN9cLCLh | 4 | 3/4 | 4 | 2972/2643 | 0.89 | 0.741 | 0.866 | 0 | 1 |
| 20260717 | NaJ7mkBdD | 4 | 0/4 | 0 | 0/107 | n/a | 0.000 | 0.000 | 0 | 4 |
| 20260717 | 0RsbFFA_P | 4 | 2/3 | 2 | 170/183 | 1.08 | 0.263 | 0.533 | 0 | 1 |
| 20260717 | w0hvdqHSM | 4 | 1/4 | 1 | 58/202 | 3.48 | 0.010 | 0.138 | 0 | 3 |
| 20260717 | m5GY9IZQ_ | 4 | 1/4 | 1 | 8/51 | 6.38 | 0.000 | 0.000 | 0 | 3 |
| 20260717 | loWORb3JY | 4 | 2/4 | 3 | 54/805 | 14.91 | 0.051 | 0.102 | 0 | 2 |
| 20260717 | VR0MaNxeI | 4 | 4/4 | 5 | 593/326 | 0.55 | 0.376 | 0.601 | 0 | 0 |
| 20260717 | ZrvdjDrOf | 4 | 2/3 | 3 | 557/656 | 1.18 | 0.705 | 0.824 | 0 | 1 |

### 20260723

| Date | Room ID | Tracks | Detected V/W | V clusters | Words V/W | W:V words | Edit sim. | Token F1 | V-only | W-only |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20260723 | fSD0GoXhr | 4 | 0/4 | 0 | 0/101 | n/a | 0.000 | 0.000 | 0 | 4 |
| 20260723 | Fme7Gdehk | 4 | 1/4 | 1 | 7/60 | 8.57 | 0.117 | 0.209 | 0 | 3 |
| 20260723 | UlrRepXO_ | 4 | 0/2 | 0 | 0/48 | n/a | 0.000 | 0.000 | 0 | 2 |
| 20260723 | fuphCpn-4 | 4 | 2/4 | 4 | 1167/557 | 0.48 | 0.317 | 0.526 | 0 | 2 |
| 20260723 | Kv3UdLPPK | 4 | 0/4 | 0 | 0/43 | n/a | 0.000 | 0.000 | 0 | 4 |
| 20260723 | OefYWl1Gp | 4 | 4/4 | 5 | 2775/2679 | 0.96 | 0.796 | 0.888 | 0 | 0 |
| 20260723 | _fIfJMEcc | 4 | 2/4 | 2 | 444/554 | 1.25 | 0.572 | 0.733 | 0 | 2 |
| 20260723 | ZTvCUFMcv | 4 | 3/4 | 4 | 208/254 | 1.22 | 0.498 | 0.636 | 0 | 1 |
| 20260723 | 8YH5nCIBX | 4 | 2/4 | 2 | 50/89 | 1.78 | 0.357 | 0.504 | 0 | 2 |
| 20260723 | ai3PRceQw | 4 | 3/4 | 3 | 1474/1427 | 0.97 | 0.849 | 0.911 | 0 | 1 |
| 20260723 | C5BHnF4k- | 4 | 2/3 | 2 | 176/183 | 1.04 | 0.689 | 0.791 | 0 | 1 |
| 20260723 | OKJA_efXH | 4 | 0/3 | 0 | 0/11 | n/a | 0.000 | 0.000 | 0 | 3 |
| 20260723 | vpcg-aRJX | 4 | 2/4 | 2 | 1089/2210 | 2.03 | 0.396 | 0.582 | 0 | 2 |
| 20260723 | Mkmc_nXsB | 4 | 1/4 | 1 | 73/106 | 1.45 | 0.340 | 0.536 | 0 | 3 |
| 20260723 | SyI-6emLi | 4 | 2/3 | 2 | 25/40 | 1.60 | 0.196 | 0.400 | 0 | 1 |
| 20260723 | T5rgzmUBY | 4 | 0/3 | 0 | 0/1983 | n/a | 0.000 | 0.000 | 0 | 3 |
| 20260723 | XBWT3SP6u | 4 | 1/2 | 1 | 22/81 | 3.68 | 0.160 | 0.311 | 0 | 1 |
| 20260723 | nO5VL7J7B | 4 | 3/4 | 5 | 712/742 | 1.04 | 0.795 | 0.886 | 0 | 1 |
| 20260723 | Nnox74Yxk | 4 | 0/3 | 0 | 0/66 | n/a | 0.000 | 0.000 | 0 | 3 |
| 20260723 | yCvDlc15V | 4 | 3/4 | 3 | 2030/2642 | 1.30 | 0.609 | 0.764 | 0 | 1 |
| 20260723 | ncJWJTLYV | 4 | 1/4 | 1 | 800/1350 | 1.69 | 0.377 | 0.552 | 0 | 3 |
| 20260723 | vybjyFa28 | 4 | 1/4 | 1 | 445/1139 | 2.56 | 0.016 | 0.054 | 0 | 3 |
| 20260723 | OqWzxt3pU | 4 | 1/4 | 1 | 575/602 | 1.05 | 0.833 | 0.906 | 0 | 3 |
| 20260723 | 9mIaknYSH | 4 | 0/2 | 0 | 0/5 | n/a | 0.000 | 0.000 | 0 | 2 |
| 20260723 | a47pxebMr | 4 | 2/4 | 2 | 372/698 | 1.88 | 0.287 | 0.469 | 0 | 2 |
| 20260723 | EUY4LdDbh | 4 | 4/4 | 4 | 1260/1204 | 0.96 | 0.845 | 0.904 | 0 | 0 |
| 20260723 | 1ISDT166k | 4 | 4/4 | 4 | 2527/2324 | 0.92 | 0.827 | 0.906 | 0 | 0 |
| 20260723 | aH04eFVUH | 4 | 1/4 | 1 | 8/245 | 30.62 | 0.004 | 0.008 | 0 | 3 |

## Speaker-detection findings

### Rooms where VibeVoice detects no speaker

There are 9 such rooms. WhisperX detects speech in every one:

| Room | Eligible tracks | Whisper-detected tracks | Whisper words | Empty Vibe tracks |
|---|---:|---:|---:|---:|
| session_20260717-182046_FJo7npG26 | 4 | 3 | 2836 | 2 |
| session_20260717-203832_NaJ7mkBdD | 4 | 4 | 107 | 1 |
| session_20260723-171426_fSD0GoXhr | 4 | 4 | 101 | 1 |
| session_20260723-172359_UlrRepXO_ | 4 | 2 | 48 | 1 |
| session_20260723-173241_Kv3UdLPPK | 4 | 4 | 43 | 0 |
| session_20260723-190059_OKJA_efXH | 4 | 3 | 11 | 0 |
| session_20260723-191844_T5rgzmUBY | 4 | 3 | 1983 | 1 |
| session_20260723-195105_Nnox74Yxk | 4 | 3 | 66 | 1 |
| session_20260723-203907_9mIaknYSH | 4 | 2 | 5 | 1 |

### VibeVoice-only task detections

Collapsed across all three tasks, there are no participant tracks where VibeVoice detects speech and WhisperX does not. At the narrower task-cell level there are 3 VibeVoice-only cases:

| Room | Grid | Track | VibeVoice words | VibeVoice text |
|---|---:|---|---:|---|
| session_20260717-194536_tjN6eNtks | 5 | GKmwIFnzU | 55 | And then I'm about to go see Miss Martinez. We're going to call them in the next five minutes as well to get this scheduled. All right, um it's all set. We're going to call the do… |
| session_20260717-205351_w0hvdqHSM | 6 | s0JmqLZ3b | 1 | Yeah. |
| session_20260717-211838_VR0MaNxeI | 6 | DxX2M5sFg | 23 | had the, had, uh, had, you know, the, you can see it's like, uh, that package, package, the other day. Gonna take them. |

### VibeVoice diarization behavior

VibeVoice assigns 122 distinct `(participant track, speaker_id)` clusters to 102 detected participant tracks. 17 tracks receive more than one speaker ID. Because each file is already a single participant's microphone and WhisperX has no speaker labels, these extra clusters cannot be verified as additional people from transcript data alone; they may reflect cross-talk, background audio, or diarization fragmentation.

## Grid-level comparison

| Grid | Track cells | Detection both / V-only / W-only / neither | Words V/W | Edit sim. | Token F1 |
|---:|---:|---:|---:|---:|---:|
| 6 | 229 | 94 / 2 / 65 / 68 | 4176/5351 | 0.503 | 0.659 |
| 4 | 228 | 79 / 0 / 91 / 58 | 14710/22995 | 0.462 | 0.638 |
| 5 | 228 | 89 / 1 / 95 / 43 | 14613/22841 | 0.469 | 0.642 |

Grid 6 has the highest cross-system agreement and the smallest coverage gap. Grids 4 and 5 contain far more WhisperX-only cells and account for nearly all of the aggregate word-count difference.

## Rooms with identical participant-level speaker detection

Only 7 rooms have no participant-track detection mismatch. Identical detection does not guarantee identical wording, as the last two rows show.

| Room | Detected V/W | Words V/W | Edit sim. | Token F1 |
|---|---:|---:|---:|---:|
| session_20260723-204830_EUY4LdDbh | 4/4 | 1260/1204 | 0.845 | 0.904 |
| session_20260723-205512_1ISDT166k | 4/4 | 2527/2324 | 0.827 | 0.906 |
| session_20260717-185438_qVHC6_oYT | 4/4 | 968/915 | 0.805 | 0.892 |
| session_20260717-185022_mMXeND8_2 | 4/4 | 1522/1479 | 0.803 | 0.876 |
| session_20260723-173804_OefYWl1Gp | 4/4 | 2775/2679 | 0.796 | 0.888 |
| session_20260717-211838_VR0MaNxeI | 4/4 | 593/326 | 0.376 | 0.601 |
| session_20260717-194536_tjN6eNtks | 4/4 | 497/435 | 0.300 | 0.509 |

## Highest room-level text agreement

This ranking uses within-track text similarity; participant coverage can still differ and is shown in the Detected V/W column.

| Room | Detected V/W | Words V/W | Edit sim. | Token F1 |
|---|---:|---:|---:|---:|
| session_20260717-192003_5Zls-JtGn | 2/4 | 2263/2325 | 0.849 | 0.916 |
| session_20260723-181146_ai3PRceQw | 3/4 | 1474/1427 | 0.849 | 0.911 |
| session_20260723-204830_EUY4LdDbh | 4/4 | 1260/1204 | 0.845 | 0.904 |
| session_20260717-181301_OH3o5dl0K | 2/4 | 1664/1582 | 0.842 | 0.897 |
| session_20260723-202143_OqWzxt3pU | 1/4 | 575/602 | 0.833 | 0.906 |
| session_20260723-205512_1ISDT166k | 4/4 | 2527/2324 | 0.827 | 0.906 |
| session_20260717-181610_1kbM_bzLq | 3/4 | 391/383 | 0.815 | 0.889 |
| session_20260717-185438_qVHC6_oYT | 4/4 | 968/915 | 0.805 | 0.892 |
| session_20260717-185022_mMXeND8_2 | 4/4 | 1522/1479 | 0.803 | 0.876 |
| session_20260723-173804_OefYWl1Gp | 4/4 | 2775/2679 | 0.796 | 0.888 |

## Largest room-level text disagreements

Rooms below have at least 20 words in one system and are sorted by ascending word-edit similarity.

| Room | Detected V/W | Words V/W | Edit sim. | Token F1 | W:V words |
|---|---:|---:|---:|---:|---:|
| session_20260717-182046_FJo7npG26 | 0/3 | 0/2836 | 0.000 | 0.000 | n/a |
| session_20260723-191844_T5rgzmUBY | 0/3 | 0/1983 | 0.000 | 0.000 | n/a |
| session_20260717-203832_NaJ7mkBdD | 0/4 | 0/107 | 0.000 | 0.000 | n/a |
| session_20260723-171426_fSD0GoXhr | 0/4 | 0/101 | 0.000 | 0.000 | n/a |
| session_20260723-195105_Nnox74Yxk | 0/3 | 0/66 | 0.000 | 0.000 | n/a |
| session_20260717-210540_m5GY9IZQ_ | 1/4 | 8/51 | 0.000 | 0.000 | 6.38 |
| session_20260723-172359_UlrRepXO_ | 0/2 | 0/48 | 0.000 | 0.000 | n/a |
| session_20260723-173241_Kv3UdLPPK | 0/4 | 0/43 | 0.000 | 0.000 | n/a |
| session_20260723-212458_aH04eFVUH | 1/4 | 8/245 | 0.004 | 0.008 | 30.62 |
| session_20260717-193240_jn5u_cZqG | 1/4 | 11/1267 | 0.007 | 0.017 | 115.18 |
| session_20260717-205351_w0hvdqHSM | 1/4 | 58/202 | 0.010 | 0.138 | 3.48 |
| session_20260723-201356_vybjyFa28 | 1/4 | 445/1139 | 0.016 | 0.054 | 2.56 |

## Participant tracks with an empty VibeVoice source transcript but WhisperX task speech

WhisperX detects lexical speech in 36 of the 36 tracks whose VibeVoice transcript is completely empty. This table is collapsed across grids; the excerpt is diagnostic only.

| Room | Track | Grids with Whisper speech | Whisper words | Example |
|---|---|---|---:|---|
| session_20260717-181104_rjnVRWaqT | qadivpFQG | 6,5,4 | 106 | Chick, chick, chick, chicken to the sea. Oh, son of a bitch. I got it, I got it. Yeah, I guess so. Oh, you can't walk away from the onions either, ok… |
| session_20260717-182046_FJo7npG26 | ZmWkYo1x- | 6,5,4 | 125 | I'm just going to turn that off now because I'm going to use that. I look like I look That's already. Just get in and put that right there and we're… |
| session_20260717-182046_FJo7npG26 | vb4B-qdXV | 6,5,4 | 2709 | You and everything in here suck every day. Goddamn. Cause you were trying to pull off. Here, watch this video. Oh, no, no, no, no, no, no, no. Oh, no… |
| session_20260717-182549_bi3Dh_h1d | teL9JXhNo | 6,4,5 | 106 | All right. I can do the onion part. Yeah. Of cooking fever. Where's my honey? I think they're just going to keep coming out. We're still, where's the… |
| session_20260717-183625_BHChOhKLd | gXW893g8C | 6,5,4 | 1540 | Hi, this is bear. Okay. Well, this is bear. i'm just gonna try cooking and move i guess we all could just work together everybody's on their own I kn… |
| session_20260717-185950_GRnOcCOTe | Rkkwp2aiO | 4,5 | 125 | Cool. Can we just work together more as a team? Because it's annoying that we're not making orders. Because some of them are about to end. So we need… |
| session_20260717-192435_TeDJgLdXM | sucoC_D4T | 5,4 | 46 | No. I don't know. I think we should just put the onions on this side. I don't know. Let's take this one. Oh. Ah! Ah! I'm not the stakes. You may gues… |
| session_20260717-192932_mADtR7bv6 | CaeORp0Nw | 6,5,4 | 1215 | So I guess I should never do that. So yeah, I don't know that I didn't realize that she didn't choose me. So, I have to wait for her to tell me that… |
| session_20260717-193240_jn5u_cZqG | BhtLCQH6L | 6,4,5 | 102 | Thank you. What is bear doing? Bear, you have to chop the onions. Bear, you have to chop the onions on the board first before you can put it in the p… |
| session_20260717-193240_jn5u_cZqG | CmoqMp-mA | 6,4,5 | 1109 | It's your favorite snack. This is why. Fight, fight, fight. Fight, fight, fight. Fight, fight, fight. My little buddy. Three to go. Oh, my gosh. Righ… |
| session_20260717-193550_Rh5h4ERlv | dv7D5Ng3N | 6,4,5 | 517 | Hey! Let's have a little respect for public transportation. You came back. You're not a punk, I've heard about it. Going somewhere? Sorry, jail? Noti… |
| session_20260717-194255_MV_b7wDse | 8nvrR8dpq | 6,4,5 | 1790 | I don't really know what's going on here. Oh, but you will. Hey, guess what? I'm going to come from different places. I'll sign up here. I'll have au… |
| session_20260717-195613_TO_4W6nEk | tE68YKLXy | 6 | 5 | in your food today, buddy. |
| session_20260717-195851_7vQckUpij | qtOCpipki | 6,5,4 | 182 | Mm-hmm. Yeah. Who didn't? Oh. So I didn't wait a week, I guess, then, did I? Nope. Gave who good money? Hello? Okay. Hello. I don't know, I'm a littl… |
| session_20260717-203122_3QkrtpWXj | QcNwox6B6 | 6,4,5 | 1709 | Yeah. Oh, I know, every day. I don't want to go. I don't want to have breakfast. My favorite breakfast is pretty much every day. You see that? I'm go… |
| session_20260717-203832_NaJ7mkBdD | Je3Nyw9o2 | 5,4 | 17 | No. That's my mistake. I won't even let us get it. Somebody's got to get their steaks. |
| session_20260717-205351_w0hvdqHSM | o1A5sTCe2 | 4,5 | 7 | Mm hmm. Thank you. it's Thank you. |
| session_20260723-171426_fSD0GoXhr | fsLyl0Vwu | 6,5,4 | 31 | Of course. you can feel like that has a function. Thank you. I'll care up up structural settlement to call into being? Thank you. Thank you. Thank yo… |
| session_20260723-172359_UlrRepXO_ | Khyk10f9p | 6,5,4 | 44 | Where are you guys feeding the snake? Thank you. Thank you. Okay. Thanks, Phil. Like the steak. You guys can hear me. Thank you. Thank you. No. No su… |
| session_20260723-180425_8YH5nCIBX | bNviDks23 | 6,4,5 | 24 | Hello. Special game. Yeah. Thank you. Okay. Okay. Okay. you you you you Thank you. you so so Okay. you so so Okay. you |
| session_20260723-180425_8YH5nCIBX | wHcVHvzsd | 6,4,5 | 23 | Good. on the top. Ah. Oh, did I not? Did not take a point. Oh. Oh. Oh. Thank you. you Uh-huh. Oh. |
| session_20260723-184010_C5BHnF4k- | XT3RwVsAE | 5,4 | 11 | Thank you. Oh my god. because you're gonna go find it. |
| session_20260723-190824_vpcg-aRJX | 2WbndG7hL | 6,4,5 | 1099 | How do I know which one I am? OK. I am wolf. OK. I guess I am getting a steak. I'm going down. I'm cooking my steak. OK. Oh, wait. I need to get a pl… |
| session_20260723-191000_Mkmc_nXsB | HS0XGyykb | 6,5,4 | 27 | Thank you. Huh. What is it? Any other place? Thank you. Thank you. Thank you. There's the soup done. Thank you. I'll just roll the plates. No. |
| session_20260723-191407_SyI-6emLi | m2V7BdJzi | 6,5,4 | 20 | Hello. All right. Got the steak. Oh, shoot. All right. I got the onions. So I played a soup. you |
| session_20260723-191844_T5rgzmUBY | Myty_SCuO | 6,5,4 | 1849 | And the 1924 National Origins Quota system blocked all of these non-white immigrants. Get it? In the early 1900s, U.S. immigration, it was strictly g… |
| session_20260723-195105_Nnox74Yxk | hE6TpgrgI | 5 | 46 | I don't think so. Max, did you have anything there? Order anything? Bye. Bye. Bye. Fridge dried? A little bit. I'm gaming. I'll put it right there. N… |
| session_20260723-200118_yCvDlc15V | YGJ-e03x0 | 6,4,5 | 710 | Hello, hello, hello. How are you? I'm Kat. Hi, I'm Kat. OK. Oh, I know. Woo hoo. Oh, my God. I'm so bad at this. Okay. I should get some stakes. No s… |
| session_20260723-200856_ncJWJTLYV | -bD3toocz | 6,4,5 | 108 | What the fuck? I'm not so dumb. What the fuck? Hello. Hello. Hello. Oh, my God. Oh, my God. Oh, my God. uh... uh... uh... uh... All right, good. Hell… |
| session_20260723-200856_ncJWJTLYV | c-dP-QRR7 | 6,4,5 | 578 | I'm Fox. I'll grab the steak too. I'm plating the first steak. I'm grabbing another steak. Alright I'll grab some onions to chop. You have to put it… |
| session_20260723-201356_vybjyFa28 | vTNp8of_4 | 6,4,5 | 1023 | Right now. Yeah. Sorry, it's me. Damn, dog. Right-clicking. What did I ask you? What did I ask you? Who is it? What? What you want, Makani? Who is it… |
| session_20260723-202143_OqWzxt3pU | m_zThjKi9 | 6,4,5 | 38 | Okay, I will do the onions Uh, I'm gonna do a stake. I didn't realize that we are running low on time for that. Okay, I'm gonna do a stake. Oh. I got… |
| session_20260723-202143_OqWzxt3pU | oc7idmr29 | 6,4,5 | 19 | I will take this next stick. You done? Okay. okay thank you I don't know. Oh. Hello. Shh. Hey. |
| session_20260723-203907_9mIaknYSH | 0_WNsLsjN | 6,5 | 3 | Thank you. So, |
| session_20260723-204347_a47pxebMr | -EqzbBNpq | 6 | 1 | you |
| session_20260723-212458_aH04eFVUH | Oeu2E8rgi | 6,5 | 15 | Yeah. I'll chop onions. Okay, I guess we've done a good job. Thank you. you |

## Lowest-agreement participant/task examples

These text-only excerpts are provided for manual inspection. They are not adjudications of which system is correct.

### 1. session_20260717-182046_FJo7npG26 / vb4B-qdXV / grid 5

Words V/W: 0/1305; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “Hey Bella, don't you lie. I know you're in here. Is she in your trunk? Did y'all get fired? Bella, where you at? Bella, if you don't answer me, I will do this for an hour. I have an hour left. I will try to find you. I will get the fuck off this agent plane. Where's Waldo, Bella? Okay, Bella, I was…”

### 2. session_20260717-182046_FJo7npG26 / vb4B-qdXV / grid 4

Words V/W: 0/1296; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “How long? How long? Eight years. Eight years, beautiful, beautiful. You guys married? No, fiance. Fiance? When did you fiance? Two years ago. Two years ago, beautiful. Have you guys planned your wedding yet or not yet? You're too busy, too busy. Too busy, what do you do for work that you're so godd…”

### 3. session_20260723-191844_T5rgzmUBY / Myty_SCuO / grid 4

Words V/W: 0/1252; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “Like it became, like I said, they didn't want to defeat everybody. I guess the team was over them. Like, okay, make it about them, but don't make it about them. So, you know, Mark and Dad be like, nah, like, it's key. Like, we see something in his key. Like, we really want to focus on his key right…”

### 4. session_20260717-203122_3QkrtpWXj / QcNwox6B6 / grid 5

Words V/W: 0/910; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “Oh my God. Oh my God. Oh my God. I said 18 states. Getting the snow down, going to the east now. You're healthy. You're not sick. You're out well. You're going to be okay. You're going to be okay. You're going to be okay. You're going to be okay. You're going to be okay. You're going to be okay. an…”

### 5. session_20260723-201356_vybjyFa28 / vTNp8of_4 / grid 5

Words V/W: 0/895; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “Go and get the other eye. You know, maybe I'll be for eight hours for her school, though. Do what? I can't hear shit with you. She's not going to talk to my baby. She's not asking for eight hours for school, though. Her mama ain't giving her damn none of that money. She old enough for her mama to g…”

### 6. session_20260717-194255_MV_b7wDse / 8nvrR8dpq / grid 5

Words V/W: 0/881; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “Come on, guys. Get away from the car. Hello, employee. I'm in first. Gentlemen, the mystery is solved. What's going on? Unfortunately, that is all I can tell you. What? Why? As a new member of the Alamo family, I signed a non-dispensary agreement, which means that while I am privy to company secret…”

### 7. session_20260717-194255_MV_b7wDse / 8nvrR8dpq / grid 4

Words V/W: 0/821; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “You are out of control. I don't really know any part of the entire concept. You know, Mr. Poe, at best, it's the founder of our club, Mr. Trump. The sausage sauce guy? You look like gender on the label. Ah, this is a loose dog on the label. Peggy is just joking. You'll find the hills are they weird…”

### 8. session_20260717-183625_BHChOhKLd / gXW893g8C / grid 4

Words V/W: 0/747; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “Here we are okay, so Yeah And where's the plates go go when you take the plate to the one of the pots that's got cooked food in it like the steak up there and you faced it hit the space bar and then that steak will go on that plate yeah but all right now that red square take the steak down there to…”

### 9. session_20260717-203122_3QkrtpWXj / QcNwox6B6 / grid 4

Words V/W: 0/744; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “You know, one day I came back home. Nice. I've got four different things to do. So that's my work. for this long this Nice. You gotta fucking interesting overcooked. Like, you play with a team and you have to, like, do a kitchen. It's like a super beta version of it. I'm just testing it out, see if…”

### 10. session_20260717-183625_BHChOhKLd / gXW893g8C / grid 5

Words V/W: 0/720; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “And. OK, we're back. I realized my last one. I forgot to shop my onion. oh that's an older top yeah onion soup so where is this choppy board all right i thought we had to do all three oh yeah well i'll try to stay I know I gotta go get a plate. Yeah. As I say, hands are. All right, so where's the o…”

### 11. session_20260723-190824_vpcg-aRJX / 2WbndG7hL / grid 4

Words V/W: 0/687; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “Okay, where am I now? Okay, what's the next order? I'm not sure what I'm supposed to be doing. Okay, I'll grab a steak. Okay. Picking a steak. Okay, plates are down here. Grab a plate. Okay, I'm delivering a steak. Okay, I'm gonna start on, looks like we need another steak. I'll start on another st…”

### 12. session_20260717-192932_mADtR7bv6 / CaeORp0Nw / grid 5

Words V/W: 0/678; edit similarity 0.000; token F1 0.000.

- VibeVoice: “”

- WhisperX: “Okay. I mean, do you doubt what you did caused her death? Is there any doubt in mind what you could have caused her death, caused her to die? Well, at the time when it first landed at them, Now I do now. There's no other way. I just think it was actually true. That way I was just. I would just like…”

## Qualitative review of major discrepancies

The following are text-only inferences from manually inspecting the largest mismatches; audio review is required to adjudicate them.

1. **Complete VibeVoice omissions are the dominant failure mode.** All 36 empty VibeVoice source tracks contain WhisperX task-window words. Several are not merely short generic phrases: `vb4B-qdXV` in `FJo7npG26` has 2,709 WhisperX words, `Myty_SCuO` in `T5rgzmUBY` has 1,849, `8nvrR8dpq` in `MV_b7wDse` has 1,790, and `QcNwox6B6` in `3QkrtpWXj` has 1,709. Their coherent long-form text makes the empty VibeVoice output a material coverage loss, although some content appears unrelated to the cooking task.

2. **Many high-volume unmatched tracks look like background media or off-task conversation.** Examples include a history/immigration discussion on `Myty_SCuO`, TV-like dialogue on `8nvrR8dpq`, and long unrelated conversations on `vb4B-qdXV` and `QcNwox6B6`. This is an inference from subject matter, not proof: WhisperX may be correctly transcribing audible background audio, while VibeVoice may suppress it or fail on the entire track.

3. **Short WhisperX-only tracks often contain generic repetition.** Several low-volume examples repeatedly produce “Thank you,” “Okay,” “you,” or “Oh.” These include `o1A5sTCe2`, `fsLyl0Vwu`, `Khyk10f9p`, `bNviDks23`, and `0_WNsLsjN`. Such phrases are weak evidence of a real speaker without audio and should be prioritized for hallucination/background-noise review rather than accepted solely because a lexical token exists.

4. **VibeVoice can also be the longer or sole transcript.** The three VibeVoice-only task cells include 55 words from a medical scheduling call on `GKmwIFnzU` (grid 5), 23 words on `DxX2M5sFg` (grid 6), and “Yeah” on `s0JmqLZ3b` (grid 6). In `tjN6eNtks`, VibeVoice records 192 words on `GKmwIFnzU` in grid 6 while WhisperX records only five. These require audio review for possible WhisperX omission versus VibeVoice leakage or timing error.

5. **Repetition and boundary differences depress sequence scores even when vocabulary overlaps.** In `vybjyFa28`, VibeVoice repeats “and then” extensively on `iiGEkBdhf`; in `tjN6eNtks`, both systems capture overlapping fragments but with very different coverage. Across all data, token F1 (0.642) is substantially above edit similarity (0.469), consistent with omissions, insertions, repetition, and reordering being more important than completely unrelated vocabularies.

6. **There is also a stable high-agreement subset.** `EUY4LdDbh`, `1ISDT166k`, `qVHC6_oYT`, `mMXeND8_2`, and `OefYWl1Gp` have identical four-of-four participant detection plus room edit similarity around 0.80–0.85 and token F1 around 0.88–0.91. Other rooms, such as `5Zls-JtGn` and `ai3PRceQw`, have similarly strong text agreement on covered tracks but still have WhisperX-only participant detections. When both systems detect speech in the same task/track cell, their aggregate token F1 is 0.835.

Only 235 of 9,359 WhisperX segments assigned to target tasks are flagged below `avg_logprob=-1` (2.5%). Low confidence alone therefore does not account for the broad coverage differences.

## Interpretation limits

- This is a cross-system agreement audit, not WER against a human reference. A low score identifies a review priority, not which system is wrong.
- The source recordings are separate participant tracks. Other voices can leak into a microphone, so “one track = one speaker” is an operational proxy rather than diarization ground truth.
- VibeVoice provides no transcript or timestamp confidence. WhisperX `avg_logprob` is a decoding diagnostic, not a calibrated probability of correctness.
- Generated VibeVoice segment boundaries and WhisperX forced alignment boundaries are methodologically different. Speaking duration is included in CSV outputs for diagnostics but should not be used to rank transcript correctness without audio review.
- Segment assignment includes a whole segment's text in the task window with greatest positive overlap. This mirrors the existing VibeVoice filter but can move boundary-straddling words between adjacent tasks.

## Machine-readable appendices

- [`room_metrics.csv`](room_metrics.csv): one row per room.
- [`room_grid_metrics.csv`](room_grid_metrics.csv): one row per room and target grid.
- [`track_grid_metrics.csv`](track_grid_metrics.csv): one row per eligible participant track and target grid, including the paired transcript text.
- [`summary.json`](summary.json): aggregate metrics and model metadata.

The analysis is reproducible with [`scripts/compare_vibevoice_whisperx.py`](../../scripts/compare_vibevoice_whisperx.py).
